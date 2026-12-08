"""Training of both detectors under one protocol, with resumable runs and one results table."""
import gc
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import efficiency as ef
from . import frcnn as fb
from . import yolo as yb
from .data import CocoDet, FlipSampler, collate, prepare_dataset, ram_cache_ok, COCO_FILE
from .evaluate import coco_eval, predict_frcnn, predict_yolo

DEFAULT_CFG = {
    "imgsz": 640,
    "seeds": [0, 1, 2],
    "modules": ["SE", "ECA", "CBAM", "CoordAtt", "SimAM"],
    "position": "backbone",
    "match_head_init": True,
    "workers": 2,
    "yolo": {"scale": "n", "epochs": 100, "batch": 16, "patience": 30, "optimizer": "SGD", "lr0": 0.01,
             "bifpn_variant": True, "ultralytics_val": True},
    "frcnn": {"modules": None, "epochs": 50, "batch": 4, "lr": 0.01, "weight_decay": 1e-4, "patience": 15,
              "eval_every": 2, "fast": False, "pretrained": True, "dcn_variant": False, "bifpn_variant": False,
              "cache": None},
}


def merge_cfg(user=None):
    cfg = json.loads(json.dumps(DEFAULT_CFG))
    for k, v in (user or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    if cfg["frcnn"]["modules"] is None:
        cfg["frcnn"]["modules"] = list(cfg["modules"])
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_frcnn(model, train_dir, val_dir, class_names, out_dir, epochs=50, batch=4, lr=0.01, weight_decay=1e-4,
                workers=2, seed=0, eval_every=2, patience=15, device="cuda", cache=None, log=print):
    """SGD + warm-up + cosine decay, mixed precision, best-on-validation checkpoint.

    The full training state is saved after every epoch (two alternating files), so calling the
    function again with the same arguments continues an interrupted run.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f, best_f = out_dir / "train_log.json", out_dir / "best.pth"
    ckpts = [out_dir / "last_a.pth", out_dir / "last_b.pth"]
    recipe = dict(epochs=epochs, batch=batch, lr=lr, weight_decay=weight_decay, eval_every=eval_every,
                  patience=patience, seed=seed)
    use_cuda = str(device).startswith("cuda")

    if log_f.exists() and best_f.exists():
        info = json.loads(log_f.read_text())
        model.load_state_dict(torch.load(best_f, map_location=device))
        return model.to(device), info["train_hours"]

    set_seed(seed)
    torch.backends.cudnn.benchmark = True
    if cache is None:
        cache = ram_cache_ok(train_dir)
    tr = CocoDet(train_dir, class_names, train=True, cache=cache)
    va = CocoDet(val_dir, class_names, cache=cache)
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(tr, batch, sampler=FlipSampler(len(tr), g), num_workers=workers,
                                     collate_fn=collate, pin_memory=use_cuda, persistent_workers=workers > 0,
                                     generator=torch.Generator().manual_seed(seed + 1))
    model.to(device)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr, momentum=0.9,
                          weight_decay=weight_decay)
    total, warm = epochs * len(dl), min(500, len(dl) * 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.99 + 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    best, best_ep, hist, elapsed, start = -1, 0, [], 0.0, 1

    ck = None
    for f in ckpts:
        if f.exists():
            try:
                c = torch.load(f, map_location="cpu", weights_only=False)
            except Exception:
                continue
            if ck is None or c["epoch"] > ck["epoch"]:
                ck = c
    if ck is not None:
        if ck["recipe"] != recipe:
            raise RuntimeError(f"{out_dir} was trained with {ck['recipe']}; current settings are {recipe}. "
                               "Restore the settings or delete the folder.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        best, best_ep, hist, elapsed = ck["best"], ck["best_ep"], ck["hist"], ck["elapsed"]
        g.set_state(ck["rng"]["loader"].cpu())
        torch.set_rng_state(ck["rng"]["torch"].cpu())
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        if torch.cuda.is_available() and ck["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state_all([st.cpu() for st in ck["rng"]["cuda"]])
        start = ck["epoch"] + 1
        if best_ep and not best_f.exists():
            best, best_ep = -1, 0
        log(f"resuming {out_dir.name} from epoch {start}")
        ck = None

    t0 = time.time()
    for ep in range(start, epochs + 1):
        model.train()
        run, te = 0.0, time.time()
        for imgs, tg in dl:
            imgs = [i.to(device, non_blocking=True) for i in imgs]
            tg = [{k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in t.items()} for t in tg]
            with torch.autocast("cuda", enabled=use_cuda):
                loss = sum(model(imgs, tg).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        rec = {"epoch": ep, "loss": run / len(dl), "train_sec": round(time.time() - te, 1)}
        stop = False
        if ep % eval_every == 0 or ep == epochs:
            dets = predict_frcnn(model, val_dir, class_names, device=device, dataset=va)
            st = coco_eval(Path(val_dir) / COCO_FILE, dets, class_names)
            rec.update(val_map50=st["mAP50"], val_map=st["mAP50-95"])
            if st["mAP50-95"] > best:
                best, best_ep = st["mAP50-95"], ep
                _atomic_save(model.state_dict(), best_f)
            elif ep - best_ep >= patience:
                stop = True
        hist.append(rec)
        _atomic_save({"epoch": ep, "recipe": recipe, "model": model.state_dict(), "opt": opt.state_dict(),
                      "sched": sched.state_dict(), "scaler": scaler.state_dict(), "best": best, "best_ep": best_ep,
                      "hist": hist, "elapsed": elapsed + time.time() - t0,
                      "rng": {"loader": g.get_state(), "torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                              "python": random.getstate(),
                              "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}},
                     ckpts[ep % 2])
        log(rec)
        if stop:
            log(f"early stop at epoch {ep}")
            break
    hours = (elapsed + time.time() - t0) / 3600
    log_f.write_text(json.dumps({"history": hist, "best_val_map": best, "best_epoch": best_ep,
                                 "train_hours": hours}, indent=1))
    for f in ckpts:
        f.unlink(missing_ok=True)
    if not best_f.exists():
        _atomic_save(model.state_dict(), best_f)
    model.load_state_dict(torch.load(best_f, map_location=device))
    return model, hours


class Benchmark:
    """Runs every configuration with every seed and appends one row per run to ``results/runs.csv``.

    Finished runs are skipped, and interrupted runs are resumed, so the same call can be repeated
    after a disconnection.
    """

    def __init__(self, data_yaml, out_dir, cfg=None):
        self.cfg = merge_cfg(cfg)
        self.out = Path(out_dir).resolve()
        for d in ("runs/yolo", "runs/frcnn", "weights", "results"):
            (self.out / d).mkdir(parents=True, exist_ok=True)
        self.ds = prepare_dataset(data_yaml, out_dir=self.out)
        self.names = self.ds["class_names"]
        self.nc = len(self.names)
        self.test_dir = self.ds["coco"]["test"]
        self.test_gt = str(Path(self.test_dir) / COCO_FILE)
        self.csv = self.out / "results" / "runs.csv"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.out / "results" / "config.json").write_text(json.dumps(self.cfg, indent=1))

    # ------------------------------------------------------------------ bookkeeping
    def done(self, exp, seed):
        if not self.csv.exists():
            return False
        df = pd.read_csv(self.csv)
        return bool(((df.exp == exp) & (df.seed == seed)).any())

    def save_row(self, row):
        df = pd.DataFrame([row])
        if self.csv.exists():
            df = pd.concat([pd.read_csv(self.csv), df], ignore_index=True)
        df.to_csv(self.csv, index=False)

    def yolo_experiments(self):
        exps = [dict(attention=None)] + [dict(attention=a) for a in self.cfg["modules"]]
        if self.cfg["yolo"].get("bifpn_variant"):
            exps.append(dict(attention=None, bifpn=True))
        return exps

    def frcnn_experiments(self):
        f = self.cfg["frcnn"]
        exps = [dict(attention=None)] + [dict(attention=a) for a in f["modules"]]
        if f.get("dcn_variant"):
            exps.append(dict(attention=None, dcn=True))
        if f.get("bifpn_variant"):
            exps.append(dict(attention=None, bifpn=True))
        return exps

    # ------------------------------------------------------------------ YOLOv8
    def run_yolo(self, attention=None, seed=0, bifpn=False, position=None):
        from ultralytics import YOLO
        c, y = self.cfg, self.cfg["yolo"]
        position = position or c["position"]
        name = yb.variant_name(y["scale"], attention, position, bifpn)
        if self.done(name, seed):
            print("skip", name, seed)
            return
        init_seed = seed if c["match_head_init"] else None
        ckpt, n_tr, n_tot = yb.make_pretrained_variant(self.nc, self.out / "weights", y["scale"], attention,
                                                       position, bifpn, init_seed=init_seed)
        run_name = f"{name}_s{seed}"
        run_dir = self.out / "runs" / "yolo" / run_name
        last, marker = run_dir / "weights" / "last.pt", run_dir / "weights" / "best.pt.done"
        dev = 0 if self.device == "cuda" else "cpu"
        if marker.exists() or (last.exists() and self._yolo_finished(last)):
            pass
        elif last.exists():
            YOLO(str(last)).train(resume=True)
        else:
            run_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(ckpt + ".init.json", run_dir / "init.json")
            YOLO(ckpt).train(data=self.ds["data_yaml"], epochs=y["epochs"], imgsz=c["imgsz"], batch=y["batch"],
                             patience=y["patience"], optimizer=y["optimizer"], lr0=y["lr0"], seed=seed,
                             deterministic=True, workers=c["workers"], device=dev,
                             project=str(run_dir.parent), name=run_name, exist_ok=True, plots=False)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("ok")
        r = pd.read_csv(run_dir / "results.csv")
        r.columns = r.columns.str.strip()
        hours = r["time"].max() / 3600 if "time" in r else float("nan")
        best = YOLO(str(run_dir / "weights" / "best.pt"))

        row = dict(exp=name, detector=f"YOLOv8{y['scale']}", attention=attention or "none", position=position,
                   neck=yb.bifpn_mode(bifpn) or "panet", dcn=False, seed=seed, transferred=f"{n_tr}/{n_tot}")
        if y.get("ultralytics_val"):
            v = best.val(data=self.ds["data_yaml"], split="test", imgsz=c["imgsz"], batch=16, plots=False,
                         device=dev, project=str(self.out / "runs" / "yolo_test"), name=run_name, exist_ok=True)
            row.update(ul_mAP50=v.box.map50, ul_mAP50_95=v.box.map)
        dets = predict_yolo(best, self.test_dir, self.names, imgsz=c["imgsz"], device=dev)
        (run_dir / "test_dets_coco.json").write_text(json.dumps(dets))
        m = best.model.float().eval().to(self.device)
        x = torch.zeros(1, 3, c["imgsz"], c["imgsz"], device=self.device)
        row.update(params_M=ef.count_params(m) / 1e6, GFLOPs=ef.gflops(m, x),
                   latency_ms=ef.latency_ms(ef.yolo_end2end(m), x), train_hours=hours,
                   **coco_eval(self.test_gt, dets, self.names))
        row["FPS"] = 1000 / row["latency_ms"]
        self.save_row(row)
        print(f"{run_name}: test mAP50-95 = {row['mAP50-95']:.4f}")
        del best, m
        gc.collect()
        torch.cuda.empty_cache()

    @staticmethod
    def _yolo_finished(last_pt):
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        return ck.get("epoch", -1) == -1 or ck.get("optimizer") is None

    # ------------------------------------------------------------------ Faster R-CNN
    def run_frcnn(self, attention=None, seed=0, dcn=False, bifpn=False, position=None):
        c, f = self.cfg, self.cfg["frcnn"]
        position = position or c["position"]
        name = fb.variant_name(attention, position, dcn, bifpn)
        if self.done(name, seed):
            print("skip", name, seed)
            return
        run_dir = self.out / "runs" / "frcnn" / f"{name}_s{seed}"
        set_seed(seed)
        model = fb.build_frcnn(self.nc + 1, attention, position, dcn, bifpn, pretrained=f["pretrained"],
                               imgsz=c["imgsz"], fast=f["fast"])
        model, hours = train_frcnn(model, self.ds["coco"]["train"], self.ds["coco"]["val"], self.names, run_dir,
                                   epochs=f["epochs"], batch=f["batch"], lr=f["lr"], weight_decay=f["weight_decay"],
                                   workers=c["workers"], seed=seed, eval_every=f["eval_every"],
                                   patience=f["patience"], device=self.device, cache=f["cache"])
        dets = predict_frcnn(model, self.test_dir, self.names, device=self.device)
        (run_dir / "test_dets_coco.json").write_text(json.dumps(dets))
        model.eval()
        x = torch.zeros(3, c["imgsz"], c["imgsz"], device=self.device)
        model.roi_heads.score_thresh = 0.25
        row = dict(exp=name, detector="FasterRCNN-R50-FPN", attention=attention or "none", position=position,
                   neck="bifpn" if bifpn else "fpn", dcn=dcn, seed=seed, transferred="",
                   params_M=ef.count_params(model) / 1e6,
                   GFLOPs=ef.gflops_frcnn(model, c["imgsz"], device=self.device),
                   latency_ms=ef.latency_ms(lambda t: model([t]), x), train_hours=hours,
                   **coco_eval(self.test_gt, dets, self.names))
        row["FPS"] = 1000 / row["latency_ms"]
        self.save_row(row)
        print(f"{run_dir.name}: test mAP50-95 = {row['mAP50-95']:.4f}")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ all runs
    def run(self, detectors=("yolo", "frcnn"), seeds=None):
        for seed in seeds or self.cfg["seeds"]:
            if "yolo" in detectors:
                for e in self.yolo_experiments():
                    self.run_yolo(seed=seed, **e)
            if "frcnn" in detectors:
                for e in self.frcnn_experiments():
                    self.run_frcnn(seed=seed, **e)
