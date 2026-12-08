"""YOLOv8 variants with attention modules or a BiFPN-style neck.

COCO-pretrained YOLOv8 weights are transferred with layer re-indexing, so every
variant starts from the same pretrained tensors as the baseline.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
import yaml

from . import modules as am

import ultralytics.nn.tasks as _tasks

for _name, _cls in {**am.ATTENTION, **am.ATTENTION_ID}.items():
    setattr(_tasks, _name, _cls)
# WConcat with default arguments is a plain torch.cat, so the baseline is unchanged.
_tasks.Concat = am.WConcat

SCALES = {"n": [0.33, 0.25, 1024], "s": [0.33, 0.50, 1024], "m": [0.67, 0.75, 768],
          "l": [1.00, 1.00, 512], "x": [1.00, 1.25, 512]}
BACKBONE = [
    [-1, 1, "Conv", [64, 3, 2]],      # 0  P1/2
    [-1, 1, "Conv", [128, 3, 2]],     # 1  P2/4
    [-1, 3, "C2f", [128, True]],      # 2
    [-1, 1, "Conv", [256, 3, 2]],     # 3  P3/8
    [-1, 6, "C2f", [256, True]],      # 4  P3 feature
    [-1, 1, "Conv", [512, 3, 2]],     # 5  P4/16
    [-1, 6, "C2f", [512, True]],      # 6  P4 feature
    [-1, 1, "Conv", [1024, 3, 2]],    # 7  P5/32
    [-1, 3, "C2f", [1024, True]],     # 8
    [-1, 1, "SPPF", [1024, 5]],       # 9  P5 feature
]
HEAD = [
    [-1, 1, "nn.Upsample", [None, 2, "nearest"]],  # 10
    [[-1, 6], 1, "Concat", [1]],                   # 11
    [-1, 3, "C2f", [512]],                         # 12
    [-1, 1, "nn.Upsample", [None, 2, "nearest"]],  # 13
    [[-1, 4], 1, "Concat", [1]],                   # 14
    [-1, 3, "C2f", [256]],                         # 15 P3 out
    [-1, 1, "Conv", [256, 3, 2]],                  # 16
    [[-1, 12], 1, "Concat", [1]],                  # 17
    [-1, 3, "C2f", [512]],                         # 18 P4 out
    [-1, 1, "Conv", [512, 3, 2]],                  # 19
    [[-1, 9], 1, "Concat", [1]],                   # 20
    [-1, 3, "C2f", [1024]],                        # 21 P5 out
    [[15, 18, 21], 1, "Detect", ["nc"]],           # 22
]
OUT_CH = {4: 256, 6: 512, 9: 1024, 15: 256, 18: 512, 21: 1024}

# Index of the layer after which the module is inserted.
POSITIONS = {
    "none": [],
    "backbone": [4, 6, 9],   # P3, P4, P5 backbone outputs (default)
    "p3": [4],
    "p4p5": [6, 9],
    "neck": [15, 18, 21],
}


def _ch(c, scale):
    _, w, mx = SCALES[scale]
    return int(math.ceil(min(c, mx) * w / 8) * 8)


def bifpn_mode(bifpn):
    """True/'full': weighted fusion + P4 skip; 'weights': weighted fusion only; 'skip': P4 skip only."""
    return {True: "full", False: None, None: None}.get(bifpn, bifpn)


def build_yaml(nc, scale="n", attention=None, position="backbone", bifpn=False):
    """Return (model yaml dict, old -> new layer index map)."""
    layers = copy.deepcopy(BACKBONE + HEAD)
    mode = bifpn_mode(bifpn)
    assert mode in (None, "full", "weights", "skip"), bifpn
    if mode in ("full", "weights"):
        for l in layers:
            if l[2] == "Concat":
                l[3] = [1, len(l[0])]
    if mode in ("full", "skip"):
        layers[17] = [[-1, 12, 6], 1, "Concat", [1, 3] if mode == "full" else [1]]
    pos = POSITIONS[position] if attention else []
    new_idx = {j: j + sum(p < j for p in pos) for j in range(len(layers))}
    ref = {j: new_idx[j] + (1 if j in pos else 0) for j in range(len(layers))}

    def remap(f):
        if isinstance(f, list):
            return [x if x == -1 else ref[x] for x in f]
        return f if f == -1 else ref[f]

    out = []
    for j, (f, n, m, a) in enumerate(layers):
        out.append([remap(f), n, m, a])
        if j in pos:
            args = [] if attention in ("SimAM", "SimAMId") else [_ch(OUT_CH[j], scale)]
            out.append([-1, 1, attention, args])
    nb = len(BACKBONE) + sum(p < len(BACKBONE) for p in pos)
    d = {"nc": nc, "scales": {scale: SCALES[scale]}, "scale": scale,
         "backbone": out[:nb], "head": out[nb:]}
    return d, new_idx


def variant_name(scale, attention, position="backbone", bifpn=False):
    s = f"yolov8{scale}_" + (attention or "base")
    if attention and position != "backbone":
        s += f"_{position}"
    return s + {None: "", "full": "_bifpn", "weights": "_bifpnW", "skip": "_bifpnS"}[bifpn_mode(bifpn)]


def make_pretrained_variant(nc, out_dir, scale="n", attention=None, position="backbone",
                            bifpn=False, pretrained=None, init_seed=None, verbose=False):
    """Build a variant, load the re-indexed COCO weights and save it as a .pt checkpoint.

    If ``init_seed`` is given, the randomly initialised part of the Detect head is copied from
    a baseline built with the same seed, so all variants of one seed start from the same head.
    Returns (checkpoint path, transferred tensors, total tensors).
    """
    from ultralytics.nn.tasks import DetectionModel
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = variant_name(scale, attention, position, bifpn)
    d, new_idx = build_yaml(nc, scale, attention, position, bifpn)
    (out_dir / f"{name}.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
    if init_seed is not None:
        torch.manual_seed(init_seed)
    model = DetectionModel(copy.deepcopy(d), ch=3, nc=nc, verbose=verbose)

    pretrained = pretrained or f"yolov8{scale}.pt"
    if not Path(pretrained).exists():
        from ultralytics.utils.downloads import attempt_download_asset
        pretrained = attempt_download_asset(pretrained)
    ck = torch.load(pretrained, map_location="cpu", weights_only=False)
    src = (ck.get("ema") or ck["model"]).float().state_dict()
    renamed = {}
    for k, v in src.items():
        p = k.split(".")
        if p[0] == "model" and p[1].isdigit():
            p[1] = str(new_idx[int(p[1])])
        renamed[".".join(p)] = v
    dst = model.state_dict()
    ok = {k: v for k, v in renamed.items() if k in dst and dst[k].shape == v.shape}
    model.load_state_dict(ok, strict=False)
    info = {"variant": name, "init_seed": init_seed, "transferred": len(ok), "total": len(dst),
            "untransferred": sorted(k for k in dst if k not in ok)}

    if init_seed is not None:
        torch.manual_seed(init_seed)
        ref = DetectionModel(copy.deepcopy(build_yaml(nc, scale)[0]), ch=3, nc=nc, verbose=False)
        det_old = len(BACKBONE) + len(HEAD) - 1
        det_new = new_idx[det_old]
        copied = {}
        for k, v in ref.state_dict().items():
            p = k.split(".")
            if p[0] == "model" and p[1] == str(det_old):
                p[1] = str(det_new)
                k2 = ".".join(p)
                if k2 in dst and k2 not in ok and dst[k2].shape == v.shape:
                    copied[k2] = v
        model.load_state_dict(copied, strict=False)
        h = hashlib.sha1()
        for k in sorted(copied):
            h.update(".".join(k.split(".")[2:]).encode())
            h.update(copied[k].detach().cpu().numpy().tobytes())
        info.update(head_tensors_matched=len(copied), head_init_fingerprint=h.hexdigest()[:12])

    path = out_dir / (f"{name}.pt" if init_seed is None else f"{name}_init{init_seed}.pt")
    torch.save({"model": model, "train_args": {}, "date": None, "version": None}, path)
    Path(str(path) + ".init.json").write_text(json.dumps(info, indent=1))
    return str(path), len(ok), len(dst)
