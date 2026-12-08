"""Prediction export and one evaluation protocol (pycocotools) for both detectors."""
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from .data import COCO_FILE, CocoDet

EVAL_CONF, EVAL_IOU, MAX_DET = 0.001, 0.7, 300
METRICS = ["mAP50-95", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large", "AR100"]


def _label2cat(split_dir, class_names):
    js = json.loads((Path(split_dir) / COCO_FILE).read_text())
    name2cat = {c["name"]: c["id"] for c in js["categories"]}
    return js, [name2cat[n] for n in class_names]


@torch.no_grad()
def predict_frcnn(model, split_dir, class_names, device="cuda", batch=8, dataset=None):
    ds = dataset if dataset is not None else CocoDet(split_dir, class_names)
    _, label2cat = _label2cat(split_dir, class_names)
    model.eval().to(device)
    old = (model.roi_heads.score_thresh, model.roi_heads.detections_per_img)
    model.roi_heads.score_thresh, model.roi_heads.detections_per_img = EVAL_CONF, MAX_DET
    out = []
    for s0 in range(0, len(ds), batch):
        items = [ds[i] for i in range(s0, min(s0 + batch, len(ds)))]
        preds = model([x.to(device, non_blocking=True) for x, _ in items])
        for (_, t), p in zip(items, preds):
            for b, sc, l in zip(p["boxes"].cpu().tolist(), p["scores"].cpu().tolist(), p["labels"].cpu().tolist()):
                out.append({"image_id": t["image_id"], "category_id": label2cat[l - 1],
                            "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": sc})
    model.roi_heads.score_thresh, model.roi_heads.detections_per_img = old
    return out


def predict_yolo(yolo, split_dir, class_names, imgsz=640, device=0):
    js, label2cat = _label2cat(split_dir, class_names)
    out = []
    for im in js["images"]:
        r = yolo.predict(str(Path(split_dir) / im["file_name"]), imgsz=imgsz, conf=EVAL_CONF, iou=EVAL_IOU,
                         max_det=MAX_DET, device=device, verbose=False)[0]
        assert r.orig_shape == (im["height"], im["width"]), f"size mismatch {im['file_name']}"
        for b, s, c in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.cls.cpu().tolist()):
            out.append({"image_id": im["id"], "category_id": label2cat[int(c)],
                        "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": s})
    return out


def load_gt(gt_json):
    """COCO ground truth with annotation ids from 1 (pycocotools treats id 0 as unmatched)."""
    js = json.loads(Path(gt_json).read_text())
    for k, a in enumerate(js["annotations"]):
        a["id"] = k + 1
        a.setdefault("iscrowd", 0)
        a.setdefault("area", a["bbox"][2] * a["bbox"][3])
    return js


def coco_evaluate(gt_json, dets, class_names, img_ids=None):
    """Return the evaluated pycocotools COCOeval object (maxDets = 1, 10, 100)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    js = load_gt(gt_json)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = js
        gt.createIndex()
        name2cat = {c["name"]: c["id"] for c in js["categories"]}
        if not dets:
            dets = [dict(image_id=js["images"][0]["id"], category_id=name2cat[class_names[0]],
                         bbox=[0, 0, 1, 1], score=1e-9)]
        E = COCOeval(gt, gt.loadRes(dets), "bbox")
        E.params.catIds = [name2cat[n] for n in class_names]
        if img_ids is not None:
            E.params.imgIds = sorted(img_ids)
        E.evaluate()
        E.accumulate()
        E.summarize()
    return E


def coco_eval(gt_json, dets, class_names):
    """Overall, size-wise and per-class AP as a flat dict."""
    E = coco_evaluate(gt_json, dets, class_names)
    s = E.stats
    res = dict(zip(METRICS, [s[0], s[1], s[2], s[3], s[4], s[5], s[8]]))
    P = E.eval["precision"]
    for k, n in enumerate(class_names):
        p, p50 = P[:, :, k, 0, -1], P[0, :, k, 0, -1]
        res[f"AP50_{n}"] = float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else float("nan")
        res[f"AP_{n}"] = float(np.mean(p[p > -1])) if (p > -1).any() else float("nan")
    return {k: (float("nan") if v is None or v < 0 else float(v)) for k, v in res.items()}


def size_bin(area):
    return "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"


def box_counts(gt_json, class_names):
    """Ground-truth boxes per class and COCO size bin."""
    js = json.loads(Path(gt_json).read_text())
    id2name = {c["id"]: c["name"] for c in js["categories"]}
    rows = {n: {"small": 0, "medium": 0, "large": 0} for n in class_names}
    for a in js["annotations"]:
        n = id2name.get(a["category_id"])
        if n in rows:
            rows[n][size_bin(a.get("area") or a["bbox"][2] * a["bbox"][3])] += 1
    return rows


def _iou_xyxy(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _match(gt_json, dets, class_names, conf, iou_thr):
    js = json.loads(Path(gt_json).read_text())
    name2k = {n: k for k, n in enumerate(class_names)}
    cat2n = {c["id"]: c["name"] for c in js["categories"] if c["name"] in name2k}
    gts, dts = {}, {}
    for a in js["annotations"]:
        if a["category_id"] in cat2n:
            gts.setdefault(a["image_id"], []).append(a)
    for d in dets:
        if d["score"] >= conf:
            dts.setdefault(d["image_id"], []).append(d)
    xy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]
    for im in js["images"]:
        g = gts.get(im["id"], [])
        d = sorted(dts.get(im["id"], []), key=lambda z: -z["score"])
        I = _iou_xyxy(np.array([xy(x["bbox"]) for x in d]).reshape(-1, 4),
                      np.array([xy(a["bbox"]) for a in g]).reshape(-1, 4))
        used = set()
        for i, x in enumerate(d):
            cand = [(I[i, j], j) for j in range(len(g)) if j not in used and I[i, j] >= iou_thr]
            if cand:
                iou, j = max(cand)
                used.add(j)
                yield im, "match", cat2n[g[j]["category_id"]], cat2n[x["category_id"]], iou, x
            else:
                best = I[i].max() if len(g) else 0.0
                yield im, "fp", None, cat2n[x["category_id"]], best, x
        for j, a in enumerate(g):
            if j not in used:
                yield im, "fn", cat2n[a["category_id"]], None, 0.0, a


def confusion_matrix(gt_json, dets, class_names, conf=0.25, iou_thr=0.5):
    """Rows = ground truth, columns = prediction; the last row/column is background."""
    k = {n: i for i, n in enumerate(class_names)}
    K = len(class_names)
    M = np.zeros((K + 1, K + 1), int)
    for _, kind, g, p, _, _ in _match(gt_json, dets, class_names, conf, iou_thr):
        M[k[g] if g else K, k[p] if p else K] += 1
    return M


def failure_table(gt_json, dets, class_names, conf=0.25, iou_thr=0.5):
    """One row per error: FN (missed), FP-bg (background), FP-loc (0.1 <= IoU < iou_thr), CLS (wrong class)."""
    import pandas as pd
    rows = []
    for im, kind, g, p, iou, x in _match(gt_json, dets, class_names, conf, iou_thr):
        if kind == "match" and g == p:
            continue
        t = {"match": "CLS", "fn": "FN"}.get(kind) or ("FP-loc" if iou >= 0.1 else "FP-bg")
        rows.append(dict(image=im["file_name"], type=t, gt_cls=g, pred_cls=p, iou=float(iou),
                         score=x.get("score"), size=size_bin(x["bbox"][2] * x["bbox"][3])))
    return pd.DataFrame(rows, columns=["image", "type", "gt_cls", "pred_cls", "iou", "score", "size"])
