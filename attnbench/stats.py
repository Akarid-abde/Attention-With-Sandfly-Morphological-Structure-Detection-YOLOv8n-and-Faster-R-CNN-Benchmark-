"""Aggregation over seeds and paired uncertainty of the change from the baseline.

For each variant, the change in test mAP50-95 is computed against the baseline trained with the
same seed, on the same test images. Its 95% interval comes from a two-level bootstrap that
resamples the seeds and then the test images (the same images for both models).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import COCO_FILE
from .evaluate import coco_evaluate

AREA_INDEX = {"all": 0, "small": 1, "medium": 2, "large": 3}
SUMMARY_METRICS = ["mAP50", "mAP50-95", "mAP75", "mAP_medium", "mAP_large", "AR100",
                   "params_M", "GFLOPs", "FPS", "train_hours"]


def prep_bootstrap(E, area="all"):
    """Matching results of an evaluated COCOeval, sorted by score, so that AP can be recomputed
    for any resample of the test images without matching again."""
    p = E.params
    K, A, I, T = len(p.catIds), len(p.areaRng), len(p.imgIds), len(p.iouThrs)
    a = AREA_INDEX[area]
    per = []
    for k in range(K):
        sc, dm, di, im, npig = [], [], [], [], np.zeros(I)
        for i in range(I):
            e = E.evalImgs[k * A * I + a * I + i]
            if e is None:
                continue
            s_ = np.asarray(e["dtScores"], float)
            sc.append(s_)
            im.append(np.full(len(s_), i))
            dm.append(np.asarray(e["dtMatches"]).reshape(T, -1) > 0)
            di.append(np.asarray(e["dtIgnore"], bool).reshape(T, -1))
            npig[i] = np.count_nonzero(np.asarray(e["gtIgnore"]) == 0)
        if sc:
            sc = np.concatenate(sc)
            order = np.argsort(-sc, kind="mergesort")
            dm, di = np.concatenate(dm, 1)[:, order], np.concatenate(di, 1)[:, order]
            tp, fp, img = dm & ~di, ~dm & ~di, np.concatenate(im)[order]
            hit = np.nonzero(tp.any(0))[0]
            n = hit[-1] + 1 if hit.size else 0
            per.append(dict(tp=tp[:, :n].astype(float), fp=fp[:, :n].astype(float), img=img[:n], npig=npig))
        else:
            per.append(dict(tp=np.zeros((T, 0)), fp=np.zeros((T, 0)), img=np.zeros(0, int), npig=npig))
    return dict(per=per, imgIds=list(p.imgIds), recThrs=p.recThrs, T=T, K=K, I=I)


def map_from_sample(prep, idx):
    """COCO mAP on the image index list ``idx`` (an image drawn twice counts twice)."""
    R, T, K = prep["recThrs"], prep["T"], prep["K"]
    w = np.bincount(np.asarray(idx, int), minlength=prep["I"]).astype(float)
    aps = np.full((T, K), -1.0)
    for k in range(K):
        c = prep["per"][k]
        npig = float(w @ c["npig"])
        if npig == 0:
            continue
        if c["img"].size == 0:
            aps[:, k] = 0.0
            continue
        dw = w[c["img"]]
        tps = np.cumsum(c["tp"] * dw, axis=1)
        fps = np.cumsum(c["fp"] * dw, axis=1)
        rc = tps / npig
        pr = tps / (fps + tps + np.spacing(1))
        pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
        n = rc.shape[1]
        for t in range(T):
            inds = np.searchsorted(rc[t], R, side="left")
            ok = inds < n
            q = np.zeros(len(R))
            q[ok] = pr[t, inds[ok]]
            aps[t, k] = q.mean()
    v = aps[aps > -1]
    return float(v.mean()) if v.size else float("nan")


def paired_delta(preps_var, preps_base, B=1000, seed=0):
    """Mean paired change (points) with a 95% two-level bootstrap interval. preps_*: {train_seed: prep}."""
    seeds = sorted(set(preps_var) & set(preps_base))
    assert seeds, "no common seeds"
    n = len(preps_var[seeds[0]]["imgIds"])
    full = list(range(n))
    per_seed = {s: 100 * (map_from_sample(preps_var[s], full) - map_from_sample(preps_base[s], full)) for s in seeds}
    rng = np.random.default_rng(seed)
    draws = np.empty(B)
    for b in range(B):
        ss = rng.choice(seeds, len(seeds), replace=True)
        idx = rng.integers(0, n, n)
        d = np.array([map_from_sample(preps_var[s], idx) - map_from_sample(preps_base[s], idx) for s in ss])
        draws[b] = 100 * np.nanmean(d) if (~np.isnan(d)).any() else np.nan
    return dict(seeds=seeds, point=float(np.mean(list(per_seed.values()))), per_seed=per_seed,
                lo=float(np.nanpercentile(draws, 2.5)), hi=float(np.nanpercentile(draws, 97.5)))


def classify(lo, hi, margin):
    """Decision against a practical margin (points), fixed before looking at the results."""
    if hi < -margin:
        return "worse beyond margin"
    if lo > margin:
        return "better beyond margin"
    if -margin < lo and hi < margin:
        return "equivalent within margin"
    if hi < 0:
        return "lower"
    if lo > 0:
        return "higher"
    return "inconclusive"


def summarize(out_dir, margin=1.0, B=1000, areas=("all",)):
    """Write results/summary_mean_std.csv and results/paired_differences.csv; return both tables."""
    out = Path(out_dir)
    df = pd.read_csv(out / "results" / "runs.csv")
    key = ["detector", "exp"]
    metrics = [m for m in SUMMARY_METRICS if m in df]
    agg = df.groupby(key)[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg["n_seeds"] = df.groupby(key).size().values
    agg.to_csv(out / "results" / "summary_mean_std.csv", index=False)

    test_gt, names = _test_gt(out)
    rows = []
    for det, g in df.groupby("detector"):
        base = g[g.attention.eq("none") & g.neck.isin(["panet", "fpn"]) & ~g.dcn.astype(bool)].exp.unique()
        if len(base) != 1:
            continue
        base = base[0]
        sub = "yolo" if det.startswith("YOLO") else "frcnn"
        preps = {}
        for _, r in g.iterrows():
            f = out / "runs" / sub / f"{r.exp}_s{int(r.seed)}" / "test_dets_coco.json"
            if not f.exists():
                continue
            E = coco_evaluate(test_gt, json.loads(f.read_text()), names)
            for area in areas:
                preps[(r.exp, int(r.seed), area)] = prep_bootstrap(E, area)
        for exp in g.exp.unique():
            if exp == base:
                continue
            for area in areas:
                pv = {s: p for (e, s, a), p in preps.items() if e == exp and a == area}
                pb = {s: p for (e, s, a), p in preps.items() if e == base and a == area}
                if not set(pv) & set(pb):
                    continue
                r = paired_delta(pv, pb, B=B)
                rows.append(dict(detector=det, variant=exp, baseline=base, area=area, seeds=r["seeds"],
                                 delta_points=r["point"], ci95_lo=r["lo"], ci95_hi=r["hi"],
                                 per_seed={k: round(v, 2) for k, v in r["per_seed"].items()},
                                 decision=classify(r["lo"], r["hi"], margin)))
    paired = pd.DataFrame(rows)
    paired.to_csv(out / "results" / "paired_differences.csv", index=False)
    return agg, paired


def _test_gt(out):
    import yaml
    d = yaml.safe_load((out / "data_abs.yaml").read_text())
    names = d["names"]
    img_dir = Path(d["test"])
    split_dir = img_dir.parent if img_dir.name == "images" else img_dir
    return str(split_dir / COCO_FILE), names


def plot_paired(paired, path=None, margin=1.0):
    import matplotlib.pyplot as plt
    p = paired[paired.area == "all"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(p) + 1.2))
    y = np.arange(len(p))[::-1]
    ax.axvspan(-margin, margin, color="0.9", zorder=0)
    ax.axvline(0, color="k", lw=0.7)
    ax.errorbar(p.delta_points, y, xerr=[p.delta_points - p.ci95_lo, p.ci95_hi - p.delta_points],
                fmt="o", capsize=3, color="#1f4e79")
    ax.set_yticks(y)
    ax.set_yticklabels(p.detector.str.replace("FasterRCNN-R50-FPN", "FRCNN") + "  " + p.variant)
    ax.set_xlabel("Change in test mAP50-95 vs. baseline (points), 95% interval")
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=200, bbox_inches="tight")
    return fig
