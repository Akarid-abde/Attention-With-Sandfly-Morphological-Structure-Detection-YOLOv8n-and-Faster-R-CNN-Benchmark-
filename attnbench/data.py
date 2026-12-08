"""Dataset preparation and the COCO-format dataset used by Faster R-CNN.

A dataset is given as an Ultralytics ``data.yaml`` (YOLO format). For every split, a COCO
annotation file ``_annotations.coco.json`` is written next to the ``images`` folder, so both
detectors and the evaluation use exactly the same images and boxes.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageOps

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
COCO_FILE = "_annotations.coco.json"
SPLITS = ("train", "val", "test")


def _names(d):
    n = d["names"]
    return [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)


def _split_dirs(d, yaml_path):
    root = Path(d.get("path") or Path(yaml_path).parent)
    if not root.is_absolute():
        root = (Path(yaml_path).parent / root).resolve()
    out = {}
    for sp in SPLITS:
        if not d.get(sp):
            continue
        img_dir = Path(d[sp])
        img_dir = img_dir if img_dir.is_absolute() else (root / img_dir).resolve()
        out[sp] = img_dir
    return root, out


def _label_path(img_path):
    parts = list(img_path.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def yolo_split_to_coco(img_dir, class_names, out_json):
    """Write a COCO annotation file for one YOLO split. Paths in the file are relative to ``out_json``'s folder."""
    img_dir, out_json = Path(img_dir), Path(out_json)
    base = out_json.parent
    images, anns = [], []
    files = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT)
    for i, p in enumerate(files, 1):
        with Image.open(p) as im:
            w, h = ImageOps.exif_transpose(im).size
        images.append({"id": i, "file_name": p.relative_to(base).as_posix(), "width": w, "height": h})
        lab = _label_path(p)
        if not lab.exists():
            continue
        for line in lab.read_text().splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            c = int(v[0])
            xs, ys = [float(t) for t in v[1::2]], [float(t) for t in v[2::2]]
            if len(v) == 5:                                   # box: cls xc yc bw bh
                xc, yc, bw, bh = map(float, v[1:5])
                x0, y0, bw, bh = (xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h
            else:                                             # polygon: enclosing box
                x0, y0 = min(xs) * w, min(ys) * h
                bw, bh = max(xs) * w - x0, max(ys) * h - y0
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c + 1,
                         "bbox": [round(x0, 3), round(y0, 3), round(bw, 3), round(bh, 3)],
                         "area": round(bw * bh, 3), "iscrowd": 0})
    cats = [{"id": k + 1, "name": n} for k, n in enumerate(class_names)]
    out_json.write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    return len(images), len(anns)


def prepare_dataset(data_yaml, out_dir=None, overwrite=False):
    """Check a YOLO dataset and add the COCO annotation files.

    Returns a dict with ``class_names``, ``data_yaml`` (absolute paths, for Ultralytics) and
    ``coco`` = {split: folder containing _annotations.coco.json}.
    """
    data_yaml = Path(data_yaml).resolve()
    d = yaml.safe_load(data_yaml.read_text())
    names = _names(d)
    root, img_dirs = _split_dirs(d, data_yaml)
    for sp in ("train", "val", "test"):
        if sp not in img_dirs:
            raise ValueError(f"data.yaml must define '{sp}' (path to the {sp} images)")
        if not img_dirs[sp].exists():
            raise FileNotFoundError(img_dirs[sp])
    coco = {}
    for sp, img_dir in img_dirs.items():
        split_dir = img_dir.parent if img_dir.name == "images" else img_dir
        js = split_dir / COCO_FILE
        if overwrite or not js.exists():
            n_img, n_box = yolo_split_to_coco(img_dir, names, js)
            print(f"{sp:5s}: {n_img} images, {n_box} boxes -> {js}")
        coco[sp] = str(split_dir)
    abs_yaml = Path(out_dir or data_yaml.parent) / "data_abs.yaml"
    yaml.safe_dump({"path": str(root), "train": str(img_dirs["train"]), "val": str(img_dirs["val"]),
                    "test": str(img_dirs["test"]), "names": names}, open(abs_yaml, "w"), sort_keys=False)
    return {"class_names": names, "data_yaml": str(abs_yaml), "coco": coco}


class CocoDet(torch.utils.data.Dataset):
    """COCO-format split; classes are mapped by name to ``class_names`` (label 0 = background)."""

    def __init__(self, split_dir, class_names, train=False, cache=False):
        self.dir = Path(split_dir)
        self.js = json.loads((self.dir / COCO_FILE).read_text())
        name2label = {n: i + 1 for i, n in enumerate(class_names)}
        self.cat2label = {c["id"]: name2label[c["name"]] for c in self.js["categories"] if c["name"] in name2label}
        self.imgs = self.js["images"]
        self.anns = {im["id"]: [] for im in self.imgs}
        for a in self.js["annotations"]:
            if a["category_id"] in self.cat2label and a["bbox"][2] > 1 and a["bbox"][3] > 1:
                self.anns[a["image_id"]].append(a)
        self.train = train
        self.cache = None
        if cache:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(8) as ex:
                self.cache = list(ex.map(self._load, range(len(self.imgs))))

    def _load(self, i):
        with Image.open(self.dir / self.imgs[i]["file_name"]) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).contiguous()

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        flip = None
        if isinstance(i, tuple):
            i, flip = i
        im = self.imgs[i]
        x = (self.cache[i] if self.cache is not None else self._load(i)).float() / 255.0
        a = self.anns[im["id"]]
        boxes = torch.tensor([[b["bbox"][0], b["bbox"][1], b["bbox"][0] + b["bbox"][2], b["bbox"][1] + b["bbox"][3]]
                              for b in a], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([self.cat2label[b["category_id"]] for b in a], dtype=torch.int64)
        if flip is None:
            flip = self.train and random.random() < 0.5
        if flip:
            x = x.flip(-1)
            w = x.shape[-1]
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
        return x, {"boxes": boxes, "labels": labels, "image_id": im["id"]}


def ram_cache_ok(split_dir, max_gb=4.0):
    js = json.loads((Path(split_dir) / COCO_FILE).read_text())
    return sum(i["width"] * i["height"] * 3 for i in js["images"]) / 1e9 < max_gb


class FlipSampler(torch.utils.data.Sampler):
    """Order and flip decisions from one generator, so a resumed run repeats the same sequence."""

    def __init__(self, n, generator):
        self.n, self.g = n, generator

    def __len__(self):
        return self.n

    def __iter__(self):
        perm = torch.randperm(self.n, generator=self.g).tolist()
        flips = (torch.rand(self.n, generator=self.g) < 0.5).tolist()
        return iter(list(zip(perm, flips)))


def collate(b):
    return tuple(zip(*b))
