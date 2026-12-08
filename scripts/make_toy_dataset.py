"""Create a tiny synthetic dataset (YOLO format) to check the pipeline without real data.

    python scripts/make_toy_dataset.py --out toy_data
"""
import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="toy_data")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--n", nargs=3, type=int, default=[24, 8, 8], metavar=("TRAIN", "VAL", "TEST"))
    a = ap.parse_args()
    rnd = random.Random(0)
    root = Path(a.out)
    for split, n in zip(["train", "valid", "test"], a.n):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        for i in range(n):
            s = a.size
            im = Image.new("RGB", (s, s), tuple(rnd.randint(150, 230) for _ in range(3)))
            dr = ImageDraw.Draw(im)
            lines = []
            for _ in range(rnd.randint(1, 4)):
                c = rnd.randint(0, 1)
                w, h = rnd.randint(s // 8, s // 3), rnd.randint(s // 8, s // 3)
                x, y = rnd.randint(0, s - w), rnd.randint(0, s - h)
                (dr.rectangle if c == 0 else dr.ellipse)([x, y, x + w, y + h], fill=(40, 40, 160) if c == 0 else (160, 40, 40))
                lines.append(f"{c} {(x + w / 2) / s:.6f} {(y + h / 2) / s:.6f} {w / s:.6f} {h / s:.6f}")
            im.save(root / split / "images" / f"{split}_{i:03d}.jpg")
            (root / split / "labels" / f"{split}_{i:03d}.txt").write_text("\n".join(lines) + "\n")
    (root / "data.yaml").write_text("path: .\ntrain: train/images\nval: valid/images\ntest: test/images\n"
                                    "names: [square, disc]\n")
    print("toy dataset written to", root.resolve())


if __name__ == "__main__":
    main()
