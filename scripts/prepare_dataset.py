"""Check a YOLO-format dataset and write the COCO annotation files used for evaluation.

    python scripts/prepare_dataset.py --data path/to/data.yaml
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attnbench.data import COCO_FILE, prepare_dataset  # noqa: E402
from attnbench.evaluate import box_counts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--overwrite", action="store_true", help="rewrite existing COCO files")
    a = ap.parse_args()
    ds = prepare_dataset(a.data, overwrite=a.overwrite)
    print("classes:", ds["class_names"])
    for sp, d in ds["coco"].items():
        c = box_counts(Path(d) / COCO_FILE, ds["class_names"])
        tot = {b: sum(v[b] for v in c.values()) for b in ("small", "medium", "large")}
        print(f"{sp:5s} boxes by size: {tot}")
    print(json.dumps(ds, indent=1))


if __name__ == "__main__":
    main()
