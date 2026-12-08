"""Train and evaluate the baseline and every attention variant.

    python scripts/run_benchmark.py --data path/to/data.yaml --out runs_benchmark
    python scripts/run_benchmark.py --data data.yaml --config configs/quick_test.yaml --detectors yolo
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attnbench import Benchmark  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Ultralytics data.yaml of your dataset (YOLO format)")
    ap.add_argument("--out", default="runs_benchmark", help="output folder")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "default.yaml"))
    ap.add_argument("--detectors", nargs="+", default=["yolo", "frcnn"], choices=["yolo", "frcnn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="override the seeds of the config")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)) or {}
    Benchmark(a.data, a.out, cfg).run(detectors=a.detectors, seeds=a.seeds)


if __name__ == "__main__":
    main()
