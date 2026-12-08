"""Mean and standard deviation over seeds, and paired changes from the baseline with 95% intervals.

    python scripts/summarize.py --out runs_benchmark --margin 1.0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attnbench.stats import plot_paired, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_benchmark", help="output folder of run_benchmark.py")
    ap.add_argument("--margin", type=float, default=1.0, help="practical margin in mAP50-95 points")
    ap.add_argument("--bootstrap", type=int, default=1000, help="number of bootstrap replicates")
    ap.add_argument("--areas", nargs="+", default=["all"], choices=["all", "small", "medium", "large"])
    a = ap.parse_args()
    agg, paired = summarize(a.out, margin=a.margin, B=a.bootstrap, areas=a.areas)
    cols = ["detector", "exp", "n_seeds", "mAP50_mean", "mAP50-95_mean", "mAP50-95_std", "params_M_mean", "FPS_mean"]
    print(agg[[c for c in cols if c in agg]].round(4).to_string(index=False))
    if len(paired):
        print(paired.drop(columns=["per_seed"]).round(2).to_string(index=False))
        plot_paired(paired, Path(a.out) / "results" / "paired_differences.png", margin=a.margin)
    print(f"tables written to {Path(a.out) / 'results'}")


if __name__ == "__main__":
    main()
