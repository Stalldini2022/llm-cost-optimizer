"""Stage 5: sweep thresholds on the held-out test set, compare to baselines, draw the chart.

  python scripts/04_evaluate.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.common import ROOT, read_jsonl  # noqa: E402
from router.evaluate import plot, summary, sweep  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=str(ROOT / "data/test.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(args.test)
    points = sweep(rows)
    summ = summary(rows, points)

    with open(out / "curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(points[0]))
        w.writeheader()
        w.writerows(points)
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    plot(points, summ, out / "cost_vs_quality.png")

    print(f"Test prompts: {summ['n_test']}")
    print(f"All cheap : quality {summ['quality_cheap']:.2f}   cost ${summ['cost_cheap']:.4f}")
    print(f"All strong: quality {summ['quality_strong']:.2f}   cost ${summ['cost_strong']:.4f}")
    print(f"Oracle    : quality {summ['oracle_quality']:.2f}   cost {summ['oracle_cost_pct_of_strong']:.0f}% of strong")
    print(f"APGR      : router {summ['apgr_router']:.3f}  vs random 0.500")
    best = summ.get("at_95pct_gap_recovered")
    if best:
        print(f"95% of the quality gap at {best['cost_pct_of_strong']:.0f}% of strong cost "
              f"(threshold {best['threshold']:.3f}, {100 * best['share_strong']:.0f}% of prompts sent to strong)")
    print(f"Wrote {out}/summary.json, curve.csv, cost_vs_quality.png")


if __name__ == "__main__":
    main()
