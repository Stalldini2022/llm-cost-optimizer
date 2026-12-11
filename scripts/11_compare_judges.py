"""Two judges disagree. How, exactly? (Free: no API calls.)

Compares the original judge (scores in data/judged.jsonl) with every second judge saved by
09_label_noise.py (data/rejudged.jsonl), on the prompts both scored:

  - average score each judge gives the cheap and the strong answers, and the gap between them
  - how often each judge says "cheap is good enough" (the router's label)
  - length preference: does a judge give higher scores to longer answers?
    (correlation between score and log answer length, and between the strong-minus-cheap score
     gap and how much longer the strong answer is)
  - what a perfect router would cost under each judge's labels

  python scripts/11_compare_judges.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from router.common import ROOT, load_config, read_jsonl  # noqa: E402


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else float("nan")


def ntoks(side):
    return side.get("output_tokens") or len((side.get("text") or "").split())


def describe(name, cheap, strong, rows, margin):
    cl = np.log([max(ntoks(r["cheap"]), 1) for r in rows])
    sl = np.log([max(ntoks(r["strong"]), 1) for r in rows])
    cc = np.array([r["cheap"]["cost_usd"] for r in rows])
    sc = np.array([r["strong"]["cost_usd"] for r in rows])
    good = cheap >= strong - margin
    oracle_keep = cheap >= strong
    return {
        "judge": name,
        "avg_cheap": float(cheap.mean()), "avg_strong": float(strong.mean()),
        "gap": float((strong - cheap).mean()),
        "cheap_good_enough": float(good.mean()),
        "score_vs_length": corr(np.concatenate([cheap, strong]), np.concatenate([cl, sl])),
        "gap_vs_length_gap": corr(strong - cheap, sl - cl),
        "oracle_cost_pct": float(100 * np.where(oracle_keep, cc, sc).sum() / sc.sum()),
    }


def main():
    cfg = load_config()
    margin = cfg["labeling"]["margin"]
    rows = {r["id"]: r for r in read_jsonl(ROOT / "data/judged.jsonl")}
    path = ROOT / "data/rejudged.jsonl"
    if not path.exists():
        raise SystemExit("No data/rejudged.jsonl yet: run 09_label_noise.py first.")
    by_tag = {}
    for s in read_jsonl(path):
        if s["cheap_score2"] is not None and s["strong_score2"] is not None and s["id"] in rows:
            by_tag.setdefault(s["tag"], []).append(s)

    original = cfg["judge"]["name"]
    report = []
    for tag, saved in by_tag.items():
        common = [rows[s["id"]] for s in saved]
        c1 = np.array([r["cheap_score"] for r in common], float)
        s1 = np.array([r["strong_score"] for r in common], float)
        c2 = np.array([s["cheap_score2"] for s in saved], float)
        s2 = np.array([s["strong_score2"] for s in saved], float)
        a, b = describe(f"{original} (original)", c1, s1, common, margin), describe(tag, c2, s2, common, margin)
        both = (c1 >= s1 - margin) == (c2 >= s2 - margin)
        print(f"\n=== {len(common)} prompts scored by both: {a['judge']}  vs  {b['judge']} ===")
        print(f"{'':<34} {'original':>10} {'second':>10}")
        print(f"{'avg score, cheap answers':<34} {a['avg_cheap']:>10.2f} {b['avg_cheap']:>10.2f}")
        print(f"{'avg score, strong answers':<34} {a['avg_strong']:>10.2f} {b['avg_strong']:>10.2f}")
        print(f"{'strong minus cheap (avg gap)':<34} {a['gap']:>10.2f} {b['gap']:>10.2f}")
        print(f"{'cheap good enough (label rate)':<34} {a['cheap_good_enough']:>10.0%} {b['cheap_good_enough']:>10.0%}")
        print(f"{'score vs answer length (corr)':<34} {a['score_vs_length']:>10.2f} {b['score_vs_length']:>10.2f}")
        print(f"{'score gap vs length gap (corr)':<34} {a['gap_vs_length_gap']:>10.2f} {b['gap_vs_length_gap']:>10.2f}")
        print(f"{'perfect router cost (% strong)':<34} {a['oracle_cost_pct']:>9.0f}% {b['oracle_cost_pct']:>9.0f}%")
        print(f"Judges agree on the label for {both.mean():.0%} of these prompts.")
        notes = []
        if abs(a["gap"] - b["gap"]) > 0.5:
            notes.append(f"The judges see different quality gaps ({a['gap']:.1f} vs {b['gap']:.1f} points): "
                         "how much better the strong model is depends on who is grading.")
        if max(a["score_vs_length"], b["score_vs_length"]) > 0.3:
            longer = a if a["score_vs_length"] >= b["score_vs_length"] else b
            notes.append(f"{longer['judge']} rewards longer answers more (corr {longer['score_vs_length']:.2f}).")
        for n in notes:
            print("  - " + n)
        report.append({"tag": tag, "prompts": len(common), "label_agreement": float(both.mean()),
                       "original": a, "second": b, "notes": notes})

    out = ROOT / "results/judge_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
