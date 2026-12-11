"""How noisy are the labels? Re-judge a sample of answers and measure how often the label flips.

Every training label comes from one judge call per answer. If judging the same answer again
often gives a different score, some labels are effectively coin flips, and no router can learn
them. This script measures that.

  python scripts/09_label_noise.py --n 100                                  # same judge, sampled (temperature 0.7)
  python scripts/09_label_noise.py --n 100 --judge some-provider/other-model # a second judge from another company
  python scripts/09_label_noise.py --n all --write-average                   # re-judge everything, average the scores
  python scripts/09_label_noise.py --n 50 --dry-run                          # simulate: no key, no cost

Cost: 2 judge calls per prompt (about $0.50 for 100 prompts at the pilot's prices).
Progress is saved after every prompt; rerun the same command to resume.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from router.common import ROOT, load_config, read_jsonl, write_jsonl  # noqa: E402


def label(cheap, strong, margin):
    return int(cheap >= strong - margin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(ROOT / "data/judged.jsonl"))
    ap.add_argument("--n", default="100", help="how many prompts to re-judge, or 'all'")
    ap.add_argument("--judge", help="judge model for the second opinion (default: the same judge as config.yaml)")
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="sampling temperature for the re-judge; 0 makes the same judge repeat itself")
    ap.add_argument("--out", default=str(ROOT / "data/rejudged.jsonl"))
    ap.add_argument("--write-average", action="store_true",
                    help="also write data/judged_avg.jsonl with first and second scores averaged")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="simulate re-judging: no key, no cost")
    args = ap.parse_args()
    cfg = load_config()
    margin = cfg["labeling"]["margin"]
    judge_model = args.judge or cfg["judge"]["name"]
    same_judge = judge_model == cfg["judge"]["name"]

    rows = read_jsonl(args.inp)
    sample = rows if args.n == "all" else random.Random(args.seed).sample(rows, min(int(args.n), len(rows)))
    tag = f"{judge_model}@{args.temperature}" + (" (dry run)" if args.dry_run else "")

    out = Path(args.out)
    saved = {(r["id"], r["tag"]): r for r in read_jsonl(out)} if out.exists() else {}
    print(f"Re-judging {len(sample)} prompts with {judge_model} "
          f"({'same judge' if same_judge else 'a different judge'}, temperature {args.temperature})"
          + (" -- DRY RUN" if args.dry_run else ""))

    if args.dry_run:
        rng = random.Random(args.seed + 1)

        def rejudge(question, answer, first):
            return float(min(10, max(1, round(first + rng.gauss(0, 1.2)))))
    else:
        from router.judge import judge
        from router.llm import LLMClient
        client = LLMClient(cfg)

        def rejudge(question, answer, first):
            return judge(client, judge_model, question, answer, cfg["judge"]["max_tokens"], args.temperature)[0]

    pairs = []
    for i, r in enumerate(sample):
        key = (r["id"], tag)
        if key not in saved:
            try:
                c2 = rejudge(r["prompt"], r["cheap"]["text"], r["cheap_score"])
                s2 = rejudge(r["prompt"], r["strong"]["text"], r["strong_score"])
            except Exception as e:
                write_jsonl(list(saved.values()), out)
                raise SystemExit(f"Stopped at prompt {i + 1} ({e}). Progress saved; run the same command again to resume.")
            saved[key] = {"id": r["id"], "tag": tag, "cheap_score2": c2, "strong_score2": s2}
            write_jsonl(list(saved.values()), out)
            print(f"[{i + 1}/{len(sample)}] cheap {r['cheap_score']:.0f}->{c2 if c2 is None else round(c2)}  "
                  f"strong {r['strong_score']:.0f}->{s2 if s2 is None else round(s2)}")
        s = saved[key]
        if s["cheap_score2"] is not None and s["strong_score2"] is not None:
            pairs.append((r, s))

    if not pairs:
        raise SystemExit("No usable re-judgments.")
    first = np.array([[r["cheap_score"], r["strong_score"]] for r, _ in pairs]).ravel()
    second = np.array([[s["cheap_score2"], s["strong_score2"]] for _, s in pairs]).ravel()
    l1 = np.array([label(r["cheap_score"], r["strong_score"], margin) for r, _ in pairs])
    l2 = np.array([label(s["cheap_score2"], s["strong_score2"], margin) for _, s in pairs])
    flip = float((l1 != l2).mean())
    stats = {
        "prompts": len(pairs), "judge": judge_model, "same_judge": same_judge, "temperature": args.temperature,
        "dry_run": args.dry_run,
        "score_exact_agreement": float((first == second).mean()),
        "score_within_1": float((np.abs(first - second) <= 1).mean()),
        "score_mean_abs_diff": float(np.abs(first - second).mean()),
        "score_correlation": float(np.corrcoef(first, second)[0, 1]) if first.std() and second.std() else None,
        "label_flip_rate": flip,
    }

    print(f"\nScores on {len(pairs)} prompts ({2 * len(pairs)} answers):")
    print(f"  identical score          {100 * stats['score_exact_agreement']:.0f}%")
    print(f"  within 1 point           {100 * stats['score_within_1']:.0f}%")
    print(f"  average difference       {stats['score_mean_abs_diff']:.2f} points")
    if stats["score_correlation"] is not None:
        print(f"  correlation              {stats['score_correlation']:.2f}")
    print(f"Labels (cheap good enough, margin {margin}) flipped on {100 * flip:.0f}% of prompts.")
    if flip < 0.10:
        note = "Low noise: labels are mostly stable, so label noise isn't what limits the router."
    elif flip < 0.25:
        note = ("Moderate noise: a real share of labels are unstable. Averaging two judgments per answer "
                "(--n all --write-average) should give the router cleaner labels to learn from.")
    else:
        note = ("High noise: many labels are close to coin flips, which caps any router's accuracy. Average "
                "several judgments, use a second judge, or widen the margin before buying more data.")
    print(note)
    stats["interpretation"] = note

    res = ROOT / "results/label_noise.json"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps(stats, indent=2))
    print(f"Wrote {res}")

    if args.write_average:
        by_id = {r["id"]: s for r, s in pairs}
        avg_rows, n_avg = [], 0
        for r in rows:
            r2 = dict(r)
            if r["id"] in by_id:
                s = by_id[r["id"]]
                r2["cheap_score"] = (r["cheap_score"] + s["cheap_score2"]) / 2
                r2["strong_score"] = (r["strong_score"] + s["strong_score2"]) / 2
                n_avg += 1
            avg_rows.append(r2)
        avg_path = ROOT / "data/judged_avg.jsonl"
        write_jsonl(avg_rows, avg_path)
        print(f"Wrote {avg_path}: {n_avg} of {len(rows)} prompts have averaged scores"
              + ("" if n_avg == len(rows) else " (use --n all so every label is averaged the same way)") + ".")
        print("Compare: python scripts/08_learning_curve.py --inp data/judged_avg.jsonl")


if __name__ == "__main__":
    main()
