"""Stage 2b: have a judge model score each answer from 1 to 10.

  python scripts/02_judge.py --synthetic
  python scripts/02_judge.py
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.common import ROOT, load_config, read_jsonl, write_jsonl  # noqa: E402
from router import synthetic  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(ROOT / "data/responses.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/judged.jsonl"))
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    rows = read_jsonl(args.inp)

    if args.synthetic:
        rng = random.Random(2)
        for r in rows:
            r["cheap_score"] = synthetic.fake_score(r, "cheap", rng)
            r["strong_score"] = synthetic.fake_score(r, "strong", rng)
        write_jsonl(rows, args.out)
        print(f"Scored {len(rows)} synthetic rows -> {args.out}")
        return

    from router.judge import judge
    from router.llm import LLMClient
    client = LLMClient(cfg)
    jm, jmax = cfg["judge"]["name"], cfg["judge"]["max_tokens"]
    kept, failed = [], 0
    for i, r in enumerate(rows):
        cs, craw = judge(client, jm, r["prompt"], r["cheap"]["text"], jmax)
        ss, sraw = judge(client, jm, r["prompt"], r["strong"]["text"], jmax)
        if cs is None or ss is None:
            failed += 1  # judge broke format; drop the row rather than guess
            continue
        r.update(cheap_score=cs, strong_score=ss, cheap_judge_raw=craw, strong_judge_raw=sraw)
        kept.append(r)
        print(f"[{i + 1}/{len(rows)}] cheap {cs:.0f}  strong {ss:.0f}")
    write_jsonl(kept, args.out)
    print(f"Kept {len(kept)}, dropped {failed} unparseable judgments -> {args.out}")


if __name__ == "__main__":
    main()
