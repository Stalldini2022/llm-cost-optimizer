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

    # Resume: reuse a saved score when the answer it scored is unchanged, so a crash halfway
    # (or swapping in a new cheap model) only pays for answers that actually need judging.
    out = Path(args.out)
    done = {r["id"]: r for r in read_jsonl(out)} if out.exists() else {}
    kept, failed, reused = [], 0, 0

    def save(next_i):
        # Saved scores for prompts not reached yet stay in the file, so stopping early never loses them.
        write_jsonl(kept + [done[x["id"]] for x in rows[next_i:] if x["id"] in done], out)

    for i, r in enumerate(rows):
        d = done.get(r["id"])
        scores, raws, new = {}, {}, []
        for w in ("cheap", "strong"):
            if d and f"{w}_score" in d and d[w]["text"] == r[w]["text"]:
                scores[w], raws[w] = d[f"{w}_score"], d.get(f"{w}_judge_raw")
                reused += 1
            else:
                new.append(w)
        try:
            for w in new:
                scores[w], raws[w] = judge(client, jm, r["prompt"], r[w]["text"], jmax)
        except Exception as e:
            save(i)
            raise SystemExit(f"Stopped at prompt {i + 1} ({e}). Progress saved; run the same command again to resume.")
        if scores["cheap"] is None or scores["strong"] is None:
            failed += 1  # judge broke format; skip the row rather than guess (a rerun retries it)
            continue
        r.update(cheap_score=scores["cheap"], strong_score=scores["strong"],
                 cheap_judge_raw=raws["cheap"], strong_judge_raw=raws["strong"])
        kept.append(r)
        if new:
            save(i + 1)  # save after every newly judged prompt
            print(f"[{i + 1}/{len(rows)}] cheap {scores['cheap']:.0f}  strong {scores['strong']:.0f}"
                  + ("  (strong score reused)" if new == ["cheap"] else ""))
    if reused:
        print(f"Reused {reused} saved scores for unchanged answers.")
    write_jsonl(kept, out)
    print(f"Kept {len(kept)}, dropped {failed} unparseable judgments -> {out}")


if __name__ == "__main__":
    main()
