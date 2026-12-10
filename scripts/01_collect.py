"""Stage 2a: send every prompt to BOTH models and record answers, tokens and cost.

  python scripts/01_collect.py --synthetic                  # no key, fake data
  python scripts/01_collect.py --prompts data/sample_prompts.jsonl
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.common import ROOT, load_config, read_jsonl, token_cost, write_jsonl  # noqa: E402
from router import synthetic  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=str(ROOT / "data/sample_prompts.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/responses.jsonl"))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=600, help="number of synthetic prompts")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (cheap test run)")
    args = ap.parse_args()
    cfg = load_config()
    cheap, strong = cfg["models"]["cheap"], cfg["models"]["strong"]

    if args.synthetic:
        rng = random.Random(1)
        rows = synthetic.make_prompts(args.n)
        for r in rows:
            for which, mcfg in (("cheap", cheap), ("strong", strong)):
                a = synthetic.fake_answer(r, which, rng)
                a["cost_usd"] = token_cost(mcfg, a["input_tokens"], a["output_tokens"])
                r[which] = a
        write_jsonl(rows, args.out)
        print(f"Wrote {len(rows)} synthetic rows to {args.out}")
        return

    from router.llm import LLMClient
    client = LLMClient(cfg)
    prompts = read_jsonl(args.prompts)[: args.limit]

    # Resume: skip prompts already collected, so a crash halfway doesn't cost you twice.
    out = Path(args.out)
    done = {r["id"]: r for r in read_jsonl(out)} if out.exists() else {}
    rows = []
    gen = cfg["generation"]
    for i, p in enumerate(prompts):
        pid = p.get("id", f"p-{i}")
        if pid in done:
            rows.append(done[pid])
            continue
        row = {"id": pid, "prompt": p["prompt"]}
        for which, mcfg in (("cheap", cheap), ("strong", strong)):
            row[which] = client.complete(mcfg["name"], p["prompt"], model_cfg=mcfg,
                                         max_tokens=gen["max_tokens"], temperature=gen["temperature"])
        rows.append(row)
        write_jsonl(rows, out)  # save after every prompt
        print(f"[{i + 1}/{len(prompts)}] cheap ${row['cheap']['cost_usd']:.5f}  "
              f"strong ${row['strong']['cost_usd']:.5f}")

    total = sum(r["cheap"]["cost_usd"] + r["strong"]["cost_usd"] for r in rows)
    print(f"Done: {len(rows)} prompts, ${total:.4f} spent on answers.")


if __name__ == "__main__":
    main()
