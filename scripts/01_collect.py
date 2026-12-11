"""Stage 2a: send every prompt to BOTH models and record answers, tokens and cost.

  python scripts/01_collect.py --synthetic                  # no key, fake data
  python scripts/01_collect.py --prompts data/sample_prompts.jsonl
  python scripts/01_collect.py --prompts data/real_prompts.jsonl --limit 200 --refresh cheap
      # after changing the cheap model in config.yaml: re-ask ONLY the cheap model,
      # keeping the strong answers you already paid for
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
    ap.add_argument("--refresh", choices=["cheap", "strong"],
                    help="re-ask this model for prompts whose saved answer came from a different model")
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
    gen = cfg["generation"]
    models = {"cheap": cheap, "strong": strong}
    rows, spent = [], 0.0

    def save(upto):
        # Keep rows not reached yet, so stopping early never deletes earlier work.
        rest = [done[p.get("id", f"p-{j}")] for j, p in enumerate(prompts)
                if j > upto and p.get("id", f"p-{j}") in done]
        write_jsonl(rows + rest, out)

    for i, p in enumerate(prompts):
        pid = p.get("id", f"p-{i}")
        row = done.get(pid) or {"id": pid, "prompt": p["prompt"]}
        # Which answers are missing (new prompt) or stale (--refresh, and a different model wrote them)?
        todo = [w for w in ("cheap", "strong") if w not in row
                or (args.refresh == w and row[w].get("model") != models[w]["name"])]
        if not todo:
            rows.append(row)
            continue
        try:
            for which in todo:
                mcfg = models[which]
                ans = client.complete(mcfg["name"], p["prompt"], model_cfg=mcfg,
                                      max_tokens=gen["max_tokens"], temperature=gen["temperature"])
                ans["model"] = mcfg["name"]
                row[which] = ans
                spent += ans["cost_usd"]
        except Exception as e:
            save(i - 1)
            raise SystemExit(f"Stopped at prompt {i + 1} ({e}). Progress saved; run the same command again to resume.")
        rows.append(row)
        save(i)  # save after every prompt
        print(f"[{i + 1}/{len(prompts)}] " + "  ".join(f"{w} ${row[w]['cost_usd']:.5f}" for w in todo))

    print(f"Done: {len(rows)} prompts, ${spent:.4f} spent on answers this run.")
    return



if __name__ == "__main__":
    main()
