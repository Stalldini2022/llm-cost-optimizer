"""Use both modules together: cache first, then router, then a model.

  python scripts/ask.py --dry-run "What is the capital of Peru?" "what's the capital of peru" "Prove sqrt 2 is irrational"
  python scripts/ask.py "What is the capital of Peru?"          # real API call, needs your key
  python scripts/ask.py --interactive --dry-run                  # type prompts one by one

The cache is saved to models/cache.joblib, so it remembers answers between runs.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.cache import SemanticCache, TextEncoder  # noqa: E402
from router.common import ROOT, load_config  # noqa: E402
from router.pipeline import CostOptimizer, DryRunClient  # noqa: E402
from router.router import Router  # noqa: E402

CACHE_PATH = ROOT / "models/cache.joblib"
ROUTER_PATH = ROOT / "models/router.joblib"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts", nargs="*")
    ap.add_argument("--dry-run", action="store_true", help="fake model calls: no key, no cost")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-router", action="store_true")
    ap.add_argument("--reset-cache", action="store_true")
    ap.add_argument("--route-threshold", type=float, default=0.5)
    args = ap.parse_args()
    cfg = load_config()
    c = cfg["cache"]

    if args.dry_run:
        client = DryRunClient(cfg)
    else:
        from router.llm import LLMClient
        client = LLMClient(cfg)

    router = None
    if not args.no_router:
        if ROUTER_PATH.exists():
            router = Router.load(ROUTER_PATH)
        else:
            print("No trained router found (run scripts 01-03 first); sending everything to strong.")

    cache = None
    if not args.no_cache:
        if CACHE_PATH.exists() and not args.reset_cache:
            cache = SemanticCache.load(CACHE_PATH)
        else:
            ttl = c["ttl_hours"] * 3600 if c.get("ttl_hours") else None
            cache = SemanticCache(TextEncoder(c["backend"], c["st_model"]), threshold=c["threshold"],
                                  max_entries=c["max_entries"], ttl_seconds=ttl)

    opt = CostOptimizer(client, cfg, router=router, cache=cache, threshold=args.route_threshold)
    total = 0.0

    def handle(prompt):
        nonlocal total
        r = opt.ask(prompt)
        total += r["cost_usd"]
        if r["source"] == "cache":
            detail = f"similarity {r['similarity']} to {r['cached_prompt']!r}"
        else:
            detail = f"P(cheap ok) = {r['p_cheap_ok']}" if r.get("p_cheap_ok") is not None else "no router"
        print(f"[{r['source'].upper():6}] ${r['cost_usd']:.5f}  {prompt!r}\n          {detail}\n          {r['text'][:200]}")

    for p in args.prompts:
        handle(p)
    if args.interactive:
        print("Type a prompt (empty line to quit).")
        while True:
            p = input("> ").strip()
            if not p:
                break
            handle(p)

    print(f"\nTotal spent this run: ${total:.5f}")
    if cache is not None:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        cache.save(CACHE_PATH)
        s = cache.stats
        print(f"Cache: {len(cache)} entries, {s['hits']} hits / {s['misses']} misses this session, "
              f"saved ${s['saved_usd']:.5f}")


if __name__ == "__main__":
    main()
