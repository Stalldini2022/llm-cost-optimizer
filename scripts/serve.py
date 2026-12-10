"""Start the inference gateway.

  python scripts/serve.py --dry-run                        # fake models: no key, no cost
  python scripts/serve.py --dry-run --fail-rate 0.15       # fake models where the strong one fails 15% of the time
  python scripts/serve.py                                  # real models (set your API key first)

Then open http://127.0.0.1:8000/dashboard in a browser.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import uvicorn  # noqa: E402

from gateway.app import create_app  # noqa: E402
from gateway.store import RequestStore  # noqa: E402
from router.cache import SemanticCache, TextEncoder  # noqa: E402
from router.common import ROOT, load_config  # noqa: E402
from router.pipeline import DryRunClient  # noqa: E402
from router.router import Router  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="fake model calls: no key, no cost")
    ap.add_argument("--fail-rate", type=float, default=0.0, help="dry-run only: share of strong-model calls that fail")
    ap.add_argument("--no-router", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--reset-db", action="store_true", help="delete the request log before starting")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    cfg = load_config()
    g, c = cfg["gateway"], cfg["cache"]

    if args.dry_run:
        client = DryRunClient(cfg, fail_rate=args.fail_rate, fail_models=[cfg["models"]["strong"]["name"]],
                              simulate_latency=True)
    else:
        from router.llm import LLMClient
        client = LLMClient(cfg)

    router = None
    router_path = ROOT / "models/router.joblib"
    if not args.no_router:
        if router_path.exists():
            router = Router.load(router_path)
        else:
            print("No trained router found (run scripts 01-03 first); every request goes to the strong model.")

    cache = None
    if not args.no_cache:
        ttl = c["ttl_hours"] * 3600 if c.get("ttl_hours") else None
        cache = SemanticCache(TextEncoder(c["backend"], c["st_model"]), threshold=c["threshold"],
                              max_entries=c["max_entries"], ttl_seconds=ttl)

    db_path = ROOT / g["db_path"]
    if args.reset_db and db_path.exists():
        db_path.unlink()
    store = RequestStore(str(db_path))

    app = create_app(cfg, client, store, router=router, cache=cache)
    mode = "DRY RUN (fake models)" if args.dry_run else "REAL models"
    print(f"Gateway starting in {mode}. Dashboard: http://{args.host}:{args.port}/dashboard")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
