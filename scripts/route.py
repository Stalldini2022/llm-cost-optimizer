"""Try the trained router on your own prompt.

  python scripts/route.py "What is the capital of Peru?"
  python scripts/route.py "Design a schema for a payroll service" --threshold 0.6
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.common import ROOT  # noqa: E402
from router.router import Router  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--model", default=str(ROOT / "models/router.joblib"))
    args = ap.parse_args()
    choice, p = Router.load(args.model).route(args.prompt, args.threshold)
    print(f"P(cheap is good enough) = {p:.2f}  ->  {choice.upper()} model")


if __name__ == "__main__":
    main()
