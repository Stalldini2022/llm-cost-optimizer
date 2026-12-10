"""Download real user prompts for training and testing the router.

Source: OpenAssistant Conversations (oasst1), Apache-2.0 license, on Hugging Face.
We keep only the first message of each conversation (a real person's question),
in English, not deleted, and between 20 and 2,000 characters.

  pip install datasets
  python scripts/00_get_prompts.py --n 1000
  python scripts/00_get_prompts.py --n 5 --out data/tiny.jsonl      # a small file for a first test
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.common import ROOT, write_jsonl  # noqa: E402


def select_prompts(rows, n, seed=42, min_chars=20, max_chars=2000):
    """Pure filtering logic, kept separate so it can be tested without a download."""
    seen, keep = set(), []
    for r in rows:
        if r.get("parent_id") is not None:   # not the first message of a conversation
            continue
        if r.get("role") != "prompter" or r.get("lang") != "en":
            continue
        if r.get("deleted") is True or r.get("review_result") is False:
            continue
        text = (r.get("text") or "").strip()
        if not (min_chars <= len(text) <= max_chars):
            continue
        key = " ".join(text.lower().split())
        if key in seen:                       # drop exact duplicates
            continue
        seen.add(key)
        keep.append({"id": "oa-" + str(r["message_id"])[:12], "prompt": text})
    random.Random(seed).shuffle(keep)
    return keep[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "data/real_prompts.jsonl"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Run `pip install datasets` first.")

    print("Downloading OpenAssistant/oasst1 (about 40 MB, first time only)...")
    rows = []
    for split in ("train", "validation"):
        rows.extend(load_dataset("OpenAssistant/oasst1", split=split))
    prompts = select_prompts(rows, args.n, args.seed)
    write_jsonl(prompts, args.out)
    print(f"Wrote {len(prompts)} prompts to {args.out}")
    for p in prompts[:3]:
        print("  e.g.", p["prompt"][:100].replace("\n", " "))


if __name__ == "__main__":
    main()
