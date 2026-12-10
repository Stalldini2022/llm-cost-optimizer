"""Send realistic traffic to a running gateway so the dashboard has something to show.

Start the gateway first (in another window):   python scripts/serve.py --dry-run --fail-rate 0.15
Then run:                                       python scripts/load_test.py --n 300

The traffic mix is designed to exercise every feature:
  - repeated FAQ-style questions        -> cache hits
  - one-off questions of varying difficulty -> router sends some cheap, some strong
  - personal health questions           -> never cached
  - user "bob" has a 10 requests/minute limit  -> some 429 rate-limit rejections
  - user "carol" has a $0.01 daily budget       -> 429 budget rejections once she spends it
"""
import argparse
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import httpx  # noqa: E402

from router.common import ROOT, read_jsonl  # noqa: E402
from router.synthetic import ADD_ONS, HARD, MEDIUM, _fill  # noqa: E402

FAQ = [
    "How do I reset my password?", "What is your refund policy?", "How long do I boil an egg?",
    "What are the symptoms of the flu?", "What is the capital of Peru?", "What currency does Japan use?",
    "How do I export my data to CSV?", "What are your support hours?",
]
PERSONAL = [
    "I have type 2 diabetes and my doctor prescribed metformin 500 mg. Can I take ibuprofen with it?",
    "My son has a fever of 102 and a rash, should I take him to urgent care?",
    "My lab results show high cholesterol, what should I ask my doctor?",
    "Here is my member id 88412-A, can you check my insurance claim status?",
]
USERS = [("demo-key-alice", 0.75), ("demo-key-bob", 0.15), ("demo-key-carol", 0.10)]


def build_traffic(n, seed=7):
    rng = random.Random(seed)
    unique = [r["prompt"] for r in read_jsonl(ROOT / "data/sample_prompts.jsonl")]
    out = []
    for _ in range(n):
        kind = rng.choices(["faq", "unique", "personal"], weights=[0.5, 0.42, 0.08])[0]
        if kind == "faq":
            prompt = rng.choice(FAQ)
        elif kind == "personal":
            prompt = rng.choice(PERSONAL)
        else:  # mostly one-off questions, like real traffic
            prompt = rng.choice(unique + [_fill(t, rng) for t in MEDIUM + HARD]) + rng.choice(ADD_ONS)
        key = rng.choices([k for k, _ in USERS], weights=[w for _, w in USERS])[0]
        out.append((key, prompt))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--rps", type=float, default=5.0, help="requests per second (300 at 5/s takes one minute)")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    try:
        httpx.get(f"{args.url}/health", timeout=5).raise_for_status()
    except Exception:
        raise SystemExit(f"No gateway at {args.url}. Start it first: python scripts/serve.py --dry-run")

    traffic = build_traffic(args.n)
    results = Counter()
    client = httpx.Client(timeout=60)

    def send(item):
        key, prompt = item
        r = client.post(f"{args.url}/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                        json={"model": "auto", "messages": [{"role": "user", "content": prompt}]})
        if r.status_code == 200:
            info = r.json()["x_gateway"]
            label = info["source"] + (" (fallback)" if info.get("fallback_used") else "")
        else:
            label = f"HTTP {r.status_code} {r.json()['error']['type']}"
        results[label] += 1

    start = time.time()
    with ThreadPoolExecutor(args.concurrency) as pool:
        futures = []
        for i, item in enumerate(traffic):
            # Pace requests like real users instead of firing them all at once.
            delay = start + i / args.rps - time.time()
            if delay > 0:
                time.sleep(delay)
            futures.append(pool.submit(send, item))
            if (i + 1) % 50 == 0:
                print(f"  sent {i + 1}/{args.n}...")
        for f in futures:
            f.result()
    elapsed = time.time() - start

    print(f"Sent {args.n} requests in {elapsed:.1f}s")
    for label, count in results.most_common():
        print(f"  {label:<40} {count}")
    m = httpx.get(f"{args.url}/metrics?minutes=60").json()
    print(f"\nLast hour: spend ${m['spend_usd']:.4f} vs ${m['baseline_usd']:.4f} all-strong baseline "
          f"({m['savings_pct']:.1f}% saved), cache hit rate {100 * m['cache_hit_rate']:.1f}%, "
          f"p95 {m['p95_ms']:.0f} ms, {m['fallbacks']} fallbacks")
    print(f"Open {args.url}/dashboard to see it.")


if __name__ == "__main__":
    main()
