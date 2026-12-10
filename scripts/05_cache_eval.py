"""Module 2: measure the semantic cache. For each similarity threshold, replay a stream of user
questions through an empty cache and count hits, wrong answers and dollars saved.

  python scripts/05_cache_eval.py --synthetic
  python scripts/05_cache_eval.py --stream data/my_stream.jsonl   # needs "prompt" and "intent" fields
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.cache import SemanticCache, TextEncoder  # noqa: E402
from router.common import ROOT, load_config, read_jsonl, token_cost  # noqa: E402
from router import synthetic  # noqa: E402

THRESHOLDS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99, 0.9999]


def replay(stream, vectors, threshold, cost_per_call):
    cache = SemanticCache(threshold=threshold, max_entries=10 ** 9)
    hits = wrong = 0
    examples = []
    for i, q in enumerate(stream):
        vec = vectors[i]
        entry, sim = cache.lookup_vector(vec, now=i)
        if entry is None:
            cache.add_vector(vec, q["prompt"], "", cost_usd=cost_per_call[i], meta={"intent": q["intent"]}, now=i)
            continue
        hits += 1
        if entry.meta["intent"] != q["intent"]:
            wrong += 1
            if len(examples) < 5:
                examples.append({"asked": q["prompt"], "got_answer_for": entry.prompt, "similarity": round(sim, 3)})
    n = len(stream)
    saved = hits * (sum(cost_per_call) / n)
    return {"threshold": threshold, "hit_rate": hits / n, "wrong_answer_rate": wrong / n,
            "precision": (hits - wrong) / hits if hits else 1.0,
            "cost_saved_pct": 100 * saved / sum(cost_per_call), "cache_size": len(cache),
            "wrong_examples": examples}


def plot(results, chosen, path, backend):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [r["threshold"] for r in results]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.plot(xs, [100 * r["hit_rate"] for r in results], marker="o", ms=3, color="#2a6fdb",
            lw=2, label="Hit rate (model calls avoided)")
    ax.plot(xs, [100 * r["wrong_answer_rate"] for r in results], marker="o", ms=3, color="#d9822b",
            lw=2, label="Wrong-answer rate (cached answer to a different question)")
    if chosen:
        ax.axvline(chosen["threshold"], color="#666", ls="--", lw=1)
        ax.text(chosen["threshold"] - 0.005, 112, f"chosen: {chosen['threshold']}", ha="right",
                va="top", fontsize=8.5, color="#444")
    ax.set_xlabel("Similarity threshold (higher = stricter)")
    ax.set_ylabel("% of all queries")
    sub = (f"\nthreshold {chosen['threshold']}: {100 * chosen['hit_rate']:.0f}% of calls avoided, "
           f"{100 * chosen['wrong_answer_rate']:.1f}% wrong answers") if chosen else ""
    ax.set_title(f"Semantic cache: savings vs wrong answers ({backend} encoder){sub}", fontsize=10.5)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.95)
    ax.set_ylim(0, 115)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--stream", help="JSONL with prompt and intent fields")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    cfg = load_config()
    c = cfg["cache"]

    if args.synthetic:
        stream = synthetic.make_cache_stream()
    elif args.stream:
        stream = read_jsonl(args.stream)
    else:
        raise SystemExit("Pass --synthetic or --stream FILE.")

    # Cost of answering each query with the strong model (a cache hit saves this call).
    strong = cfg["models"]["strong"]
    cost_per_call = [token_cost(strong, int(len(q["prompt"].split()) * 1.4) + 8, 250) for q in stream]

    encoder = TextEncoder(c["backend"], c["st_model"])
    vectors = encoder.encode([q["prompt"] for q in stream])
    vectors = [vectors[i] for i in range(len(stream))]

    results = [replay(stream, vectors, t, cost_per_call) for t in THRESHOLDS]
    ok = [r for r in results if r["wrong_answer_rate"] <= c["max_wrong_rate"]]
    chosen = max(ok, key=lambda r: r["hit_rate"]) if ok else None

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache_summary.json").write_text(json.dumps(
        {"n_queries": len(stream), "distinct_intents": len({q["intent"] for q in stream}),
         "encoder": c["backend"], "max_wrong_rate": c["max_wrong_rate"], "chosen": chosen,
         "results": results}, indent=2))
    plot(results, chosen, out / "cache_tradeoff.png", c["backend"])

    print(f"{len(stream)} queries, {len({q['intent'] for q in stream})} distinct intents, encoder={c['backend']}")
    print(f"{'threshold':>9} {'hit rate':>9} {'wrong':>7} {'precision':>9} {'saved':>7}")
    for r in results:
        print(f"{r['threshold']:>9} {100 * r['hit_rate']:>8.1f}% {100 * r['wrong_answer_rate']:>6.1f}% "
              f"{100 * r['precision']:>8.1f}% {r['cost_saved_pct']:>6.1f}%")
    if chosen:
        print(f"\nBest threshold with at most {100 * c['max_wrong_rate']:.1f}% wrong answers: "
              f"{chosen['threshold']} -> {100 * chosen['hit_rate']:.1f}% of model calls avoided")
    worst = results[0]["wrong_examples"][:3]
    if worst:
        print(f"\nWrong hits at threshold {results[0]['threshold']}:")
        for ex in worst:
            print(f"  asked {ex['asked']!r}\n    got the answer for {ex['got_answer_for']!r} (sim {ex['similarity']})")
    print(f"\nWrote {out}/cache_summary.json and cache_tradeoff.png")


if __name__ == "__main__":
    main()
