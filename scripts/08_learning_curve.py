"""Would more data make the router better? (Free: no API calls.)

Holds out a fixed test set, trains the router on growing slices of the rest (50, 100, 200, ...
prompts), and plots test AUC and APGR against training size. Repeats with several random
splits and reports the average and spread.

  python scripts/08_learning_curve.py                       # uses features.backend from config.yaml
  python scripts/08_learning_curve.py --features tfidf      # compare with word-count features
  python scripts/08_learning_curve.py --inp data/judged_avg.jsonl   # after 09_label_noise.py --write-average

Reading it: a curve still climbing at the right edge means buying more data should help.
A flat curve means more of the same data won't, so change the labels, features or models instead.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

from router.common import make_logreg, ROOT, load_config, read_jsonl  # noqa: E402
from router.evaluate import summary, sweep  # noqa: E402
from router.features import cached_embeddings  # noqa: E402

warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)


def sizes_for(n_pool):
    sizes, s = [], 50
    while s < n_pool:
        sizes.append(s)
        s *= 2
    return sizes + [n_pool]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(ROOT / "data/judged.jsonl"))
    ap.add_argument("--features", choices=["embeddings", "tfidf"], help="default: from config.yaml")
    ap.add_argument("--C", type=float, default=0.1, help="regularization strength (smaller = simpler model)")
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--splits", type=int, default=5, help="random train/test splits to average over")
    args = ap.parse_args()
    cfg = load_config()
    margin = cfg["labeling"]["margin"]
    features = args.features or ("embeddings" if cfg["features"]["backend"] == "sentence-transformers" else "tfidf")

    rows = read_jsonl(args.inp)
    texts = [r["prompt"] for r in rows]
    y = np.array([int(r["cheap_score"] >= r["strong_score"] - margin) for r in rows])
    idx = np.arange(len(rows))
    E = cached_embeddings(texts, cfg["features"]["st_model"], ROOT / "data") if features == "embeddings" else None

    n_test = int(round(len(rows) * args.test_size))
    pool_n = len(rows) - n_test
    sizes = sizes_for(pool_n)
    print(f"{len(rows)} prompts ({features} features, C={args.C}): {n_test} held out for testing, "
          f"training on {sizes} prompts, averaged over {args.splits} random splits.\n")

    results = {n: {"auc": [], "apgr": []} for n in sizes}
    for split in range(args.splits):
        pool, test = train_test_split(idx, test_size=n_test, random_state=split, stratify=y)
        rng = np.random.default_rng(split)
        order = rng.permutation(pool)
        test_rows = [{"cheap_score": rows[i]["cheap_score"], "strong_score": rows[i]["strong_score"],
                      "cheap_cost": rows[i]["cheap"]["cost_usd"], "strong_cost": rows[i]["strong"]["cost_usd"]}
                     for i in test]
        for n in sizes:
            tr = order[:n]
            if len(set(y[tr])) < 2:
                continue
            clf = make_logreg(args.C, max_iter=3000, class_weight="balanced")
            if features == "embeddings":
                clf.fit(E[tr], y[tr])
                p = clf.predict_proba(E[test])[:, 1]
            else:
                model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), clf)
                model.fit([texts[i] for i in tr], y[tr])
                p = model.predict_proba([texts[i] for i in test])[:, 1]
            for tr_row, pi in zip(test_rows, p):
                tr_row["p_cheap_ok"] = float(pi)
            results[n]["auc"].append(roc_auc_score(y[test], p))
            results[n]["apgr"].append(summary(test_rows, sweep(test_rows))["apgr_router"])

    table = [{"train_size": n, "auc_mean": float(np.mean(v["auc"])), "auc_sd": float(np.std(v["auc"])),
              "apgr_mean": float(np.mean(v["apgr"])), "apgr_sd": float(np.std(v["apgr"]))}
             for n, v in results.items() if v["auc"]]
    print(f"{'train size':>10} {'AUC':>7} {'± sd':>6} {'APGR':>7} {'± sd':>6}")
    for t in table:
        print(f"{t['train_size']:>10} {t['auc_mean']:>7.3f} {t['auc_sd']:>6.3f} {t['apgr_mean']:>7.3f} {t['apgr_sd']:>6.3f}")

    # Verdict: compare the largest size with the biggest one at most half its size (a doubling of data).
    verdict = "Not enough points to judge the trend."
    halves = [t for t in table[:-1] if t["train_size"] <= table[-1]["train_size"] / 2]
    if halves:
        a, b = halves[-1], table[-1]
        gain = b["auc_mean"] - a["auc_mean"]
        noise = np.sqrt(a["auc_sd"] ** 2 + b["auc_sd"] ** 2) / np.sqrt(args.splits)
        if b["auc_mean"] < 0.55:
            verdict = ("AUC is still near 0.5 at the largest size: no reliable signal yet. More data might "
                       "help, but check label noise (09_label_noise.py) before spending more.")
        elif gain > max(0.01, 2 * noise):
            verdict = (f"Still climbing: AUC rose {gain:+.3f} from {a['train_size']} to {b['train_size']} prompts. "
                       "More data is likely to help.")
        else:
            verdict = (f"Flattening: AUC changed {gain:+.3f} from {a['train_size']} to {b['train_size']} prompts, "
                       "within noise. More of the same data probably won't help much; try cleaner labels or a "
                       "different model instead.")
    print(f"\n{verdict}")

    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "learning_curve.json").write_text(json.dumps(
        {"n_prompts": len(rows), "features": features, "C": args.C, "n_test": n_test,
         "splits": args.splits, "table": table, "verdict": verdict}, indent=2))
    plot(table, features, n_test, out / "learning_curve.png")
    print(f"Wrote {out / 'learning_curve.json'} and learning_curve.png")


def plot(table, features, n_test, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    x = [t["train_size"] for t in table]
    fig, ax = plt.subplots(figsize=(7, 4.3), dpi=150)
    for key, color, label in (("auc", "#2a6fdb", "Test AUC"), ("apgr", "#2f9e6e", "Test APGR")):
        m = np.array([t[f"{key}_mean"] for t in table])
        sd = np.array([t[f"{key}_sd"] for t in table])
        ax.plot(x, m, marker="o", color=color, lw=2, label=label)
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.12)
    ax.axhline(0.5, color="#999", ls="--", lw=1)
    ax.text(x[0], 0.505, "random routing (0.5)", fontsize=8.5, color="#666", va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Training prompts (log scale)")
    ax.set_ylabel("Score on held-out prompts")
    ax.set_title(f"Router learning curve ({features}; {n_test} test prompts; shaded = ±1 sd)", fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
