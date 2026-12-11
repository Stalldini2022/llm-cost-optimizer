"""Which way of describing a prompt lets the router actually learn? (Free: no API calls.)

Compares several feature sets with repeated 5-fold cross-validation on data/judged.jsonl:
every prompt is used for testing once per repeat, so results are far more stable than
one small train/test split.

  python scripts/07_compare_features.py
  python scripts/07_compare_features.py --repeats 5        # steadier numbers, slower

Sentence-embedding rows run only if `pip install sentence-transformers` has been done.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, StandardScaler  # noqa: E402

from router.common import make_logreg, ROOT, load_config, read_jsonl  # noqa: E402
from router.evaluate import summary, sweep  # noqa: E402
from router.features import cached_embeddings  # noqa: E402

# Newer scikit-learn renames C to alpha (alpha = 1/C). C still works and gives identical results,
# and it is what older versions understand, so keep C and silence the rename notice.
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)


def length_feats(texts):
    """Simple shape-of-the-prompt signals: long, multi-line or code-heavy prompts tend to be harder."""
    out = []
    for t in texts:
        words = t.split()
        out.append([np.log1p(len(t)), np.log1p(len(words)), t.count("\n"), t.count("?"),
                    int("```" in t or "def " in t or "{" in t), int(any(w.lower() in ("write", "explain", "design",
                    "prove", "implement", "analyze", "compare") for w in words[:12]))])
    return np.array(out, dtype=float)


def lr(C):
    return make_logreg(C, max_iter=3000, class_weight="balanced")


def build_candidates(texts, st_model, cache_dir):
    """Each candidate: (name, X, model). X is the raw input for that model."""
    cands = [
        ("TF-IDF, C=1 (current)", texts, make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), lr(1.0))),
        ("TF-IDF, C=0.1", texts, make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), lr(0.1))),
        ("TF-IDF, C=0.01", texts, make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), lr(0.01))),
        ("Prompt length and shape", texts, make_pipeline(FunctionTransformer(length_feats), StandardScaler(), lr(1.0))),
    ]
    try:
        E = cached_embeddings(texts, st_model, cache_dir)
        L = length_feats(texts)
        cands += [
            ("Sentence embeddings, C=1", E, lr(1.0)),
            ("Sentence embeddings, C=0.1", E, lr(0.1)),
            ("Embeddings + length", np.hstack([E, StandardScaler().fit_transform(L)]), lr(0.1)),
        ]
    except ImportError:
        print("sentence-transformers not installed: skipping embedding rows "
              "(pip install sentence-transformers to include them).")
    return cands


def cross_validate(X, y, model, repeats, seed):
    """Repeated stratified 5-fold CV. Returns per-fold AUCs and averaged out-of-fold probabilities."""
    aucs, oof_sum, oof_n = [], np.zeros(len(y)), np.zeros(len(y))
    for r in range(repeats):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + r)
        for tr, te in skf.split(np.zeros(len(y)), y):
            m = clone(model)
            Xtr = [X[i] for i in tr] if isinstance(X, list) else X[tr]
            Xte = [X[i] for i in te] if isinstance(X, list) else X[te]
            m.fit(Xtr, y[tr])
            p = m.predict_proba(Xte)[:, 1]
            aucs.append(roc_auc_score(y[te], p))
            oof_sum[te] += p
            oof_n[te] += 1
    return np.array(aucs), oof_sum / np.maximum(oof_n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(ROOT / "data/judged.jsonl"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config()
    margin = cfg["labeling"]["margin"]

    rows = read_jsonl(args.inp)
    texts = [r["prompt"] for r in rows]
    y = np.array([int(r["cheap_score"] >= r["strong_score"] - margin) for r in rows])
    print(f"{len(rows)} prompts, cheap good enough on {y.mean():.0%}. "
          f"{args.repeats} x 5-fold cross-validation: every prompt is tested {args.repeats} times.\n")

    eval_rows = [{"p_cheap_ok": 0.0, "cheap_score": r["cheap_score"], "strong_score": r["strong_score"],
                  "cheap_cost": r["cheap"]["cost_usd"], "strong_cost": r["strong"]["cost_usd"]} for r in rows]
    results = []
    for name, X, model in build_candidates(texts, cfg["features"]["st_model"], ROOT / "data"):
        t0 = time.time()
        aucs, oof = cross_validate(X, y, model, args.repeats, args.seed)
        for er, p in zip(eval_rows, oof):
            er["p_cheap_ok"] = float(p)
        summ = summary(eval_rows, sweep(eval_rows))
        results.append({"features": name, "auc_mean": float(aucs.mean()), "auc_std": float(aucs.std()),
                        "auc_low": float(np.percentile(aucs, 10)), "auc_high": float(np.percentile(aucs, 90)),
                        "apgr": summ["apgr_router"], "seconds": round(time.time() - t0, 1)})

    oracle = summary(eval_rows, sweep(eval_rows))
    print(f"{'Features':<30} {'AUC':>6} {'± sd':>6} {'APGR':>6}")
    for r in sorted(results, key=lambda r: -r["auc_mean"]):
        print(f"{r['features']:<30} {r['auc_mean']:>6.3f} {r['auc_std']:>6.3f} {r['apgr']:>6.3f}")
    print(f"\nReference: random routing AUC 0.500, APGR 0.500. "
          f"Oracle keeps full quality at {oracle['oracle_cost_pct_of_strong']:.0f}% of strong cost.")

    best = max(results, key=lambda r: r["auc_mean"])
    signal = best["auc_mean"] - 2 * best["auc_std"] / np.sqrt(5 * args.repeats) > 0.5
    print(f"Best: {best['features']} (AUC {best['auc_mean']:.3f}). "
          + ("Its AUC is clearly above 0.5: there is real signal to learn."
             if signal else "Not clearly above 0.5: no reliable signal yet at this data size."))

    out = ROOT / "results/feature_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n_prompts": len(rows), "label_rate": float(y.mean()), "repeats": args.repeats,
                               "results": results}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
