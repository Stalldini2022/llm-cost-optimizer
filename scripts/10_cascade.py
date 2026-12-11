"""Cascade vs. router: does looking at the cheap model's ANSWER beat looking at the prompt alone?
(Free: no API calls. Uses the answers and scores already in data/judged.jsonl.)

Router  (what 03-08 test): read the prompt, pick ONE model.
Cascade (this script):     always ask the cheap model first, inspect its answer, and re-ask the
                           strong model only when the answer looks weak.

A cascade always pays for the cheap answer (about 1% of a strong answer on this data) and makes
escalated prompts wait for two models, so it costs a little more and is slower on escalations.
In return the checker sees far more: whether the answer was cut off, refused, hedged, skipped
the code, or is suspiciously short.

Everything is measured with the same repeated 5-fold cross-validation as 07_compare_features.py:

  python scripts/10_cascade.py
  python scripts/10_cascade.py --repeats 5      # steadier numbers, slower

Rows:
  Router: prompt embeddings              the 07 baseline (C=0.1)
  Router: prompt embeddings, cost-weighted   same, but expensive prompts count more in training
  Cascade: answer signals                hand-made checks on the cheap answer
  Cascade: answer embeddings             meaning of the cheap answer
  Cascade: prompt + answer + signals     everything together
"""
import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from router.common import ROOT, load_config, make_logreg, read_jsonl  # noqa: E402
from router.evaluate import summary, sweep  # noqa: E402
from router.features import cached_embeddings  # noqa: E402

warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)

REFUSAL = re.compile(r"\b(i can'?t|i cannot|i'?m sorry|i am sorry|i'?m unable|i am unable|as an ai|"
                     r"i won'?t be able|i do not have access|i don'?t have access)\b", re.I)
HEDGE = re.compile(r"\b(i'?m not sure|i am not sure|may not be accurate|might be wrong|not certain|"
                   r"i don'?t know|it depends|consult a)\b", re.I)
WANTS_CODE = re.compile(r"\b(code|function|script|python|javascript|sql|program|implement|regex|class)\b", re.I)
WANTS_LONG = re.compile(r"\b(explain|detailed|essay|step[- ]by[- ]step|in depth|compare|design|plan|story)\b", re.I)

SIGNAL_NAMES = ["log answer tokens", "hit token cap", "refusal", "hedging", "code asked, none given",
                "long asked, answer short", "answer/prompt length ratio", "lists/headings",
                "ends mid-sentence", "log cheap latency"]


def answer_signals(rows, cap):
    """Things a reviewer would notice about the cheap answer in one glance."""
    out = []
    for r in rows:
        p, a = r["prompt"], r["cheap"].get("text", "") or ""
        toks = r["cheap"].get("output_tokens", len(a.split()))
        stripped = a.rstrip()
        out.append([
            np.log1p(toks),
            float(toks >= 0.98 * cap),
            float(bool(REFUSAL.search(a[:400]))),
            float(bool(HEDGE.search(a))),
            float(bool(WANTS_CODE.search(p)) and "```" not in a),
            float(bool(WANTS_LONG.search(p)) and toks < 150),
            np.log1p(len(a) / max(len(p), 1)),
            float(len(re.findall(r"^\s*(?:[-*]|\d+\.|#+)\s", a, re.M))),
            float(bool(stripped) and stripped[-1] not in ".!?)]`\"'*|"),
            np.log1p(r["cheap"].get("latency_s", 0.0)),
        ])
    return np.array(out, dtype=float)


def lr(C):
    return make_logreg(C, max_iter=3000, class_weight="balanced")


def scaled(C):
    return Pipeline([("scale", StandardScaler()), ("clf", lr(C))])


def plain(C):
    return Pipeline([("clf", lr(C))])


def cross_validate(X, y, model, repeats, seed, weights=None):
    """Repeated stratified 5-fold CV. Returns per-fold AUCs and averaged out-of-fold probabilities."""
    aucs, oof_sum, oof_n = [], np.zeros(len(y)), np.zeros(len(y))
    for r in range(repeats):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + r)
        for tr, te in skf.split(np.zeros(len(y)), y):
            m = clone(model)
            fit_kw = {} if weights is None else {"clf__sample_weight": weights[tr]}
            m.fit(X[tr], y[tr], **fit_kw)
            p = m.predict_proba(X[te])[:, 1]
            aucs.append(roc_auc_score(y[te], p))
            oof_sum[te] += p
            oof_n[te] += 1
    return np.array(aucs), oof_sum / np.maximum(oof_n, 1)


def operating_points(p, cs, ss, cc, sc, cl, sl, cascade, n=201):
    """Cost, quality and latency at every threshold. Cost is a % of sending everything to strong."""
    q_cheap, q_strong, full = cs.mean(), ss.mean(), sc.sum()
    pts = []
    for t in np.append(np.linspace(0, 1, n), 1.01):
        keep = p >= t                                   # keep the cheap answer
        q = np.where(keep, cs, ss).mean()
        if cascade:                                     # cheap is always paid; escalations wait for both
            cost = np.where(keep, cc, cc + sc).sum()
            lat = np.where(keep, cl, cl + sl)
        else:
            cost = np.where(keep, cc, sc).sum()
            lat = np.where(keep, cl, sl)
        gap = q_strong - q_cheap
        pts.append({"threshold": float(t), "share_strong": float(1 - keep.mean()), "quality": float(q),
                    "pgr": float((q - q_cheap) / gap) if gap > 0 else float("nan"),
                    "cost_pct_of_strong": float(100 * cost / full) if full else 0.0,
                    "p50_latency_s": float(np.percentile(lat, 50)), "p95_latency_s": float(np.percentile(lat, 95))})
    return pts


def cheapest_at(pts, target):
    ok = [pt for pt in pts if pt["pgr"] >= target]
    return min(ok, key=lambda pt: pt["cost_pct_of_strong"]) if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(ROOT / "data/judged.jsonl"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--C", type=float, default=0.1)
    args = ap.parse_args()
    cfg = load_config()
    margin = cfg["labeling"]["margin"]
    cap = cfg["generation"]["max_tokens"]

    rows = [r for r in read_jsonl(args.inp) if r.get("cheap", {}).get("text") is not None]
    y = np.array([int(r["cheap_score"] >= r["strong_score"] - margin) for r in rows])
    cs = np.array([r["cheap_score"] for r in rows], dtype=float)
    ss = np.array([r["strong_score"] for r in rows], dtype=float)
    cc = np.array([r["cheap"]["cost_usd"] for r in rows])
    sc = np.array([r["strong"]["cost_usd"] for r in rows])
    cl = np.array([r["cheap"].get("latency_s", 0.0) for r in rows])
    sl = np.array([r["strong"].get("latency_s", 0.0) for r in rows])
    print(f"{len(rows)} prompts, cheap good enough on {y.mean():.0%}. Token cap {cap}. "
          f"{args.repeats} x 5-fold cross-validation.\n")

    S = answer_signals(rows, cap)
    print("How often each answer signal fires, and how often the cheap answer was good enough when it did:")
    for j, name in enumerate(SIGNAL_NAMES):
        col = S[:, j]
        if set(np.unique(col)) <= {0.0, 1.0}:
            fired = col == 1
            ok = f"{y[fired].mean():.0%}" if fired.any() else "  -"
            print(f"  {name:<28} fires on {fired.mean():>5.1%}   good enough when fired: {ok:>4}")
    print(f"  (overall good-enough rate: {y.mean():.0%})\n")

    prompts = [r["prompt"] for r in rows]
    answers = [(r["cheap"]["text"] or "")[:2000] for r in rows]
    try:
        PE = cached_embeddings(prompts, cfg["features"]["st_model"], ROOT / "data")
        AE = cached_embeddings(answers, cfg["features"]["st_model"], ROOT / "data")
        kind = "embeddings"
    except ImportError:
        print("sentence-transformers not installed: using TF-IDF instead of embeddings.\n")
        PE = TfidfVectorizer(sublinear_tf=True, min_df=2).fit_transform(prompts).toarray()
        AE = TfidfVectorizer(sublinear_tf=True, min_df=2).fit_transform(answers).toarray()
        kind = "TF-IDF"

    w = sc / sc.mean()  # cost weights: a prompt twice as expensive counts twice as much
    candidates = [
        (f"Router: prompt {kind}", PE, plain(args.C), None, False),
        (f"Router: prompt {kind}, cost-weighted", PE, plain(args.C), w, False),
        ("Cascade: answer signals", S, scaled(1.0), None, True),
        (f"Cascade: answer {kind}", AE, plain(args.C), None, True),
        (f"Cascade: prompt + answer + signals", np.hstack([PE, AE, S]), scaled(args.C), None, True),
    ]

    results = []
    for name, X, model, weights, cascade in candidates:
        t0 = time.time()
        aucs, oof = cross_validate(X, y, model, args.repeats, args.seed, weights)
        er = [{"p_cheap_ok": float(p), "cheap_score": a, "strong_score": b, "cheap_cost": c, "strong_cost": d}
              for p, a, b, c, d in zip(oof, cs, ss, cc, sc)]
        apgr = summary(er, sweep(er))["apgr_router"]
        pts = operating_points(oof, cs, ss, cc, sc, cl, sl, cascade)
        results.append({"name": name, "cascade": cascade, "auc_mean": float(aucs.mean()),
                        "auc_std": float(aucs.std()), "apgr": apgr,
                        "at_90": cheapest_at(pts, 0.90), "at_95": cheapest_at(pts, 0.95),
                        "points": pts, "seconds": round(time.time() - t0, 1)})

    # Oracle references: a perfect router, and a perfect cascade (pays cheap on every prompt).
    oracle_keep = cs >= ss
    oracle_router = 100 * np.where(oracle_keep, cc, sc).sum() / sc.sum()
    oracle_cascade = 100 * np.where(oracle_keep, cc, cc + sc).sum() / sc.sum()
    all_strong_p95 = float(np.percentile(sl, 95))

    def fmt(pt):
        if not pt:
            return f"{'n/a':>7} {'':>7} {'':>7}"
        return f"{pt['cost_pct_of_strong']:>6.0f}% {pt['share_strong']:>6.0%} {pt['p95_latency_s']:>6.1f}s"

    print(f"{'':<44} {'':>6} {'':>6} {'':>6}  {'--- at 95% of quality gap ---':^23}")
    print(f"{'Approach':<44} {'AUC':>6} {'± sd':>6} {'APGR':>6}  {'cost':>7} {'strong':>7} {'p95':>7}")
    for r in results:
        print(f"{r['name']:<44} {r['auc_mean']:>6.3f} {r['auc_std']:>6.3f} {r['apgr']:>6.3f}  {fmt(r['at_95'])}")
    print(f"\nReference: random AUC 0.500, APGR 0.500. All-strong p95 latency {all_strong_p95:.1f}s.")
    print(f"Perfect router costs {oracle_router:.0f}% of all-strong; perfect cascade {oracle_cascade:.0f}%.")
    print("'cost' = spend as % of sending everything to strong; 'strong' = share of prompts that reach strong.")

    base = results[0]
    best = max(results, key=lambda r: r["auc_mean"])
    noise = np.sqrt(base["auc_std"] ** 2 + best["auc_std"] ** 2) / np.sqrt(5 * args.repeats)
    if best is base or best["auc_mean"] - base["auc_mean"] <= 2 * noise:
        verdict = ("No approach clearly beats the prompt-only router. Even seeing the answer, the checker "
                   "can't tell reliably when the cheap model is good enough: the savings have to come from "
                   "other levers (caching, output limits, a different model pair).")
    else:
        verdict = (f"{best['name']} beats the prompt-only router: AUC {best['auc_mean']:.3f} vs "
                   f"{base['auc_mean']:.3f} (+{best['auc_mean'] - base['auc_mean']:.3f}, beyond noise).")
        if best["cascade"] and best["at_95"] and base["at_95"]:
            verdict += (f" At 95% of the quality gap it spends {best['at_95']['cost_pct_of_strong']:.0f}% of "
                        f"all-strong vs {base['at_95']['cost_pct_of_strong']:.0f}% for the router, with p95 "
                        f"latency {best['at_95']['p95_latency_s']:.1f}s vs {base['at_95']['p95_latency_s']:.1f}s.")
    print(f"\n{verdict}")

    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cascade.json").write_text(json.dumps(
        {"n_prompts": len(rows), "label_rate": float(y.mean()), "repeats": args.repeats, "features": kind,
         "oracle_router_cost_pct": float(oracle_router), "oracle_cascade_cost_pct": float(oracle_cascade),
         "results": [{k: v for k, v in r.items() if k != "points"} for r in results],
         "verdict": verdict}, indent=2))
    plot(results, out / "cascade.png")
    print(f"Wrote {out / 'cascade.json'} and cascade.png")


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    for r in results:
        pts = sorted(r["points"], key=lambda p: p["cost_pct_of_strong"])
        ax.plot([p["cost_pct_of_strong"] for p in pts], [p["quality"] for p in pts],
                ls="-" if r["cascade"] else "--", lw=1.6, label=r["name"])
    ax.set_xlabel("Cost (% of sending everything to the strong model)")
    ax.set_ylabel("Average judged quality (1-10)")
    ax.set_title("Router (dashed) vs. cascade (solid): quality for the money")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
