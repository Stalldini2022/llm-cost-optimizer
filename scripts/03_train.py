"""Stage 3: label each prompt, split train/test, train the difficulty classifier.

  python scripts/03_train.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from router.common import ROOT, load_config, read_jsonl, write_jsonl  # noqa: E402
from router.router import Router  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(ROOT / "data/judged.jsonl"))
    ap.add_argument("--model-out", default=str(ROOT / "models/router.joblib"))
    ap.add_argument("--test-out", default=str(ROOT / "data/test.jsonl"))
    args = ap.parse_args()
    cfg = load_config()
    rows = read_jsonl(args.inp)
    margin = cfg["labeling"]["margin"]

    # Label: 1 = the cheap answer was good enough (within `margin` points of the strong one).
    for r in rows:
        r["label"] = int(r["cheap_score"] >= r["strong_score"] - margin)
    pos = sum(r["label"] for r in rows)
    print(f"{len(rows)} prompts; cheap was good enough on {pos} ({100 * pos / len(rows):.0f}%)")
    if pos in (0, len(rows)):
        raise SystemExit("Every label is the same, so there is nothing to learn. Change margin or models.")

    t = cfg["training"]
    train, test = train_test_split(rows, test_size=t["test_size"], random_state=t["seed"],
                                   stratify=[r["label"] for r in rows])

    f = cfg["features"]
    router = Router.train([r["prompt"] for r in train], [r["label"] for r in train],
                          backend=f["backend"], st_model=f["st_model"], seed=t["seed"])
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    router.save(args.model_out)

    p_train = router.p_cheap_ok([r["prompt"] for r in train])
    p_test = router.p_cheap_ok([r["prompt"] for r in test])
    print(f"AUC train {roc_auc_score([r['label'] for r in train], p_train):.3f}   "
          f"AUC test {roc_auc_score([r['label'] for r in test], p_test):.3f}   (0.5 = coin flip)")

    out = [{"id": r["id"], "prompt": r["prompt"], "label": r["label"], "p_cheap_ok": float(p),
            "cheap_score": r["cheap_score"], "strong_score": r["strong_score"],
            "cheap_cost": r["cheap"]["cost_usd"], "strong_cost": r["strong"]["cost_usd"],
            "cheap_latency": r["cheap"].get("latency_s"), "strong_latency": r["strong"].get("latency_s")}
           for r, p in zip(test, p_test)]
    write_jsonl(out, args.test_out)
    print(f"Saved model -> {args.model_out}\nSaved {len(out)} held-out test rows -> {args.test_out}")


if __name__ == "__main__":
    main()
