"""Model onboarding gate: should a new model replace the current cheap or strong model?

Runs the candidate on held-out prompts, judges its answers, compares quality, cost, latency and
error rate against the model it would replace, and writes a go/no-go report.
Exits with code 0 for GO and 1 for NO-GO, so it can block a release in CI.

  python scripts/06_onboard_model.py --role strong --candidate some/new-model --input-price 1.5 --output-price 8
  python scripts/06_onboard_model.py --role strong --candidate demo/better --dry-run --sim-quality-shift 0.2 --sim-cost-ratio 0.8
  python scripts/06_onboard_model.py --role strong --candidate demo/worse  --dry-run --sim-quality-shift -0.6

Needs data/test.jsonl from scripts/03_train.py (held-out prompts with the current models' scores).
"""
import argparse
import random
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.common import ROOT, load_config, read_jsonl, token_cost  # noqa: E402


def p95(values):
    v = sorted(values)
    return v[max(0, -(-95 * len(v) // 100) - 1)] if v else None


def run_candidate(rows, role, cand_cfg, cfg, args):
    """Returns one result per prompt: score, cost, latency, or an error."""
    results = []
    if args.dry_run:
        rng = random.Random(args.seed)
        for r in rows:
            if rng.random() < args.sim_error_rate:
                results.append({"error": "simulated failure"})
                continue
            score = min(10.0, max(1.0, round(r[f"{role}_score"] + args.sim_quality_shift + rng.gauss(0, 0.8))))
            base_lat = r.get(f"{role}_latency") or 1.0
            results.append({"score": score, "cost": r[f"{role}_cost"] * args.sim_cost_ratio,
                            "latency": base_lat * args.sim_latency_ratio * rng.uniform(0.85, 1.15)})
        return results

    from router.judge import judge
    from router.llm import LLMClient
    client = LLMClient(cfg)
    gen = cfg["generation"]
    for i, r in enumerate(rows):
        try:
            out = client.complete(cand_cfg["name"], r["prompt"], model_cfg=cand_cfg,
                                  max_tokens=gen["max_tokens"], temperature=gen["temperature"], retries=2)
            score, _ = judge(client, cfg["judge"]["name"], r["prompt"], out["text"], cfg["judge"]["max_tokens"])
            if score is None:
                results.append({"error": "judge could not parse a score"})
            else:
                results.append({"score": score, "cost": out["cost_usd"], "latency": out["latency_s"]})
        except Exception as e:
            results.append({"error": f"{type(e).__name__}: {e}"[:160]})
        print(f"  [{i + 1}/{len(rows)}] {results[-1].get('score', results[-1].get('error'))}")
    return results


def evaluate(rows, results, role, limits):
    ok = [(r, c) for r, c in zip(rows, results) if "error" not in c]
    n, n_err = len(rows), len(rows) - len(ok)
    inc_q = statistics.mean(r[f"{role}_score"] for r, _ in ok) if ok else 0
    cand_q = statistics.mean(c["score"] for _, c in ok) if ok else 0
    inc_cost = statistics.mean(r[f"{role}_cost"] for r, _ in ok) if ok else 0
    cand_cost = statistics.mean(c["cost"] for _, c in ok) if ok else 0
    inc_lat = [r.get(f"{role}_latency") for r, _ in ok if r.get(f"{role}_latency") is not None]
    cand_lat = [c["latency"] for _, c in ok]
    lat_ratio = (p95(cand_lat) / p95(inc_lat)) if inc_lat and cand_lat else None

    checks = [
        ("Quality", f"{cand_q:.2f} vs {inc_q:.2f} (change {cand_q - inc_q:+.2f})",
         f"drop of at most {limits['max_quality_drop']}", cand_q - inc_q >= -limits["max_quality_drop"]),
        ("Cost per prompt", f"${cand_cost:.5f} vs ${inc_cost:.5f} ({cand_cost / inc_cost:.2f}x)" if inc_cost else "n/a",
         f"at most {limits['max_cost_ratio']:.2f}x", inc_cost > 0 and cand_cost / inc_cost <= limits["max_cost_ratio"]),
        ("p95 latency", f"{p95(cand_lat):.2f}s vs {p95(inc_lat):.2f}s ({lat_ratio:.2f}x)" if lat_ratio else "no incumbent latency recorded",
         f"at most {limits['max_p95_latency_ratio']:.2f}x", lat_ratio is None or lat_ratio <= limits["max_p95_latency_ratio"]),
        ("Error rate", f"{n_err}/{n} ({100 * n_err / n:.1f}%)", f"at most {100 * limits['max_error_rate']:.0f}%",
         n_err / n <= limits["max_error_rate"]),
    ]
    diffs = sorted(((c["score"] - r[f"{role}_score"], r["prompt"], r[f"{role}_score"], c["score"]) for r, c in ok))
    wins = sum(d > 0 for d, *_ in diffs)
    ties = sum(d == 0 for d, *_ in diffs)
    return {"checks": checks, "go": all(c[3] for c in checks), "n": n, "n_ok": len(ok),
            "wins": wins, "ties": ties, "losses": len(ok) - wins - ties, "worst": diffs[:3]}


def write_report(path, args, cand_cfg, inc_cfg, judge_name, ev):
    lines = [
        f"# Onboarding report: {args.candidate} as the {args.role} model",
        "",
        f"**Decision: {'GO' if ev['go'] else 'NO-GO'}**  ",
        f"{datetime.now():%Y-%m-%d %H:%M} · {ev['n']} held-out prompts · judge `{judge_name}`"
        + (" · **DRY RUN (simulated results)**" if args.dry_run else ""),
        "",
        f"Replacing `{inc_cfg['name']}` (${inc_cfg['input_price_per_m']}/{inc_cfg['output_price_per_m']} per 1M tokens) "
        f"with `{cand_cfg['name']}` (${cand_cfg['input_price_per_m']}/{cand_cfg['output_price_per_m']}).",
        "",
        "| Check | Result | Threshold | Pass |",
        "| --- | --- | --- | --- |",
    ]
    lines += [f"| {name} | {result} | {limit} | {'yes' if ok else '**NO**'} |" for name, result, limit, ok in ev["checks"]]
    lines += [
        "",
        f"Head to head on {ev['n_ok']} judged prompts: candidate better on {ev['wins']}, tied on {ev['ties']}, "
        f"worse on {ev['losses']}.",
        "",
        "## Biggest regressions (review these by hand)",
        "",
    ]
    for d, prompt, old, new in ev["worst"]:
        short = re.sub(r"\s+", " ", prompt)[:140]
        lines.append(f"- {old:.0f} → {new:.0f}: {short}")
    lines += [
        "",
        "## Next steps",
        "",
    ]
    if ev["go"]:
        lines += [
            "1. Read the regressions above. A GO on averages can still hide a failure on one important prompt type.",
            f"2. Update `models.{args.role}` in `config.yaml`, then retrain the router (scripts 01-04): its labels "
            "depend on which models it routes between.",
            "3. Roll out gradually: send a small share of gateway traffic to the new model and watch the dashboard "
            "for errors, latency and cost before switching fully.",
        ]
    else:
        failed = [c[0] for c in ev["checks"] if not c[3]]
        lines += [f"1. Blocked by: {', '.join(failed)}.",
                  "2. If the threshold is wrong for this launch, change it in `config.yaml` deliberately and record why."]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["cheap", "strong"], required=True, help="which model the candidate would replace")
    ap.add_argument("--candidate", required=True, help="model ID, e.g. provider/model-name")
    ap.add_argument("--input-price", type=float, help="candidate's USD per 1M input tokens")
    ap.add_argument("--output-price", type=float, help="candidate's USD per 1M output tokens")
    ap.add_argument("--test", default=str(ROOT / "data/test.jsonl"))
    ap.add_argument("--n", type=int, help="number of held-out prompts (default from config)")
    ap.add_argument("--dry-run", action="store_true", help="simulate the candidate: no key, no cost")
    ap.add_argument("--sim-quality-shift", type=float, default=0.0)
    ap.add_argument("--sim-cost-ratio", type=float, default=1.0)
    ap.add_argument("--sim-latency-ratio", type=float, default=1.0)
    ap.add_argument("--sim-error-rate", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config()
    limits = cfg["onboarding"]
    inc_cfg = cfg["models"][args.role]

    if not Path(args.test).exists():
        raise SystemExit("No data/test.jsonl yet. Run scripts 01-03 first (add --synthetic to try it for free).")
    if not args.dry_run and (args.input_price is None or args.output_price is None):
        raise SystemExit("Give --input-price and --output-price (USD per 1M tokens, from the provider's page).")
    cand_cfg = {"name": args.candidate,
                "input_price_per_m": args.input_price if args.input_price is not None else inc_cfg["input_price_per_m"],
                "output_price_per_m": args.output_price if args.output_price is not None else inc_cfg["output_price_per_m"]}

    rows = read_jsonl(args.test)[: args.n or limits["eval_prompts"]]
    print(f"Testing {args.candidate} as the {args.role} model on {len(rows)} held-out prompts"
          + (" (dry run)" if args.dry_run else "") + "...")
    t0 = time.time()
    results = run_candidate(rows, args.role, cand_cfg, cfg, args)
    ev = evaluate(rows, results, args.role, limits)

    slug = re.sub(r"[^a-zA-Z0-9]+", "-", args.candidate).strip("-").lower()
    report = ROOT / "results" / f"onboarding_{slug}.md"
    write_report(report, args, cand_cfg, inc_cfg, cfg["judge"]["name"], ev)

    print(f"\nDecision: {'GO' if ev['go'] else 'NO-GO'}  ({time.time() - t0:.1f}s)")
    for name, result, limit, ok in ev["checks"]:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<16} {result}   [limit: {limit}]")
    print(f"Report: {report}")
    sys.exit(0 if ev["go"] else 1)


if __name__ == "__main__":
    main()
