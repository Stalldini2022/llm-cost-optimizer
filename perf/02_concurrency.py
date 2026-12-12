"""Concurrency: what happens to speed, latency and cost as more users share one GPU?

Starts llama.cpp's `llama-server` with one model and N parallel slots, then sends 1, 2, 4, 8 and 16
simultaneous requests. For each level it measures:

  - total throughput (all users' tokens per second together)
  - per-user generation speed (tokens per second each user sees)
  - time to first token (TTFT), median and p95
  - cost per million tokens, from electricity and the laptop's price spread over its life

Expectation from the roofline: one decode step reads the weights once whether it serves 1 user or 8,
so total throughput should climb steeply while each user slows only a little, until compute
or memory runs out (the "knee").

  python perf/02_concurrency.py --model C:\\path\\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
  python perf/02_concurrency.py --model ... --levels 1,2,4,8,16,32 --rounds 3
  python perf/02_concurrency.py --url http://127.0.0.1:8080 --no-start   # use a server you started
  python perf/02_concurrency.py --dry-run                                 # simulated, to test the script

Before a real run: plugged in, Best performance, other apps closed, walk-away screen-off disabled.
Results: perf/results/concurrency.json and concurrency.png
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
DEFAULT_SERVER = r"C:\Tools\llama.cpp\llama-server.exe"

TOPICS = ["how a refrigerator works", "how vaccines train the immune system", "how a bill becomes a law",
          "how GPS finds your position", "how compound interest grows savings", "how a jet engine works",
          "how DNS turns a name into an address", "how photosynthesis stores energy",
          "how a database index speeds up queries", "how noise-cancelling headphones work",
          "how a heat pump moves heat", "how credit scores are calculated", "how tides happen",
          "how a transistor switches", "how earthquakes are measured", "how bread rises"]


def prompt_for(i):
    """Distinct prompts, so the server can't reuse one request's work for another."""
    return (f"Request {i}. Explain {TOPICS[i % len(TOPICS)]} in detail, step by step, for a curious adult. "
            "Cover the key parts, what each does, and a common misconception.")


# ---------------------------------------------------------------- server

def server_flags(server):
    """Which loading flag this llama-server build understands (names change between builds)."""
    try:
        help_text = subprocess.run([server, "--help"], capture_output=True, text=True, timeout=60)
        text = help_text.stdout + help_text.stderr
    except Exception:
        return []
    if "--load-mode" in text:
        return ["--load-mode", "none"]
    if "--no-mmap" in text:
        return ["--no-mmap"]
    return []


def start_server(server, model, slots, ctx_per_slot, port, extra):
    cmd = [server, "-m", str(model), "-ngl", "99", "-np", str(slots), "-c", str(slots * ctx_per_slot),
           "--port", str(port), "--host", "127.0.0.1"] + server_flags(server) + extra
    print("Starting: " + " ".join(cmd))
    log = open(OUT / "llama-server.log", "w")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log


def wait_ready(url, proc, timeout=300):
    import httpx
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"llama-server exited early; see {OUT / 'llama-server.log'}")
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1)
    raise SystemExit("llama-server didn't become ready in time.")


# ---------------------------------------------------------------- one request

def one_request(url, i, n_predict):
    """Stream one completion; return timing measured by the client and by the server."""
    import httpx
    body = {"prompt": prompt_for(i), "n_predict": n_predict, "temperature": 0, "stream": True,
            "ignore_eos": True, "cache_prompt": False}
    t0 = time.perf_counter()
    first = None
    timings = {}
    n_chunks = 0
    with httpx.stream("POST", f"{url}/completion", json=body, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            msg = json.loads(payload)
            if msg.get("content") and first is None:
                first = time.perf_counter()
            if msg.get("content"):
                n_chunks += 1
            if msg.get("stop"):
                timings = msg.get("timings", {})
                break
    end = time.perf_counter()
    first = first or end
    n_gen = timings.get("predicted_n", n_chunks)
    gen_s = max(end - first, 1e-9)
    return {"start": t0, "first": first, "end": end, "ttft_s": first - t0, "n_gen": n_gen,
            "user_tps": (n_gen - 1) / gen_s if n_gen > 1 else 0.0,
            "prompt_n": timings.get("prompt_n"), "server_gen_tps": timings.get("predicted_per_second")}


def run_level(url, users, rounds, n_predict, counter):
    """`rounds` waves of `users` simultaneous requests."""
    results, walls = [], []
    for _ in range(rounds):
        ids = list(range(counter, counter + users))
        counter += users
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(max_workers=users) as pool:
            results += list(pool.map(lambda i: one_request(url, i, n_predict), ids))
        walls.append(time.perf_counter() - t0)
    tokens = sum(r["n_gen"] for r in results)
    return results, tokens / sum(walls), counter


# ---------------------------------------------------------------- simulation (dry run)

def simulate(levels, rounds, n_predict, size_gb=4.91, bw=240, fixed_ms=2.3, prompt_tokens=45, prefill_tps=950):
    """Roofline-shaped fake: a decode step costs size/BW + fixed + a little per extra user."""
    rng = np.random.default_rng(1)
    rows = []
    for users in levels:
        step = size_gb / bw + fixed_ms / 1000 + 0.0009 * (users - 1) + 0.00006 * (users - 1) ** 2
        recs = []
        for _ in range(rounds * users):
            ttft = users * prompt_tokens / prefill_tps * rng.uniform(0.5, 1.0) + step
            recs.append({"ttft_s": ttft, "n_gen": n_predict, "user_tps": 1 / step * rng.normal(1, 0.02)})
        wall = n_predict * step + users * prompt_tokens / prefill_tps
        rows.append(summarize(users, recs, users * n_predict / wall))
    return rows


# ---------------------------------------------------------------- analysis

def summarize(users, recs, throughput):
    ttft = np.array([r["ttft_s"] for r in recs])
    utps = np.array([r["user_tps"] for r in recs])
    return {"users": users, "requests": len(recs), "throughput_tps": float(throughput),
            "user_tps_mean": float(utps.mean()), "user_tps_min": float(utps.min()),
            "ttft_p50_s": float(np.percentile(ttft, 50)), "ttft_p95_s": float(np.percentile(ttft, 95))}


def add_costs(rows, watts, kwh_price, hw_cost, years, utilization):
    power_per_hr = watts / 1000 * kwh_price
    hw_per_hr = hw_cost / (years * 365 * 24 * utilization) if hw_cost else 0.0
    for r in rows:
        tokens_per_hr = r["throughput_tps"] * 3600
        r["cost_per_m_tokens"] = (power_per_hr + hw_per_hr) / tokens_per_hr * 1e6
    return {"power_per_hr": power_per_hr, "hardware_per_hr": hw_per_hr}


def report(rows, base, api_price, slo):
    print(f"\n{'Users':>5} {'Total tok/s':>12} {'x vs 1':>7} {'Per-user tok/s':>15} {'TTFT p50':>9} "
          f"{'TTFT p95':>9} {'$ / M tokens':>13}")
    for r in rows:
        print(f"{r['users']:>5} {r['throughput_tps']:>12.1f} {r['throughput_tps'] / base:>6.1f}x "
              f"{r['user_tps_mean']:>15.1f} {r['ttft_p50_s']:>8.2f}s {r['ttft_p95_s']:>8.2f}s "
              f"{r['cost_per_m_tokens']:>13.3f}")
    best = max(rows, key=lambda r: r["throughput_tps"])
    print(f"\nPeak throughput {best['throughput_tps']:.0f} tok/s at {best['users']} users "
          f"({best['throughput_tps'] / base:.1f}x one user), each user getting {best['user_tps_mean']:.0f} tok/s.")
    drops = [(a, b) for a, b in zip(rows, rows[1:]) if b["throughput_tps"] < 0.95 * a["throughput_tps"]]
    for a, b in drops:
        print(f"Throughput FELL from {a['throughput_tps']:.0f} to {b['throughput_tps']:.0f} tok/s going from "
              f"{a['users']} to {b['users']} users: more parallel work made the GPU less efficient.")
    ok = [r for r in rows if r["user_tps_mean"] >= slo]
    if ok:
        pick = max(ok, key=lambda r: r["throughput_tps"])
        print(f"Best setting that keeps every user at {slo:g}+ tok/s: {pick['users']} users, "
              f"{pick['throughput_tps']:.0f} tok/s total, ${pick['cost_per_m_tokens']:.3f} per million tokens.")
    else:
        print(f"No level keeps users at {slo:g}+ tok/s.")
    if api_price:
        print(f"For comparison, the API price you gave is ${api_price:.2f} per million output tokens.")


def plot(rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u = [r["users"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), dpi=150)
    ax = axes[0]
    ax.plot(u, [r["throughput_tps"] for r in rows], "o-", color="#2a6fdb", label="Total (all users)")
    ax.plot(u, [r["user_tps_mean"] for r in rows], "s--", color="#d1495b", label="Each user")
    ax.set_title("Throughput vs. per-user speed")
    ax.set_ylabel("Generated tokens/s")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(u, [r["ttft_p50_s"] for r in rows], "o-", color="#2a6fdb", label="median")
    ax.plot(u, [r["ttft_p95_s"] for r in rows], "s--", color="#d1495b", label="p95")
    ax.set_title("Time to first token")
    ax.set_ylabel("Seconds")
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.plot(u, [r["cost_per_m_tokens"] for r in rows], "o-", color="#3c8d5a")
    ax.set_title("Cost per million tokens")
    ax.set_ylabel("$ per million generated tokens")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(u)
        ax.set_xticklabels([str(x) for x in u])
        ax.set_xlabel("Simultaneous users")
        ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="the .gguf model to serve")
    ap.add_argument("--server", default=DEFAULT_SERVER, help="path to llama-server")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--no-start", action="store_true", help="use a llama-server that is already running")
    ap.add_argument("--levels", default="1,2,4,8,16", help="simultaneous users to test")
    ap.add_argument("--rounds", type=int, default=3, help="waves of requests per level")
    ap.add_argument("--n-predict", type=int, default=256, help="tokens each request generates")
    ap.add_argument("--ctx-per-slot", type=int, default=1024, help="context per user slot (prompt + output)")
    ap.add_argument("--server-arg", action="append", default=[], help="extra llama-server argument (repeatable)")
    ap.add_argument("--watts", type=float, default=90, help="laptop power draw under load (assumption)")
    ap.add_argument("--kwh-price", type=float, default=0.17, help="electricity price, $/kWh (assumption)")
    ap.add_argument("--hardware-cost", type=float, default=500, help="laptop price, $, spread over its life")
    ap.add_argument("--years", type=float, default=3)
    ap.add_argument("--utilization", type=float, default=1.0,
                    help="share of the time it serves traffic (1.0 = always busy)")
    ap.add_argument("--api-price", type=float, help="an API's $ per million output tokens, for comparison")
    ap.add_argument("--slo-tps", type=float, default=20,
                    help="minimum tokens/s each user must get; picks the best concurrency that meets it")
    ap.add_argument("--from-json", help="re-analyze a saved result (e.g. with new cost assumptions)")
    ap.add_argument("--out", default="concurrency")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    levels = [int(x) for x in args.levels.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    proc = log = None

    if args.from_json:
        saved = json.loads(Path(args.from_json).read_text())
        rows, meta = saved["rows"], saved["meta"]
        stem = Path(args.from_json).stem
        args.model = meta.get("model")
    elif args.dry_run:
        rows = simulate(levels, args.rounds, args.n_predict)
        meta = {"dry_run": True}
        stem = f"{args.out}_dryrun"
    else:
        if not args.no_start:
            if not args.model:
                raise SystemExit("Give --model <file.gguf>, or --no-start to use a running server.")
            slots = max(levels)
            kv_gb = slots * args.ctx_per_slot * 131072 / 1e9
            print(f"{slots} slots x {args.ctx_per_slot} tokens of context. For Llama 3.1 8B the KV cache "
                  f"needs about {kv_gb:.1f} GB (128 KB per token: 32 layers x 8 KV heads x 128 dims x 2 "
                  f"(K and V) x 2 bytes).")
            proc, log = start_server(args.server, args.model, slots, args.ctx_per_slot,
                                     args.url.rsplit(":", 1)[-1], args.server_arg)
        try:
            wait_ready(args.url, proc)
            print("Server ready. Warm-up request...")
            one_request(args.url, 9999, 32)
            rows, counter = [], 0
            for users in levels:
                recs, tput, counter = run_level(args.url, users, args.rounds, args.n_predict, counter)
                rows.append(summarize(users, recs, tput))
                r = rows[-1]
                print(f"  {users:>2} users: {r['throughput_tps']:.1f} tok/s total, {r['user_tps_mean']:.1f} each, "
                      f"TTFT p95 {r['ttft_p95_s']:.2f}s")
        finally:
            if proc is not None:
                proc.terminate()
                proc.wait(timeout=30)
                log.close()
        meta = {"date": dt.datetime.now().isoformat(timespec="seconds"), "machine": platform.platform(),
                "model": str(args.model), "levels": levels, "rounds": args.rounds, "n_predict": args.n_predict,
                "ctx_per_slot": args.ctx_per_slot}
        stem = args.out

    costs = add_costs(rows, args.watts, args.kwh_price, args.hardware_cost, args.years, args.utilization)
    meta.update({"watts": args.watts, "kwh_price": args.kwh_price, "hardware_cost": args.hardware_cost,
                 "years": args.years, "utilization": args.utilization, **costs})
    report(rows, rows[0]["throughput_tps"], args.api_price, args.slo_tps)
    print(f"\nCost assumptions: {args.watts:.0f} W at ${args.kwh_price}/kWh = ${costs['power_per_hr']:.4f}/hour "
          f"electricity, plus ${args.hardware_cost:.0f} over {args.years:g} years at {args.utilization:.0%} "
          f"utilization = ${costs['hardware_per_hr']:.4f}/hour hardware. Change them with --watts, --kwh-price, "
          "--hardware-cost, --years, --utilization.")
    (OUT / f"{stem}.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    title = Path(args.model).name if args.model else "simulated (dry run)"
    plot(rows, OUT / f"{stem}.png", title)
    print(f"Wrote {OUT / (stem + '.json')} and .png")


if __name__ == "__main__":
    sys.exit(main())
