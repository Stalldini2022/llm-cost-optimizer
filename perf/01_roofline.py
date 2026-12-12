"""Roofline: how close does local generation get to the memory-bandwidth limit?

Runs llama.cpp's `llama-bench` on each model, then fits

    time per token = model size / bandwidth + fixed overhead

and draws measured speed against the theoretical ceiling (bandwidth / model size).

  python perf/01_roofline.py --models-dir "%USERPROFILE%\\.lmstudio\\models"
  python perf/01_roofline.py --model C:\\path\\a.gguf --model C:\\path\\b.gguf
  python perf/01_roofline.py --from-json perf/results/roofline.json     # re-plot, no benchmarking
  python perf/01_roofline.py --model C:\\path\\b.gguf --cooldown 120          # rerun one model, rested
  python perf/01_roofline.py --dry-run                                  # fake numbers, to test the script

Before a real run: plug in, set Windows power mode to Best performance, close other apps.
Results: perf/results/roofline.json, roofline.csv and roofline.png
"""
import argparse
import csv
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
DEFAULT_BENCH = r"C:\Tools\llama.cpp\llama-bench.exe"


def find_models(models_dir, pattern):
    return sorted(Path(models_dir).expanduser().rglob(pattern))


def memory_in_use():
    """Percent of RAM in use, or None if psutil isn't installed."""
    try:
        import psutil
        return psutil.virtual_memory().percent
    except ImportError:
        return None


def run_bench(bench, model, reps, ngl, n_prompt, n_gen, load_mode=None):
    cmd = [bench, "-m", str(model), "-ngl", str(ngl), "-r", str(reps),
           "-p", str(n_prompt), "-n", str(n_gen), "-o", "json"]
    if load_mode:
        cmd += ["--load-mode", load_mode]
    print("  " + " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"llama-bench failed for {model}:\n{proc.stderr[-2000:]}")
    backend_lines = [ln for ln in proc.stderr.splitlines() if "ggml_vulkan: 0 =" in ln or "found" in ln.lower()]
    return json.loads(proc.stdout), backend_lines


def summarize(records, model_path):
    """Turn llama-bench JSON records into one row per model."""
    row = {"model": Path(model_path).name}
    for rec in records:
        row["size_gb"] = rec["model_size"] / 1e9
        row["params_b"] = rec["model_n_params"] / 1e9
        row["backend"] = rec.get("backend", "")
        if rec.get("n_gen", 0) > 0 and rec.get("n_prompt", 0) == 0:
            row["tg_tps"], row["tg_sd"] = rec["avg_ts"], rec["stddev_ts"]
        elif rec.get("n_prompt", 0) > 0 and rec.get("n_gen", 0) == 0:
            row["pp_tps"], row["pp_sd"] = rec["avg_ts"], rec["stddev_ts"]
    if "tg_tps" not in row:
        raise SystemExit(f"No generation result for {model_path}")
    return row


def fit(rows):
    """Least squares on: seconds per token = size / bandwidth + fixed."""
    size = np.array([r["size_gb"] for r in rows])
    t = 1 / np.array([r["tg_tps"] for r in rows])
    if len(rows) < 2 or np.ptp(size) == 0:
        return None
    slope, fixed = np.polyfit(size, t, 1)
    pred = size * slope + fixed
    return {"bandwidth_gbs": float(1 / slope), "fixed_ms": float(fixed * 1000),
            "max_error_pct": float(np.max(np.abs(pred - t) / t) * 100)}


def fake_rows():
    """Dry run: models that follow 250 GB/s + 2 ms with a little noise."""
    rng = np.random.default_rng(0)
    rows = []
    for name, size, pp in [("demo-3B-Q4_K_M.gguf", 2.01, 2100), ("demo-8B-Q4_K_M.gguf", 4.92, 940),
                           ("demo-8B-Q8_0.gguf", 8.54, 1110)]:
        tps = 1 / (size / 250 + 0.002) * rng.normal(1, 0.01)
        rows.append({"model": name, "size_gb": size, "params_b": 0.0, "backend": "dry-run",
                     "tg_tps": tps, "tg_sd": tps * 0.01, "pp_tps": pp, "pp_sd": pp * 0.02})
    return rows


def report(rows, theory, f):
    print(f"\n{'Model':<44} {'Size GB':>8} {'Gen tok/s':>13} {'ms/token':>9} {'Eff. GB/s':>10} "
          f"{'% of peak':>9} {'Prefill tok/s':>14}")
    for r in sorted(rows, key=lambda r: r["size_gb"]):
        eff = r["tg_tps"] * r["size_gb"]
        pct = f"{100 * eff / theory:.0f}%" if theory else "-"
        pp = f"{r['pp_tps']:,.0f}" if "pp_tps" in r else "-"
        gen = f"{r['tg_tps']:.1f} ± {r.get('tg_sd', 0):.1f}"
        print(f"{r['model'][:44]:<44} {r['size_gb']:>8.2f} {gen:>13} {1000 / r['tg_tps']:>9.1f} "
              f"{eff:>10.0f} {pct:>9} {pp:>14}")
    if f:
        print(f"\nFit: time per token = size / {f['bandwidth_gbs']:.0f} GB/s + {f['fixed_ms']:.2f} ms "
              f"(worst point off by {f['max_error_pct']:.1f}%)")
        if theory:
            print(f"Fitted bandwidth is {100 * f['bandwidth_gbs'] / theory:.0f}% of the theoretical "
                  f"{theory:.0f} GB/s.")
        if f["fixed_ms"] < 0 or f["max_error_pct"] > 5:
            print("WARNING: the fit doesn't hold (negative overhead, or a point more than 5% off). That usually "
                  "means the runs didn't share the same conditions: heat building up over back-to-back runs, "
                  "memory pressure, or a power-mode change. Rerun with a longer --cooldown, or rerun the odd "
                  "model on its own, before trusting these numbers.")
        else:
            for r in sorted(rows, key=lambda r: r["size_gb"]):
                share = f["fixed_ms"] / (1000 / r["tg_tps"]) * 100
                print(f"  fixed overhead is {share:.0f}% of each token's time for {r['model']}")
    else:
        print("\nNeed at least two models of different sizes to fit bandwidth and overhead.")


def plot(rows, theory, f, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = np.linspace(0.5, max(r["size_gb"] for r in rows) * 1.4, 200)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    if theory:
        ax.plot(sizes, theory / sizes, color="0.6", ls="--", lw=1.4,
                label=f"Theoretical ceiling ({theory:.0f} GB/s ÷ size)")
    if f:
        ax.plot(sizes, 1 / (sizes / f["bandwidth_gbs"] + f["fixed_ms"] / 1000), color="#2a6fdb", lw=1.6,
                label=f"Fit: {f['bandwidth_gbs']:.0f} GB/s + {f['fixed_ms']:.1f} ms per token")
    for r in rows:
        ax.errorbar(r["size_gb"], r["tg_tps"], yerr=r.get("tg_sd", 0), fmt="o", color="#d1495b", capsize=3)
        ax.annotate(r["model"].replace(".gguf", ""), (r["size_gb"], r["tg_tps"]), fontsize=7,
                    xytext=(6, 6), textcoords="offset points")
    ax.set_xlabel("Model size (GB) = bytes read per generated token")
    ax.set_ylabel("Generation speed (tokens/s)")
    ax.set_title("Generation is memory-bound: speed ≈ bandwidth ÷ model size")
    ax.set_ylim(0, max(max(r["tg_tps"] for r in rows) * 1.5, 10))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=DEFAULT_BENCH, help="path to llama-bench")
    ap.add_argument("--model", action="append", default=[], help="a .gguf file (repeatable)")
    ap.add_argument("--models-dir", help="search this folder for models")
    ap.add_argument("--pattern", default="*.gguf", help="file pattern inside --models-dir")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--ngl", type=int, default=99, help="layers on the GPU (99 = all)")
    ap.add_argument("--cooldown", type=int, default=60,
                    help="seconds to rest between models, so heat from one run doesn't slow the next")
    ap.add_argument("--n-prompt", type=int, default=512)
    ap.add_argument("--n-gen", type=int, default=128)
    ap.add_argument("--mts", type=float, default=8000, help="memory speed in MT/s (Task Manager > Memory)")
    ap.add_argument("--bus-bits", type=int, default=256, help="memory bus width in bits")
    ap.add_argument("--load-mode", choices=["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"],
                    help="how llama-bench loads the file; 'none' reads it without memory-mapping it in system RAM")
    ap.add_argument("--no-mmap", action="store_true", help="shortcut for --load-mode none")
    ap.add_argument("--out", default="roofline", help="name for the result files (so runs don't overwrite)")
    ap.add_argument("--from-json", help="re-analyze a saved roofline.json instead of benchmarking")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.no_mmap:
        args.load_mode = "none"
    theory = args.mts * 1e6 * args.bus_bits / 8 / 1e9  # GB/s
    OUT.mkdir(parents=True, exist_ok=True)

    if args.from_json:
        saved = json.loads(Path(args.from_json).read_text())
        rows, meta = saved["rows"], saved["meta"]
        theory = meta.get("theoretical_gbs", theory)
    elif args.dry_run:
        rows = fake_rows()
        meta = {"dry_run": True}
    else:
        models = [Path(m) for m in args.model]
        if args.models_dir:
            models += find_models(args.models_dir, args.pattern)
        models = [m for m in dict.fromkeys(models) if "mmproj" not in m.name.lower()]
        if not models:
            raise SystemExit("No models given. Use --model <file.gguf> or --models-dir <folder>.")
        if not Path(args.bench).exists():
            raise SystemExit(f"llama-bench not found at {args.bench}. Pass --bench <path>.")
        mem = memory_in_use()
        if mem is not None and mem > 85:
            print(f"Warning: {mem:.0f}% of RAM is in use. Close other apps or results will be noisy.")
        print(f"Benchmarking {len(models)} model(s), {args.reps} repetitions each:")
        rows, devices = [], []
        for i, m in enumerate(models):
            if i and args.cooldown:
                print(f"  cooling down {args.cooldown}s...")
                time.sleep(args.cooldown)
            records, dev = run_bench(args.bench, m, args.reps, args.ngl, args.n_prompt, args.n_gen,
                                     load_mode=args.load_mode)
            devices = devices or dev
            rows.append(summarize(records, m))
            print(f"    {rows[-1]['tg_tps']:.1f} ± {rows[-1]['tg_sd']:.1f} tok/s generation, "
                  f"{rows[-1].get('pp_tps', 0):,.0f} ± {rows[-1].get('pp_sd', 0):,.0f} tok/s prefill")
        meta = {"date": dt.datetime.now().isoformat(timespec="seconds"), "machine": platform.platform(),
                "cpu": platform.processor(), "device": devices, "ram_in_use_pct": mem, "reps": args.reps,
                "n_prompt": args.n_prompt, "n_gen": args.n_gen, "ngl": args.ngl,
                "mts": args.mts, "bus_bits": args.bus_bits, "load_mode": args.load_mode or "auto"}
    meta["theoretical_gbs"] = theory

    f = fit(rows)
    report(rows, theory, f)
    if args.from_json:
        stem = Path(args.from_json).stem
    else:
        stem = "roofline_dryrun" if args.dry_run else args.out
    if not args.from_json:
        (OUT / f"{stem}.json").write_text(json.dumps({"meta": meta, "fit": f, "rows": rows}, indent=2))
        with open(OUT / f"{stem}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["model", "size_gb", "params_b", "backend", "tg_tps", "tg_sd",
                                                "pp_tps", "pp_sd"], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    plot(rows, theory, f, OUT / f"{stem}.png")
    print(f"\nWrote {OUT / (stem + '.json')}, .csv and .png")


if __name__ == "__main__":
    sys.exit(main())
