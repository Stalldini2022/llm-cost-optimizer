"""Score a router offline. Because every test prompt has BOTH answers judged,
any routing threshold can be simulated without calling a model again."""
import numpy as np


def _arrays(rows):
    p = np.array([r["p_cheap_ok"] for r in rows])
    cs = np.array([r["cheap_score"] for r in rows], dtype=float)
    ss = np.array([r["strong_score"] for r in rows], dtype=float)
    cc = np.array([r["cheap_cost"] for r in rows])
    sc = np.array([r["strong_cost"] for r in rows])
    return p, cs, ss, cc, sc


def sweep(rows, n=201):
    """One point per threshold: quality, cost and share of prompts sent to the strong model."""
    p, cs, ss, cc, sc = _arrays(rows)
    q_cheap, q_strong = cs.mean(), ss.mean()
    full_cost = sc.sum()
    points = []
    for t in np.append(np.linspace(0, 1, n), 1.01):  # 1.01 = everything goes to strong
        to_cheap = p >= t
        q = np.where(to_cheap, cs, ss).mean()
        cost = np.where(to_cheap, cc, sc).sum()
        gap = q_strong - q_cheap
        points.append({
            "threshold": float(t),
            "share_strong": float(1 - to_cheap.mean()),
            "quality": float(q),
            "cost": float(cost),
            "cost_pct_of_strong": float(100 * cost / full_cost) if full_cost else 0.0,
            "pgr": float((q - q_cheap) / gap) if gap > 0 else float("nan"),
        })
    return points


def summary(rows, points, target_pgr=0.95):
    p, cs, ss, cc, sc = _arrays(rows)
    q_cheap, q_strong = cs.mean(), ss.mean()

    # Oracle: knows the scores in advance, uses cheap whenever it is at least as good.
    oracle_cheap = cs >= ss
    oracle_q = np.where(oracle_cheap, cs, ss).mean()
    oracle_cost = np.where(oracle_cheap, cc, sc).sum()

    # APGR: average performance gain recovered (PGR) across strong-call budgets from 0% to 100%.
    by_share = {}
    for pt in points:
        s = round(pt["share_strong"], 4)
        by_share[s] = max(by_share.get(s, -np.inf), pt["pgr"])
    shares = np.array(sorted(by_share))
    pgrs = np.maximum.accumulate(np.array([by_share[s] for s in shares]))  # best quality at or under each budget
    grid = np.linspace(0, 1, 101)
    apgr = float(np.interp(grid, shares, pgrs).mean())

    # Cheapest operating point that recovers target_pgr of the quality gap.
    ok = [pt for pt in points if pt["pgr"] >= target_pgr]
    best = min(ok, key=lambda pt: pt["cost"]) if ok else None

    return {
        "n_test": len(rows),
        "quality_cheap": float(q_cheap),
        "quality_strong": float(q_strong),
        "cost_cheap": float(cc.sum()),
        "cost_strong": float(sc.sum()),
        "oracle_quality": float(oracle_q),
        "oracle_cost_pct_of_strong": float(100 * oracle_cost / sc.sum()) if sc.sum() else 0.0,
        "apgr_router": apgr,
        "apgr_random": 0.5,  # a random router recovers the gap linearly, so its average is 0.5
        f"at_{int(target_pgr * 100)}pct_gap_recovered": best,
    }


def plot(points, summ, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    pts = sorted(points, key=lambda r: r["cost_pct_of_strong"])
    xc = 100 * summ["cost_cheap"] / summ["cost_strong"] if summ["cost_strong"] else 0
    qc, qs = summ["quality_cheap"], summ["quality_strong"]

    ax.plot([xc, 100], [qc, qs], ls="--", color="#999", lw=1.2, label="Random routing")
    ax.plot([r["cost_pct_of_strong"] for r in pts], [r["quality"] for r in pts],
            color="#2a6fdb", lw=2, label="Learned router")
    ax.scatter([xc], [qc], color="#444", zorder=3)
    ax.annotate("All cheap", (xc, qc), textcoords="offset points", xytext=(6, -12), fontsize=9)
    ax.scatter([100], [qs], color="#444", zorder=3)
    ax.annotate("All strong", (100, qs), textcoords="offset points", xytext=(4, 10), ha="right", fontsize=9)
    ax.scatter([summ["oracle_cost_pct_of_strong"]], [summ["oracle_quality"]], marker="*", s=120,
               color="#d9822b", zorder=3, label="Oracle (perfect router)")

    best = next((v for k, v in summ.items() if k.startswith("at_") and v), None)
    if best:
        ax.scatter([best["cost_pct_of_strong"]], [best["quality"]], color="#2a6fdb", s=50, zorder=4)
        ax.annotate(f"{100 - best['cost_pct_of_strong']:.0f}% cheaper,\n95% of the quality gap kept",
                    (best["cost_pct_of_strong"], best["quality"]), textcoords="offset points",
                    xytext=(-10, -100), ha="right", fontsize=9,
                    arrowprops=dict(arrowstyle="-", color="#2a6fdb", lw=0.8))

    ax.set_xlabel("Cost (% of sending everything to the strong model)")
    ax.set_ylabel("Average judge score (1-10)")
    ax.set_title(f"Router cost vs quality  (APGR {summ['apgr_router']:.2f} vs 0.50 random)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
