"""SQLite request log: one row per request, plus the queries the dashboard and budgets need."""
import math
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = [
    ("ts", "REAL"), ("user", "TEXT"), ("status", "INTEGER"), ("source", "TEXT"),
    ("model_key", "TEXT"), ("model_name", "TEXT"), ("cost_usd", "REAL"), ("baseline_usd", "REAL"),
    ("latency_ms", "REAL"), ("cache_similarity", "REAL"), ("fallback_used", "INTEGER"),
    ("attempts", "INTEGER"), ("error", "TEXT"), ("personal", "INTEGER"),
    ("input_tokens", "INTEGER"), ("output_tokens", "INTEGER"),
]


def _pct(values, q):
    """Nearest-rank percentile (q in 0..100); None for an empty list."""
    if not values:
        return None
    v = sorted(values)
    k = max(0, min(len(v) - 1, math.ceil(q / 100 * len(v)) - 1))
    return v[k]


class RequestStore:
    def __init__(self, path=":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        cols = ", ".join(f"{n} {t}" for n, t in COLUMNS)
        with self.lock:
            self.db.execute(f"CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, {cols})")
            self.db.execute("CREATE INDEX IF NOT EXISTS idx_ts ON requests(ts)")
            self.db.commit()

    def log(self, **row):
        row.setdefault("ts", time.time())
        names = [n for n, _ in COLUMNS]
        values = [row.get(n) for n in names]
        with self.lock:
            self.db.execute(f"INSERT INTO requests ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
                            values)
            self.db.commit()

    def spend_today(self, user, now=None):
        """Dollars this user has spent since midnight UTC."""
        now = time.time() if now is None else now
        day = datetime.fromtimestamp(now, tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        with self.lock:
            (total,) = self.db.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM requests WHERE user = ? AND ts >= ?",
                                       (user, day.timestamp())).fetchone()
        return total

    def rows(self, since):
        names = [n for n, _ in COLUMNS]
        with self.lock:
            cur = self.db.execute(f"SELECT {', '.join(names)} FROM requests WHERE ts >= ? ORDER BY ts", (since,))
            return [dict(zip(names, r)) for r in cur.fetchall()]

    def metrics(self, minutes=60, now=None):
        """Everything the dashboard shows, computed from the log for the last `minutes`."""
        now = time.time() if now is None else now
        rows = self.rows(now - minutes * 60)
        ok = [r for r in rows if r["status"] == 200]
        model_calls = [r for r in ok if r["source"] != "cache"]
        cache_hits = [r for r in ok if r["source"] == "cache"]
        spend = sum(r["cost_usd"] or 0 for r in ok)
        baseline = sum(r["baseline_usd"] or 0 for r in ok)
        lat_all = [r["latency_ms"] for r in ok if r["latency_ms"] is not None]
        lat_model = [r["latency_ms"] for r in model_calls if r["latency_ms"] is not None]

        by_source, by_user = {}, {}
        for r in rows:
            key = r["source"] if r["status"] == 200 else f"http_{r['status']}"
            by_source[key] = by_source.get(key, 0) + 1
            u = by_user.setdefault(r["user"] or "unknown", {"requests": 0, "spend_usd": 0.0, "rejected": 0})
            u["requests"] += 1
            u["spend_usd"] += r["cost_usd"] or 0
            u["rejected"] += int(r["status"] == 429)

        # One bucket per minute for the charts.
        start = int((now - minutes * 60) // 60) * 60
        buckets = {start + 60 * i: [] for i in range(minutes + 1)}
        for r in rows:
            b = int(r["ts"] // 60) * 60
            if b in buckets:
                buckets[b].append(r)
        series = []
        for b, rs in sorted(buckets.items()):
            okb = [r for r in rs if r["status"] == 200]
            series.append({
                "t": b,
                "cache": sum(r["source"] == "cache" for r in okb),
                "cheap": sum(r["source"] == "cheap" for r in okb),
                "strong": sum(r["source"] in ("strong", "backup_strong") for r in okb),
                "rejected": sum(r["status"] == 429 for r in rs),
                "errors": sum(r["status"] >= 500 for r in rs),
                "p95_ms": _pct([r["latency_ms"] for r in okb if r["source"] != "cache"], 95),
                "spend_usd": sum(r["cost_usd"] or 0 for r in okb),
                "baseline_usd": sum(r["baseline_usd"] or 0 for r in okb),
            })

        recent = [{k: r[k] for k in ("ts", "user", "status", "source", "model_name", "cost_usd", "latency_ms",
                                     "cache_similarity", "fallback_used", "error", "personal")}
                  for r in rows[-25:]][::-1]
        n = len(rows)
        return {
            "window_minutes": minutes,
            "requests": n,
            "ok": len(ok),
            "rejected_429": sum(r["status"] == 429 for r in rows),
            "errors_5xx": sum(r["status"] >= 500 for r in rows),
            "error_rate": (sum(r["status"] >= 500 for r in rows) / n) if n else 0.0,
            "cache_hits": len(cache_hits),
            "cache_hit_rate": len(cache_hits) / len(ok) if ok else 0.0,
            "fallbacks": sum(r["fallback_used"] or 0 for r in ok),
            "personal_skipped_cache": sum(r["personal"] or 0 for r in rows),
            "spend_usd": spend,
            "baseline_usd": baseline,
            "savings_pct": 100 * (1 - spend / baseline) if baseline else 0.0,
            "p50_ms": _pct(lat_all, 50),
            "p95_ms": _pct(lat_all, 95),
            "p95_model_ms": _pct(lat_model, 95),
            "by_source": by_source,
            "by_user": by_user,
            "series": series,
            "recent": recent,
        }
