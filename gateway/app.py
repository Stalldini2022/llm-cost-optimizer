"""The inference gateway: an OpenAI-compatible API that applies, in order,

  auth -> rate limit -> daily budget -> privacy check -> cache -> router -> model (with fallback) -> log

Any app that talks to OpenAI can use it by changing its base URL to this server.
"""
import threading
import time
import uuid
from pathlib import Path

from fastapi import Body, FastAPI, Header
from fastapi.responses import HTMLResponse, JSONResponse

from router.common import token_cost
from router.privacy import personal_reasons

from .limits import RateLimiter

DASHBOARD = Path(__file__).with_name("dashboard.html")


def _error(status, message, kind, headers=None):
    """Errors in the same JSON shape OpenAI uses, so client libraries handle them normally."""
    return JSONResponse(status_code=status, headers=headers,
                        content={"error": {"message": message, "type": kind}})


def create_app(cfg, client, store, router=None, cache=None, limiter=None, clock=time.time):
    g = cfg["gateway"]
    models = cfg["models"]
    keys = g["api_keys"]
    limiter = limiter or RateLimiter()
    cache_lock = threading.Lock()  # the cache is shared by request threads
    app = FastAPI(title="LLM cost-optimizing gateway")

    def baseline_cost(in_tok, out_tok):
        """What this request would have cost on the strong model: the 'no optimization' baseline."""
        return token_cost(models["strong"], in_tok, out_tok)

    @app.get("/health")
    def health():
        return {"status": "ok", "cache_entries": len(cache) if cache is not None else 0,
                "router_loaded": router is not None}

    @app.get("/metrics")
    def metrics(minutes: int = 60):
        return store.metrics(minutes=max(1, min(minutes, 24 * 60)), now=clock())

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard():
        return DASHBOARD.read_text(encoding="utf-8")

    # A plain `def` (not async): FastAPI runs it in a thread pool, so a slow model call
    # doesn't block other requests.
    @app.post("/v1/chat/completions")
    def chat(body: dict = Body(...), authorization: str = Header(default="")):
        t0 = time.perf_counter()
        base = {"ts": clock()}

        # 1. Auth: "Authorization: Bearer <key>"
        key = authorization.removeprefix("Bearer ").strip()
        if key not in keys:
            return _error(401, "Invalid API key.", "invalid_api_key")
        user_cfg = keys[key]
        user = user_cfg["user"]
        base["user"] = user

        # 2. Rate limit
        allowed, retry_after = limiter.allow(user, user_cfg["requests_per_minute"])
        if not allowed:
            store.log(**base, status=429, source="rejected", error="rate_limit")
            return _error(429, f"Rate limit of {user_cfg['requests_per_minute']} requests/minute exceeded.",
                          "rate_limit_exceeded", headers={"Retry-After": str(int(retry_after) + 1)})

        # 3. Daily budget
        spent = store.spend_today(user, now=clock())
        if spent >= user_cfg["daily_budget_usd"]:
            store.log(**base, status=429, source="rejected", error="budget")
            return _error(429, f"Daily budget of ${user_cfg['daily_budget_usd']:.2f} reached.", "budget_exceeded")

        # 4. Validate the request
        messages = body.get("messages") or []
        if not messages or not all(isinstance(m, dict) and "content" in m for m in messages):
            return _error(400, "`messages` must be a non-empty list of {role, content}.", "invalid_request_error")
        if body.get("stream"):
            return _error(400, "Streaming is not supported by this gateway.", "invalid_request_error")
        last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        full_text = "\n".join(f"{m.get('role')}: {m['content']}" for m in messages)

        # 5. Privacy: never share answers to personal prompts through the cache.
        reasons = personal_reasons(full_text)
        single_turn = not any(m.get("role") == "assistant" for m in messages)
        use_cache = cache is not None and single_turn and not reasons and body.get("cache", True) is not False

        # 6. Cache
        if use_cache:
            with cache_lock:
                hit, sim = cache.lookup(full_text)
            if hit is not None:
                in_tok, out_tok = hit.meta.get("input_tokens", 0), hit.meta.get("output_tokens", 0)
                latency_ms = 1000 * (time.perf_counter() - t0)
                store.log(**base, status=200, source="cache", model_key="cache", model_name=hit.model,
                          cost_usd=0.0, baseline_usd=baseline_cost(in_tok, out_tok), latency_ms=latency_ms,
                          cache_similarity=sim, fallback_used=0, attempts=0, personal=0,
                          input_tokens=in_tok, output_tokens=out_tok)
                return _completion(hit.response, hit.model, in_tok, out_tok,
                                   {"source": "cache", "cost_usd": 0.0, "cache_similarity": round(sim, 4),
                                    "latency_ms": round(latency_ms, 1)})

        # 7. Route. "auto" (or no model) lets the router decide; "cheap"/"strong" force a tier.
        requested = body.get("model") or "auto"
        if requested in ("cheap", "strong"):
            role, p = requested, None
        elif router is not None:
            role, p = router.route(last_user, g["route_threshold"])
        else:
            role, p = "strong", None

        # 8. Call models in fallback order until one succeeds.
        chain = [k for k in g["fallback_chain"][role] if k in models]
        errors, out, used = [], None, None
        for attempt_key in chain:
            m = models[attempt_key]
            try:
                out = client.complete(m["name"], messages=messages, model_cfg=m,
                                      max_tokens=body.get("max_tokens") or cfg["generation"]["max_tokens"],
                                      temperature=body.get("temperature", cfg["generation"]["temperature"]),
                                      retries=1, timeout=g["timeout_s"])
                used = attempt_key
                break
            except Exception as e:  # provider error or timeout: try the next model
                errors.append(f"{attempt_key}: {type(e).__name__}: {e}"[:200])

        latency_ms = 1000 * (time.perf_counter() - t0)
        if out is None:
            store.log(**base, status=502, source="error", model_key=role, latency_ms=latency_ms,
                      attempts=len(chain), error=" | ".join(errors), personal=int(bool(reasons)))
            return _error(502, "All models in the fallback chain failed.", "upstream_error")

        fallback_used = used != chain[0]
        store.log(**base, status=200, source=used, model_key=used, model_name=models[used]["name"],
                  cost_usd=out["cost_usd"], baseline_usd=baseline_cost(out["input_tokens"], out["output_tokens"]),
                  latency_ms=latency_ms, fallback_used=int(fallback_used), attempts=len(errors) + 1,
                  error=" | ".join(errors) or None, personal=int(bool(reasons)),
                  input_tokens=out["input_tokens"], output_tokens=out["output_tokens"])

        # 9. Store for next time (only shareable, single-turn prompts).
        if use_cache:
            with cache_lock:
                cache.add(full_text, out["text"], model=models[used]["name"], cost_usd=out["cost_usd"],
                          meta={"input_tokens": out["input_tokens"], "output_tokens": out["output_tokens"]})

        return _completion(out["text"], models[used]["name"], out["input_tokens"], out["output_tokens"],
                           {"source": used, "routed_to": role, "p_cheap_ok": None if p is None else round(p, 3),
                            "fallback_used": fallback_used, "cost_usd": round(out["cost_usd"], 6),
                            "latency_ms": round(latency_ms, 1), "cache_skipped_reason": reasons or None})

    return app


def _completion(text, model, in_tok, out_tok, gateway_info):
    """A response in OpenAI's chat.completion format, plus an `x_gateway` block explaining the decision."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok, "total_tokens": in_tok + out_tok},
        "x_gateway": gateway_info,
    }
