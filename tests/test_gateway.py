"""Gateway behavior, tested with fake models. Run with:  python -m pytest tests"""
import copy
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gateway.app import create_app  # noqa: E402
from gateway.limits import RateLimiter  # noqa: E402
from gateway.store import RequestStore  # noqa: E402
from router.cache import SemanticCache, TextEncoder  # noqa: E402
from router.common import load_config  # noqa: E402
from router.pipeline import DryRunClient  # noqa: E402
from router.privacy import looks_personal, personal_reasons  # noqa: E402

KEY = {"Authorization": "Bearer test-key"}


def make_client(fail_rate=0.0, fail_models=None, rpm=100, budget=10.0, with_cache=True):
    cfg = copy.deepcopy(load_config())
    cfg["gateway"]["api_keys"] = {"test-key": {"user": "tester", "requests_per_minute": rpm, "daily_budget_usd": budget}}
    client = DryRunClient(cfg, fail_rate=fail_rate, fail_models=fail_models, seed=1)
    cache = SemanticCache(TextEncoder("hashing"), threshold=0.95) if with_cache else None
    store = RequestStore(":memory:")
    app = create_app(cfg, client, store, router=None, cache=cache)
    return TestClient(app), store, cfg


def ask(tc, text, **extra):
    return tc.post("/v1/chat/completions", headers=KEY,
                   json={"model": "auto", "messages": [{"role": "user", "content": text}], **extra})


def test_rejects_unknown_key():
    tc, _, _ = make_client()
    r = tc.post("/v1/chat/completions", headers={"Authorization": "Bearer nope"},
                json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 401 and r.json()["error"]["type"] == "invalid_api_key"


def test_response_has_openai_shape_and_gateway_info():
    tc, _, _ = make_client()
    body = ask(tc, "What is the capital of Peru?").json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["usage"]["total_tokens"] > 0
    assert body["x_gateway"]["source"] == "strong"  # no router loaded -> strong


def test_second_identical_question_is_a_free_cache_hit():
    tc, store, _ = make_client()
    ask(tc, "How do I reset my password?")
    second = ask(tc, "How do I reset my password?").json()["x_gateway"]
    assert second["source"] == "cache" and second["cost_usd"] == 0.0
    m = store.metrics(minutes=5)
    assert m["cache_hits"] == 1 and m["savings_pct"] > 40


def test_personal_health_question_is_never_cached():
    tc, store, _ = make_client()
    q = "I have diabetes and my doctor prescribed metformin. Can I take ibuprofen?"
    ask(tc, q)
    second = ask(tc, q).json()["x_gateway"]
    assert second["source"] != "cache"
    assert "first_person_health" in second["cache_skipped_reason"]
    assert store.metrics(minutes=5)["personal_skipped_cache"] == 2


def test_rate_limit_returns_429_with_retry_after():
    tc, _, _ = make_client(rpm=2)
    assert ask(tc, "one").status_code == 200
    assert ask(tc, "two").status_code == 200
    r = ask(tc, "three")
    assert r.status_code == 429 and r.json()["error"]["type"] == "rate_limit_exceeded"
    assert int(r.headers["Retry-After"]) >= 1


def test_daily_budget_blocks_after_spending():
    tc, _, _ = make_client(budget=0.000001, with_cache=False)
    assert ask(tc, "first question").status_code == 200   # spends more than the budget
    r = ask(tc, "second question")
    assert r.status_code == 429 and r.json()["error"]["type"] == "budget_exceeded"


def test_falls_back_when_primary_model_fails():
    cfg = load_config()
    tc, store, _ = make_client(fail_rate=1.0, fail_models=[cfg["models"]["strong"]["name"]])
    info = ask(tc, "Explain the CAP theorem.").json()["x_gateway"]
    assert info["fallback_used"] is True and info["source"] == "backup_strong"
    assert store.metrics(minutes=5)["fallbacks"] == 1


def test_returns_502_when_every_model_fails():
    tc, store, _ = make_client(fail_rate=1.0, with_cache=False)
    r = ask(tc, "Explain the CAP theorem.")
    assert r.status_code == 502 and r.json()["error"]["type"] == "upstream_error"
    assert store.metrics(minutes=5)["errors_5xx"] == 1


def test_forcing_a_tier_skips_the_router():
    tc, _, _ = make_client(with_cache=False)
    info = tc.post("/v1/chat/completions", headers=KEY,
                   json={"model": "cheap", "messages": [{"role": "user", "content": "hi there"}]}).json()["x_gateway"]
    assert info["source"] == "cheap"


def test_multi_turn_conversations_are_not_cached():
    tc, store, _ = make_client()
    convo = [{"role": "user", "content": "What is the capital of Peru?"},
             {"role": "assistant", "content": "Lima."},
             {"role": "user", "content": "And Chile?"}]
    for _ in range(2):
        tc.post("/v1/chat/completions", headers=KEY, json={"messages": convo})
    assert store.metrics(minutes=5)["cache_hits"] == 0


def test_sliding_window_rate_limiter():
    t = [0.0]
    rl = RateLimiter(window_s=60, clock=lambda: t[0])
    assert rl.allow("u", 2)[0] and rl.allow("u", 2)[0]
    allowed, retry = rl.allow("u", 2)
    assert not allowed and retry == pytest.approx(60)
    t[0] = 61
    assert rl.allow("u", 2)[0]


@pytest.mark.parametrize("text,expected", [
    ("What is the capital of Peru?", False),
    ("What are the symptoms of the flu?", False),          # general health question: shareable
    ("My son has a fever of 102, should I go to urgent care?", True),
    ("I was diagnosed with anxiety, what therapy works?", True),
    ("My SSN is 123-45-6789", True),
    ("Email me at jane.doe@example.com", True),
    ("Check claim for member id 88412-A", True),
])
def test_privacy_heuristic(text, expected):
    assert looks_personal(text) is expected, personal_reasons(text)
