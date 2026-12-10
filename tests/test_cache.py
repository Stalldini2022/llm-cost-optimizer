"""Run with:  python -m pytest tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.cache import SemanticCache, TextEncoder  # noqa: E402
from router.common import load_config  # noqa: E402
from router.pipeline import CostOptimizer, DryRunClient  # noqa: E402


def make(threshold=0.9, **kw):
    return SemanticCache(TextEncoder("hashing"), threshold=threshold, **kw)


def test_exact_repeat_hits():
    c = make()
    c.add("What is the capital of Peru?", "Lima", cost_usd=0.01, now=0)
    hit, sim = c.lookup("What is the capital of Peru?", now=1)
    assert hit is not None and hit.response == "Lima" and sim > 0.99
    assert c.stats["saved_usd"] == 0.01


def test_case_and_punctuation_do_not_matter():
    c = make()
    c.add("What is the capital of Peru?", "Lima", now=0)
    hit, _ = c.lookup("what is the capital of peru", now=1)
    assert hit is not None


def test_different_country_misses_at_strict_threshold():
    c = make(threshold=0.95)
    c.add("What is the capital of Peru?", "Lima", now=0)
    hit, sim = c.lookup("What is the capital of Chile?", now=1)
    assert hit is None and sim < 0.95


def test_single_digit_numbers_are_kept():
    # Regression test: the default tokenizer drops "2" and "7", making these identical.
    c = make(threshold=0.99)
    c.add("Prove that the square root of 2 is irrational", "...", now=0)
    hit, _ = c.lookup("Prove that the square root of 7 is irrational", now=1)
    assert hit is None


def test_ttl_expires_old_answers():
    c = make(ttl_seconds=10)
    c.add("What is the refund policy?", "30 days", now=0)
    assert c.lookup("What is the refund policy?", now=5)[0] is not None
    assert c.lookup("What is the refund policy?", now=20)[0] is None
    assert len(c) == 0


def test_lru_eviction_keeps_recently_used():
    c = make(max_entries=2)
    c.add("question one about apples", "a", now=0)
    c.add("question two about bananas", "b", now=1)
    c.lookup("question one about apples", now=2)        # touch "one"
    c.add("question three about cherries", "c", now=3)  # evicts "two"
    prompts = {e.prompt for e in c.entries}
    assert prompts == {"question one about apples", "question three about cherries"}


def test_pipeline_second_ask_comes_from_cache():
    cfg = load_config()
    opt = CostOptimizer(DryRunClient(cfg), cfg, router=None, cache=make())
    first = opt.ask("How do I reset my password?")
    second = opt.ask("how do i reset my password")
    assert first["source"] == "strong" and first["cost_usd"] > 0
    assert second["source"] == "cache" and second["cost_usd"] == 0
