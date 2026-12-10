"""The full cost optimizer: check the cache, then route, then call a model and cache the answer."""
import random
import time

from .common import token_cost


class CostOptimizer:
    def __init__(self, client, cfg, router=None, cache=None, threshold=0.5):
        self.client = client
        self.cfg = cfg
        self.router = router
        self.cache = cache
        self.threshold = threshold

    def ask(self, prompt):
        # 1. Cache: a close-enough earlier prompt means no model call at all.
        if self.cache is not None:
            hit, sim = self.cache.lookup(prompt)
            if hit is not None:
                return {"text": hit.response, "source": "cache", "cost_usd": 0.0,
                        "similarity": round(sim, 3), "cached_prompt": hit.prompt}

        # 2. Router: pick cheap or strong. Without a router, always use strong.
        which, p = ("strong", None)
        if self.router is not None:
            which, p = self.router.route(prompt, self.threshold)
        mcfg = self.cfg["models"][which]
        gen = self.cfg["generation"]
        out = self.client.complete(mcfg["name"], prompt, model_cfg=mcfg,
                                   max_tokens=gen["max_tokens"], temperature=gen["temperature"])

        # 3. Store the answer for next time.
        if self.cache is not None:
            self.cache.add(prompt, out["text"], model=which, cost_usd=out["cost_usd"])
        return {"text": out["text"], "source": which, "cost_usd": out["cost_usd"],
                "p_cheap_ok": None if p is None else round(p, 3)}


class ProviderError(RuntimeError):
    """Raised by DryRunClient to imitate a provider outage or timeout."""


class DryRunClient:
    """Stands in for a real API: no key, no cost. Prices still come from config so costs look real.

    fail_rate:        share of calls that raise ProviderError, to exercise fallbacks.
    fail_models:      only these model names fail (default: every model can fail).
    simulate_latency: sleep like a real model would (bigger models and longer answers are slower).
    """

    def __init__(self, cfg, fail_rate=0.0, fail_models=None, simulate_latency=False, seed=None):
        self.cfg = cfg
        self.fail_rate = fail_rate
        self.fail_models = set(fail_models or [])
        self.simulate_latency = simulate_latency
        self.rng = random.Random(seed)

    def complete(self, model_name, prompt=None, model_cfg=None, max_tokens=512, temperature=0.0,
                 retries=1, messages=None, timeout=None):
        text = prompt if prompt is not None else " ".join(m.get("content", "") for m in messages or [])
        can_fail = not self.fail_models or model_name in self.fail_models
        if can_fail and self.rng.random() < self.fail_rate:
            raise ProviderError(f"simulated outage for {model_name}")
        in_tok, out_tok = int(len(text.split()) * 1.4) + 8, 250
        price = (model_cfg or {}).get("output_price_per_m", 1.0)
        latency = (0.05 + 0.25 * min(price, 20) / 20) * self.rng.uniform(0.7, 1.6)
        if self.simulate_latency:
            time.sleep(latency)
        return {"text": f"[dry-run answer from {model_name}]", "input_tokens": in_tok,
                "output_tokens": out_tok, "latency_s": round(latency, 3),
                "cost_usd": token_cost(model_cfg, in_tok, out_tok) if model_cfg else 0.0}
