"""The full cost optimizer: check the cache, then route, then call a model and cache the answer."""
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


class DryRunClient:
    """Stands in for a real API: no key, no cost. Prices still come from config so costs look real."""

    def __init__(self, cfg):
        self.cfg = cfg

    def complete(self, model_name, prompt, model_cfg=None, max_tokens=512, temperature=0.0):
        in_tok, out_tok = int(len(prompt.split()) * 1.4) + 8, 250
        return {"text": f"[dry-run answer from {model_name}]", "input_tokens": in_tok,
                "output_tokens": out_tok, "latency_s": 0.0,
                "cost_usd": token_cost(model_cfg, in_tok, out_tok) if model_cfg else 0.0}
