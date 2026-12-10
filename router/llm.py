"""Thin wrapper over any OpenAI-compatible chat API that records tokens, cost and latency."""
import os
import time

from .common import token_cost


class LLMClient:
    def __init__(self, cfg):
        from openai import OpenAI  # imported here so synthetic mode needs no key

        key = os.environ.get(cfg["api"]["api_key_env"])
        if not key:
            raise SystemExit(f"Set {cfg['api']['api_key_env']} first, or run with --synthetic / --dry-run.")
        self.client = OpenAI(base_url=cfg["api"]["base_url"], api_key=key)
        self.cfg = cfg

    def complete(self, model_name, prompt=None, model_cfg=None, max_tokens=512, temperature=0.0,
                 retries=3, messages=None, timeout=None):
        """Send one chat request. Pass either `prompt` (a single user message) or full `messages`."""
        messages = messages or [{"role": "user", "content": prompt}]
        for attempt in range(retries):
            try:
                start = time.time()
                resp = self.client.chat.completions.create(
                    model=model_name, messages=messages, max_tokens=max_tokens,
                    temperature=temperature, timeout=timeout,
                )
                latency = time.time() - start
                break
            except Exception as e:  # rate limits and timeouts: back off and retry
                if attempt == retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"  call failed ({e}); retrying in {wait}s")
                time.sleep(wait)

        usage = resp.usage
        in_tok = usage.prompt_tokens if usage else 0
        out_tok = usage.completion_tokens if usage else 0
        return {
            "text": resp.choices[0].message.content or "",
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": token_cost(model_cfg, in_tok, out_tok) if model_cfg else 0.0,
            "latency_s": round(latency, 3),
        }
