"""Shared helpers: config loading and JSONL input/output."""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def token_cost(model_cfg, input_tokens, output_tokens):
    """Dollar cost of one call, from per-million-token prices."""
    return (input_tokens * model_cfg["input_price_per_m"]
            + output_tokens * model_cfg["output_price_per_m"]) / 1_000_000
