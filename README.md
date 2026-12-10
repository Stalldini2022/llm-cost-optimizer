# LLM Cost Optimizer: an inference gateway with a learned router and a semantic cache

> **Status: work in progress.** The charts and numbers below come from the built-in *synthetic* demo data and fake
> models, not real ones. Replace them with real results before you share this repo.

**Headline (fill in after a real run):** routing kept __% of the quality gap at __% of the cost of always using the
strong model; the cache answered __% of requests for free with a __% wrong-answer rate.

An OpenAI-compatible API that sits in front of your LLM providers and cuts cost without hiding the tradeoffs:

| Layer | What it does |
| --- | --- |
| **Router** | A small classifier predicts whether a cheap model is good enough for each prompt |
| **Semantic cache** | Answers repeated questions for free, with a threshold chosen by measured wrong-answer rate |
| **Gateway** | Per-user API keys, rate limits, daily budgets, provider fallback, privacy-aware caching |
| **Observability** | Every request logged; live dashboard of spend vs. baseline, cache hits, p95 latency, errors |
| **Onboarding gate** | Tests a new model on held-out prompts and prints a go/no-go report against set thresholds |

![Gateway dashboard](results/dashboard.png)

## Quick start (no API key needed)

```bash
pip install -r requirements.txt

# Train the router on synthetic data
python scripts/01_collect.py --synthetic
python scripts/02_judge.py --synthetic
python scripts/03_train.py
python scripts/04_evaluate.py

# Start the gateway with fake models (the strong one fails 15% of the time, to exercise fallback)
python scripts/serve.py --dry-run --fail-rate 0.15

# In a second terminal: send a minute of realistic traffic, then open http://127.0.0.1:8000/dashboard
python scripts/load_test.py

# Try the onboarding gate on a simulated candidate model
python scripts/06_onboard_model.py --role strong --candidate demo/worse --dry-run --sim-quality-shift -0.7

python -m pytest tests     # 25 tests
```

## How a request flows

```
client ──► auth ──► rate limit ──► daily budget ──► privacy check ──► cache ──► router ──► model ──► log
            401        429             429          (skip cache if    hit: $0    cheap or    fallback
                                                     personal)                   strong      on failure
```

Any OpenAI client works by changing its base URL:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="demo-key-alice")
r = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "What is the capital of Peru?"}])
print(r.choices[0].message.content)
```

`model` can be `auto` (router decides), `cheap` or `strong` (forced). Each response carries an `x_gateway` block that
explains the decision: source, router probability, fallback, cost and latency.

## Module 1: the router

Most prompts don't need a frontier model. The router predicts, from the prompt text alone, whether the cheap model's
answer will be good enough.

1. **Collect** answers from both models for every training prompt (`01_collect.py`; `00_get_prompts.py` downloads real
   prompts from OpenAssistant oasst1, Apache-2.0).
2. **Judge** each answer 1–10 with a third model (`02_judge.py`).
3. **Label** a prompt "cheap is good enough" when its score is within `margin` of the strong score.
4. **Train** TF-IDF + logistic regression (`03_train.py`).
5. **Evaluate** on held-out prompts against random routing and a perfect oracle (`04_evaluate.py`).

![Cost vs quality](results/cost_vs_quality.png)

| Metric | Meaning |
| --- | --- |
| PGR | Performance gain recovered: (router quality − cheap quality) / (strong quality − cheap quality) |
| APGR | PGR averaged over every budget from 0% to 100% strong calls. Random routing scores 0.50 |

## Module 2: the semantic cache

Each prompt becomes a vector; a new prompt close enough to a stored one (cosine similarity ≥ threshold) gets the stored
answer. The threshold is chosen by measuring **wrong answers**, not just hits (`05_cache_eval.py`).

![Cache tradeoff](results/cache_tradeoff.png)

## Module 3: the gateway

`scripts/serve.py` runs a FastAPI server (`gateway/`):

- **Auth and limits:** per-key sliding-window rate limits and daily dollar budgets, returning OpenAI-style 429 errors.
- **Fallback:** if a provider errors or times out, the next model in `fallback_chain` answers; if all fail, 502.
- **Privacy-aware caching:** prompts that look personal (first-person health questions, IDs, contact details) and
  multi-turn conversations are never cached. This is a conservative heuristic, not a compliance control.
- **Logging:** every request goes to SQLite (`data/gateway.db`); `/metrics` and `/dashboard` read from it.

## Module 4: the model onboarding gate

`scripts/06_onboard_model.py` runs a candidate model on held-out prompts, judges it, and checks quality, cost per
prompt, p95 latency and error rate against thresholds in `config.yaml`. It writes a markdown report and exits with code
0 (GO) or 1 (NO-GO), so it can block a release in CI. See `docs/LAUNCH_CHECKLIST.md` for the full launch process.

## Results

_Fill in: models used, number of prompts, the charts, APGR, cost at 95% PGR, cache hit and wrong-answer rates, a
load-test run against real models, and two or three examples the router got right and wrong._

## Limitations

- An LLM judge is not a human. It can favor longer answers or answers in its own style.
- The router is only as good as how closely training prompts match real traffic, and it drifts as traffic changes.
- The `hashing` cache encoder matches shared words, not meaning; `sentence-transformers` is needed for paraphrases.
- The privacy check is keyword-based and will miss some personal prompts. Real deployments need a proper PII/PHI
  detection service and per-user cache scoping.
- Rate limits and the cache live in one process's memory; multiple servers would need a shared store such as Redis.
- Demo API keys live in `config.yaml`; production keys belong in environment variables or a secrets manager.

## Project layout

```
config.yaml              models, prices, thresholds, gateway keys and limits
router/                  router, cache, privacy check, judge, LLM client, evaluation, synthetic data
gateway/                 FastAPI app, rate limiter, SQLite request log, dashboard page
scripts/00-04_*.py       router pipeline: prompts, collect, judge, train, evaluate
scripts/05_cache_eval.py cache threshold sweep
scripts/06_onboard_model.py  go/no-go gate for new models
scripts/serve.py         start the gateway;  scripts/load_test.py  send test traffic
scripts/ask.py, route.py command-line demos
docs/                    design doc and launch checklist
tests/                   25 tests for cache, gateway, limits and privacy
```

## Related work

The router setup follows [RouteLLM](https://github.com/lm-sys/RouteLLM) (LMSYS), which introduced the APGR metric.
