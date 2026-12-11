# LLM Cost Optimizer: an inference gateway with a learned router and a semantic cache

**Headline:** on 1,000 real prompts, the savings from routing depended more on *which LLM graded the answers* than on
the router. Under one judge a perfect router would cut cost by about 19%; under another, by about 71%. Prompt-only
routing barely beat random (AUC 0.56). A cascade that inspects the cheap model's answer predicted better (AUC 0.64)
but saved nothing at a 95% quality target. Every number, and how to reproduce it, is in [Results](#results).

> The router and judge results come from real models and real API spend. The gateway, cache and
> onboarding-gate demos run on synthetic data and fake models.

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

Most prompts don't need a frontier model. The router predicts whether the cheap model's answer will be good enough.

1. **Collect** answers from both models for every training prompt (`01_collect.py`; `00_get_prompts.py` downloads real
   prompts from OpenAssistant oasst1, Apache-2.0).
2. **Judge** each answer 1–10 with a third model (`02_judge.py`).
3. **Label** a prompt "cheap is good enough" when its score is within `margin` (1 point) of the strong score.
4. **Train** a classifier on prompt features (`03_train.py`): sentence embeddings and logistic regression.
5. **Evaluate** on held-out prompts against random routing and a perfect oracle (`04_evaluate.py`).

Five more experiments ask *why* it works or doesn't. All are free except the second-judge check (under $1):

| Script | Question |
| --- | --- |
| `07_compare_features.py` | Which prompt features carry signal? (repeated 5-fold cross-validation) |
| `08_learning_curve.py` | Would more data help? |
| `09_label_noise.py` | Are the labels stable, with the same judge again or a different judge? |
| `10_cascade.py` | Does looking at the cheap model's answer beat looking at the prompt? |
| `11_compare_judges.py` | When two judges disagree, how do they differ? |

| Metric | Meaning |
| --- | --- |
| AUC | How well the router ranks "cheap is enough" prompts above the rest. 0.5 is a coin flip, 1.0 is perfect |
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

### Setup

| | |
| --- | --- |
| Prompts | 1,000 English first-turn prompts from OpenAssistant oasst1; 994 judged (6 judge outputs unparseable) |
| Cheap model | `meta-llama/llama-3.3-70b-instruct` ($0.10 / $0.32 per million input / output tokens) |
| Strong model | `anthropic/claude-sonnet-5.5` ($2 / $10) |
| Judge | `openai/gpt-6-sol`, single-answer 1–10 grading, temperature 0 |
| Output cap | 4,000 tokens. A 512-token pilot cut off 85% of strong answers and was discarded |
| Label | Cheap is good enough when its score is within 1 point of the strong score: **45%** of prompts |

### 1. Even a perfect router has a low ceiling

On a 299-prompt held-out split:

| | Quality (1–10) | Cost |
| --- | --- | --- |
| All cheap | 6.72 | $0.05 |
| All strong | 8.68 | $4.01 |
| Perfect router (oracle) | 8.75 | 86% of all-strong |
| Trained router | APGR 0.491 (random: 0.500) | 97% of all-strong at 95% of the quality gap |

The cheap model is good enough on 45% of prompts at about 1/77th of the price, yet perfect routing saves only about
14%. **The prompts the cheap model handles are mostly short and cheap already; the cost sits in long answers that need
the strong model.**

![Cost vs quality](results/cost_vs_quality.png)

### 2. The prompt carries only a weak signal

Repeated 5-fold cross-validation (3 repeats, every prompt tested 3 times):

| Features | AUC | ± sd | APGR |
| --- | --- | --- | --- |
| Sentence embeddings (all-MiniLM-L6-v2), C=0.1 | **0.559** | 0.023 | 0.524 |
| Embeddings + prompt length | 0.556 | 0.029 | 0.524 |
| TF-IDF (three settings) | 0.550–0.551 | 0.026–0.027 | 0.513–0.520 |
| Prompt length and shape only | 0.528 | 0.033 | 0.515 |
| Random | 0.500 | | 0.500 |

The signal is real (clearly above 0.5 given the spread) but too small to save money. A 200-prompt pilot had suggested
AUC 0.61; the full run showed that was noise.

### 3. More data would not help

| Training prompts | 50 | 100 | 200 | 400 | 746 |
| --- | --- | --- | --- | --- | --- |
| AUC (5 random splits, 248 held out) | 0.549 | 0.552 | 0.551 | 0.543 | 0.541 |

Flat from 50 to 746 prompts, so a planned 5,000-prompt run (about $90) was cancelled.

![Learning curve](results/learning_curve.png)

### 4. Looking at the answer helps prediction, not savings

A cascade always asks the cheap model first and escalates to the strong model when its answer looks weak. Same
cross-validation; cost and latency are at the cheapest setting that keeps 95% of the quality gap:

| Approach | AUC | APGR | Cost | Reaches strong | p95 latency |
| --- | --- | --- | --- | --- | --- |
| Router: prompt embeddings | 0.559 | 0.524 | 97% | 96% | 27.5 s |
| Router: prompt embeddings, cost-weighted | 0.535 | 0.520 | 94% | 95% | 26.9 s |
| **Cascade: answer signals** | **0.641** | 0.543 | 100% | 93% | 35.1 s |
| Cascade: answer embeddings | 0.587 | 0.536 | 97% | 93% | 34.6 s |
| Cascade: prompt + answer + signals | 0.571 | 0.534 | 97% | 94% | 35.1 s |

Seeing the answer lifts AUC from 0.56 to 0.64, beyond noise. But the cheap model almost never fails *visibly*: it
never hit the token cap, and refusals, hedging and missing code each appear in under 3% of its answers (when they do,
it is good enough only 16–25% of the time). Its shortfall is a small, widespread quality gap, so at a 95% quality
target the cascade still sends 93% of prompts to the strong model, spends as much, and adds 7.6 s to p95 latency.

![Router vs cascade](results/cascade.png)

### 5. The judge decides the savings

The same judge re-scoring 99 prompts at temperature 0.7 is very consistent: identical score 75% of the time, within
1 point 98%, correlation 0.97, labels flipped on 8%. A **different** judge (`google/gemini-3.6-flash`, temperature 0,
84 usable prompts) is not: identical 18%, within 1 point 60%, correlation 0.66, labels flipped on 37%.

| On the same 84 prompts | gpt-6-sol (original) | gemini-3.6-flash |
| --- | --- | --- |
| Avg score, cheap answers | 7.15 | 9.31 |
| Avg score, strong answers | 8.77 | 9.79 |
| Quality gap (strong − cheap) | 1.62 | 0.48 |
| Cheap good enough | 54% | **88%** |
| Perfect router cost | 81% of all-strong | **29% of all-strong** |
| Score vs answer length (correlation) | −0.03 | −0.04 |

Under one judge, routing is barely worth building; under the other, it saves about 70%. The second judge scores almost
everything 9–10, a ceiling effect that leaves little room to tell answers apart, so the original judge is probably the
more useful one, but neither has been checked against human labels yet. Neither judge rewards longer answers, so the
cascade's gain is not judge length bias.

### Conclusions

1. **Validate the judge before trusting any routing result.** The savings ceiling swung from 19% to 71% with the
   grader alone. A small human-labeled set is the cheapest insurance in the pipeline.
2. **Measure the ceiling first.** The perfect-router calculation costs nothing and showed routing could save at most
   about 15% here, before any model was trained.
3. **For this model pair and traffic, don't route on the prompt.** If routing is wanted, a cascade on the answer is
   the better design, with its latency cost on escalations made explicit.
4. **Spend on other levers:** caching, output-length limits, provider prompt caching, or a cheaper strong model.
5. **Check whether more data helps before buying it.** The flat learning curve saved a ~$90 run.

### What I'd do next

- Hand-label 50–100 prompts where the judges disagree, and measure each judge against those labels.
- Pairwise judging ("which answer is better?"), usually more consistent across judges than 1–10 scores.
- A cheap LLM verifier in the cascade, and a middle-tier model for three-way routing.
- A combined savings stack (cache, output limits, prompt caching, routing) measured together through the gateway.

### Reproduce

```bash
python scripts/00_get_prompts.py --n 1000
python scripts/01_collect.py          # about $12 with the models above
python scripts/02_judge.py
python scripts/03_train.py && python scripts/04_evaluate.py
python scripts/07_compare_features.py
python scripts/08_learning_curve.py
python scripts/09_label_noise.py --n 100
python scripts/09_label_noise.py --n 100 --judge google/gemini-3.6-flash --temperature 0
python scripts/10_cascade.py
python scripts/11_compare_judges.py
```

Set `OPENROUTER_API_KEY` in your environment first, never in a file. Raw answers and scores are not committed.

## Limitations

- An LLM judge is not a human, and two LLM judges disagreed on 37% of labels here. No judge has been validated
  against human labels yet.
- One cheap/strong model pair, one prompt source (OpenAssistant, mostly general chat), English only. Results on
  coding, support or domain traffic could differ a lot.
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
scripts/07-11_*.py       router experiments: features, learning curve, label noise, cascade, judges
scripts/05_cache_eval.py cache threshold sweep
scripts/06_onboard_model.py  go/no-go gate for new models
scripts/serve.py         start the gateway;  scripts/load_test.py  send test traffic
scripts/ask.py, route.py command-line demos
docs/                    design doc and launch checklist
tests/                   25 tests for cache, gateway, limits and privacy
```

## Related work

The router setup follows [RouteLLM](https://github.com/lm-sys/RouteLLM) (LMSYS), which introduced the APGR metric.
