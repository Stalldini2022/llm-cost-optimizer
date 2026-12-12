# LLM Cost Optimizer: an inference gateway with a learned router and a semantic cache

![tests](https://github.com/Stalldini2022/llm-cost-optimizer/actions/workflows/tests.yml/badge.svg) ![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg) ![python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

**Headline:** on 1,000 real prompts, the savings from routing depended more on *which LLM graded the answers* than on
the router. On the same 84 prompts and answers, a perfect router would cut cost by about 19% under one LLM judge and
about 71% under another (across all 994 judged prompts, the original judge's ceiling was about 16%). Prompt-only
routing barely beat random (AUC 0.56). A cascade that inspects the cheap model's answer predicted better (AUC 0.64)
but saved nothing at a 95% quality target. Every number, and how to reproduce it, is in [Results](#results).

**Performance lab:** on an AMD laptop GPU, local generation ran at about 94% of the memory-bandwidth roofline plus a
fixed 2.3 ms per token, and batching was nearly free up to 4 users, fell off a cliff at 5, and reached 7.6× at 32.
See [Performance lab](#performance-lab-local-inference-on-an-amd-laptop).

> The router and judge results come from real models ($25.38 of API spend, pilots included). The gateway, cache and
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
14% on this split (about 16% across all 994 prompts; see the table under finding 5). **The prompts the cheap model handles are mostly short and cheap already; the cost sits in long answers that need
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

Across all 994 prompts, a perfect router would cost 84% of all-strong (about 16% savings). The signal is real
(clearly above 0.5 given the spread) but too small to save money. A 200-prompt pilot had suggested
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

**Which prompts each savings figure uses.** Every figure is the most a perfect router could save, measured on a
different set of prompts:

| Prompts | Judge | Perfect-router cost | Maximum savings |
| --- | --- | --- | --- |
| All 994 judged prompts (cross-validation, finding 2) | gpt-6-sol | 84% of all-strong | about 16% |
| 299-prompt held-out split (finding 1) | gpt-6-sol | 86% of all-strong | about 14% |
| 84 prompts scored by both judges (this finding) | gpt-6-sol | 81% of all-strong | about 19% |
| 84 prompts scored by both judges (this finding) | gemini-3.6-flash | 29% of all-strong | about 71% |

### Conclusions

1. **Validate the judge before trusting any routing result.** On the same 84 prompts, the savings ceiling swung
   from 19% to 71% with the grader alone. A small human-labeled set is the cheapest insurance in the pipeline.
2. **Measure the ceiling first.** The perfect-router calculation costs nothing and showed routing could save at most
   about 16% across all 994 prompts, before any model was trained.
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

## Performance lab: local inference on an AMD laptop

The router asks *which* model should answer; the performance lab asks how fast a model can answer, and why.
Hardware: ASUS ProArt PX13, AMD Ryzen AI Max+ 388, Radeon 8060S integrated GPU, 32 GB unified LPDDR5X-8000 memory
(256-bit bus, 256 GB/s theoretical), 16 GB assigned to the GPU. Engine: llama.cpp, Vulkan build. Models: Llama 3.2 3B
and Llama 3.1 8B in GGUF (Q4_K_M and Q8_0).

### Roofline: generation is memory-bound

`perf/01_roofline.py` runs `llama-bench` on each model (10 repetitions) and fits
*time per token = model size ÷ bandwidth + fixed overhead*.

| Model | Size | Generation | Time per token | Effective bandwidth | Prefill |
| --- | --- | --- | --- | --- | --- |
| Llama 3.2 3B Q4_K_M | 2.01 GB | 98.2 ± 1.7 tok/s | 10.2 ms | 198 GB/s | 2,069 tok/s |
| Llama 3.1 8B Q4_K_M | 4.91 GB | 46.6 ± 0.3 tok/s | 21.5 ms | 229 GB/s | 956 tok/s |
| Llama 3.1 8B Q8_0 | 8.53 GB | 28.2 ± 0.1 tok/s | 35.4 ms | 241 GB/s | 1,142 tok/s |

All three fit one line within 0.2%. Using file size as bytes read gives 259 GB/s + 2.4 ms per token, slightly above
the 256 GB/s ceiling, because the input embedding table is only looked up, not read in full, each token. Correcting
for it gives about **240 GB/s (94% of peak) + 2.3 ms per token**. The fixed cost is 24% of the 3B model's time per
token but 7% of the 8B Q8's, so small models fall furthest short of their roofline. Q8 processes prompts faster
than Q4 (prefill is compute-bound and Q8 is cheaper to unpack), while Q4 generates 1.65× faster for a 1.74× smaller file.

![Roofline](perf/results/roofline_clean.png)

### Measuring cleanly

The same 8B Q4 model went from 28 to 47 tok/s with no code change. Each cause left its own fingerprint:

| Cause | What it hurt | Fingerprint | Fix |
| --- | --- | --- | --- |
| Default power mode, other apps open | Everything | 28 → 42.5 tok/s with Best performance, 46.8 with apps closed | Plug in, Best performance, close apps |
| Memory pressure from mmap | Generation, largest model | 23.7 ± 8.6 vs 28.3 ± 0.1 tok/s | `--load-mode none` |
| Heat from back-to-back runs | Prefill | Last model's prefill halved | Short rests between models |
| Idle power saving (screen off on walk-away) | Both | Flat slowdown with ± 0 after idle | Disable walk-away screen-off |

A two-minute cooldown added to fix heat caused the idle power-saving problem; the fit's sanity check caught it.

### Batching: nearly free to 4 users, a cliff at 5, scaling again at 16–32

`perf/02_concurrency.py` drives a real `llama-server` with 1–16 simultaneous users; `llama-batched-bench` measures the
same batch sizes on the raw GPU ([full table](perf/results/batched_bench.md)).

| Users | Raw GPU total | Step time | Each user | Server total | Server TTFT p95 |
| --- | --- | --- | --- | --- | --- |
| 1 | 47 tok/s | 21.3 ms | 47 tok/s | 44 tok/s | 0.27 s |
| 4 | 163 tok/s | 24.5 ms | 41 tok/s | 139 tok/s | 0.58 s |
| 5 | 138 tok/s | 36.3 ms | 28 tok/s | | |
| 8 | 166 tok/s | 48.1 ms | 21 tok/s | 100 tok/s | 0.90 s |
| 16 | 199 tok/s | 80.6 ms | 12 tok/s | 157 tok/s | 1.57 s |
| 32 | 357 tok/s | 89.6 ms | 11 tok/s | | |

- **1–4 users share one pass over the weights:** step time barely moves, so output rises 3.5×.
- **A 5th user makes every step 48% slower**: each user is about a third slower and total output drops about 15%.
- **The cliff is in llama.cpp's integer matrix-vector (MMVQ) shader path.** llama.cpp's Vulkan backend uses
  matrix-vector shaders for up to 8 sequences (`mul_mat_vec_max_cols = 8`) and, on this GPU, an integer-math (MMVQ)
  version of them. With MMVQ turned off (`GGML_VK_DISABLE_MMVQ=1`), the jump at 5 disappears and step time climbs
  smoothly, but about 2.8× slower overall (69 ms at 4 users, 85 at 5, 121 at 8). So MMVQ is still the right default;
  its 5–8-sequence versions are the slow band. The likely cause, register pressure or lower occupancy in those wider
  shaders, has not been confirmed with a profiler. Single run, one machine and driver.
- **From 16 to 32, step time is nearly flat**, so output reaches 7.6× one user.
- **The server costs about 15%** versus the raw GPU (HTTP, scheduling, interleaving new prompts).

**Decisions it supports:** cap interactive serving at 4 users (`-np 4`, about 40 tok/s each, about $0.069 per million
tokens at a 20 tok/s-per-user target); run offline jobs at 32+ for 2.2× the output per hour. Cost assumes 90 W at
$0.17/kWh and the $500 laptop over 3 years at full utilization; at 10% utilization the hardware share per token is 10×.

![Concurrency](perf/results/concurrency_fine.png)

```bash
python perf/01_roofline.py --models-dir <folder of .gguf files> --no-mmap --cooldown 30
python perf/02_concurrency.py --model <model.gguf> --levels 1,2,3,4,6,8,10,12,16
llama-batched-bench -m <model.gguf> -ngl 99 --load-mode none -c 16384 -npp 128 -ntg 128 -npl 1,2,3,4,5,6,8,12,16,24,32
```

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
perf/                    performance lab: roofline sweep, concurrency load test, results
scripts/05_cache_eval.py cache threshold sweep
scripts/06_onboard_model.py  go/no-go gate for new models
scripts/serve.py         start the gateway;  scripts/load_test.py  send test traffic
scripts/ask.py, route.py command-line demos
docs/                    design doc and launch checklist
tests/                   25 tests for cache, gateway, limits and privacy
```

## Related work

The router setup follows [RouteLLM](https://github.com/lm-sys/RouteLLM) (LMSYS), which introduced the APGR metric.
