# LLM Cost Optimizer: a learned router plus a semantic cache

> **Status: work in progress.** The chart below comes from the built-in *synthetic* demo data, not real models.
> Replace it with your real results before you share this repo.

![Cost vs quality](results/cost_vs_quality.png)

**Headline (fill in after a real run):** routing kept __% of the quality gap at __% of the cost of always using the strong model.

Two modules that cut LLM spend from different directions:

1. **Router:** sends each prompt to the cheapest model that can handle it.
2. **Semantic cache:** skips the model call entirely when someone already asked the same question.

## Module 1: the router

Most prompts don't need a frontier model. "What's the capital of Peru?" gets the same answer from a small model that
costs a tiny fraction as much. This project trains a lightweight classifier that reads a prompt and predicts whether
the cheap model's answer will be good enough. If yes, it goes to the cheap model; if not, to the strong one.
One threshold sets the tradeoff between cost and quality.

### How the router works

1. **Collect:** send every training prompt to both models; record answers, tokens and cost.
2. **Judge:** a judge model scores every answer from 1 to 10.
3. **Label:** a prompt is "cheap is good enough" when the cheap score is within `margin` points of the strong score.
4. **Train:** TF-IDF (or sentence embeddings) plus logistic regression predicts that label from the prompt text.
5. **Evaluate:** on held-out prompts, sweep the threshold and plot cost against quality, compared with random routing
   and a perfect-knowledge oracle.

## Quick start

```bash
pip install -r requirements.txt

# Run the whole pipeline on synthetic data (no API key, no cost)
python scripts/01_collect.py --synthetic
python scripts/02_judge.py --synthetic
python scripts/03_train.py
python scripts/04_evaluate.py
python scripts/route.py "What is the capital of Peru?"
```

### With real models

1. Edit `config.yaml`: set the cheap, strong and judge model names and their prices per million tokens.
2. `export OPENROUTER_API_KEY=...` (or point `base_url` at any OpenAI-compatible API).
3. Replace or extend `data/sample_prompts.jsonl` (one `{"id": ..., "prompt": ...}` per line). 40 prompts are
   enough to test the plumbing; aim for 1,000+ for real results.
4. Run the four scripts without `--synthetic`. Try `--limit 5` first to check cost.

## Module 2: the semantic cache

![Cache tradeoff](results/cache_tradeoff.png)

Every prompt becomes a vector. If a new prompt's vector is close enough to a stored one (cosine similarity at
or above a threshold), the stored answer is returned and no model is called. Too loose a threshold returns the
answer to a *different* question ("capital of Chile" gets "capital of Peru"), so the threshold is chosen by
measuring wrong answers, not just hits.

```bash
python scripts/05_cache_eval.py --synthetic      # sweep thresholds: hit rate vs wrong-answer rate
python scripts/ask.py --dry-run "What is the capital of Peru?" "what is the capital of peru?"
python -m pytest tests                           # unit tests for the cache
```

Features: cosine-similarity lookup, LRU eviction, time-to-live for stale answers, saved-dollar tracking,
and a pluggable encoder (`hashing` with no download, or `sentence-transformers` for paraphrases).

**Real evaluation:** `05_cache_eval.py --stream FILE.jsonl` takes any log of questions with an `intent` label
(questions with the same intent should share an answer). Duplicate-question datasets work well for this.

## Using both together

`router/pipeline.py` chains them: **cache lookup → router → model → store in cache.** `scripts/ask.py` runs that
pipeline on your prompts and keeps the cache on disk between runs.

## Router metrics

| Metric | Meaning |
| --- | --- |
| Quality | Average judge score of the answers actually served |
| Cost % | Dollar cost as a share of sending every prompt to the strong model |
| PGR | Performance gain recovered: how much of the quality gap between the two models you keep, (router quality − cheap quality) / (strong quality − cheap quality) |
| APGR | PGR averaged over every budget from 0% to 100% strong calls. Random routing scores 0.50 |

## Results

_Fill in: models used, number of prompts, the chart, APGR, cost at 95% PGR, and two or three example prompts the router
got right and wrong._

## Limitations

- An LLM judge is not a human. It can favor longer answers or answers in its own style.
- The router is only as good as how closely your training prompts match real traffic.
- Cost here counts answer tokens only, not the one-time cost of judging the training set.
- The cache shares answers across users. Never cache personal or patient-specific questions without
  scoping the cache per user; in regulated settings, cached answers are stored data.
- The `hashing` encoder only matches shared words, so it misses most paraphrases. Use `sentence-transformers`
  for a real semantic cache.

## Project layout

```
config.yaml            models, prices, settings
router/                library code (client, judge, features, router, cache, pipeline, evaluation, synthetic data)
scripts/01-04_*.py     the pipeline, one script per stage
scripts/route.py       try the trained router on one prompt
scripts/05_cache_eval.py  sweep cache thresholds on a question stream
scripts/ask.py         cache + router + model, end to end
tests/                 unit tests for the cache
data/                  prompts in, responses and labels out
results/               chart, curve.csv, summary.json
```

## Related work

This follows the setup of [RouteLLM](https://github.com/lm-sys/RouteLLM) (LMSYS), which introduced the APGR metric for
routers.
