# Design doc: LLM cost-optimizing gateway

> **This is a template. Write it in your own words.** Each section has prompts in *italics*; replace
> them with your answers and delete the prompts. Aim for 2–3 pages. Interviewers read this to see how
> you think, so the reasoning matters more than polish.

**Author:** *your name* · **Status:** *Draft / Final* · **Last updated:** *date*

## 1. Problem

*Who is paying too much for LLM calls, and why? One paragraph. Use a number from your own results if
you can ("sending every prompt to the strong model costs $X per 1,000 prompts").*

## 2. Goals and non-goals

**Goals** *(measurable)*
- *e.g. Cut cost per 1,000 requests by at least N% versus all-strong, keeping at least 90% of the quality gap.*
- *e.g. p95 latency no worse than the strong model alone.*
- *e.g. No single user can exceed their daily budget.*

**Non-goals** *(what you deliberately did not build, and why)*
- *e.g. Streaming responses.*
- *e.g. Multi-region deployment.*

## 3. Architecture

*Describe the request path: auth → rate limit → budget → privacy check → cache → router → model with
fallback → log. One sentence per step on what it does and why it is in that position. A diagram helps.*

## 4. Key decisions and tradeoffs

*For each decision: what you chose, the alternative, and why. Three to five of these is plenty.*

| Decision | Chosen | Alternative | Why |
| --- | --- | --- | --- |
| Router model | *logistic regression on TF-IDF* | *an LLM classifying difficulty* | *…* |
| Cache threshold | *0.95* | *0.90* | *…wrong-answer rate…* |
| Rate limiting | *sliding window* | *fixed window* | *…* |
| Fallback order | *strong → backup → cheap* | *…* | *…* |

## 5. Results

*Your real numbers: models used, prompt source and count, cost vs quality chart, APGR, cache hit rate
and wrong-answer rate, load-test results. Say which numbers come from synthetic data, if any.*

## 6. Risks and mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| *Router sends a hard prompt to the cheap model* | *…* | *…threshold, monitoring…* |
| *Cache returns an answer to a different question* | *…* | *…* |
| *Personal data shared through the cache* | *…* | *…privacy check, its limits…* |
| *Provider outage* | *…* | *…fallback chain…* |
| *Router drift as traffic changes* | *…* | *…* |

## 7. Rollout plan

*How would you launch this at a real company? e.g. shadow mode (route decisions logged but not applied)
→ 5% of traffic → 50% → 100%, with the metrics and thresholds that decide each step.*

## 8. Open questions

*What you'd investigate next, and what you're unsure about.*
