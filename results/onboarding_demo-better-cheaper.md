# Onboarding report: demo/better-cheaper as the strong model

**Decision: GO**  
2026-12-10 13:47 · 50 held-out prompts · judge `YOUR_JUDGE_MODEL` · **DRY RUN (simulated results)**

Replacing `YOUR_STRONG_MODEL` ($3.0/15.0 per 1M tokens) with `demo/better-cheaper` ($3.0/15.0).

| Check | Result | Threshold | Pass |
| --- | --- | --- | --- |
| Quality | 8.58 vs 8.40 (change +0.18) | drop of at most 0.25 | yes |
| Cost per prompt | $0.00356 vs $0.00444 (0.80x) | at most 1.10x | yes |
| p95 latency | 11.86s vs 10.70s (1.11x) | at most 1.25x | yes |
| Error rate | 0/50 (0.0%) | at most 2% | yes |

Head to head on 50 judged prompts: candidate better on 18, tied on 22, worse on 10.

## Biggest regressions (review these by hand)

- 8 → 6: Design a database schema for a clinical trial tracker and explain the tradeoffs of your design.
- 8 → 7: A train leaves at 28:00 going 49 mph and another leaves 39 hours later going 62 mph. When does the second catch up? Show your reasoning.
- 9 → 8: A train leaves at 43:00 going 70 mph and another leaves 56 hours later going 64 mph. When does the second catch up? Show your reasoning.

## Next steps

1. Read the regressions above. A GO on averages can still hide a failure on one important prompt type.
2. Update `models.strong` in `config.yaml`, then retrain the router (scripts 01-04): its labels depend on which models it routes between.
3. Roll out gradually: send a small share of gateway traffic to the new model and watch the dashboard for errors, latency and cost before switching fully.
