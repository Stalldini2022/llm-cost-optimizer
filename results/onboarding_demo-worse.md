# Onboarding report: demo/worse as the strong model

**Decision: NO-GO**  
2026-12-10 13:47 · 50 held-out prompts · judge `YOUR_JUDGE_MODEL` · **DRY RUN (simulated results)**

Replacing `YOUR_STRONG_MODEL` ($3.0/15.0 per 1M tokens) with `demo/worse` ($3.0/15.0).

| Check | Result | Threshold | Pass |
| --- | --- | --- | --- |
| Quality | 7.70 vs 8.40 (change -0.70) | drop of at most 0.25 | **NO** |
| Cost per prompt | $0.00444 vs $0.00444 (1.00x) | at most 1.10x | yes |
| p95 latency | 17.80s vs 10.70s (1.66x) | at most 1.25x | **NO** |
| Error rate | 0/50 (0.0%) | at most 2% | yes |

Head to head on 50 judged prompts: candidate better on 2, tied on 19, worse on 29.

## Biggest regressions (review these by hand)

- 8 → 5: Design a database schema for a clinical trial tracker and explain the tradeoffs of your design.
- 9 → 7: Give three tips for improving time management.
- 8 → 6: Is France in Europe? Answer yes or no.

## Next steps

1. Blocked by: Quality, p95 latency.
2. If the threshold is wrong for this launch, change it in `config.yaml` deliberately and record why.
