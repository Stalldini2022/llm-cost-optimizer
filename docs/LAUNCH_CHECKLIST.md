# New model launch checklist

> **A template: adapt it to how you'd actually run a launch.** Copy this list into an issue or doc for each
> new model, and tick items off. The goal is that every model change goes through the same steps, so
> launches are routine instead of risky.

**Model:** *provider/model-id* · **Replaces:** *cheap / strong / backup_strong* · **Owner:** *name* · **Target date:** *date*

## 1. Before testing
- [ ] Model ID, context window and prices confirmed on the provider's page (date checked: ____)
- [ ] Provider terms and data-handling policy reviewed (data retention, training on inputs)
- [ ] Rate limits and quotas at the provider are high enough for expected traffic

## 2. Evaluation gate
- [ ] `scripts/06_onboard_model.py` run on at least 50 held-out prompts
- [ ] Decision is GO, or a threshold change is written down with the reason
- [ ] Biggest regressions in the report read by a person
- [ ] Spot check of 10 answers on topics that matter most to users (for healthcare: safety-related questions)

## 3. Integration
- [ ] `config.yaml` updated (name and prices) in a separate commit
- [ ] Router retrained and re-evaluated if the cheap or strong model changed
- [ ] Fallback chain still makes sense (backup is a different provider than primary)
- [ ] All tests pass (`python -m pytest tests`)

## 4. Rollout
- [ ] Shadow or small-share traffic first; dashboard watched for at least ____ hours
- [ ] Error rate, p95 latency and cost per request within ____ of the previous model
- [ ] Rollback plan: previous config committed and the revert command written down
- [ ] Stakeholders told the date and what changes for them

## 5. After launch
- [ ] One-week review: cost, quality complaints, latency, fallback count
- [ ] Results and lessons added to this checklist for next time
