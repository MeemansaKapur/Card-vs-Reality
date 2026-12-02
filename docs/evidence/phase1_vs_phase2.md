# Phase 1 vs Phase 2 on the same 25 dev datasets

Same datasets, model (`gemini-3.5-flash-lite`) and labels. Phase 1 is the code at tag `phase1`; Phase 2 adds the bug fix (no claim silently lost) and the feature (second look before "contradicted"). There is one run per dataset per phase, and the model does not give identical results every time, so small differences are noise.

Sources: `phase1_log_analysis.md`, `phase2_log_analysis.md`, `phase1_eval.md`, `phase2_eval.md` (all produced by `scripts/analyze_logs.py` and `python -m cvr eval`).

## The bug: claims silently lost after a failed tool call

| | Phase 1 | Phase 2 |
|---|---:|---:|
| Tool calls that failed | 95 / 393 (24.2%) | 27 / 345 (7.8%) |
| Failed claim checks never redone | 74, in 15 of 26 runs | 7, in 2 of 25 runs |
| ...of which visible in the report | 0 | all (listed under `unresolved`) |
| Runs that crashed | 1 (network error stopped the batch) | 0 |
| Model calls | 120 | 89 |
| Tokens | 584,958 | 397,318 (−32%) |
| Wall time (sum over runs) | 1,224 s | 1,050 s |

## The feature: second look before "contradicted"

| | Phase 1 | Phase 2 |
|---|---:|---:|
| False "contradicted" (label: supported) | 6 | 5 |
| Would-be false contradictions turned into "ambiguous" by the second look | (feature absent) | 17 |
| Real contradictions hidden by the second look | (feature absent) | 0 |

Without the feature, Phase 2 would have had 5 + 17 = 22 false contradictions: in this batch the model often checked per-class counts as row counts (wisesight's class table, financial-tweets' class counts). All 5 that remain are GLUE per-config file sizes checked without a config; the second look does not yet cover file sizes.

## Scores against the hand labels

| | Phase 1 | Phase 2 |
|---|---:|---:|
| Claim recall | 193 / 358 = 53.9% (per-dataset 66.0%) | 201 / 358 = 56.1% (per-dataset 67.3%) |
| Verdict accuracy on found claims | 181 / 193 = 93.8% | 174 / 201 = 86.6% |
| No-claim datasets with no claims reported | 4 / 4 | 4 / 4 |

**Why accuracy fell:** 17 of the 27 wrong verdicts are "ambiguous" where the label says "supported". These are the claims the second look rescued from being false contradictions. "Ambiguous" counts as wrong against a "supported" label, by design: the agent checked the wrong scope, and the honest output names the matching scope rather than declaring the claim true.

**What did not improve much:** recall. The fixes recover claims the model tried to check, but most missed claims were never attempted: AfriSenti's table cells (6 / 60 in Phase 1) and GLUE/SuperGLUE per-config sections. That is the next target (see DECISIONS.md).
