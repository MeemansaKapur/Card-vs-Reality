# Card vs Reality: spec v1

These rules are fixed before the agent is built. If one changes, record it in [DECISIONS.md](DECISIONS.md) with the evidence that changed it.

## Outcome

> Given a public Hugging Face dataset ID, the agent lists every measurable claim its card makes about row counts, splits, columns, labels, size category or file size. It gives each claim a verdict (**supported**, **contradicted**, **ambiguous** or **uncheckable**) along with the measured value, the endpoint that produced it, and the dataset commit it was measured at.

A run passes on a dataset when its claim list and verdicts match the hand labels in `eval/labels/`. See "Evaluation" below.

## What counts as a claim

A claim is a statement in the card, either in the YAML metadata or in the prose, that can be confirmed or refuted by measuring the dataset.

| Claim type | Example from a real card | How it is measured |
|---|---|---|
| Row count (total, per split, per config) | "50000 training images and 10000 test images" | `/size` |
| Split names | "train / validation / test" | `/splits` |
| Columns and types | "`dataset[0]["image"]`", "label: 0-9" | `/info` (features) |
| Label set and per-class counts | "10 classes, with 6000 images per class" | `/statistics` (class frequencies), `/info` (label names) |
| Size category (YAML `size_categories`) | `10K<n<100K` | `/size`, under rule R3 |
| File size | "Size of downloaded dataset files: 84.13 MB" | `/size` (`num_bytes_original_files`, `num_bytes_memory`) |

**Out of scope for v1:**
- Task tags such as "translation", because they need judgement rather than measurement.
- Quality and provenance claims ("high quality", "collected from Twitter").
- Language claims.
- License claims, because nothing in the data can confirm or refute them.

**Excluded from the claim list:** the YAML `dataset_info` block (`num_examples`, `num_bytes`). The feasibility check showed it matching the measured split counts exactly on the three well-known datasets, which suggests it is generated from the data. Counting it as a claim would inflate the accuracy numbers without testing anything.

## Verdicts

| Verdict | Meaning |
|---|---|
| `supported` | The measured value satisfies the claim under the rules below |
| `contradicted` | The measured value does not satisfy the claim under any reasonable reading |
| `ambiguous` | The claim has two or more reasonable readings and they give different answers. The output shows each reading and its result. |
| `uncheckable` | The claim cannot be measured. The output must give one reason code: `gated`, `no_viewer`, `no_data`, `no_statistics`, `no_schema`, `partial_measurement`, `not_reported`, `not_in_data`, `not_measurable` |

The costliest error is a false `contradicted`, because it accuses a dataset author of being wrong. When in doubt, the agent should choose `ambiguous` or `uncheckable`.

## Rules (fixed)

- **R1, exact numbers:** a plain number ("25,000", "exactly 1000") must match exactly.
- **R2, rounded numbers:** "60k", "1.5M" and similar must round to the stated value at the stated precision. "About", "~" and "approximately" allow ±10%.
- **R3, size categories:** compute *n* two ways, as the total rows across all configs and as the largest single config.
  - Both readings fall in the category: `supported`.
  - Neither does: `contradicted`.
  - Only one does: `ambiguous`.
  - Boundary values count for both neighbouring categories, so 100,000 satisfies `10K<n<100K` and `100K<n<1M`.
- **R4, file sizes:** compare against both MB (10⁶ bytes) and MiB (2²⁰ bytes) with ±5% tolerance.
  - "downloaded files" maps to `num_bytes_original_files`.
  - "generated dataset" or "in memory" maps to `num_bytes_memory`.
  - "total amount of disk used" maps to original files + memory. Older cards follow this convention; it was added after labelling found the phrase in 8 of 25 cards.
  - If the card does not say which size it means, both readings are checked. The verdict is `ambiguous` only when they disagree.
- **R5, missing measurements:** if the viewer is disabled, or `/size` reports 0 rows while `/is-valid` says `viewer: false`, the verdict is `uncheckable/no_viewer`. **The agent must never report `contradicted` because a measurement is missing.** This rule comes from the feasibility check, where `ylecun/mnist` returned HTTP 200 from `/size` with 0 rows.
- **R6, partial data:** if `/size` or `/statistics` reports `partial: true`, exact claims become `uncheckable/partial_measurement`. Range claims and file sizes may still be judged when the partial measurement already exceeds what the claim allows.
- **R9, second look (Phase 2):** before an exact count claim is reported `contradicted`, code checks every other count the dataset reports: total, configs, splits, and per-class counts for up to 3 configs. Before a columns claim is reported `contradicted`, it checks the column names ignoring case and separators. If the claimed number or name appears elsewhere, the verdict is `ambiguous`, and the output lists where it matched.
- **No claim is dropped (Phase 2):** a claim check that fails is sent back to the model once before it may finish. Any still failing are listed in the report under `unresolved`.
- **Combining readings:** a claim is `contradicted` only when every reading was measured and fails. When one reading fails and another could not be measured, the verdict is `uncheckable`. A row count with no config or split refers to the whole dataset, so it has one reading: the total.
- **R7, fixed commit:** each run records the dataset commit SHA from `/api/datasets/{id}` and reads the card at that SHA. The dataset viewer only measures the latest revision. If the commit changes during a run, the run is marked stale.
- **R8, arithmetic belongs to code:** the LLM extracts claims and maps each one to a measurement. Code fetches values, does the arithmetic and applies R1–R6. The LLM never produces a measured number.

## Data handling (privacy)

- **Sent to the model:** card text, with emails and URLs with query strings redacted, and summary statistics such as counts, column names and label names.
- **Never sent to the model:** dataset rows. Some test datasets contain real people's posts.
- **Stays on this machine:** any HF token. v1 uses no token, so gated datasets are `uncheckable/gated`.
- **Kept in the logs:** input, plan, each tool call's name, arguments and a summarised result, verdicts, timing and tokens. Rows, tokens and full card text are never logged. The log records the card's SHA so the exact text can be fetched again.

## Concurrency

- **Run in parallel:** measurement calls across configs and splits, capped at 4 concurrent requests across all runs.
- **Must not run in parallel:**
  - Claim extraction must finish before measurement planning starts.
  - Verdicts wait until every measurement has finished.
  - Two identical requests must not both run. Use a single in-flight cache keyed by URL and SHA.
  - Writes to one run's log are ordered.

## Evaluation

- **Inputs:** 25 development datasets plus a hold-out set, listed in [eval/datasets.csv](eval/datasets.csv).
- **Labels:** one YAML file per dataset in `eval/labels/`, written by hand before the agent first runs on that dataset. [eval/labels/uoft-cs__cifar10.yaml](eval/labels/uoft-cs__cifar10.yaml) is the worked example.
- **Metrics:**
  - **Claim recall:** the share of labelled claims the agent found.
  - **Verdict accuracy:** the share of found claims with the correct verdict.
  - **False `contradicted` count:** reported separately.
  - Cost per run in time and tokens.
- **Phase 1 targets:** claim recall ≥ 80%, verdict accuracy ≥ 85%, and zero false `contradicted` verdicts. These are goals, not claims about results.

## Model

Gemini free tier through the `google-genai` SDK, default `gemini-flash-lite-latest`. Every log records the exact model version that answered. The agent loop is written by hand, with the SDK's automatic function calling turned off, so every model turn and tool call is logged. Free-tier quotas are the main limit on parallel work: one rate limiter is shared by every run in the process, and a per-day quota error stops the run with status `daily_quota_exhausted` instead of retrying.

## Still open

- Whether to add language claims after Phase 1.
