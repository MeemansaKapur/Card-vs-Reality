# Decisions and evidence log

This is a running record for the Google Doc. Each entry says what was chosen, what was rejected, why, and the evidence. Add entries as they happen, not afterwards.

## 2026-12-02: Project choice
- **Chosen:** Card vs Reality, which checks Hugging Face dataset cards against measurements of their data.
- **Rejected:**
  - ShippedIn (issue to release), because it is too close to the brief's own GitHub release-notes example.
  - Photo Alibi, because it depends on a vision model's weather judgement and on having enough geotagged photos.
  - No-Hindsight, because labelling old Wikipedia revisions takes time that Phase 2 needs.
- **Evidence:** the feasibility check called the public endpoints for 5 datasets, then surveyed 30. Every call needed no token, the median response was about 0.8 s, and 3 of the first 5 cards made measurable claims in their prose.

## 2026-12-02: Exclude the YAML `dataset_info` block from claims
- **Why:** it matched the measured split counts exactly on IMDB, GLUE and CIFAR-10, which suggests it is generated from the data. Scoring it would inflate accuracy without testing anything.
- **Rejected:** scoring it like any other claim.

## 2026-12-02: No HF token in v1
- **Why:** with no credential, there is nothing to leak or log. Gated datasets need the user to accept terms dataset by dataset, which adds a manual step.
- **Cost:** gated datasets always come out `uncheckable/gated`.
- **Rejected:** an optional token, which can be revisited if the logs show many gated inputs.

## 2026-12-02: Four verdicts, including `ambiguous`
- **Why:** the survey found size categories that are true or false depending on whether *n* is a total or per config: rotten_tomatoes, emotion, gsm8k and glue. With only three verdicts, one reading would be forced and some authors would be called wrong unfairly.
- **Rejected:** always using the total, which would make 4 of the 25 dev datasets "contradicted" on an interpretation.

## 2026-12-02: Missing measurement is never "contradicted" (rule R5)
- **Evidence:** `/size?dataset=ylecun/mnist` returned HTTP 200 with `num_rows: 0` because the viewer is disabled.
- **Why:** comparing claims to 0 would flag every MNIST count as false.
- **Note:** this was found during design, before Phase 1, so it is handled up front. It is not available as a Phase 2 bug.

## 2026-12-02: Model: Gemini free tier, Flash-Lite
- **Chosen:** Gemini through `google-genai`, default `gemini-flash-lite-latest`. The cost is $0.
- **Rejected:**
  - A paid model API, because it needs a paid key (about $10–25 for the project).
  - A local model through Ollama, because it reads cards less well and runs slower, although it would keep everything on the machine.
  - No model at all, because the brief asks for an agent with reasoning and token costs, and fixed patterns miss claims written in prose.
- **Privacy cost:** on the unpaid tier, Google may use prompts to improve its products, and human reviewers may read them. That is acceptable because the model only receives public card text and summary statistics, never dataset rows.
- **Why Flash-Lite over Flash:** reported free-tier limits are about 20 requests per day for Flash and about 500 for Flash-Lite. At 4 or more model calls per run, Flash would allow about 5 runs a day.

## 2026-12-02: A hand-written loop, not the SDK's automatic function calling
- **Why:** every model turn, wait, retry and tool call needs its own log entry with timing and tokens. The loop also guarantees the logging order and stops at a turn limit.
- **Rejected:** automatic function calling, which hides the turns inside the SDK.

## 2026-12-02: Reason codes changed during the build
- Replaced `data_moved` with `no_data`. The viewer reports `EmptyDatasetError`; we can see the data is missing, but not that it moved.
- Added `no_schema` and `not_reported` for missing measurements.

## 2026-12-02: Labels drafted by the coding assistant, then cross-checked
- **What:** the 24 dev label files were drafted by the assistant from the label sheets, without running the agent. CIFAR-10 had already been run once, and its file says so. Conventions are in `eval/labels/README.md`. There are 358 claims across 25 datasets (206 supported, 123 contradicted, 25 uncheckable, 4 ambiguous); 5 datasets have none.
- **Checks:** every quote is verified to be verbatim in the card. Every numeric verdict was recomputed by the rule engine on live data. The first pass disagreed on 20 claims: 9 were label gaps (missing `size_kind` or `split`), 3 were artefacts of the cross-check script, and the rest were the rule bugs below. After the fixes, 185 of 186 agree.
- **Rejected:** having the user label every file by hand, because of time. The cost is that the reference labels are not fully independent of the person who wrote the rules. The mitigation is a human review step (`reviewed_by`), and the evaluation report warns while it is missing.
- **Per-dataset averages added to the evaluation:** GLUE (72 claims) and AfriSenti (60) would otherwise dominate the totals.

## 2026-12-02: Rule fixes found while labelling (before Phase 1, not from agent logs)
These were found by reading cards and by the label cross-check, not by running the agent. So they are fixed now and are not Phase 2 material.
1. `20_000` was parsed as 20 (dair-ai/emotion writes counts with underscores).
2. "ca." was not an approximation word (PolyAI/minds14 writes "*ca.* 600").
3. "Total amount of disk used" had no rule, although it appears in 8 of 25 cards. Added `size_kind: total` = original files + memory (SPEC R4).
4. File sizes ignored partial measurements (R6). C4's "`en`: 305GB" was contradicted by a partial 5.8 GB lower bound. It is now uncheckable.
5. Combining readings: a failing reading plus an unmeasured one used to give "contradicted". It now gives "uncheckable", because contradicted requires every reading to fail.
6. Whole-dataset row counts were also checked against the largest config, a reading SPEC never defined. AfriSenti's "110,000+ tweets" came out "ambiguous". Row counts with no config or split now use the total only.

## Coding-assistant log (where it helped, where it was wrong)
- **Wrong, in labelling:** the first draft of the OPUS-100 labels said "every validation/test split is 2,000". The live check showed splits as small as 917. The verdict ("up to 2000") was unaffected, and the note was corrected.
- **Wrong, in labelling:** 9 file-size and row-count labels were missing `size_kind` or `split`. The cross-check found them.
- **Wrong, in the label-file template:** the CIFAR-10 file header first claimed the agent had not been run on it. It had been run once, and the header was corrected.
- **Wrong, caught in review before running:** the first number parser matched qualifier words inside other words. "overall 60000" would have been read as "at least 60000", and "32x32" as 3. Both were fixed with whole-word and whole-number matching, and both are covered by tests.
- **Wrong, found at first run:** `python -m cvr models` crashed with "Cannot send a request, as the client has been closed". The assistant had written `genai.Client().models.list()`, so the client was garbage-collected while the lazy pager was still fetching. The fix keeps a reference to the client.
- **Wrong, in the evaluation script:** quote matching used word overlap. It missed a correct agent claim that quoted part of a labelled quote, the CIFAR-10 label list. The assistant's first fix, word overlap measured against the shorter quote, made it worse: it paired the "five training batches" label with an unrelated sentence, because both mention "training", "images" and "10000". The working fix matches by position: both quotes are found in the card rebuilt at the pinned commit, and they match when their spans overlap. The card's hash is checked against the run's log. Tests cover all three cases.
- **Wrong assumption:** the default model was set to the alias `gemini-flash-lite-latest`, which this key's model list does not include. The default is now pinned to `gemini-3.5-flash-lite`, which also keeps Phase 1 and Phase 2 runs comparable.
- **Wrong, caught in review before running:** the code that built HTTP log entries for the pin step unpacked the dict before removing the URL, so full URLs would have stayed in the log. It now goes through one shared helper (`trace_for_log`).
- **Wrong:** the assistant first said IMDB's "84.13 MB" download size looked out of date. Doing the arithmetic showed it is within 0.8% of the measured 83.45 MB, and "133.23 MB generated" is within 0.5%. Only GLUE's "1.00 GB" against 162 MB is clearly off.
- **Wrong:** in a feasibility shell script, the assistant used `tr '/' '__'` to build folder names. That writes one underscore, not two, so the first analysis step failed with file-not-found errors.
- **Wrong:** the first idea list was dev-tool heavy, and its top pick was close to the brief's own example.
- **Helped:** prior-art searches, endpoint discovery, and the dataset survey script (`eval/survey_candidates.py`).
