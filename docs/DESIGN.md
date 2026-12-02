# Card vs Reality: design, privacy, concurrency and debugging

2 December 2026 · Meemansa Kapur · Repository: https://github.com/MeemansaKapur/Card-vs-Reality

## 1. Outcome and results

Card vs Reality is a retrieval agent that checks whether a Hugging Face dataset card tells the truth about its own data. I fixed the outcome before coding:

> **Given a public Hugging Face dataset ID, list every measurable claim its card makes about row counts, splits, columns, labels, size category or file size. Give each claim a verdict (supported, contradicted, ambiguous or uncheckable), with the measured value, the endpoint it came from and the dataset commit it was measured at.**

On CIFAR-10 it confirms "6000 images per class" and flags that the card's code reads a column `image` the data calls `img`. I scored it on 25 varied, hand-labelled datasets (358 claims), one run per dataset per phase, using `gemini-3.5-flash-lite` on the free tier ($0). All numbers come from the logs in the repository's `docs/evidence/`.

| Same 25 datasets | Phase 1 | Phase 2 |
| --- | --- | --- |
| Tool calls that failed | 24.2% | 7.8% |
| Claims silently lost after a failure | 74, in 15 of 26 runs | 7, each listed as unresolved |
| False "contradicted" (the costliest error) | 6 | 5, and 17 more averted |
| Recall / verdict accuracy | 53.9% / 93.8% | 56.1% / 86.6% (section 7) |
| Tokens, summed run time | 585k, 1,224 s | 397k, 1,050 s |

## 2. Architecture

A run is a short tool-calling loop. Gemini decides what each claim is and where it should be measured; deterministic code fetches the measurement and decides the verdict.

![One run of the agent: 5 steps, every step written to the run log](architecture.png)

The code is about 2,400 lines of Python in `cvr/`: the loop (`agent.py`), the five tools (`tools.py`), the verdict rules (`checks.py`), a read-only Hugging Face client (`hub.py`), logging (`runlog.py`) and scoring (`evaluate.py`). Its only network calls go to Hugging Face, with no token, and to Gemini.

## 3. Design decisions

Each choice favours checkable answers and readable logs.

| Decision | Chosen | Rejected | Why |
| --- | --- | --- | --- |
| Problem | Card claims checked against measured data | Issue-to-release finder; photo checker | Every verdict is checkable, and real cards fail naturally. |
| Model | Gemini 3.5 Flash-Lite, free tier, pinned | Flash; a paid model API; a local model | About 500 free requests a day at about 4 per run. Pinned so the phases compare. |
| Loop | Hand-written, automatic function calling off, 12-turn cap | The SDK's automatic loop; frameworks | Each turn, retry and tool call is its own log event. |
| Who decides | The model picks the claim and scope; code measures and decides | The model judges verdicts | No model arithmetic, and the rules are unit-tested. |
| Tools | Five read-only tools; the dataset fixed by the harness | A generic fetch tool | No other URL is reachable, and quotes must be verbatim. |
| Retrieval | Hub API plus viewer `/size`, `/info`, `/statistics`, at a pinned commit; never `/rows` | Downloading data; sampling rows | Summaries answer every claim, runs are reproducible, and no personal data is read. |
| Verdicts | Four, including ambiguous; rules R1 to R9 fixed first | True or false only | Readings disagree on 4 of 25 cards, and a false "contradicted" is the worst error. |
| Errors | Errors go back to the model; backoff; a daily quota stops a run cleanly | Crashing; endless retries | The model repairs its arguments, and quota is a status. |
| Tests | 55 offline tests, including a scripted full run; scoring against 358 labels | Testing only with live calls | No key is needed, and both phases are scored on the same inputs. |

## 4. Privacy

The model sees only public card text and summary statistics. Rows are never fetched, and the key never leaves the machine.

- **What the model sees:** card YAML and prose, with emails and URL query strings redacted, plus counts, column and label names, and byte sizes. No tool reads `/rows`, and some datasets hold real people's posts.
- **What third parties see:** Hugging Face sees which public dataset is read, with no token. Google sees card text and statistics. On the unpaid tier it may use them to improve its products, which is acceptable only because all of it is public.
- **What the logs keep:** the input, the plan, each tool call's arguments and result, verdicts, time, tokens and the model version. The card is kept as a SHA-256 hash, its length and a 300-character excerpt; it can be fetched again at the pinned commit.
- **What never leaves the machine:** the API key (in `.env`, file mode 600, git-ignored, never logged) and the run logs (git-ignored).
- **Prompt injection:** the tools are read-only and the dataset is fixed, so card text cannot make the agent write anything or reach another URL.

## 5. Concurrency

Independent reads run in parallel under shared limits. Anything that decides, records or orders runs in sequence.

- **In parallel:** the tool calls of one model turn (4 threads), independent HTTP reads inside a tool, and whole runs in an evaluation batch (2 workers).
- **Shared limits:**
    - at most 4 Hugging Face requests at once per process;
    - a single-flight cache, so an identical URL is fetched once while parallel callers wait (failures are not cached);
    - one model rate limiter shared by every run, set below the free-tier quota.
- **Never in parallel:**
    - a verdict waits for all of its measurements;
    - tool results are logged, numbered and returned in the order the model asked, so logs and claim ids are deterministic;
    - the commit is pinned before any read and checked again at the end. A run is marked stale if the commit changed.

## 6. Phase 2 bug: claims silently lost after a failed tool call

**Symptom.** The first CIFAR-10 run ended with *"All measurable claims ... were successfully verified"*, yet three claims were missing from `report.json`. Across the Phase 1 batch, 95 of 393 tool calls failed, and 74 failed claim checks were never redone, in 15 of 26 runs.

**Hypotheses, tested on the logs** (`scripts/analyze_logs.py` groups failed `tool_call` events by error):

1. *The model ignores errors.* **Ruled out:** 54 of 95 failures were retried with the same quote.
2. *Arguments do not fit the schema.* **Confirmed:** 29 calls lacked `claim_type` (19 sent `"type"`), 16 sent `"column"` instead of `names`, and 7 hid the size category in the quote. 33 quotes did not match: 19 contained a literal `\n`, and others had re-spaced table rows.
3. *Nothing accounts for failures.* **Confirmed:** the report had no field for them.

**Experiment.** Gemini's `VALIDATED` function-calling mode on the three worst datasets cut tool errors from 56% to 8.3%. But quote errors remained, and 4 claims were still lost.

**Fix.** `VALIDATED` mode is the default. Quotes may contain a literal `\n` or re-spaced table pipes, and a missing size category is read from the quote. Failed checks are tracked and sent back once as a reminder; any still failing are reported as `unresolved`.

**Rejected:** prompt changes alone, because the model repeated malformed calls after clear errors; an alias for every argument variant, because the variants are open-ended; a higher turn limit, because gsm8k had already spent 12 turns and 60,673 tokens failing.

**Result.** Tool-call failures fell from 24.2% to 7.8%. Lost claims fell from 74 to 7, all now visible, and tokens fell 32%. Regression tests replay each argument shape from the logs.

**Second finding.** `ReadError: [Errno 65] No route to host` crashed a run and stopped the whole batch. Network errors are now retried and reported, and a failed run no longer stops a batch.

## 7. Phase 2 feature: a second look before "contradicted"

**Log evidence.** In 5 of Phase 1's 6 false contradictions, the model checked a correct number against the wrong scope, and the exact value appeared elsewhere in the data:

| Dataset | Card says | Model checked against | Value matches |
| --- | --- | --- | --- |
| CIFAR-10 | 60000 images | the train split (50,000) | the dataset total |
| Rotten Tomatoes | 5,331 positive | all rows (10,662) | that class's total |
| emotion | 20_000 examples | `split/train` (16,000) | the `split` config total |
| wisesight | `# q` = 42 | every class | class `q` in validation |
| financial tweets | **Tweet** | an exact column name | column `tweet` |

**Design (rule R9).** Before an exact count is called contradicted, code compares it with every count the dataset reports: total, configs, splits and per-class counts. Column names are compared ignoring case. A match turns the verdict into `ambiguous` and names the match. Approximate claims are excluded, to avoid chance matches. **Rejected:** a second model call per claim, and silently re-scoping the claim.

**Result.** 17 false contradictions were averted, all of them claims labelled "supported". No real contradiction was hidden: CIFAR's `image`, GLUE's `id` and AfriSenti's off-by-one cells stayed contradicted. Because "ambiguous" scores as wrong against a "supported" label, verdict accuracy fell from 93.8% to 86.6%; I kept that honest scoring. The 5 false contradictions that remain are GLUE per-config file sizes, which R9 does not yet cover.

## 8. Coding assistant, limitations and next steps

**Use.** An AI coding assistant helped with idea research, the feasibility check, code, tests, log analysis, and drafting the hand labels. The labels were drafted from label sheets without running the agent on those datasets. Their quotes were verified verbatim, and 185 of 186 numeric verdicts matched the rule engine. Because the same assistant wrote the rules, label independence is the main threat to the evaluation.

**What it got wrong** (logged in `DECISIONS.md`):

- a parser that read "overall 60000" as a lower bound and "32x32" as 3;
- a `models` command that crashed because its client was garbage-collected mid-fetch;
- a default model alias this key does not offer;
- a scoring fix that matched unrelated sentences by shared words;
- six rule gaps in its own code, found by the label cross-check (for example, `20_000` read as 20) and fixed before Phase 1;
- labelling slips, and one misreported figure (39% instead of 56%).

I also pasted the Gemini key into its chat; the key will be rotated.

**Next steps.**

- **Raise recall.** It is 56% because most missed claims were never attempted (split-table cells, per-config sections). Parsing split tables in code would address this.
- **Extend the second look to file sizes,** which would cover the last 5 false contradictions.
- **Firm up the numbers:** run each dataset three times, and score the 5 held-out datasets.
