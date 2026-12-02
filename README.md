# Card vs Reality

An agent that reads a Hugging Face dataset card, finds its measurable claims (row counts, splits, columns, labels, size category, file sizes), and checks each one against the dataset itself.

> **Outcome:** given a public Hugging Face dataset ID, the agent lists every measurable claim its card makes and gives each a verdict (**supported**, **contradicted**, **ambiguous** or **uncheckable**) with the measured value, the endpoint it came from, and the dataset commit it was measured at.

## Run it in three commands

Python 3.10 or later. Get a free Gemini API key at <https://aistudio.google.com/apikey>.

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your-key-here
python -m cvr check uoft-cs/cifar10
```

Instead of `export`, you can put `GEMINI_API_KEY=your-key-here` in a `.env` file in this folder. Git ignores that file, and variables already set in your shell take priority.

The command prints a timeline of the run and the paths of its files:

- `runs/<run_id>/events.jsonl`: every step in order. It covers the input, the plan, each model call (tokens and latency), each tool call (arguments, result and HTTP requests), each verdict, and the totals.
- `runs/<run_id>/report.json`: the final claims and verdicts.

## Other commands

```bash
python -m cvr show latest              # readable timeline of the latest run
python -m cvr eval --set dev           # run and score every dataset that has hand labels
python -m cvr eval --set dev --reuse   # score the latest existing runs without calling the model
python -m cvr models                   # Gemini models your key can use
python -m cvr label --set dev          # label sheets (card + measured facts) and empty label files
python -m pytest -q                    # offline tests (no network, no key)
```

| Setting | Default | Purpose |
|---|---|---|
| `CVR_MODEL` | `gemini-flash-lite-latest` | model to use |
| `CVR_MODEL_RPM` | `10` | model requests per minute; keep it below your AI Studio quota |
| `CVR_MAX_TURNS` | `12` | model turns per run before stopping |

## How it works

```
dataset id -> pin commit -> model: plan, read card, read structure
           -> model: one check_claim per claim (in parallel)
           -> code measures and decides each verdict -> report + log
```

- **The model** (Gemini) reads the card and decides what each claim is, and which config, split or column it refers to.
- **Code** fetches the measurements from the Hugging Face dataset viewer and applies the fixed rules in [SPEC.md](SPEC.md). The model never produces a measured number.
- **Quotes are verified:** a claim is checked only if its quote is in the card. Every number must also appear in its quote.
- **Privacy:** only card text, with emails redacted, and summary statistics are sent to the model. Dataset rows are never fetched, and the logs keep a hash and short excerpt of the card, not the full text.

- **Design doc:** [docs/DESIGN.md](docs/DESIGN.md), the submitted write-up covering architecture, design choices, privacy, concurrency and the Phase 2 debugging.
- **Decision log:** [DECISIONS.md](DECISIONS.md), every choice and what was rejected, as it happened.
- **Rules:** [SPEC.md](SPEC.md).
- **Test datasets and labels:** [eval/](eval/).
- **Every run log used in the write-up:** [docs/evidence/runs/](docs/evidence/runs/).

## Phase 1 and Phase 2

- `git checkout phase1` gives the agent as it ran in the first 25-dataset batch.
- `git checkout phase2` gives it after the log-driven bug fix and feature.
- `CVR_FC_MODE=AUTO` restores Phase 1's function-calling mode on the Phase 2 code.
- `python scripts/analyze_logs.py runs/<dir>` summarises a batch of logs: tool errors by kind, lost claims, retries, and tokens per turn.
- The before-and-after numbers and the logs they came from are in [docs/evidence/](docs/evidence/).
