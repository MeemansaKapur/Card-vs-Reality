"""Read every run log in a directory and summarise what went wrong and what it cost.

Usage: python scripts/analyze_logs.py runs/phase1

Only events.jsonl files are read: the same logs a stranger would read.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def events(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "events.jsonl").open(encoding="utf-8") if line.strip()]


def error_kind(message: str) -> str:
    for pattern, kind in [
        (r"quote not found", "quote not found in card"),
        (r"number_text is required", "number_text missing"),
        (r"does not occur in the quote", "number not in quote"),
        (r"unknown split", "unknown split"),
        (r"unknown config", "unknown config"),
        (r"unknown column", "unknown column"),
        (r"pass config", "config required"),
        (r"names is required", "names missing"),
        (r"category is required", "category missing"),
        (r"no ClassLabel column", "no label column"),
        (r"'unknown' states no size", "size category 'unknown'"),
        (r"no number found|no file size found|not a size category", "unparseable number"),
    ]:
        if re.search(pattern, message):
            return kind
    return "other: " + message[:60]


def main(root: Path) -> None:
    runs = sorted(p for p in root.iterdir() if (p / "events.jsonl").exists())
    totals = Counter()
    error_kinds = Counter()
    error_examples: dict[str, list] = defaultdict(list)
    per_run = []
    turn_tokens = defaultdict(list)  # turn number -> prompt tokens
    for run in runs:
        ev = events(run)
        start = next(e for e in ev if e["type"] == "run_start")
        end = next((e for e in ev if e["type"] == "run_end"), None)
        tool_calls = [e for e in ev if e["type"] == "tool_call"]
        errors = [e for e in tool_calls if not e["ok"]]
        claims = [e["claim"] for e in ev if e["type"] == "claim"]
        model_calls = [e for e in ev if e["type"] == "model_call"]
        crashes = [e for e in ev if e["type"] == "model_error"]

        # A failed call is "lost" when no later claim was recorded with the same quote.
        recorded_quotes = {c["quote"].strip() for c in claims}
        lost = [e for e in errors if e["name"] in ("check_claim", "mark_uncheckable") and e["args"].get("quote", "").strip() not in recorded_quotes]
        # A step that ran twice: the same (quote, claim_type, args) recorded more than once.
        keys = Counter(json.dumps([c["quote"].strip(), c["claim_type"], c.get("args")], sort_keys=True) for c in claims)
        duplicates = sum(n - 1 for n in keys.values() if n > 1)
        literal_newlines = sum(1 for e in tool_calls if "\\n" in e["args"].get("quote", ""))
        retried_after_error = 0
        for e in errors:
            later = [t for t in tool_calls if t["seq"] > e["seq"] and t["name"] in ("check_claim", "mark_uncheckable")]
            if any(t["args"].get("quote", "")[:30] == e["args"].get("quote", "")[:30] for t in later):
                retried_after_error += 1

        for e in errors:
            kind = error_kind(e["result"].get("error", ""))
            error_kinds[kind] += 1
            if len(error_examples[kind]) < 3:
                error_examples[kind].append((start["dataset"], e["args"].get("quote", "")[:70]))
        for m in model_calls:
            turn_tokens[m["turn"]].append(m["usage"]["prompt"])

        row = {
            "dataset": start["dataset"],
            "status": end["status"] if end else "no run_end",
            "model_calls": len(model_calls),
            "tool_calls": len(tool_calls),
            "tool_errors": len(errors),
            "lost_after_error": len(lost),
            "retried_after_error": retried_after_error,
            "duplicate_claims": duplicates,
            "literal_newline_quotes": literal_newlines,
            "claims": len(claims),
            "tokens": end["totals"]["tokens"]["total"] if end else 0,
            "wall_s": end["totals"]["wall_s"] if end else 0,
            "crash": crashes[0]["error"][:60] if crashes else "",
        }
        per_run.append(row)
        for k in ("model_calls", "tool_calls", "tool_errors", "lost_after_error", "retried_after_error", "duplicate_claims",
                  "literal_newline_quotes", "claims", "tokens"):
            totals[k] += row[k]
        totals["runs"] += 1
        totals["runs_with_errors"] += bool(errors)
        totals["runs_with_lost_claims"] += bool(lost)

    print(f"# Log analysis: {root} ({totals['runs']} runs)\n")
    print("| dataset | status | model calls | tool calls | tool errors | lost | retried | dup | \\n quotes | claims | tokens | wall s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in per_run:
        print(f"| {r['dataset']} | {r['status']}{' (' + r['crash'] + ')' if r['crash'] else ''} | {r['model_calls']} | {r['tool_calls']} | "
              f"{r['tool_errors']} | {r['lost_after_error']} | {r['retried_after_error']} | {r['duplicate_claims']} | "
              f"{r['literal_newline_quotes']} | {r['claims']} | {r['tokens']:,} | {r['wall_s']} |")
    print(f"\nTotals: {dict(totals)}")
    print(f"Tool-call error rate: {totals['tool_errors']}/{totals['tool_calls']} = {totals['tool_errors'] / max(1, totals['tool_calls']):.1%}")
    print(f"Failed claim calls never recovered: {totals['lost_after_error']} (in {totals['runs_with_lost_claims']} of {totals['runs']} runs)")
    print("\n## Tool errors by kind\n")
    for kind, n in error_kinds.most_common():
        examples = "; ".join(f"{d}: {q!r}" for d, q in error_examples[kind])
        print(f"- {n:3d}  {kind}  e.g. {examples}")
    print("\n## Prompt tokens by turn (mean over runs that reached the turn)\n")
    for turn in sorted(turn_tokens):
        vals = turn_tokens[turn]
        print(f"- turn {turn:2d}: {sum(vals) / len(vals):8,.0f} tokens  ({len(vals)} runs)")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "runs/phase1"))
