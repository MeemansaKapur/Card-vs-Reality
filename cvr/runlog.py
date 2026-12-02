"""Run logs: one JSONL file of events per run, plus a readable timeline for people.

Each run gets runs/<run_id>/ with:
  events.jsonl  every event in order: input, plan, model calls, tool calls (+ HTTP), verdicts, totals
  report.json   the final output (claims and verdicts) and the run totals
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


def new_run_id(dataset_id: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{dataset_id.replace('/', '__')}_{secrets.token_hex(2)}"


class RunLogger:
    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "events.jsonl"
        self._fh = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self._seq = 0
        self._t0 = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self._t0

    def event(self, type_: str, **fields) -> None:
        with self._lock:
            self._seq += 1
            record = {"seq": self._seq, "t": round(self.elapsed(), 3), "type": type_, **fields}
            self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()

    def write_report(self, report: dict) -> Path:
        path = self.dir / "report.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return path

    def close(self) -> None:
        self._fh.close()


def load_events(run_dir: Path) -> list[dict]:
    with (run_dir / "events.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _short(value, limit: int = 160) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _http_note(http: list) -> str:
    if not http:
        return ""
    hits = sum(1 for h in http if h.get("cache") in ("hit", "joined"))
    errors = [h for h in http if not (200 <= h.get("status", 0) < 300)]
    note = f"[{len(http)} http, {hits} cached"
    if errors:
        note += ", " + ", ".join(f"HTTP {h['status']} {h['endpoint']}" for h in errors[:3])
    return note + "]"


def render(run_dir: Path) -> str:
    """A timeline a stranger can follow, built only from events.jsonl."""
    lines: list[str] = []
    for e in load_events(run_dir):
        t = f"{e['t']:7.2f}s"
        kind = e["type"]
        if kind == "run_start":
            lines.append(f"RUN     {e['run_id']}")
            lines.append(f"        model={e['model']}  max_turns={e['limits']['max_turns']}  code={e['code_version']}")
            lines.append(f"INPUT   dataset={e['dataset']}")
        elif kind == "pin":
            lines.append(f"{t}  PIN     commit={e.get('sha')}  gated={e.get('gated')}  {_http_note(e.get('http', []))}")
        elif kind == "plan":
            lines.append(f"{t}  PLAN")
            lines.extend(f"            {i}. {step}" for i, step in enumerate(e["steps"], 1))
        elif kind == "model_call":
            u = e.get("usage") or {}
            calls = ", ".join(c["name"] for c in e.get("function_calls", [])) or "-"
            waits = f"  waited {e['rate_limit_wait_ms']}ms for rate limit" if e.get("rate_limit_wait_ms") else ""
            retries = f"  retries={len(e['retries'])}" if e.get("retries") else ""
            lines.append(
                f"{t}  MODEL   turn {e['turn']}  finish={e.get('finish_reason')}  "
                f"tokens in={u.get('prompt')} out={u.get('output')} thinking={u.get('thoughts')}  "
                f"{e.get('latency_ms')}ms{waits}{retries}"
            )
            lines.append(f"            calls: {calls}")
            if e.get("text"):
                lines.append(f"            says:  {_short(e['text'], 200)}")
        elif kind == "tool_call":
            status = "ok" if e["ok"] else "ERROR"
            lines.append(f"{t}  TOOL    {e['name']}({_short(e['args'], 120)}) -> {status} {e['ms']}ms {_http_note(e.get('http', []))}")
            lines.append(f"            result: {_short(e['result'], 220)}")
        elif kind == "claim":
            c = e["claim"]
            reason = f" ({c['reason']})" if c.get("reason") else ""
            lines.append(f"{t}  VERDICT {c['id']} {c['verdict'].upper()}{reason}  [{c['claim_type']}]  \"{_short(c['quote'], 90)}\"")
            for r in c.get("readings", [])[:3]:
                lines.append(f"            {r['reading']}: {_short(r['measured'], 110)} -> {r['verdict']}")
            if c.get("second_look"):
                lines.append(f"            second look: same value found in {_short(', '.join(c['second_look']['matches']), 120)}")
        elif kind == "reminder":
            lines.append(f"{t}  REMIND  {len(e['unresolved'])} failed claim checks sent back to the model before it may finish")
        elif kind == "unresolved":
            lines.append(f"{t}  UNRESOLVED {len(e['claims'])} claim checks still failed at the end (listed in report.json):")
            lines.extend(f"            [{c.get('claim_type')}] \"{_short(c['quote'], 80)}\" -> {_short(c['error'], 90)}" for c in e["claims"][:10])
        elif kind == "model_error":
            lines.append(f"{t}  ERROR   {e.get('error')}")
        elif kind == "run_end":
            tot = e["totals"]
            tok = tot["tokens"]
            lines.append(f"{t}  OUTPUT  status={e['status']}  claims={e['summary']}")
            if e.get("final_text"):
                lines.append(f"            summary: {_short(e['final_text'], 220)}")
            lines.append(
                f"COST    {tot['wall_s']}s wall, {tot['model_calls']} model calls, {tot['tool_calls']} tool calls, "
                f"{tot['http_requests']} http ({tot['http_cached']} cached); tokens in={tok['prompt']} out={tok['output']} "
                f"thinking={tok['thoughts']} total={tok['total']}; model={', '.join(tot['model_versions']) or '-'}"
            )
            if e.get("stale"):
                lines.append("WARNING the dataset commit changed during the run; verdicts may mix two versions")
    return "\n".join(lines)
