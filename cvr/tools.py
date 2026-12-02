"""The five tools the model can call, their schemas, and the code that runs them.

Tools are read-only: none can write anywhere or reach a URL the model chooses. The dataset is fixed
by the harness, so the model cannot point a tool at a different dataset.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from . import checks
from .card import CardView, quote_in_card
from .dataset import DatasetView, HubError
from .hub import endpoint_label, trace_for_log

_CLAIM_TYPE = {"type": "string", "enum": list(checks.CLAIM_TYPES)}

DECLARATIONS = [
    {
        "name": "record_plan",
        "description": "Record your plan for this audit in 3 to 6 short steps. Call this first.",
        "parameters": {
            "type": "object",
            "properties": {"steps": {"type": "array", "items": {"type": "string"}}},
            "required": ["steps"],
        },
    },
    {
        "name": "get_card",
        "description": "Return the dataset card: YAML metadata, then the card text. Emails are redacted.",
    },
    {
        "name": "get_structure",
        "description": (
            "Return what the data contains: configs, splits with row counts, columns with types and label "
            "names, file sizes, and whether the viewer and statistics are available. Without config you get an "
            "overview; with config you get that config in full."
        ),
        "parameters": {"type": "object", "properties": {"config": {"type": "string"}}},
    },
    {
        "name": "check_claim",
        "description": (
            "Measure one claim and return its verdict. Code does the measuring; you only say what the claim is. "
            "Copy quote verbatim from the card (use '...' to skip words)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "quote": {"type": "string", "description": "Verbatim text from the card that makes the claim."},
                "claim_type": _CLAIM_TYPE,
                "config": {"type": "string", "description": "Config name from get_structure, if the claim is about one config."},
                "split": {"type": "string", "description": "Split name, if the claim is about one split."},
                "column": {"type": "string", "description": "Column name, for label_set and label_counts if needed."},
                "number_text": {
                    "type": "string",
                    "description": "The number exactly as written in the quote, with qualifiers and units, e.g. 'exactly 1000', '~1.5M', '84.13 MB'.",
                },
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Names the card states: split names, column names, or label names.",
                },
                "class_name": {"type": "string", "description": "For label_counts about one class only."},
                "category": {"type": "string", "description": "For size_category, e.g. '10K<n<100K'."},
                "size_kind": {
                    "type": "string",
                    "enum": ["download", "generated", "total", "unknown"],
                    "description": (
                        "For file_size: 'download' (downloaded files), 'generated' (generated / in-memory dataset), "
                        "'total' (total disk used), or 'unknown' when the card does not say."
                    ),
                },
            },
            "required": ["quote", "claim_type"],
        },
    },
    {
        "name": "mark_uncheckable",
        "description": "Record an in-scope claim that cannot be measured, e.g. it describes how the original files were batched.",
        "parameters": {
            "type": "object",
            "properties": {
                "quote": {"type": "string"},
                "claim_type": _CLAIM_TYPE,
                "reason": {"type": "string", "enum": ["not_in_data", "not_measurable"]},
                "explanation": {"type": "string"},
            },
            "required": ["quote", "claim_type", "reason"],
        },
    },
]
TOOL_NAMES = [d["name"] for d in DECLARATIONS]


@dataclass
class RunState:
    view: DatasetView
    card: CardView | None = None
    card_reason: str | None = None
    card_loaded: bool = False
    plan: list[str] | None = None
    claims: list[dict] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class ToolOutcome:
    name: str
    args: dict
    ok: bool
    for_model: dict  # what the model receives
    for_log: dict  # what the log keeps (no full card text)
    http: list
    ms: int
    claim: dict | None = None
    plan: list[str] | None = None


def run_tool(name: str, args: dict, state: RunState) -> ToolOutcome:
    """Run one tool call. Never raises: errors become an error result the model can react to."""
    t0 = time.monotonic()
    trace: list = []
    claim = plan = None
    try:
        if name == "record_plan":
            plan = [str(s) for s in (args.get("steps") or [])][:10]
            result = {"recorded": True}
            log_result = result
        elif name == "get_card":
            result = _get_card(state, trace)
            log_result = _card_for_log(state, result)
        elif name == "get_structure":
            result = _get_structure(state, args.get("config"), trace)
            log_result = result
        elif name == "check_claim":
            claim = _check_claim(state, args, trace)
            result = {k: v for k, v in claim.items() if k != "quote"}
            log_result = result
        elif name == "mark_uncheckable":
            claim = _mark_uncheckable(state, args, trace)
            result = {"recorded": True, "verdict": "uncheckable", "reason": claim["reason"]}
            log_result = result
        else:
            raise checks.ToolError(f"unknown tool {name!r}; tools are {', '.join(TOOL_NAMES)}")
        ok = True
    except checks.ToolError as e:
        ok, result = False, {"error": str(e)}
        log_result = result
    except HubError as e:
        ok, result = False, {"error": f"Hugging Face request failed: {e}"}
        log_result = result
    http = trace_for_log(trace)
    return ToolOutcome(name, args, ok, result, log_result, http, int((time.monotonic() - t0) * 1000), claim, plan)


def _ensure_card(state: RunState, trace: list) -> None:
    with state.lock:
        if state.card_loaded:
            return
        state.card, state.card_reason = state.view.card(trace)
        state.card_loaded = True


def _get_card(state: RunState, trace: list) -> dict:
    _ensure_card(state, trace)
    if state.card is None:
        return {"card_available": False, "reason": state.card_reason}
    out = {"card_available": True, "text": state.card.text}
    if state.card.truncated:
        out["note"] = "The card was cut to fit; claims after the cut cannot be checked."
    return out


def _card_for_log(state: RunState, result: dict) -> dict:
    if not result.get("card_available"):
        return result
    c = state.card
    return {
        "card_available": True,
        "chars": c.chars,
        "sha256": c.sha256,
        "redactions": c.redactions,
        "truncated": c.truncated,
        "excerpt": c.text[:300],
    }


def _column_summary(spec: dict) -> str:
    if spec.get("class_names") is not None:
        names = spec["class_names"]
        shown = ", ".join(names[:12]) + (f", ... ({len(names)} total)" if len(names) > 12 else "")
        return f"ClassLabel[{len(names)}]: {shown}"
    return spec["type"]


def _get_structure(state: RunState, config: str | None, trace: list) -> dict:
    s = state.view.structure(trace)
    head = {k: s[k] for k in ("viewer", "statistics_available", "unavailable_reason", "size_partial", "total_rows", "bytes")}
    cfgs = s["configs"]
    if config:
        if config not in cfgs:
            raise checks.ToolError(f"unknown config {config!r}. Configs: {checks._list_names(cfgs)}")
        c = cfgs[config]
        return {
            **head,
            "config": config,
            "rows": c["rows"],
            "bytes": c["bytes"],
            "splits": c["splits"],
            "columns": {n: (spec if spec.get("class_names") is None else {**spec, "class_names": spec["class_names"][:200]}) for n, spec in c["columns"].items()},
        }
    shown = list(cfgs.items())[:10]
    out = {
        **head,
        "configs_total": len(cfgs),
        "configs": [
            {"name": n, "rows": c["rows"], "splits": c["splits"], "columns": {k: _column_summary(v) for k, v in c["columns"].items()}}
            for n, c in shown
        ],
    }
    if len(cfgs) > len(shown):
        out["more_configs"] = [n for n in list(cfgs)[len(shown):]][:200]
        out["note"] = "Only the first 10 configs are detailed; pass config for another one."
    return out


def _require_quote(state: RunState, quote: str | None, trace: list) -> str:
    if not quote or not quote.strip():
        raise checks.ToolError("quote is required")
    _ensure_card(state, trace)
    if state.card is None:
        raise checks.ToolError(f"there is no card to quote ({state.card_reason})")
    if not quote_in_card(quote, state.card.text):
        raise checks.ToolError("quote not found in the card. Copy it verbatim; use '...' to skip words")
    return quote


def _check_claim(state: RunState, args: dict, trace: list) -> dict:
    _require_quote(state, args.get("quote"), trace)
    outcome = checks.check(state.view, args, trace)
    endpoints = sorted({endpoint_label(h["url"]) for h in trace})
    passed = {k: v for k, v in args.items() if k not in ("quote", "claim_type") and v not in (None, "", [])}
    return {"quote": args["quote"], "claim_type": args["claim_type"], "args": passed, **outcome, "measured_from": endpoints}


def _mark_uncheckable(state: RunState, args: dict, trace: list) -> dict:
    _require_quote(state, args.get("quote"), trace)
    if args.get("claim_type") not in checks.CLAIM_TYPES:
        raise checks.ToolError(f"claim_type must be one of {', '.join(checks.CLAIM_TYPES)}")
    reason = args.get("reason") if args.get("reason") in ("not_in_data", "not_measurable") else "not_measurable"
    return {
        "quote": args["quote"],
        "claim_type": args["claim_type"],
        "args": {"explanation": args.get("explanation", "")},
        "verdict": "uncheckable",
        "reason": reason,
        "readings": [],
        "marked_by": "model",
    }
