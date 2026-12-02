"""Deterministic claim checks (SPEC.md rules R1-R6 and R8).

The model decides which claim to check and which config, split or column it refers to.
This module fetches the measurement and decides the verdict; the model never supplies a number.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

from . import numbers as N
from .card import contains_text
from .dataset import DatasetView

CLAIM_TYPES = ("row_count", "split_names", "columns", "label_set", "label_counts", "size_category", "file_size")
MAX_READINGS_SHOWN = 6


class ToolError(Exception):
    """The model's arguments cannot be checked as given. The message is sent back so it can fix them."""


def check(view: DatasetView, args: dict, trace: list) -> dict:
    ctype = args.get("claim_type")
    if ctype not in CLAIM_TYPES:
        raise ToolError(f"claim_type must be one of {', '.join(CLAIM_TYPES)}")
    struct = view.structure(trace)
    if struct["unavailable_reason"]:
        return {"verdict": "uncheckable", "reason": struct["unavailable_reason"], "readings": []}
    return _CHECKS[ctype](view, struct, args, trace)


# Combining readings (R3/R4 style): one verdict per reasonable reading of the claim.
def combine(readings: list[dict]) -> str:
    """One verdict from several readings of a claim.

    "contradicted" needs every reading to be measured and to fail: a reading we could not measure might
    still hold, so contradicted + unmeasured gives "uncheckable" (a false contradiction is the costliest error)."""
    verdicts = {r["verdict"] for r in readings if r["verdict"] != "uncheckable"}
    unmeasured = any(r["verdict"] == "uncheckable" for r in readings)
    if not verdicts:
        return "uncheckable"
    if verdicts == {"supported"}:
        return "supported"
    if verdicts == {"contradicted"}:
        return "uncheckable" if unmeasured else "contradicted"
    return "ambiguous"


def _reading(label: str, measured, verdict: str, reason: str | None = None, **extra) -> dict:
    r = {"reading": label, "measured": measured, "verdict": verdict}
    if reason:
        r["reason"] = reason
    r.update(extra)
    return r


def _result(readings: list[dict], **extra) -> dict:
    verdict = combine(readings)
    out = {"verdict": verdict}
    if verdict == "uncheckable":
        out["reason"] = next((r.get("reason") for r in readings if r.get("reason")), "not_measurable")
    out.update(extra)
    out["readings"] = readings[:MAX_READINGS_SHOWN]
    if len(readings) > MAX_READINGS_SHOWN:
        out["readings_not_shown"] = len(readings) - MAX_READINGS_SHOWN
    return out


# Argument helpers
def _list_names(items, limit: int = 25) -> str:
    items = list(items)
    more = f" (+{len(items) - limit} more)" if len(items) > limit else ""
    return ", ".join(map(str, items[:limit])) + more


def _configs(struct: dict, config: str | None) -> list[str]:
    cfgs = struct["configs"]
    if config is None:
        return list(cfgs)
    if config not in cfgs:
        raise ToolError(f"unknown config {config!r}. Configs: {_list_names(cfgs)}")
    return [config]


def _one_config(struct: dict, config: str | None) -> str:
    cfgs = _configs(struct, config)
    if len(cfgs) != 1:
        raise ToolError(f"this dataset has {len(cfgs)} configs; pass config. Configs: {_list_names(cfgs)}")
    return cfgs[0]


def _clean(name: str) -> str:
    return name.strip().strip("`'\" ")


def _names_arg(args: dict) -> list[str]:
    names = [_clean(n) for n in (args.get("names") or []) if _clean(n)]
    if not names:
        raise ToolError("names is required for this claim type: list the names the card states")
    return names


def _count_claim(args: dict) -> N.CountClaim:
    text = args.get("number_text")
    if not text:
        raise ToolError("number_text is required: pass the number exactly as written, with words like 'about' or 'exactly'")
    if not contains_text(args["quote"], text):
        raise ToolError(f"number_text {text!r} does not occur in the quote; copy it from the quote")
    try:
        return N.parse_count(text)
    except ValueError as e:
        raise ToolError(str(e)) from None


def _judge_count(claim: N.CountClaim, n, partial: bool) -> tuple[str, str | None]:
    if n is None:
        return "uncheckable", "not_reported"
    if not partial:
        return ("supported" if claim.satisfied_by(n) else "contradicted"), None
    # R6: a partial measurement is a lower bound on the true value.
    if n > claim.high:
        return "contradicted", None
    if claim.kind == "lower" and n >= claim.low:
        return "supported", None
    return "uncheckable", "partial_measurement"


# Phase 2 feature: a second look before reporting "contradicted".
# Phase 1 logs: 5 of the 6 false contradictions were the right number checked against the wrong scope
# (CIFAR 60000 vs the train split; 5,331 positives vs all rows; 20_000 vs one split; 42 vs every class;
# "Tweet" vs column tweet). Before saying "contradicted", code looks for that exact number elsewhere.
SECOND_LOOK_MAX_CONFIGS_WITH_STATS = 3


def _count_candidates(view: DatasetView, s: dict, trace: list) -> list[tuple[str, int]]:
    """Every count the dataset reports: totals, configs, splits, and per-class counts (first few configs)."""
    cands: list[tuple[str, int]] = [("total rows across all configs", s["total_rows"])]
    for c, d in list(s["configs"].items())[:60]:
        cands.append((f"rows in config {c}", d["rows"]))
        cands += [(f"rows in {c}/{sp}", n) for sp, n in d["splits"].items()]
    if not s["statistics_available"]:
        return cands
    for c, d in list(s["configs"].items())[:SECOND_LOOK_MAX_CONFIGS_WITH_STATS]:
        label_cols = [n for n, spec in d["columns"].items() if spec.get("class_names")]
        totals: dict[tuple[str, str], int] = {}
        for sp in d["splits"]:
            stats, _ = view.statistics(c, sp, trace)
            for col in label_cols:
                freq = (_column_stats(stats, col) or {}).get("frequencies") if stats else None
                for cls, n in (freq or {}).items():
                    cands.append((f"class {cls} of {col} in {c}/{sp}", int(n)))
                    totals[(col, cls)] = totals.get((col, cls), 0) + int(n)
        cands += [(f"class {cls} of {col} in {c}, all splits", n) for (col, cls), n in totals.items()]
    return cands


def _second_look_count(view, s, claim: N.CountClaim, result: dict, trace: list) -> dict:
    """Exact count claims only: approximate ones would match too much by chance."""
    if result["verdict"] != "contradicted" or claim.kind != "exact":
        return result
    checked = {r["reading"] for r in result.get("readings", [])}
    matches = []
    for label, n in _count_candidates(view, s, trace):
        if n is not None and label not in checked and claim.satisfied_by(n) and label not in matches:
            matches.append(label)
    if matches:
        result = {**result, "verdict": "ambiguous", "second_look": {
            "matches": matches[:5],
            "note": "the scope checked contradicts the claim, but the same number appears elsewhere in the data; "
                    "the claim may refer to that",
        }}
    return result


def _loose(name: str) -> str:
    return re.sub(r"[\s_\-]", "", name).lower()


# Checks
def _row_count(view, s, a, trace):
    claim = _count_claim(a)
    cfg, split = a.get("config"), a.get("split")
    if split:
        cfgs = _configs(s, cfg)
        found = [c for c in cfgs if split in s["configs"][c]["splits"]]
        if not found:
            listing = "; ".join(f"{c}: {_list_names(s['configs'][c]['splits'])}" for c in cfgs[:10])
            raise ToolError(f"unknown split {split!r}. Splits by config: {listing}")
        targets = [(f"rows in {c}/{split}", s["configs"][c]["splits"][split]) for c in found]
    elif cfg:
        _configs(s, cfg)
        targets = [(f"rows in config {cfg}", s["configs"][cfg]["rows"])]
    else:
        # A row count with no config or split is about the whole dataset (SPEC: row count = total).
        targets = [("total rows across all configs", s["total_rows"])]
    readings = []
    for label, n in targets:
        verdict, reason = _judge_count(claim, n, s["size_partial"])
        readings.append(_reading(label, n, verdict, reason))
    return _second_look_count(view, s, claim, _result(readings, expected=claim.describe()), trace)


def _split_names(view, s, a, trace):
    names = _names_arg(a)
    cfgs = _configs(s, a.get("config"))
    actual = sorted({sp for c in cfgs for sp in s["configs"][c]["splits"]})
    missing = [n for n in names if n.lower() not in {x.lower() for x in actual}]
    extra = {"missing": missing} if missing else {}
    return _result([_reading("split names", actual, "contradicted" if missing else "supported", **extra)])


def _columns(view, s, a, trace):
    names = _names_arg(a)
    readings = []
    for c in _configs(s, a.get("config")):
        cols = s["configs"][c]["columns"]
        if not cols:
            readings.append(_reading(f"columns of {c}", None, "uncheckable", "no_schema"))
            continue
        missing = [n for n in names if n not in cols]
        extra = {"missing": missing} if missing else {}
        readings.append(_reading(f"columns of {c}", sorted(cols), "contradicted" if missing else "supported", **extra))
    result = _result(readings)
    if result["verdict"] == "contradicted":
        # Second look (Phase 2 feature): names that differ only in case, spaces, "_" or "-".
        all_cols = {col for c in _configs(s, a.get("config")) for col in s["configs"][c]["columns"]}
        missing = {m for r in readings for m in r.get("missing", [])}
        near = {m: [col for col in all_cols if _loose(col) == _loose(m)] for m in missing}
        if missing and all(near[m] for m in missing):
            result = {**result, "verdict": "ambiguous", "second_look": {
                "matches": [f"{m} ~ {', '.join(near[m])}" for m in sorted(missing)],
                "note": "the names differ from real columns only in case or separators",
            }}
    return result


def _label_column(s: dict, cfg: str, column: str | None) -> tuple[str, list[str] | None]:
    """Return (column, class_names or None when the column is not a ClassLabel)."""
    cols = s["configs"][cfg]["columns"]
    if column:
        if cols and column not in cols:
            raise ToolError(f"unknown column {column!r} in {cfg}. Columns: {_list_names(cols)}")
        return column, (cols.get(column) or {}).get("class_names")
    label_cols = [n for n, spec in cols.items() if spec.get("class_names")]
    if len(label_cols) == 1:
        return label_cols[0], cols[label_cols[0]]["class_names"]
    if label_cols:
        raise ToolError(f"several label columns in {cfg}: {label_cols}; pass column")
    raise ToolError(f"no ClassLabel column in {cfg}; pass the label column in column. Columns: {_list_names(cols)}")


def _column_stats(stats: dict, column: str) -> dict | None:
    for c in stats.get("statistics", []):
        if c.get("column_name") == column:
            return c.get("column_statistics") or {}
    return None


def _label_set(view, s, a, trace):
    names = [_clean(n) for n in (a.get("names") or []) if _clean(n)]
    count_claim = _count_claim(a) if a.get("number_text") else None
    if not names and not count_claim:
        raise ToolError("label_set needs names, number_text or both")
    cfg = _one_config(s, a.get("config"))
    column, classes = _label_column(s, cfg, a.get("column"))
    if classes is None:  # a plain string label: take the label set from the statistics of the first split
        splits = list(s["configs"][cfg]["splits"])
        stats, reason = view.statistics(cfg, splits[0], trace) if splits else (None, "no_statistics")
        col = _column_stats(stats, column) if stats else None
        if not col or col.get("frequencies") is None:
            return _result([_reading(f"labels of {column} in {cfg}", None, "uncheckable", reason or "no_statistics")])
        classes = sorted(col["frequencies"])
    problems = []
    if names:
        missing = sorted({n.lower() for n in names} - {c.lower() for c in classes})
        if missing:
            problems.append(f"not label names in the data: {missing}")
    if count_claim and not count_claim.satisfied_by(len(classes)):
        problems.append(f"the data has {len(classes)} classes")
    measured = {"count": len(classes), "names": classes[:50]}
    extra = {"problems": problems} if problems else {}
    return _result([_reading(f"labels of {column} in {cfg}", measured, "contradicted" if problems else "supported", **extra)])


def _label_counts(view, s, a, trace):
    claim = _count_claim(a)
    if not s["statistics_available"]:
        return _result([_reading("per-class counts", None, "uncheckable", "no_statistics")])
    cfg = _one_config(s, a.get("config"))
    column, _ = _label_column(s, cfg, a.get("column"))
    all_splits = list(s["configs"][cfg]["splits"])
    splits = [a["split"]] if a.get("split") else all_splits
    for sp in splits:
        if sp not in all_splits:
            raise ToolError(f"unknown split {sp!r} in {cfg}. Splits: {_list_names(all_splits)}")

    # Independent requests: fetch the statistics of every split in parallel, merge traces in split order.
    traces = {sp: [] for sp in splits}
    with ThreadPoolExecutor(max_workers=min(4, len(splits))) as ex:
        fetched = dict(zip(splits, ex.map(lambda sp: view.statistics(cfg, sp, traces[sp]), splits)))
    for sp in splits:
        trace.extend(traces[sp])

    counts: dict[str, int] = {}
    for sp in splits:
        stats, reason = fetched[sp]
        if stats is None:
            return _result([_reading(f"per-class counts in {cfg}/{sp}", None, "uncheckable", reason)])
        if stats.get("partial"):
            return _result([_reading(f"per-class counts in {cfg}/{sp}", None, "uncheckable", "partial_measurement")])
        col = _column_stats(stats, column)
        if not col or col.get("frequencies") is None:
            return _result([_reading(f"per-class counts in {cfg}/{sp}", None, "uncheckable", "no_statistics")])
        for k, v in col["frequencies"].items():
            counts[str(k)] = counts.get(str(k), 0) + int(v)

    scope = f"split {splits[0]}" if len(splits) == 1 else f"summed over splits {', '.join(splits)}"
    label = f"per-class counts of {column} in {cfg}, {scope}"
    wanted = a.get("class_name")
    if wanted:
        match = next((k for k in counts if k.lower() == _clean(wanted).lower()), None)
        if match is None:
            result = _result([_reading(label, counts, "contradicted", problems=[f"no class named {wanted!r}"])], expected=claim.describe())
            return _second_look_count(view, s, claim, result, trace)
        checked = {match: counts[match]}
    else:
        checked = counts
    failing = {k: v for k, v in checked.items() if not claim.satisfied_by(v)}
    shown = dict(list(counts.items())[:30])
    extra = {"failing_classes": dict(list(failing.items())[:10])} if failing else {}
    result = _result([_reading(label, shown, "contradicted" if failing else "supported", **extra)], expected=claim.describe())
    return _second_look_count(view, s, claim, result, trace)


SIZE_CATEGORY_IN_TEXT = re.compile(r"(?:\d+(?:\.\d+)?[KMBT]?\s*<\s*n\s*<\s*\d+(?:\.\d+)?[KMBT]?|n\s*[<>]\s*\d+(?:\.\d+)?[KMBT]?)", re.I)


def _size_category(view, s, a, trace):
    category = a.get("category") or a.get("number_text")
    if not category:
        # Phase 1 logs: 7 calls gave the category only inside the quote. Take it from there if it is unique.
        found = SIZE_CATEGORY_IN_TEXT.findall(a["quote"])
        if len(found) == 1:
            category = found[0]
    if not category:
        raise ToolError("category is required: pass the size category exactly as written, e.g. 10K<n<100K")
    if not contains_text(a["quote"], category):
        raise ToolError(f"category {category!r} does not occur in the quote")
    try:
        bounds = N.parse_size_category(category)
    except ValueError as e:
        raise ToolError(str(e)) from None
    if bounds is None:
        raise ToolError("'unknown' states no size; it is not a claim to check")
    targets = [("total rows across all configs", s["total_rows"])]
    if len(s["configs"]) > 1:
        targets.append(("rows in the largest config", max((v["rows"] or 0) for v in s["configs"].values())))
    lo, hi = bounds
    readings = []
    for label, n in targets:
        if n is None:
            readings.append(_reading(label, n, "uncheckable", "not_reported"))
        elif s["size_partial"]:
            if n > hi:
                readings.append(_reading(label, n, "contradicted"))
            elif hi == float("inf") and n >= lo:
                readings.append(_reading(label, n, "supported"))
            else:
                readings.append(_reading(label, n, "uncheckable", "partial_measurement"))
        else:
            readings.append(_reading(label, n, "supported" if N.in_size_category(n, bounds) else "contradicted"))
    return _result(readings, expected=f"{lo:,.0f} <= n <= {hi:,.0f}")


def _file_size(view, s, a, trace):
    text = a.get("number_text")
    if not text:
        raise ToolError("number_text is required: pass the size exactly as written, e.g. 84.13 MB")
    if not contains_text(a["quote"], text):
        raise ToolError(f"number_text {text!r} does not occur in the quote")
    try:
        candidates = N.parse_file_size(text)
    except ValueError as e:
        raise ToolError(str(e)) from None
    kind = a.get("size_kind") or "unknown"
    cfg = a.get("config")
    sizes = s["configs"][_configs(s, cfg)[0]]["bytes"] if cfg else s["bytes"]
    where = f"config {cfg}" if cfg else "dataset"
    original, memory = sizes.get("original_files"), sizes.get("memory")
    options = {
        "download": (f"bytes of the original data files ({where})", original),
        "generated": (f"bytes in memory, i.e. the generated dataset ({where})", memory),
        "total": (f"original files + memory, i.e. total disk used ({where})", original + memory if original is not None and memory is not None else None),
    }
    # Unstated kind: download or generated. "total" is only used when the card says total.
    targets = [options[kind]] if kind in options else [options["download"], options["generated"]]
    readings = []
    for label, n in targets:
        if n is None:
            readings.append(_reading(label, None, "uncheckable", "not_reported"))
            continue
        measured = f"{n:,} bytes = {n / 1e6:.2f} MB = {n / 2**20:.2f} MiB"
        if N.file_size_matches(candidates, n):
            readings.append(_reading(label, measured, "supported"))
        elif s["size_partial"] and n < max(candidates) * (1 - N.FILE_SIZE_TOLERANCE):
            # R6: a partial measurement is a lower bound; a value still below the claim proves nothing.
            readings.append(_reading(label, measured, "uncheckable", "partial_measurement"))
        else:
            readings.append(_reading(label, measured, "contradicted"))
    return _result(readings, expected=f"{text} within 5% (MB or MiB)")


_CHECKS = {
    "row_count": _row_count,
    "split_names": _split_names,
    "columns": _columns,
    "label_set": _label_set,
    "label_counts": _label_counts,
    "size_category": _size_category,
    "file_size": _file_size,
}
