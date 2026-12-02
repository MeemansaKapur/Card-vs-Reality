"""Labelling helper: shows a person the card and the measured facts side by side.

It deliberately does not extract claims or suggest verdicts. The hand labels are the independent
reference the agent is scored against, so the judgement has to stay with the labeller.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .dataset import DatasetView
from .evaluate import label_path
from .hub import HubClient

SHEETS_DIR = Path("eval/label_sheets")
MAX_CONFIGS_WITH_COUNTS = 3

RULES = """Rules to apply (SPEC.md):
  R1 plain number = exact match       R2 "60k"/"1.5M" round to stated precision; "about"/"~" = +/-10%
  R3 size_categories: total rows AND largest config; both in range = supported, one = ambiguous; boundary counts for both
  R4 file sizes: MB or MiB, +/-5%; "downloaded" = original files, "generated" = memory
  R5 viewer off / no data / gated = uncheckable, never contradicted
  R6 partial measurement: exact claims uncheckable
  Skip: task tags, languages, licenses, provenance, numbers about other datasets, the dataset_info block."""


def _fmt_bytes(n) -> str:
    return "n/a" if n is None else f"{n:,} B = {n / 1e6:.2f} MB = {n / 2**20:.2f} MiB"


def build_sheet(dataset_id: str, hub: HubClient | None = None) -> tuple[str, str | None]:
    """Return (sheet text, pinned sha)."""
    hub = hub or HubClient()
    view = DatasetView(hub, dataset_id)
    pin = view.pin([])
    out = [f"# Label sheet: {dataset_id}", ""]
    if not pin.found:
        return "\n".join(out + [f"Dataset not found (HTTP {pin.status})."]), None
    out += [f"commit: {pin.sha}   gated: {pin.gated}   last modified: {pin.last_modified}", ""]

    card, reason = view.card([])
    s = view.structure([])

    out += ["## Measured facts", ""]
    out.append(f"viewer: {s['viewer']}   statistics: {s['statistics_available']}   "
               f"unavailable_reason: {s['unavailable_reason']}   size_partial: {s['size_partial']}")
    if s.get("viewer_error"):
        out.append(f"viewer error: {s['viewer_error']}")
    out.append(f"total rows (all configs): {s['total_rows']}")
    for kind, n in (s.get("bytes") or {}).items():
        out.append(f"dataset bytes, {kind}: {_fmt_bytes(n)}")
    cfgs = s["configs"]
    if cfgs:
        largest = max(cfgs, key=lambda c: cfgs[c]["rows"] or 0)
        out.append(f"configs: {len(cfgs)}   largest: {largest} ({cfgs[largest]['rows']} rows)")
    out.append("")

    with_counts = list(cfgs)[:MAX_CONFIGS_WITH_COUNTS] if s["statistics_available"] else []
    for name, c in list(cfgs.items())[:40]:
        out.append(f"### config {name}: {c['rows']} rows")
        out.append("splits: " + ", ".join(f"{sp}={n}" for sp, n in c["splits"].items()))
        if c.get("bytes"):
            out.append(f"bytes original: {_fmt_bytes(c['bytes'].get('original_files'))}; memory: {_fmt_bytes(c['bytes'].get('memory'))}")
        for col, spec in c["columns"].items():
            names = spec.get("class_names")
            out.append(f"  column {col}: {spec['type']}" + (f" ({len(names)} classes: {', '.join(names[:30])})" if names else ""))
        if name in with_counts:
            out += _class_counts(view, name, c)
        out.append("")
    if len(cfgs) > 40:
        out.append(f"... {len(cfgs) - 40} more configs not shown")

    out += ["## Card (exactly as the agent sees it)", ""]
    if card is None:
        out.append(f"(no card: {reason})")
    else:
        if card.truncated:
            out.append("(the card is longer than the agent's limit; it was cut)")
        out += [f"{i:4d}  {line}" for i, line in enumerate(card.text.splitlines(), 1)]
    out += ["", RULES]
    return "\n".join(out) + "\n", pin.sha


def _class_counts(view: DatasetView, cfg: str, c: dict) -> list[str]:
    label_cols = [n for n, spec in c["columns"].items() if spec.get("class_names")]
    if not label_cols:
        return []
    splits = list(c["splits"])
    with ThreadPoolExecutor(max_workers=4) as ex:
        stats = dict(zip(splits, ex.map(lambda sp: view.statistics(cfg, sp, [])[0], splits)))
    lines = []
    for col in label_cols:
        for sp in splits:
            st = stats.get(sp)
            freq = None
            for entry in (st or {}).get("statistics", []):
                if entry.get("column_name") == col:
                    freq = (entry.get("column_statistics") or {}).get("frequencies")
            shown = ", ".join(f"{k}={v}" for k, v in list((freq or {}).items())[:30]) if freq else "n/a"
            lines.append(f"  per-class counts {col} [{sp}]: {shown}")
    return lines


SKELETON = """# Hand labels for {dataset}. Fill in by reading the sheet: {sheet}
# One entry per measurable claim in the card. Do not run the agent on this dataset first.
# expected: supported | contradicted | ambiguous | uncheckable (add reason: for uncheckable)
# type: row_count | split_names | columns | label_set | label_counts | size_category | file_size
dataset: {dataset}
sha: {sha12}
labelled_by: TODO-your-name
claims: []
# Example entry:
#  - id: c1
#    quote: "verbatim text from the card"
#    type: row_count
#    expected: supported
#    measured: "what the sheet shows, e.g. train 50000"
"""


def prepare(dataset_id: str, hub: HubClient | None = None) -> tuple[Path, Path | None]:
    """Write the sheet, and an empty label file if none exists. Returns (sheet path, label path or None)."""
    text, sha = build_sheet(dataset_id, hub)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    sheet = SHEETS_DIR / f"{dataset_id.replace('/', '__')}.md"
    sheet.write_text(text, encoding="utf-8")
    lp = label_path(dataset_id)
    if lp.exists():
        return sheet, None
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.write_text(SKELETON.format(dataset=dataset_id, sheet=sheet, sha12=(sha or "")[:12]), encoding="utf-8")
    return sheet, lp
