"""Score agent runs against hand labels in eval/labels/.

Metrics (SPEC.md, Evaluation):
- claim recall: labelled claims the agent found;
- verdict accuracy: of the found claims, how many got the labelled verdict;
- false contradicted: the agent said "contradicted" where the label says otherwise (the costliest error);
- extra claims: agent claims with no label match (may be real claims the labeller missed; review them).
"""

from __future__ import annotations

import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .card import normalize, quote_span

LABELS_DIR = Path("eval/labels")
DATASETS_CSV = Path("eval/datasets.csv")
RESULTS_DIR = Path("eval/results")
MATCH_THRESHOLD = 0.5


def label_path(dataset_id: str) -> Path:
    return LABELS_DIR / f"{dataset_id.replace('/', '__')}.yaml"


def load_labels(dataset_id: str, include_unsigned: bool = False) -> dict | None:
    """Labels count only once a person has signed them (labelled_by is not TODO...)."""
    p = label_path(dataset_id)
    if not p.exists():
        return None
    labels = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not include_unsigned and str(labels.get("labelled_by", "")).upper().startswith("TODO"):
        return None
    return labels


def datasets_in_set(which: str) -> list[str]:
    with DATASETS_CSV.open(encoding="utf-8") as fh:
        return [r["dataset_id"] for r in csv.DictReader(fh) if which in ("all", r["set"])]


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9<>]+", normalize(text)))


def quote_similarity(a: str, b: str, card_text: str | None = None) -> float:
    """How strongly two quotes refer to the same card text.

    With the card: the overlap of the two quotes' positions in the card, as a share of the shorter span.
    This handles a quote that is part of a longer one, and quotes with "..." in them.
    Without the card (fallback): 1.0 when one contains the other, otherwise word overlap (Jaccard)."""
    if card_text is not None:
        sa, sb = quote_span(a, card_text), quote_span(b, card_text)
        if sa and sb:
            overlap = min(sa[1], sb[1]) - max(sa[0], sb[0])
            shorter = min(sa[1] - sa[0], sb[1] - sb[0])
            return max(0.0, overlap) / shorter if shorter > 0 else 0.0
    na, nb = normalize(a).replace("...", " "), normalize(b).replace("...", " ")
    if na and nb and (na in nb or nb in na):
        return 1.0
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def match_claims(labelled: list[dict], found: list[dict], card_text: str | None = None) -> list[tuple[dict, dict | None, float]]:
    """One-to-one greedy matching by quote similarity; the same claim type wins ties.
    Returns (label, agent_claim or None, similarity)."""
    pairs = sorted(
        (
            (sim + (0.25 if l.get("type") == f.get("claim_type") else 0.0), sim, li, fi)
            for li, l in enumerate(labelled)
            for fi, f in enumerate(found)
            for sim in [quote_similarity(l["quote"], f["quote"], card_text)]
        ),
        reverse=True,
    )
    used_l, used_f, matched = set(), set(), {}
    for _, score, li, fi in pairs:
        if score < MATCH_THRESHOLD or li in used_l or fi in used_f:
            continue
        used_l.add(li)
        used_f.add(fi)
        matched[li] = (fi, score)
    return [(l, found[matched[i][0]] if i in matched else None, matched[i][1] if i in matched else 0.0) for i, l in enumerate(labelled)]


def card_text_for(report: dict, hub=None) -> str | None:
    """The card exactly as the model saw it, rebuilt from the pinned commit (logs keep only its hash)."""
    from .config import CARD_CHAR_LIMIT
    from .card import build_card_view
    from .hub import HubClient, readme_url

    if not report.get("commit"):
        return None
    r = (hub or HubClient()).get(readme_url(report["dataset"], report["commit"]))
    if not r.ok:
        return None
    view = build_card_view(r.body, CARD_CHAR_LIMIT)
    expected = (report.get("card") or {}).get("sha256")
    return view.text if expected in (None, view.sha256) else None


def score_run(labels: dict, report: dict, card_text: str | None = None) -> dict:
    labelled = labels.get("claims") or []
    # Unresolved checks were found but got no verdict: they count as found, with the verdict "unresolved".
    found = (report.get("claims") or []) + [
        {"id": f"u{i}", "quote": u["quote"], "claim_type": u.get("claim_type"), "verdict": "unresolved"}
        for i, u in enumerate(report.get("unresolved") or [], 1)
    ]
    rows = match_claims(labelled, found, card_text)
    matched_ids = {id(c) for _, c, _ in rows if c is not None}
    details, correct, false_contra = [], 0, 0
    for label, claim, score in rows:
        got = claim["verdict"] if claim else None
        ok = got == label["expected"]
        correct += ok
        if got == "contradicted" and label["expected"] != "contradicted":
            false_contra += 1
        details.append({"label_id": label.get("id"), "quote": label["quote"], "expected": label["expected"], "got": got,
                        "agent_claim_id": claim.get("id") if claim else None, "match_score": round(score, 2), "correct": ok})
    found_count = sum(1 for _, c, _ in rows if c is not None)
    extras = [{"id": c.get("id"), "quote": c["quote"], "verdict": c["verdict"]} for c in found if id(c) not in matched_ids]
    return {
        "dataset": report["dataset"],
        "run_id": report["run_id"],
        "status": report["status"],
        "labelled": len(labelled),
        "found": found_count,
        "verdict_correct": sum(1 for d in details if d["correct"] and d["got"] is not None),
        "false_contradicted": false_contra,
        "extra_claims": extras,
        "details": details,
        "wall_s": report["totals"]["wall_s"],
        "tokens_total": report["totals"]["tokens"]["total"],
        "model_calls": report["totals"]["model_calls"],
    }


def latest_report(dataset_id: str, runs_dir: Path) -> dict | None:
    prefix = f"_{dataset_id.replace('/', '__')}_"
    candidates = sorted(p for p in runs_dir.glob("*/report.json") if prefix in p.parent.name)
    return json.loads(candidates[-1].read_text(encoding="utf-8")) if candidates else None


def evaluate(which: str, run_fn, runs_dir: Path, workers: int = 2, reuse: bool = False, only: list[str] | None = None) -> Path:
    ids = only or datasets_in_set(which)
    labelled = [d for d in ids if load_labels(d) is not None]
    skipped = [d for d in ids if d not in labelled]

    def one(dataset_id: str) -> dict:
        report = latest_report(dataset_id, runs_dir) if reuse else None
        if report is None:
            try:
                report = run_fn(dataset_id)
            except SystemExit:
                raise
            except Exception as e:  # one broken run must not stop the batch (Phase 1 crash)
                report = latest_report(dataset_id, runs_dir) or {
                    "dataset": dataset_id, "run_id": "-", "status": f"error: {type(e).__name__}", "claims": [],
                    "totals": {"wall_s": 0, "tokens": {"total": 0}, "model_calls": 0},
                }
        return score_run(load_labels(dataset_id), report, card_text_for(report))

    # Runs are independent, so they go in parallel; the shared model rate limiter keeps them under quota.
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        scores = list(ex.map(one, labelled))

    totals = {
        "labelled": sum(s["labelled"] for s in scores),
        "found": sum(s["found"] for s in scores),
        "verdict_correct": sum(s["verdict_correct"] for s in scores),
        "false_contradicted": sum(s["false_contradicted"] for s in scores),
        "extra_claims": sum(len(s["extra_claims"]) for s in scores),
        "tokens_total": sum(s["tokens_total"] for s in scores),
        "wall_s": round(sum(s["wall_s"] for s in scores), 1),
    }
    totals["claim_recall"] = round(totals["found"] / totals["labelled"], 3) if totals["labelled"] else None
    totals["verdict_accuracy"] = round(totals["verdict_correct"] / totals["found"], 3) if totals["found"] else None
    # Macro averages: each dataset counts once, so cards with many claims (GLUE, AfriSenti) do not dominate.
    with_claims = [s for s in scores if s["labelled"]]
    with_found = [s for s in scores if s["found"]]
    totals["macro_claim_recall"] = round(sum(s["found"] / s["labelled"] for s in with_claims) / len(with_claims), 3) if with_claims else None
    totals["macro_verdict_accuracy"] = round(sum(s["verdict_correct"] / s["found"] for s in with_found) / len(with_found), 3) if with_found else None
    # Datasets whose labels say "no claims": the agent should report none.
    totals["no_claim_datasets_clean"] = f"{sum(1 for s in scores if not s['labelled'] and not s['extra_claims'])}/{sum(1 for s in scores if not s['labelled'])}"
    totals["unreviewed_label_files"] = [d for d in labelled if str((load_labels(d) or {}).get("reviewed_by", "")).upper().startswith("TODO")]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS_DIR / f"{stamp}_{which}"
    out.with_suffix(".json").write_text(json.dumps({"set": which, "totals": totals, "skipped_no_labels": skipped, "datasets": scores}, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(_markdown(which, totals, scores, skipped), encoding="utf-8")
    return out.with_suffix(".md")


def _markdown(which: str, totals: dict, scores: list[dict], skipped: list[str]) -> str:
    lines = [
        f"# Evaluation: {which} set",
        "",
        f"- Claim recall: {totals['found']}/{totals['labelled']} = {totals['claim_recall']} (per-dataset average {totals['macro_claim_recall']})",
        f"- Verdict accuracy (found claims): {totals['verdict_correct']}/{totals['found']} = {totals['verdict_accuracy']} "
        f"(per-dataset average {totals['macro_verdict_accuracy']})",
        f"- Datasets labelled as having no claims, where the agent also reported none: {totals['no_claim_datasets_clean']}",
        f"- False contradicted: {totals['false_contradicted']}",
        f"- Extra (unlabelled) agent claims to review: {totals['extra_claims']}",
        f"- Tokens: {totals['tokens_total']}, wall time: {totals['wall_s']}s",
        "",
        "| Dataset | Status | Found/Labelled | Correct | False contra. | Extra | Run |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in scores:
        lines.append(
            f"| {s['dataset']} | {s['status']} | {s['found']}/{s['labelled']} | {s['verdict_correct']} | "
            f"{s['false_contradicted']} | {len(s['extra_claims'])} | {s['run_id']} |"
        )
    lines += ["", "## Mismatches", ""]
    for s in scores:
        for d in s["details"]:
            if not d["correct"]:
                lines.append(f"- {s['dataset']} {d['label_id']}: expected **{d['expected']}**, got **{d['got']}**. \"{d['quote'][:100]}\"")
    if skipped:
        lines += ["", f"Skipped (no labels yet): {', '.join(skipped)}"]
    if totals.get("unreviewed_label_files"):
        lines += ["", f"WARNING: {len(totals['unreviewed_label_files'])} label files are drafts nobody has reviewed yet (reviewed_by: TODO)."]
    return "\n".join(lines) + "\n"
