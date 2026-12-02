"""Command line: python -m cvr {check,show,eval,models}."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import DEFAULT_MODEL, MAX_TURNS, RUNS_DIR


def load_dotenv(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines from a local .env file (git-ignored). Variables already set win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        os.environ.setdefault(key, value.strip().strip("'\""))


def _model(name: str):
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        sys.exit(
            "No Gemini API key found. Create a free key at https://aistudio.google.com/apikey, then either\n"
            "  export GEMINI_API_KEY=...   or put  GEMINI_API_KEY=...  in a .env file in this folder."
        )
    from .model import GeminiModel

    return GeminiModel(name)


def _latest_run(runs_dir: Path) -> Path:
    runs = sorted(p for p in runs_dir.iterdir() if (p / "events.jsonl").exists()) if runs_dir.exists() else []
    if not runs:
        sys.exit(f"no runs in {runs_dir}")
    return runs[-1]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m cvr", description="Check a Hugging Face dataset card against its data.")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="audit one dataset card")
    c.add_argument("dataset", help="dataset id, e.g. uoft-cs/cifar10")
    c.add_argument("--model", default=DEFAULT_MODEL)
    c.add_argument("--max-turns", type=int, default=MAX_TURNS)
    c.add_argument("--runs-dir", default=RUNS_DIR)
    c.add_argument("--json", action="store_true", help="print the report as JSON instead of the timeline")

    s = sub.add_parser("show", help="print the readable timeline of a run")
    s.add_argument("run", nargs="?", default="latest", help="run directory, or 'latest'")
    s.add_argument("--runs-dir", default=RUNS_DIR)

    e = sub.add_parser("eval", help="run and score datasets that have hand labels")
    e.add_argument("--set", default="dev", choices=["dev", "holdout", "all"])
    e.add_argument("--only", help="comma-separated dataset ids")
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--reuse", action="store_true", help="score the latest existing run instead of running again")
    e.add_argument("--model", default=DEFAULT_MODEL)
    e.add_argument("--runs-dir", default=RUNS_DIR)

    sub.add_parser("models", help="list Gemini models available to your key")

    lb = sub.add_parser("label", help="write label sheets (card + measured facts) and empty label files")
    lb.add_argument("datasets", nargs="*", help="dataset ids; default: every dataset in --set without labels")
    lb.add_argument("--set", default="dev", choices=["dev", "holdout", "all"])

    a = p.parse_args(argv)
    load_dotenv()

    if a.cmd == "check":
        from .agent import run
        from .runlog import render

        report, run_dir = run(a.dataset, _model(a.model), runs_dir=a.runs_dir, max_turns=a.max_turns)
        print(json.dumps(report, indent=2) if a.json else render(run_dir))
        print(f"\nlog: {run_dir / 'events.jsonl'}\nreport: {run_dir / 'report.json'}")
        return 0 if report["status"] == "completed" else 1

    if a.cmd == "show":
        from .runlog import render

        run_dir = _latest_run(Path(a.runs_dir)) if a.run == "latest" else Path(a.run)
        print(render(run_dir))
        return 0

    if a.cmd == "eval":
        from .agent import run
        from .evaluate import evaluate

        # One model client (and so one rate limiter) shared by every parallel run.
        model = None if a.reuse else _model(a.model)

        def run_fn(dataset_id: str) -> dict:
            if model is None:
                raise SystemExit(f"--reuse: no earlier run of {dataset_id} in {a.runs_dir}; run without --reuse")
            return run(dataset_id, model, runs_dir=a.runs_dir)[0]

        only = [x.strip() for x in a.only.split(",")] if a.only else None
        out = evaluate(a.set, run_fn, Path(a.runs_dir), workers=a.workers, reuse=a.reuse, only=only)
        print(out.read_text(encoding="utf-8"))
        print(f"written: {out}")
        return 0

    if a.cmd == "label":
        from concurrent.futures import ThreadPoolExecutor

        from .evaluate import datasets_in_set, load_labels
        from .hub import HubClient
        from .labelhelp import prepare

        ids = a.datasets or [d for d in datasets_in_set(a.set) if load_labels(d, include_unsigned=True) is None]
        hub = HubClient()  # one shared client: one concurrency cap and one cache
        with ThreadPoolExecutor(max_workers=3) as ex:
            results = list(ex.map(lambda d: (d, prepare(d, hub)), ids))
        for d, (sheet, label) in results:
            print(f"{d:50} sheet: {sheet}" + (f"   new label file: {label}" if label else "   (label file exists, kept)"))
        return 0

    if a.cmd == "models":
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            sys.exit("Set GEMINI_API_KEY first.")
        from google import genai

        client = genai.Client()  # keep a reference: the pager fetches lazily and needs the client open
        for m in client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if "generateContent" in actions:
                print(m.name)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
