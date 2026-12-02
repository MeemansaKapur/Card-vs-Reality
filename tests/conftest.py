"""Offline fixtures: a fake Hugging Face transport and a fake Gemini client. No test touches the network."""

from __future__ import annotations

import json
import threading
import urllib.parse
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


class FakeTransport:
    """Serves canned responses. `routes` maps (endpoint, extra) -> (status, body)."""

    def __init__(self, routes: dict, delay: float = 0.0):
        self.routes = routes
        self.calls: list[str] = []
        self.delay = delay
        self._lock = threading.Lock()

    def key(self, url: str):
        u = urllib.parse.urlsplit(url)
        q = dict(urllib.parse.parse_qsl(u.query))
        if u.netloc == "datasets-server.huggingface.co":
            endpoint = u.path.strip("/")
            return (endpoint, q.get("split")) if endpoint == "statistics" else (endpoint, None)
        if "/raw/" in u.path:
            return ("readme", None)
        return ("meta", None)

    def __call__(self, url: str):
        import time

        with self._lock:
            self.calls.append(url)
        if self.delay:
            time.sleep(self.delay)
        status, body = self.routes.get(self.key(url), (404, json.dumps({"error": "not found"})))
        return status, body if isinstance(body, str) else json.dumps(body), {}


def _read(name: str) -> str:
    return (FIXTURES / "cifar10" / name).read_text(encoding="utf-8")


@pytest.fixture
def cifar_routes() -> dict:
    return {
        ("meta", None): (200, _read("meta.json")),
        ("readme", None): (200, _read("README.md")),
        ("is-valid", None): (200, _read("is-valid.json")),
        ("size", None): (200, _read("size.json")),
        ("info", None): (200, _read("info.json")),
        ("statistics", "train"): (200, _read("stats_train.json")),
        ("statistics", "test"): (200, _read("stats_test.json")),
    }


def synthetic_routes(configs: dict, *, viewer=True, statistics=True, partial=False, readme="---\nlicense: mit\n---\nA card.") -> dict:
    """Build routes for a made-up dataset. configs: {name: {split: rows}}."""
    splits = [
        {"dataset": "x/y", "config": c, "split": s, "num_rows": n, "num_columns": 2}
        for c, sp in configs.items()
        for s, n in sp.items()
    ]
    cfgs = [
        {"dataset": "x/y", "config": c, "num_rows": sum(sp.values()), "num_bytes_original_files": 1000, "num_bytes_memory": 2000}
        for c, sp in configs.items()
    ]
    total = sum(c["num_rows"] for c in cfgs)
    size = {
        "size": {"dataset": {"num_rows": total, "num_bytes_original_files": 1000, "num_bytes_memory": 2000}, "configs": cfgs, "splits": splits},
        "partial": partial,
    }
    info = {"dataset_info": {c: {"features": {"text": {"_type": "Value", "dtype": "string"}}} for c in configs}}
    return {
        ("meta", None): (200, {"sha": "abc123", "gated": False}),
        ("readme", None): (200, readme),
        ("is-valid", None): (200, {"viewer": viewer, "statistics": statistics}),
        ("size", None): (200, size),
        ("info", None): (200, info),
    }
