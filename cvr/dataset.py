"""Everything the agent can learn about one dataset, fetched through HubClient.

Nothing here reads dataset rows: only metadata, the card and summary endpoints.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from . import hub as H
from .card import CardView, build_card_view
from .config import CARD_CHAR_LIMIT


class HubError(Exception):
    """A Hugging Face request failed in a way the agent cannot work around."""


@dataclass(frozen=True)
class Pin:
    found: bool
    status: int
    sha: str | None = None
    gated: bool = False
    private: bool = False
    disabled: bool = False
    last_modified: str | None = None


class DatasetView:
    def __init__(self, hub: H.HubClient, dataset_id: str):
        if not H.DATASET_ID_RE.match(dataset_id):
            raise ValueError(f"not a valid Hugging Face dataset id: {dataset_id!r}")
        self.hub = hub
        self.id = dataset_id
        self.pin_info: Pin | None = None
        self._structure: dict | None = None
        self._lock = threading.Lock()

    # Pinning (R7)
    def pin(self, trace: list) -> Pin:
        r = self.hub.get(H.dataset_meta_url(self.id), trace)
        if r.status in (401, 404):
            pin = Pin(found=False, status=r.status)
        elif not r.ok:
            raise HubError(f"dataset metadata request failed with HTTP {r.status}")
        else:
            m = r.json()
            pin = Pin(
                found=True,
                status=r.status,
                sha=m.get("sha"),
                gated=m.get("gated") not in (False, None),
                private=bool(m.get("private")),
                disabled=bool(m.get("disabled")),
                last_modified=m.get("lastModified"),
            )
        self.pin_info = pin
        return pin

    def current_sha(self, trace: list) -> str | None:
        """Fetch the commit again (bypassing the cache) to detect changes during a run."""
        r = self.hub.get(H.dataset_meta_url(self.id), trace, fresh=True)
        return r.json().get("sha") if r.ok else None

    # Card
    def card(self, trace: list) -> tuple[CardView | None, str | None]:
        """Return (view, None), or (None, reason) when no card can be read."""
        assert self.pin_info and self.pin_info.sha
        r = self.hub.get(H.readme_url(self.id, self.pin_info.sha), trace)
        if r.status == 404:
            return None, "no_readme"
        if r.status in (401, 403):
            return None, "gated"
        if not r.ok:
            raise HubError(f"card request failed with HTTP {r.status}")
        return build_card_view(r.body, CARD_CHAR_LIMIT), None

    # Structure
    def structure(self, trace: list) -> dict:
        with self._lock:
            if self._structure is not None:
                return self._structure
        urls = {
            "is_valid": H.viewer_url("is-valid", dataset=self.id),
            "size": H.viewer_url("size", dataset=self.id),
            "info": H.viewer_url("info", dataset=self.id),
        }
        # The three endpoints are independent: fetch them in parallel. Each worker writes to its own
        # trace list, and the lists are merged afterwards in a fixed order, so the log order is stable.
        traces = {k: [] for k in urls}
        with ThreadPoolExecutor(max_workers=len(urls)) as ex:
            futures = {k: ex.submit(self.hub.get, u, traces[k]) for k, u in urls.items()}
            res = {k: f.result() for k, f in futures.items()}
        for k in urls:
            trace.extend(traces[k])
        struct = _build_structure(self.pin_info, res["is_valid"], res["size"], res["info"])
        with self._lock:
            self._structure = struct
        return struct

    def statistics(self, config: str, split: str, trace: list) -> tuple[dict | None, str | None]:
        r = self.hub.get(H.viewer_url("statistics", dataset=self.id, config=config, split=split), trace)
        if not r.ok:
            return None, "no_statistics"
        return r.json(), None


def _error_name(result: H.HttpResult) -> str:
    try:
        body = result.json()
        return f"{body.get('cause_exception', '')} {body.get('error', '')}".strip()
    except ValueError:
        return result.body[:120]


def _feature_summary(spec) -> dict:
    if isinstance(spec, dict) and "_type" in spec:
        t = spec["_type"]
        if t == "ClassLabel":
            return {"type": "ClassLabel", "class_names": list(spec.get("names") or [])}
        if t == "Value":
            return {"type": f"Value({spec.get('dtype')})"}
        return {"type": t}
    if isinstance(spec, dict):
        return {"type": "Struct", "fields": sorted(spec)[:20]}
    if isinstance(spec, list):
        return {"type": "List"}
    return {"type": type(spec).__name__}


def _build_structure(pin: Pin, is_valid: H.HttpResult, size: H.HttpResult, info: H.HttpResult) -> dict:
    s: dict = {
        "viewer": False,
        "statistics_available": False,
        "unavailable_reason": None,
        "size_partial": False,
        "total_rows": None,
        "bytes": {},
        "configs": {},
    }
    if pin.gated:
        s["unavailable_reason"] = "gated"
        return s
    if is_valid.ok:
        v = is_valid.json()
        s["viewer"] = bool(v.get("viewer"))
        s["statistics_available"] = bool(v.get("statistics"))

    if not size.ok:
        name = _error_name(size)
        s["unavailable_reason"] = "no_data" if "EmptyDataset" in name else ("no_viewer" if not s["viewer"] else "viewer_error")
        s["viewer_error"] = name[:200]
        return s

    size_json = size.json()
    sz = size_json.get("size", {})
    ds = sz.get("dataset", {}) or {}
    s["size_partial"] = bool(size_json.get("partial"))
    s["total_rows"] = ds.get("num_rows")
    s["bytes"] = {
        "original_files": ds.get("num_bytes_original_files"),
        "parquet_files": ds.get("num_bytes_parquet_files"),
        "memory": ds.get("num_bytes_memory"),
    }
    for c in sz.get("configs", []):
        s["configs"][c["config"]] = {
            "rows": c.get("num_rows"),
            "bytes": {
                "original_files": c.get("num_bytes_original_files"),
                "parquet_files": c.get("num_bytes_parquet_files"),
                "memory": c.get("num_bytes_memory"),
            },
            "splits": {},
            "columns": {},
        }
    for sp in sz.get("splits", []):
        s["configs"].setdefault(sp["config"], {"rows": None, "bytes": {}, "splits": {}, "columns": {}})
        s["configs"][sp["config"]]["splits"][sp["split"]] = sp.get("num_rows")

    if info.ok:
        for cfg, ci in (info.json().get("dataset_info") or {}).items():
            if cfg in s["configs"]:
                s["configs"][cfg]["columns"] = {n: _feature_summary(f) for n, f in (ci.get("features") or {}).items()}

    # R5: the viewer is off, so a 0-row answer from /size is not a measurement.
    if not s["viewer"] and not s["total_rows"]:
        s["unavailable_reason"] = "no_viewer"
    return s
