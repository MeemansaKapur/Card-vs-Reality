"""Read-only client for the Hugging Face Hub and dataset-viewer APIs.

Three properties matter for the rest of the agent:
- a global cap on simultaneous requests (shared by every run in this process);
- single-flight caching: identical URLs are fetched once, and parallel callers wait for that fetch;
- every request is recorded in the caller's trace, so the run log shows each HTTP call.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from typing import Callable

from .config import HUB_CONCURRENCY, HUB_MAX_ATTEMPTS, HUB_TIMEOUT_S, USER_AGENT

HUB = "https://huggingface.co"
VIEWER = "https://datasets-server.huggingface.co"

# "owner/name" or a legacy bare "name". Validating here also keeps arbitrary text out of URLs.
DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")

RETRY_STATUSES = {-1, 429, 500, 502, 503, 504}

Transport = Callable[[str], "tuple[int, str, dict]"]


@dataclass(frozen=True)
class HttpResult:
    url: str
    status: int  # -1 means the request never got an HTTP response
    body: str
    ms: int
    cache: str  # "miss", "hit" or "joined" (waited for an identical in-flight request)
    attempts: int

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def json(self):
        return json.loads(self.body)


def urllib_transport(url: str) -> tuple[int, str, dict]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=HUB_TIMEOUT_S) as r:
            return r.status, r.read().decode("utf-8", "replace"), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), dict(e.headers or {})
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return -1, f"network error: {e}", {}


def _retry_after_seconds(headers: dict) -> float | None:
    for key, value in headers.items():
        if key.lower() == "retry-after":
            try:
                return float(value)
            except ValueError:
                return None
    return None


class HubClient:
    def __init__(
        self,
        transport: Transport = urllib_transport,
        max_concurrency: int = HUB_CONCURRENCY,
        max_attempts: int = HUB_MAX_ATTEMPTS,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._transport = transport
        self._sem = threading.BoundedSemaphore(max_concurrency)
        self._max_attempts = max_attempts
        self._sleep = sleep
        self._lock = threading.Lock()
        self._cache: dict[str, HttpResult] = {}
        self._inflight: dict[str, threading.Event] = {}

    def get(self, url: str, trace: list | None = None, fresh: bool = False) -> HttpResult:
        t0 = time.monotonic()
        if fresh:  # bypass the cache entirely, e.g. to re-check the commit at the end of a run
            result = self._fetch(url, t0)
            if trace is not None:
                trace.append({"url": url, "status": result.status, "ms": result.ms, "cache": "bypass", "attempts": result.attempts})
            return result
        with self._lock:
            cached = self._cache.get(url)
            event = None if cached else self._inflight.get(url)
            owner = cached is None and event is None
            if owner:
                event = threading.Event()
                self._inflight[url] = event

        if cached is not None:
            result = replace(cached, cache="hit", ms=_ms(t0), attempts=0)
        elif not owner:
            event.wait()
            with self._lock:
                base = self._cache.get(url)
            # The owner's result is not cached when it failed; fetch again rather than share a failure.
            result = replace(base, cache="joined", ms=_ms(t0), attempts=0) if base else self._fetch(url, t0)
        else:
            try:
                result = self._fetch(url, t0)
                if result.status not in RETRY_STATUSES:
                    with self._lock:
                        self._cache[url] = result
            finally:
                with self._lock:
                    self._inflight.pop(url, None)
                event.set()

        if trace is not None:
            trace.append(
                {"url": url, "status": result.status, "ms": result.ms, "cache": result.cache, "attempts": result.attempts}
            )
        return result

    def _fetch(self, url: str, t0: float) -> HttpResult:
        attempts = 0
        while True:
            attempts += 1
            with self._sem:
                status, body, headers = self._transport(url)
            if status in RETRY_STATUSES and attempts < self._max_attempts:
                delay = _retry_after_seconds(headers) or (0.5 * 2 ** (attempts - 1) + random.random() * 0.25)
                self._sleep(min(delay, 10.0))
                continue
            return HttpResult(url=url, status=status, body=body, ms=_ms(t0), cache="miss", attempts=attempts)


def _ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


# URL builders. The dataset id is validated before it gets here.
def dataset_meta_url(dataset_id: str) -> str:
    return f"{HUB}/api/datasets/{dataset_id}"


def readme_url(dataset_id: str, sha: str) -> str:
    return f"{HUB}/datasets/{dataset_id}/raw/{sha}/README.md"


def viewer_url(endpoint: str, **params: str) -> str:
    return f"{VIEWER}/{endpoint}?" + urllib.parse.urlencode(params)


def trace_for_log(trace: list) -> list[dict]:
    """HTTP trace entries for the log: full URLs replaced by short endpoint names."""
    return [{**{k: v for k, v in h.items() if k != "url"}, "endpoint": endpoint_label(h["url"])} for h in trace]


def endpoint_label(url: str) -> str:
    """Short, dataset-free name of an endpoint for reports, e.g. "/statistics?config=a&split=test"."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.netloc.endswith("datasets-server.huggingface.co"):
        params = [(k, v) for k, v in urllib.parse.parse_qsl(parsed.query) if k != "dataset"]
        return parsed.path + ("?" + urllib.parse.urlencode(params) if params else "")
    if "/raw/" in parsed.path:
        return "card (README.md at pinned commit)"
    return "hub metadata"
