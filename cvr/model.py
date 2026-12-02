"""Gemini wrapper: one place for rate limiting, retries and quota errors.

The SDK's own retries are switched off so every attempt, and every wait, shows up in our log.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

from .config import FUNCTION_CALLING_MODE, MAX_OUTPUT_TOKENS, MODEL_MAX_RETRIES, MODEL_REQUESTS_PER_MINUTE, MODEL_TIMEOUT_MS


class ModelError(Exception):
    """The model could not be reached or rejected the request."""


class DailyQuotaExhausted(ModelError):
    """The free tier's daily request quota is used up. Retrying today will not help."""


class RateLimiter:
    """Spaces requests at least 60/rpm seconds apart. Shared by every run in the process."""

    def __init__(self, requests_per_minute: int, clock=time.monotonic, sleep=time.sleep):
        self.interval = 60.0 / max(1, requests_per_minute)
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._next = 0.0

    def acquire(self) -> float:
        """Block until a request may go out. Returns how long it waited, in seconds."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self.interval
        wait = start - now
        if wait > 0:
            self._sleep(wait)
        return wait


@dataclass
class CallInfo:
    attempts: int = 0
    rate_limit_wait_ms: int = 0
    retries: list = field(default_factory=list)  # [{"code": 429, "delay_s": 12.0, "status": "..."}]


def _quota_details(details) -> tuple[float | None, bool]:
    """From a 429 body, return (retry delay in seconds, whether a per-day quota is exhausted)."""
    text = str(details)
    per_day = bool(re.search(r"PerDay|per day|daily", text, re.IGNORECASE))
    delay = None
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", text)
    if m:
        delay = float(m.group(1))
    return delay, per_day


class GeminiModel:
    def __init__(self, model: str, client=None, limiter: RateLimiter | None = None, sleep=time.sleep):
        from google import genai
        from google.genai import types

        self.model = model
        self.types = types
        self._sleep = sleep
        self.limiter = limiter or RateLimiter(MODEL_REQUESTS_PER_MINUTE)
        if client is None:
            client = genai.Client(
                http_options=types.HttpOptions(timeout=MODEL_TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=1))
            )
        self.client = client

    def config(self, system: str, declarations: list[dict]):
        t = self.types
        fns = [
            t.FunctionDeclaration(name=d["name"], description=d["description"], parameters_json_schema=d.get("parameters"))
            for d in declarations
        ]
        extra = {}
        if FUNCTION_CALLING_MODE and FUNCTION_CALLING_MODE.upper() != "AUTO":
            extra["tool_config"] = t.ToolConfig(function_calling_config=t.FunctionCallingConfig(mode=FUNCTION_CALLING_MODE))
        return t.GenerateContentConfig(
            system_instruction=system,
            tools=[t.Tool(function_declarations=fns)],
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
            max_output_tokens=MAX_OUTPUT_TOKENS,
            **extra,
        )

    def generate(self, contents: list, config) -> tuple[object, CallInfo]:
        from google.genai import errors

        info = CallInfo()
        while True:
            info.attempts += 1
            info.rate_limit_wait_ms += int(self.limiter.acquire() * 1000)
            try:
                return self.client.models.generate_content(model=self.model, contents=contents, config=config), info
            except errors.ClientError as e:
                if e.code != 429:
                    raise ModelError(f"{e.code} {e.status}: {e.message}") from None
                delay, per_day = _quota_details(e.details)
                if per_day:
                    raise DailyQuotaExhausted(f"daily quota exhausted: {e.message}") from None
                if info.attempts > MODEL_MAX_RETRIES:
                    raise ModelError(f"rate limited after {info.attempts} attempts: {e.message}") from None
                delay = min(delay or 10.0 * info.attempts, 90.0)
                info.retries.append({"code": 429, "status": e.status, "delay_s": delay})
                self._sleep(delay)
            except errors.ServerError as e:
                if info.attempts > MODEL_MAX_RETRIES:
                    raise ModelError(f"server error after {info.attempts} attempts: {e.code} {e.message}") from None
                delay = 2.0 * 2 ** (info.attempts - 1)
                info.retries.append({"code": e.code, "status": e.status, "delay_s": delay})
                self._sleep(delay)
            except Exception as e:
                # Phase 1 batch: "ReadError: [Errno 65] No route to host" was not caught here, crashed the run and
                # stopped the whole batch. Network failures are now retried, then reported as a ModelError.
                if not _is_network_error(e):
                    raise
                if info.attempts > MODEL_MAX_RETRIES:
                    raise ModelError(f"network error after {info.attempts} attempts: {type(e).__name__}: {e}") from None
                delay = 2.0 * 2 ** (info.attempts - 1)
                info.retries.append({"code": "network", "status": type(e).__name__, "delay_s": delay})
                self._sleep(delay)


def _is_network_error(e: Exception) -> bool:
    return isinstance(e, (ConnectionError, TimeoutError, OSError)) or type(e).__module__.split(".")[0] in (
        "httpx", "httpx2", "httpcore", "httpcore2",
    )
