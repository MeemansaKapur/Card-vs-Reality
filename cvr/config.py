"""Settings in one place. Environment variables override the defaults."""

import os

# Model. Pinned to one version so Phase 1 and Phase 2 runs are comparable; every log also records
# the model_version that answered. Run `python -m cvr models` to see what your key can use.
DEFAULT_MODEL = os.environ.get("CVR_MODEL", "gemini-3.5-flash-lite")

# Free-tier quotas are per project and shown in Google AI Studio. Keep below them.
MODEL_REQUESTS_PER_MINUTE = int(os.environ.get("CVR_MODEL_RPM", "10"))
MODEL_MAX_RETRIES = 3          # for 429 (per-minute) and 5xx responses
MODEL_TIMEOUT_MS = 120_000
MAX_OUTPUT_TOKENS = 8192
MAX_TURNS = int(os.environ.get("CVR_MAX_TURNS", "12"))
# Phase 2: Gemini checks function-call arguments against the tool schema. Set CVR_FC_MODE=AUTO to get
# the Phase 1 behaviour back (see DECISIONS.md, "Phase 2 bug").
FUNCTION_CALLING_MODE = os.environ.get("CVR_FC_MODE", "VALIDATED")

# Hugging Face. Read-only, unauthenticated.
HUB_CONCURRENCY = 4            # cap on simultaneous HTTP requests, shared by every run in the process
HUB_TIMEOUT_S = 30
HUB_MAX_ATTEMPTS = 3
USER_AGENT = "card-vs-reality/0.1 (research prototype; read-only)"

# The card is sent to the model. Longer cards are cut, and the cut is logged and announced to the model.
CARD_CHAR_LIMIT = 60_000

RUNS_DIR = os.environ.get("CVR_RUNS_DIR", "runs")
