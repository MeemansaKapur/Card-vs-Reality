"""Turn a raw README into the exact text the model sees, and check quotes against it.

The model may only cite text that exists in this view (see quote_in_card). That stops it from
checking claims it made up.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import yaml

# Generated from the data (SPEC.md: excluded from claims) or pure loader configuration.
DROP_YAML_KEYS = {"dataset_info", "configs", "train-eval-index"}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_QUERY_RE = re.compile(r"(https?://[^\s)\]?]+)\?[^\s)\]]+")
BIBTEX_FENCE_RE = re.compile(r"```[^\n]*\n\s*@\w+\s*\{.*?```", re.S)
FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)


@dataclass(frozen=True)
class CardView:
    text: str  # exactly what the model receives
    sha256: str  # of `text`
    chars: int
    redactions: int
    truncated: bool
    has_yaml: bool
    prose_chars: int


def split_front_matter(readme: str) -> tuple[str, str]:
    m = FRONT_MATTER_RE.match(readme)
    if not m:
        return "", readme
    return m.group(1), readme[m.end():]


def build_card_view(readme: str, char_limit: int) -> CardView:
    raw_yaml, prose = split_front_matter(readme)
    meta: dict = {}
    if raw_yaml:
        try:
            loaded = yaml.safe_load(raw_yaml)
            meta = loaded if isinstance(loaded, dict) else {}
        except yaml.YAMLError:
            meta = {}
    meta = {k: v for k, v in meta.items() if k not in DROP_YAML_KEYS}
    prose = BIBTEX_FENCE_RE.sub("[citation block removed]", prose).strip()

    meta_text = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=10_000).strip() if meta else "(none)"
    text = f"=== CARD METADATA (YAML) ===\n{meta_text}\n\n=== CARD TEXT ===\n{prose or '(empty)'}\n"
    text, n_email = EMAIL_RE.subn("[email removed]", text)
    text, n_query = URL_QUERY_RE.subn(r"\1?[query removed]", text)

    truncated = len(text) > char_limit
    if truncated:
        text = text[:char_limit] + f"\n[... card cut by the agent at {char_limit} characters ...]\n"
    return CardView(
        text=text,
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        chars=len(text),
        redactions=n_email + n_query,
        truncated=truncated,
        has_yaml=bool(meta),
        prose_chars=len(prose),
    )


_QUOTE_CHARS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def normalize(text: str) -> str:
    """Lower-case, unify quotes, drop markdown emphasis/code marks and escapes, collapse whitespace.
    Spaces around table pipes are dropped, so a re-spaced table row still matches (Phase 2)."""
    text = text.translate(_QUOTE_CHARS)
    text = re.sub(r"[*`_\\]", "", text)
    text = re.sub(r"\s*\|\s*", "|", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_span(quote: str, card_text: str) -> tuple[int, int] | None:
    """Where `quote` sits in the normalized card: (start, end), or None when it is not there.
    The parts of a quote split on "..." or "…" must appear in order.

    Phase 1 logs: 19 quotes carried line breaks as the two characters backslash-n, so they never matched.
    If the quote as given is not found, it is tried once more with those turned into real line breaks."""
    span = _quote_span(quote, card_text)
    if span is None and "\\n" in quote:
        span = _quote_span(quote.replace("\\n", "\n"), card_text)
    return span


def _quote_span(quote: str, card_text: str) -> tuple[int, int] | None:
    segments = [normalize(part).strip(" \"'") for part in re.split(r"\.\.\.|…", quote)]
    segments = [s for s in segments if s]
    if not segments:
        return None
    haystack = normalize(card_text)
    pos, start = 0, None
    for seg in segments:
        i = haystack.find(seg, pos)
        if i < 0:
            return None
        start = i if start is None else start
        pos = i + len(seg)
    return start, pos


def quote_in_card(quote: str, card_text: str) -> bool:
    return quote_span(quote, card_text) is not None


def contains_text(quote: str, fragment: str) -> bool:
    """True when `fragment` (e.g. the number the model passed) occurs inside `quote`."""
    return normalize(fragment).strip(" \"'") in normalize(quote)
