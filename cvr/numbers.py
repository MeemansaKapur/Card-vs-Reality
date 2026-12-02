"""Parse numbers as written in cards and decide whether a measured value satisfies them.

Rules R1-R4 from SPEC.md live here, so they are tested without any network or model.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

SUFFIX = {
    "k": 1e3, "thousand": 1e3,
    "m": 1e6, "million": 1e6, "mn": 1e6,
    "b": 1e9, "billion": 1e9, "bn": 1e9,
    "t": 1e12, "trillion": 1e12,
}
APPROX_WORDS = ("~", "≈", "about", "approximately", "approx", "around", "roughly", "nearly", "almost", "circa", "ca", "some")
LOWER_WORDS = ("more than", "over", "at least", "greater than", "above", "upwards of", ">=", "≥", ">")
UPPER_WORDS = ("less than", "fewer than", "under", "at most", "below", "up to", "<=", "≤", "<")

NUMBER_RE = re.compile(r"\d[\d,_]*(?:\.\d+)?")  # "20_000" is written in some cards
SUFFIX_RE = re.compile(r"\s*(thousand|million|billion|trillion|mn|bn|[kmbt])(?![a-z])")


def _has_qualifier(prefix: str, words: tuple[str, ...]) -> bool:
    # Alphabetic qualifiers must be whole words ("overall" is not "over"); symbols match as-is.
    for w in words:
        pattern = rf"(?<![a-z]){re.escape(w)}(?![a-z])" if w[0].isalpha() else re.escape(w)
        if re.search(pattern, prefix):
            return True
    return False


@dataclass(frozen=True)
class CountClaim:
    """A count as written in a card, e.g. "exactly 1000", "60k", "~1.5M", "over 100,000"."""

    text: str
    value: float
    kind: str  # exact | rounded | approx | lower | upper
    low: float
    high: float

    def satisfied_by(self, measured: float) -> bool:
        return self.low - 1e-9 <= measured <= self.high + 1e-9

    def describe(self) -> str:
        if self.kind == "exact":
            return f"exactly {self.value:,.0f}"
        if self.kind == "lower":
            return f">= {self.value:,.0f}"
        if self.kind == "upper":
            return f"<= {self.value:,.0f}"
        return f"{self.low:,.0f}..{self.high:,.0f}"


def parse_count(text: str) -> CountClaim:
    s = text.strip().lower()
    m = NUMBER_RE.search(s)
    if not m:
        raise ValueError(f"no number found in {text!r}")
    raw = m.group(0).rstrip(",_").replace("_", "")
    rest = s[m.end():]
    sm = SUFFIX_RE.match(rest)
    suffix = sm.group(1) if sm else ""
    plus = rest[sm.end() if sm else 0:].lstrip().startswith("+")
    prefix = s[: m.start()]
    mult = SUFFIX.get(suffix, 1.0)
    value = float(raw.replace(",", "")) * mult
    decimals = len(raw.split(".")[1]) if "." in raw else 0

    if _has_qualifier(prefix, APPROX_WORDS):
        return CountClaim(text, value, "approx", value * 0.9, value * 1.1)
    if plus or _has_qualifier(prefix, LOWER_WORDS):
        return CountClaim(text, value, "lower", value, math.inf)
    if _has_qualifier(prefix, UPPER_WORDS):
        return CountClaim(text, value, "upper", 0.0, value)
    if suffix or decimals:
        half_step = (10 ** -decimals) * mult / 2  # R2: must round to the stated precision
        return CountClaim(text, value, "rounded", value - half_step, value + half_step)
    return CountClaim(text, value, "exact", value, value)  # R1


# R3: size categories such as "10K<n<100K". Boundary values count for both neighbours.
_SIZE_UNIT = {"": 1, "k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}
_BOUND = r"(\d+(?:\.\d+)?)\s*([kmbt]?)"


def parse_size_category(category: str) -> tuple[float, float] | None:
    """Return (low, high), or None for "unknown". Raises ValueError for anything else."""
    s = category.strip().lower().replace(" ", "")
    if s in ("unknown", ""):
        return None

    def num(v: str, u: str) -> float:
        return float(v) * _SIZE_UNIT[u]

    if m := re.fullmatch(_BOUND + r"<n<" + _BOUND, s):
        return num(m.group(1), m.group(2)), num(m.group(3), m.group(4))
    if m := re.fullmatch(r"n<" + _BOUND, s):
        return 0.0, num(m.group(1), m.group(2))
    if m := re.fullmatch(r"n>" + _BOUND, s):
        return num(m.group(1), m.group(2)), math.inf
    raise ValueError(f"not a size category: {category!r}")


def in_size_category(n: float, bounds: tuple[float, float]) -> bool:
    return bounds[0] <= n <= bounds[1]


# R4: file sizes. Decimal (MB = 10^6 B) and binary (MiB = 2^20 B) readings, +/-5%.
_DEC = {"b": 1, "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12}
_BIN = {"kib": 2**10, "mib": 2**20, "gib": 2**30, "tib": 2**40}
FILE_SIZE_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(kib|mib|gib|tib|kb|mb|gb|tb|b)\b", re.IGNORECASE)
FILE_SIZE_TOLERANCE = 0.05


def parse_file_size(text: str) -> list[float]:
    """Candidate byte values for a written size, e.g. "84.13 MB" -> [84.13e6, 84.13 * 2**20]."""
    m = FILE_SIZE_RE.search(text)
    if not m:
        raise ValueError(f"no file size found in {text!r}")
    value = float(m.group(1).replace(",", ""))
    unit = m.group(2).lower()
    if unit in _BIN:
        return [value * _BIN[unit]]
    candidates = [value * _DEC[unit]]
    if unit != "b":
        candidates.append(value * _BIN[unit[0] + "ib"])
    return candidates


def file_size_matches(candidates: list[float], measured: float) -> bool:
    return any(abs(measured - c) <= FILE_SIZE_TOLERANCE * c for c in candidates)
