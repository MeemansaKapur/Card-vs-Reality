import math

import pytest

from cvr import numbers as N


@pytest.mark.parametrize(
    "text, kind, low, high",
    [
        ("exactly 1000", "exact", 1000, 1000),
        ("25,000", "exact", 25000, 25000),
        ("20_000", "exact", 20000, 20000),  # dair-ai/emotion writes counts this way
        ("60k", "rounded", 59500, 60500),
        ("1.5M", "rounded", 1_450_000, 1_550_000),
        ("~1.5M", "approx", 1_350_000, 1_650_000),
        ("about 50 thousand", "approx", 45_000, 55_000),
        ("*ca.* 600", "approx", 540, 660),  # PolyAI/minds14
        ("over 100,000", "lower", 100_000, math.inf),
        ("10K+", "lower", 10_000, math.inf),
        ("fewer than 500", "upper", 0, 500),
    ],
)
def test_parse_count(text, kind, low, high):
    c = N.parse_count(text)
    assert (c.kind, c.low, c.high) == (kind, pytest.approx(low), high if high == math.inf else pytest.approx(high))


def test_qualifier_words_must_be_whole_words():
    # "overall" must not read as "over" (a lower bound)
    assert N.parse_count("overall 60000 images").kind == "exact"


def test_number_is_not_split_inside_digits():
    assert N.parse_count("32x32").value == 32


def test_parse_count_rejects_text_without_number():
    with pytest.raises(ValueError):
        N.parse_count("many images")


def test_size_category_bounds_and_boundary_rule():
    b = N.parse_size_category("10K<n<100K")
    assert b == (10_000, 100_000)
    assert N.in_size_category(100_000, b)  # R3: a boundary counts for both neighbours
    assert N.in_size_category(100_000, N.parse_size_category("100K<n<1M"))
    assert N.parse_size_category("n<1K") == (0, 1000)
    assert N.parse_size_category("n>1T") == (1e12, math.inf)
    assert N.parse_size_category("unknown") is None
    with pytest.raises(ValueError):
        N.parse_size_category("big")


def test_file_size_decimal_and_binary_readings():
    imdb = N.parse_file_size("84.13 MB")
    assert N.file_size_matches(imdb, 83_446_840)  # measured IMDB original files: 0.8% off
    glue = N.parse_file_size("1.00 GB")
    assert not N.file_size_matches(glue, 162_249_633)
    assert N.parse_file_size("2 MiB") == [2 * 2**20]
