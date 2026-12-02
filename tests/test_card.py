from cvr.card import build_card_view, contains_text, quote_in_card, split_front_matter

README = """---
license: mit
size_categories:
- 10K<n<100K
dataset_info:
  splits:
  - name: train
    num_examples: 123
---
# Card

Contact: someone@example.com. Data at https://example.com/file.zip?token=SECRET

The **training set** has `60000` images.

```bibtex
@inproceedings{x2020,
  title={Something 1999}
}
```
"""


def test_front_matter_split():
    yaml_text, prose = split_front_matter(README)
    assert "license: mit" in yaml_text
    assert prose.lstrip().startswith("# Card")


def test_card_view_drops_generated_metadata_citations_and_redacts():
    v = build_card_view(README, 60_000)
    assert "num_examples" not in v.text  # dataset_info removed
    assert "@inproceedings" not in v.text  # citation numbers are not claims
    assert "someone@example.com" not in v.text and "SECRET" not in v.text
    assert v.redactions == 2
    assert "10K<n<100K" in v.text
    assert not v.truncated


def test_card_view_truncation_is_flagged():
    v = build_card_view(README, 50)
    assert v.truncated and "cut by the agent" in v.text


def test_quote_matching_ignores_markdown_and_supports_ellipsis():
    v = build_card_view(README, 60_000)
    assert quote_in_card("The training set has 60000 images", v.text)
    assert quote_in_card("The training set ... 60000 images", v.text)
    assert not quote_in_card("The training set has 70000 images", v.text)
    assert not quote_in_card("   ", v.text)


def test_contains_text():
    assert contains_text("with 6000 images per class", "6000")
    assert not contains_text("with 6000 images per class", "7000")


def test_quote_with_literal_backslash_n_and_respaced_table_rows():
    # Phase 1 logs: 19 quotes carried "\\n" as two characters; table rows were re-spaced.
    card = build_card_view("---\nsize_categories:\n- 10K<n<100K\n---\n|default|120000|7600|\n", 60_000).text
    assert quote_in_card("size_categories:\\n- 10K<n<100K", card)
    assert quote_in_card("| default | 120000 | 7600 |", card)
    assert not quote_in_card("| default | 120000 | 7601 |", card)
