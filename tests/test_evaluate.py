from cvr.card import build_card_view
from cvr.evaluate import match_claims, quote_similarity

from .conftest import FIXTURES

CARD = build_card_view((FIXTURES / "cifar10" / "README.md").read_text(encoding="utf-8"), 60_000).text


def test_part_of_a_labelled_quote_with_ellipsis_matches_by_position():
    label = "label: 0-9 with the following correspondence 0 airplane ... 9 truck"
    agent = "0 airplane 1 automobile 2 bird 3 cat 4 deer 5 dog 6 frog 7 horse 8 ship 9 truck"
    assert quote_similarity(label, agent, CARD) == 1.0


def test_different_sentences_sharing_words_do_not_match():
    # Both mention training, images and 10000; they are different claims.
    label = "divided into five training batches and one test batch, each with 10000 images"
    agent = "There are 50000 training images and 10000 test images."
    assert quote_similarity(label, agent, CARD) == 0.0


def test_same_claim_type_wins_a_tie():
    labelled = [{"quote": "with 6000 images per class", "type": "label_counts", "expected": "supported"}]
    found = [
        {"quote": "The CIFAR-10 dataset consists of 60000 32x32 colour images in 10 classes, with 6000 images per class.", "claim_type": "row_count", "verdict": "supported"},
        {"quote": "...with 6000 images per class.", "claim_type": "label_counts", "verdict": "supported"},
    ]
    ((_, claim, _),) = match_claims(labelled, found, CARD)
    assert claim["claim_type"] == "label_counts"


def test_fallback_without_card_uses_containment():
    assert quote_similarity("with 6000 images per class", "in 10 classes, with 6000 images per class") == 1.0
