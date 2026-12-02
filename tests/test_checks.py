import pytest

from cvr.checks import ToolError, check
from cvr.dataset import DatasetView
from cvr.hub import HubClient

from .conftest import FakeTransport, synthetic_routes


def view_for(routes, dataset="uoft-cs/cifar10"):
    v = DatasetView(HubClient(transport=FakeTransport(routes)), dataset)
    v.pin([])
    return v


def test_cifar_row_count_per_split(cifar_routes):
    r = check(view_for(cifar_routes), {"quote": "There are 50000 training images", "claim_type": "row_count", "split": "train", "number_text": "50000"}, [])
    assert r["verdict"] == "supported"


def test_cifar_per_class_counts_summed_over_splits(cifar_routes):
    r = check(view_for(cifar_routes), {"quote": "with 6000 images per class", "claim_type": "label_counts", "number_text": "6000"}, [])
    assert r["verdict"] == "supported"
    r = check(view_for(cifar_routes), {"quote": "exactly 1000 randomly-selected images from each class", "claim_type": "label_counts", "split": "test", "number_text": "exactly 1000"}, [])
    assert r["verdict"] == "supported"


def test_cifar_column_named_in_code_example_is_contradicted(cifar_routes):
    r = check(view_for(cifar_routes), {"quote": 'dataset[0]["image"]', "claim_type": "columns", "names": ["image"]}, [])
    assert r["verdict"] == "contradicted"
    assert r["readings"][0]["missing"] == ["image"]


def test_cifar_label_set(cifar_routes):
    names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    r = check(view_for(cifar_routes), {"quote": "in 10 classes", "claim_type": "label_set", "names": names, "number_text": "10"}, [])
    assert r["verdict"] == "supported"


def test_number_must_come_from_the_quote(cifar_routes):
    with pytest.raises(ToolError):
        check(view_for(cifar_routes), {"quote": "with 6000 images per class", "claim_type": "label_counts", "number_text": "7000"}, [])


def test_unknown_split_is_an_error_the_model_can_fix(cifar_routes):
    with pytest.raises(ToolError, match="unknown split"):
        check(view_for(cifar_routes), {"quote": "q 10", "claim_type": "row_count", "split": "validation", "number_text": "10"}, [])


def test_r3_size_category_total_vs_largest_config_is_ambiguous():
    v = view_for(synthetic_routes({"main": {"train": 7473, "test": 1319}, "socratic": {"train": 7473, "test": 1319}}), "x/y")
    r = check(v, {"quote": "1K<n<10K", "claim_type": "size_category", "category": "1K<n<10K"}, [])
    assert r["verdict"] == "ambiguous"


def test_r3_boundary_value_is_supported():
    v = view_for(synthetic_routes({"plain_text": {"train": 25000, "test": 25000, "unsupervised": 50000}}), "x/y")
    assert check(v, {"quote": "10K<n<100K", "claim_type": "size_category", "category": "10K<n<100K"}, [])["verdict"] == "supported"


def test_r5_viewer_off_with_zero_rows_is_uncheckable_not_contradicted():
    v = view_for(synthetic_routes({"default": {"train": 0}}, viewer=False, statistics=False), "x/y")
    r = check(v, {"quote": "70,000 images", "claim_type": "row_count", "number_text": "70,000"}, [])
    assert r["verdict"] == "uncheckable" and r["reason"] == "no_viewer"


def test_r6_partial_measurement():
    v = view_for(synthetic_routes({"en": {"train": 200_000}}, partial=True), "x/y")
    assert check(v, {"quote": "10K<n<100K", "claim_type": "size_category", "category": "10K<n<100K"}, [])["verdict"] == "contradicted"
    r = check(v, {"quote": "about 1M rows", "claim_type": "row_count", "number_text": "about 1M"}, [])
    assert r["verdict"] == "uncheckable" and r["reason"] == "partial_measurement"


def test_gated_dataset_is_uncheckable():
    routes = synthetic_routes({"default": {"train": 10}})
    routes[("meta", None)] = (200, {"sha": "abc", "gated": "auto"})
    r = check(view_for(routes, "x/y"), {"quote": "10 rows", "claim_type": "row_count", "number_text": "10"}, [])
    assert r == {"verdict": "uncheckable", "reason": "gated", "readings": []}


def test_total_disk_used_is_original_plus_memory():
    # synthetic_routes: original 1000 B, memory 2000 B -> total 3000 B
    v = view_for(synthetic_routes({"default": {"train": 10}}), "x/y")
    r = check(v, {"quote": "Total amount of disk used: 0.003 MB", "claim_type": "file_size", "number_text": "0.003 MB", "size_kind": "total"}, [])
    assert r["verdict"] == "supported"


def test_partial_file_size_below_claim_is_uncheckable_not_contradicted():
    v = view_for(synthetic_routes({"en": {"train": 10}}, partial=True), "x/y")
    r = check(v, {"quote": "en: 305GB", "claim_type": "file_size", "number_text": "305GB", "size_kind": "generated"}, [])
    assert r["verdict"] == "uncheckable" and r["reason"] == "partial_measurement"


def test_contradicted_plus_unmeasured_reading_is_uncheckable():
    from cvr.checks import combine

    assert combine([{"verdict": "contradicted"}, {"verdict": "uncheckable"}]) == "uncheckable"
    assert combine([{"verdict": "contradicted"}, {"verdict": "contradicted"}]) == "contradicted"
    assert combine([{"verdict": "supported"}, {"verdict": "contradicted"}]) == "ambiguous"


def test_whole_dataset_row_count_uses_the_total_only():
    v = view_for(synthetic_routes({"a": {"train": 60_000}, "b": {"train": 51_718}}), "x/y")
    r = check(v, {"quote": "covering 110,000+ tweets", "claim_type": "row_count", "number_text": "110,000+"}, [])
    assert r["verdict"] == "supported" and len(r["readings"]) == 1


# Phase 2 feature: second look before "contradicted"
def test_second_look_finds_the_number_in_another_scope(cifar_routes):
    # Phase 1 run: "60000" was checked against the train split (50,000) and reported contradicted.
    r = check(view_for(cifar_routes), {"quote": "consists of 60000 32x32 colour images", "claim_type": "row_count", "split": "train",
                                       "number_text": "60000"}, [])
    assert r["verdict"] == "ambiguous"
    assert "total rows across all configs" in r["second_look"]["matches"]


def test_second_look_finds_a_single_class_count(cifar_routes):
    r = check(view_for(cifar_routes), {"quote": "exactly 1000 per class", "claim_type": "label_counts", "number_text": "1000"}, [])
    # summed over splits every class has 6,000; 1,000 is each class in the test split
    assert r["verdict"] == "ambiguous"
    assert any("/test" in m for m in r["second_look"]["matches"])


def test_second_look_keeps_real_contradictions(cifar_routes):
    r = check(view_for(cifar_routes), {"quote": "There are 50001 training images", "claim_type": "row_count", "split": "train",
                                       "number_text": "50001"}, [])
    assert r["verdict"] == "contradicted" and "second_look" not in r
    r = check(view_for(cifar_routes), {"quote": 'dataset[0]["image"]', "claim_type": "columns", "names": ["image"]}, [])
    assert r["verdict"] == "contradicted"


def test_second_look_column_case(cifar_routes):
    r = check(view_for(cifar_routes), {"quote": "**Img** and **Label**", "claim_type": "columns", "names": ["Img", "Label"]}, [])
    assert r["verdict"] == "ambiguous"


def test_second_look_skips_approximate_claims(cifar_routes):
    r = check(view_for(cifar_routes), {"quote": "about 1000 images", "claim_type": "row_count", "split": "train",
                                       "number_text": "about 1000"}, [])
    assert r["verdict"] == "contradicted"


# Phase 2 bug fix: argument shapes seen in the Phase 1 logs
def test_size_category_taken_from_the_quote_when_missing(cifar_routes):
    r = check(view_for(cifar_routes), {"quote": "size_categories:\n- 10K<n<100K", "claim_type": "size_category"}, [])
    assert r["verdict"] == "supported"
