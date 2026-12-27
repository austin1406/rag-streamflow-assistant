"""Unit tests for the hybrid retrieval pieces (no index or model needed)."""
import numpy as np

from rag.retrieval import drop_near_duplicates, reciprocal_rank_fusion, tokenize


def test_tokenize_keeps_decimals_percentages_and_identifiers():
    assert tokenize("R² = 0.954, coverage 54.1% with k_adap") == ["r", "0.954", "coverage", "54.1%", "with", "k", "adap"]


def test_rrf_rewards_ids_found_by_both_lists():
    dense = ["a", "b", "c"]
    keyword = ["b", "d", "e"]
    fused = reciprocal_rank_fusion([dense, keyword])
    assert fused[0] == "b"          # in both lists beats 1st place in only one
    assert set(fused) == {"a", "b", "c", "d", "e"}


def test_rrf_is_deterministic_on_ties():
    assert reciprocal_rank_fusion([["x", "y"], ["y", "x"]]) == ["x", "y"]


def test_dedupe_skips_near_identical_chunks():
    v = {
        "slide_a": np.array([1.0, 0.0]),
        "slide_b": np.array([0.999, 0.0447]),   # same slide in another deck
        "report": np.array([0.6, 0.8]),
    }
    v = {k: x / np.linalg.norm(x) for k, x in v.items()}
    assert drop_near_duplicates(["slide_a", "slide_b", "report"], v, top_k=2) == ["slide_a", "report"]
