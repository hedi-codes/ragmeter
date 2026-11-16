"""Every expected number here is worked out by hand in the comment next to it."""
import math

import pytest

from ragmeter import (
    evaluate,
    first_relevant_rank,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)

# One question with 1 correct page, found at rank 3. "x" pages are wrong.
ONE = (["x1", "x2", "cors", "x3", "x4"], {"cors"})


def test_first_relevant_rank():
    assert first_relevant_rank(*ONE, k=5) == 3
    assert first_relevant_rank(*ONE, k=2) is None  # rank 3 is outside the top 2


def test_hit():
    assert hit_at_k(*ONE, k=5) == 1.0
    assert hit_at_k(*ONE, k=2) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank_at_k(*ONE, k=5) == pytest.approx(1 / 3)
    assert reciprocal_rank_at_k(*ONE, k=2) == 0.0


def test_precision_counts_repeats():
    # 2 of the 5 slots are chunks from the right page.
    retrieved = ["cors", "x1", "cors", "x2", "x3"]
    assert precision_at_k(retrieved, {"cors"}, k=5) == pytest.approx(2 / 5)


def test_precision_short_list_still_divides_by_k():
    assert precision_at_k(["cors"], {"cors"}, k=5) == pytest.approx(1 / 5)


def test_recall_two_pages():
    # Q4 style: 2 correct pages, only 1 found.
    retrieved = ["response-model", "x1", "response-model", "x2", "x3"]
    assert recall_at_k(retrieved, {"response-model", "extra-models"}, k=5) == 0.5


def test_ndcg_one_page_equals_discount():
    # 1 relevant page at rank 3: DCG = 1/log2(4) = 0.5, IDCG = 1/log2(2) = 1, NDCG = 0.5
    assert ndcg_at_k(*ONE, k=5) == pytest.approx(0.5)


def test_ndcg_perfect_and_miss():
    assert ndcg_at_k(["cors", "x1"], {"cors"}, k=5) == 1.0
    assert ndcg_at_k(["x1", "x2"], {"cors"}, k=5) == 0.0


def test_ndcg_repeats_do_not_add_gain():
    # Same page 5 times is still 1 relevant page at rank 1: NDCG = 1, not more.
    assert ndcg_at_k(["cors"] * 5, {"cors"}, k=5) == 1.0


def test_ndcg_evidently_example():
    # Evidently AI "NDCG" page, binary list [1, 0, 1, 1, 0] at K = 3: DCG = 1 + 0 + 0.5 = 1.5
    # 3 relevant items, so IDCG = 1 + 1/log2(3) + 1/log2(4) = 1 + 0.6309 + 0.5 = 2.1309
    retrieved = ["a", "x", "b", "c", "y"]
    expected = 1.5 / (1 + 1 / math.log2(3) + 0.5)
    assert ndcg_at_k(retrieved, {"a", "b", "c"}, k=3) == pytest.approx(expected)
    assert expected == pytest.approx(0.7039, abs=1e-4)


def test_mrr_and_ndcg_differ_with_two_pages():
    # Both pages found at ranks 1 and 2 vs only one at rank 1: MRR is 1.0 both times, NDCG is not.
    both = ["a", "b", "x"]
    one = ["a", "x", "y"]
    rel = {"a", "b"}
    assert reciprocal_rank_at_k(both, rel, k=3) == reciprocal_rank_at_k(one, rel, k=3) == 1.0
    assert ndcg_at_k(both, rel, k=3) == 1.0
    # one: DCG = 1, IDCG = 1 + 1/log2(3) = 1.6309, NDCG = 0.613
    assert ndcg_at_k(one, rel, k=3) == pytest.approx(0.6131, abs=1e-4)


def test_evaluate_averages():
    # Q1 hit at rank 1, Q2 hit at rank 4, Q3 miss (Friday's self-check style numbers).
    runs = [
        (["a", "x", "x", "x", "x"], {"a"}),
        (["x", "x", "x", "b", "x"], {"b"}),
        (["x", "x", "x", "x", "x"], {"c"}),
    ]
    s = evaluate(runs, k=5)
    assert s["n"] == 3
    assert s["hit_rate"] == pytest.approx(2 / 3)
    assert s["mrr"] == pytest.approx((1 + 0.25 + 0) / 3)  # 0.417


@pytest.mark.parametrize("fn", [hit_at_k, reciprocal_rank_at_k, precision_at_k, recall_at_k, ndcg_at_k])
def test_bad_inputs(fn):
    with pytest.raises(ValueError):
        fn(["a"], set(), k=5)  # a question without labels is a bug, not a miss
    with pytest.raises(ValueError):
        fn(["a"], {"a"}, k=0)


def test_evaluate_empty():
    with pytest.raises(ValueError):
        evaluate([], k=5)
