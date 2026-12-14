import math

import pytest

from matchrank.metrics import (
    calibration_bins, dcg_at_k, expected_calibration_error, ndcg_at_k,
    precision_at_k, ranking_metrics, recall_at_k, roc_auc,
)


def test_precision_at_k_hand_computed():
    # grades [3,0,2,1,2]: relevant (>=2) at ranks 1,3,5
    assert precision_at_k([3, 0, 2, 1, 2], 5) == pytest.approx(3 / 5)
    assert precision_at_k([3, 0, 2, 1, 2], 2) == pytest.approx(1 / 2)
    assert precision_at_k([0, 1], 5) == 0.0  # k larger than list


def test_recall_at_k_hand_computed():
    assert recall_at_k([3, 0, 2, 1, 2], 3, total_relevant=3) == pytest.approx(2 / 3)
    assert recall_at_k([3, 0, 2], 3, total_relevant=0) == 0.0


def test_ndcg_perfect_and_reversed():
    assert ndcg_at_k([3, 2, 1, 0], 4) == pytest.approx(1.0)
    reversed_ndcg = ndcg_at_k([0, 1, 2, 3], 4)
    assert 0.0 < reversed_ndcg < 0.7
    assert ndcg_at_k([0, 0, 0], 3) == 0.0


def test_dcg_hand_computed():
    # (2^3-1)/log2(2) + (2^1-1)/log2(3) = 7 + 1/log2(3)
    assert dcg_at_k([3, 1], 2) == pytest.approx(7 + 1 / math.log2(3))


def test_roc_auc_perfect_random_and_ties():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)  # tie
    # one inversion out of 4 pos-neg pairs -> 0.75
    assert roc_auc([0, 0, 1, 1], [0.1, 0.85, 0.8, 0.9]) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        roc_auc([1, 1], [0.1, 0.2])


def test_calibration_bins_and_ece():
    labels = [0, 0, 1, 1]
    probs = [0.05, 0.15, 0.85, 0.95]
    bins = calibration_bins(labels, probs, n_bins=10)
    assert sum(b["count"] for b in bins) == 4
    perfect_ece = expected_calibration_error([0, 1], [0.0, 1.0])
    assert perfect_ece == pytest.approx(0.0)
    assert expected_calibration_error(labels, probs) > 0


def test_ranking_metrics_averages_over_candidates():
    pairs = {
        "a": [(3, 0.9), (0, 0.1), (2, 0.8)],   # ranked 3,2,0
        "b": [(0, 0.9), (3, 0.1)],             # ranked 0,3
    }
    out = ranking_metrics(pairs, ks=(2,))
    assert out["precision@2"] == pytest.approx((1.0 + 0.5) / 2)
    assert out["candidates_scored"] == 2
