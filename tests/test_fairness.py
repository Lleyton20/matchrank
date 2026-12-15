import pytest

from matchrank.data import generate_dataset
from matchrank.fairness import (
    experience_band, fairness_report, group_gaps, slice_metrics,
    threshold_sweep,
)
from matchrank.model import train_and_evaluate


def test_slice_metrics_hand_computed():
    # Group A: labels 1,1,0 with scores .9,.4,.8 at threshold .5
    #   -> TP=1, FN=1, FP=1, TN=0
    # Group B: labels 0,0,1 with scores .1,.2,.7
    #   -> TP=1, FN=0, FP=0, TN=2
    labels = [1, 1, 0, 0, 0, 1]
    scores = [0.9, 0.4, 0.8, 0.1, 0.2, 0.7]
    groups = ["A", "A", "A", "B", "B", "B"]
    slices = slice_metrics(labels, scores, groups, threshold=0.5)
    a, b = slices["A"], slices["B"]
    assert a["pairs"] == 3 and b["pairs"] == 3
    assert a["precision"] == pytest.approx(0.5)
    assert a["recall_tpr"] == pytest.approx(0.5)
    assert a["miss_rate"] == pytest.approx(0.5)
    assert a["fpr"] == pytest.approx(1.0)
    assert a["selection_rate"] == pytest.approx(2 / 3)
    assert a["false_negatives"] == 1 and a["false_positives"] == 1
    assert b["precision"] == pytest.approx(1.0)
    assert b["recall_tpr"] == pytest.approx(1.0)
    assert b["fpr"] == pytest.approx(0.0)
    assert b["selection_rate"] == pytest.approx(1 / 3)


def test_slice_metrics_empty_denominators_are_none_not_zero():
    # No positives at all -> recall/miss rate undefined; no predicted
    # positives -> precision undefined. None, never a misleading 0.
    slices = slice_metrics([0, 0], [0.1, 0.2], ["A", "A"], threshold=0.5)
    a = slices["A"]
    assert a["recall_tpr"] is None and a["miss_rate"] is None
    assert a["precision"] is None and a["f1"] is None
    assert a["fpr"] == pytest.approx(0.0)
    assert a["selection_rate"] == pytest.approx(0.0)


def test_slice_metrics_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        slice_metrics([1, 0], [0.9], ["A", "A"])


def test_group_gaps_equal_groups_have_zero_gap():
    slices = slice_metrics([1, 0, 1, 0], [0.9, 0.1, 0.9, 0.1],
                           ["A", "A", "B", "B"], threshold=0.5)
    gaps = group_gaps(slices)
    assert gaps["selection_rate"]["gap"] == pytest.approx(0.0)
    assert gaps["recall_tpr"]["gap"] == pytest.approx(0.0)


def test_group_gaps_names_the_outlier_groups():
    slices = slice_metrics([1, 1, 0, 0], [0.9, 0.9, 0.1, 0.1],
                           ["seen", "seen", "missed", "missed"],
                           threshold=0.5)
    # "missed" group has no positives, so recall gap is not measurable
    # there; selection-rate gap is 1.0 with "seen" highest.
    gap = group_gaps(slices)["selection_rate"]
    assert gap["gap"] == pytest.approx(1.0)
    assert gap["highest_group"] == "seen"
    assert gap["lowest_group"] == "missed"


def test_threshold_sweep_tradeoff_is_monotonic():
    labels = [1, 1, 1, 0, 0, 0]
    scores = [0.95, 0.65, 0.35, 0.85, 0.45, 0.15]
    sweep = threshold_sweep(labels, scores,
                            thresholds=(0.3, 0.5, 0.7, 0.9))
    recalls = [row["recall_tpr"] for row in sweep]
    selections = [row["selection_rate"] for row in sweep]
    fps = [row["false_positives"] for row in sweep]
    assert recalls == sorted(recalls, reverse=True)
    assert selections == sorted(selections, reverse=True)
    assert fps == sorted(fps, reverse=True)
    # Hand-check the 0.5 row: TP=2 (.95,.65), FP=1 (.85), FN=1 (.35).
    mid = sweep[1]
    assert mid["threshold"] == 0.5
    assert mid["precision"] == pytest.approx(2 / 3)
    assert mid["recall_tpr"] == pytest.approx(2 / 3)
    assert mid["false_negatives"] == 1 and mid["false_positives"] == 1


def test_experience_band_boundaries():
    assert experience_band(0.5) == "junior (<2y)"
    assert experience_band(2.0) == "mid (2-5y)"
    assert experience_band(4.9) == "mid (2-5y)"
    assert experience_band(5.0) == "senior (5y+)"


@pytest.fixture(scope="module")
def report():
    ds = generate_dataset(seed=42, n_jobs=200, n_candidates=300,
                          jobs_per_candidate=30)
    _model, trained = train_and_evaluate(dataset=ds)
    return trained["fairness"]


def test_fairness_report_covers_real_slices(report):
    for grouping in ("by_degree", "by_experience_band", "by_candidate_domain"):
        slices = report[grouping]
        assert slices, grouping
        total = sum(m["pairs"] for m in slices.values())
        assert total == report["threshold_sweep"][0]["pairs"]
        for metrics in slices.values():
            for rate in ("selection_rate", "positive_rate", "mean_score"):
                assert 0.0 <= metrics[rate] <= 1.0
    assert set(report["by_experience_band"]) == {
        "junior (<2y)", "mid (2-5y)", "senior (5y+)"}
    assert "protected" in report["note"]  # honesty note travels with data


def test_fairness_report_gaps_and_sweep_are_consistent(report):
    for grouping_gaps in report["gaps"].values():
        for entry in grouping_gaps.values():
            assert 0.0 <= entry["gap"] <= 1.0
    sweep = report["threshold_sweep"]
    assert [row["threshold"] for row in sweep] == [0.3, 0.4, 0.5, 0.6, 0.7]
    recalls = [row["recall_tpr"] for row in sweep]
    assert recalls == sorted(recalls, reverse=True)
