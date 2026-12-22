import numpy as np
import pytest

from matchrank.data import generate_dataset
from matchrank.model import train_and_evaluate
from matchrank.ranking import (
    ListwiseRanker, PairwiseLogisticRanker, build_pairwise_differences,
    listwise_loss, listwise_targets,
)


def test_pairwise_differences_exclude_equal_grades_and_are_antisymmetric():
    X = np.array([[3.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    X_pair, y = build_pairwise_differences(X, [3, 3, 1], ["a", "a", "a"])
    # Only preferences: both grade-3 rows over the grade-1 row = 2 prefs,
    # each mirrored -> 4 rows.
    assert len(y) == 4
    assert y.tolist().count(1) == 2 and y.tolist().count(0) == 2
    for row, label in zip(X_pair, y):
        mirror_label = 0 if label == 1 else 1
        assert any(np.allclose(-row, other) and other_label == mirror_label
                   for other, other_label in zip(X_pair, y))


def test_pairwise_differences_never_cross_candidates():
    X = np.array([[5.0], [0.0], [5.0], [0.0]])
    X_pair, y = build_pairwise_differences(X, [3, 0, 0, 3], ["a", "a", "b", "b"])
    # a: 5>0 one pref; b: 0<3 one pref (second row pair) -> 2 prefs mirrored.
    assert len(y) == 4
    assert set(np.abs(X_pair).ravel().tolist()) == {5.0}


def test_pairwise_cap_is_respected():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 2))
    grades = list(range(20))
    X_pair, y = build_pairwise_differences(
        X, grades, ["a"] * 20, max_pairs_per_candidate=10)
    assert len(y) == 20  # 10 prefs, mirrored
    with pytest.raises(ValueError):
        build_pairwise_differences(X, grades, ["a"] * 20,
                                   max_pairs_per_candidate=0)
    with pytest.raises(ValueError):
        build_pairwise_differences(X, grades[:-1], ["a"] * 20)


def test_ranker_learns_a_separable_preference():
    # Grade is a deterministic function of feature 0; feature 1 is noise.
    rng = np.random.default_rng(3)
    rows, grades, groups = [], [], []
    for cand in range(30):
        for _ in range(8):
            x0 = rng.uniform(0, 3)
            rows.append([x0, rng.normal()])
            grades.append(int(x0))
            groups.append(f"c{cand}")
    ranker = PairwiseLogisticRanker().fit(np.array(rows), grades, groups)
    assert ranker.weights[0] > 0
    scores = ranker.decision_function(np.array([[2.9, 0.0], [0.1, 0.0]]))
    assert scores[0] > scores[1]
    # Squashed scores stay in (0, 1) and preserve the order.
    probs = ranker.predict_proba(np.array([[2.9, 0.0], [0.1, 0.0]]))[:, 1]
    assert np.all((probs > 0) & (probs < 1)) and probs[0] > probs[1]


def test_ranker_refuses_no_preference_data_and_unfitted_use():
    with pytest.raises(ValueError):
        PairwiseLogisticRanker().fit(
            np.array([[1.0], [2.0]]), [1, 1], ["a", "a"])
    with pytest.raises(RuntimeError):
        PairwiseLogisticRanker().decision_function(np.array([[1.0]]))


def test_listwise_targets_sum_to_one_and_favour_higher_grades():
    target = listwise_targets([0, 1, 3])
    assert target.sum() == pytest.approx(1.0)
    assert target[2] > target[1] > target[0]
    assert listwise_targets([2, 2]).tolist() == pytest.approx([0.5, 0.5])
    with pytest.raises(ValueError):
        listwise_targets([])


def test_listwise_loss_is_lower_for_correct_ordering():
    X = np.array([[3.0], [2.0], [1.0], [0.0]])
    grades, groups = [3, 2, 1, 0], ["a"] * 4
    good = listwise_loss(X, grades, groups, np.array([1.0]))
    bad = listwise_loss(X, grades, groups, np.array([-1.0]))
    zero = listwise_loss(X, grades, groups, np.array([0.0]))
    assert good < zero < bad
    with pytest.raises(ValueError):
        listwise_loss(X, grades[:-1], groups, np.array([1.0]))


def test_listwise_ranker_learns_and_reduces_loss():
    rng = np.random.default_rng(3)
    rows, grades, groups = [], [], []
    for cand in range(30):
        for _ in range(8):
            x0 = rng.uniform(0, 3)
            rows.append([x0, rng.normal()])
            grades.append(int(x0))
            groups.append(f"c{cand}")
    ranker = ListwiseRanker(epochs=200).fit(np.array(rows), grades, groups)
    assert ranker.n_groups_ == 30
    assert ranker.final_loss_ < ranker.initial_loss_
    assert ranker.weights[0] > 0
    scores = ranker.decision_function(np.array([[2.9, 0.0], [0.1, 0.0]]))
    assert scores[0] > scores[1]
    probs = ranker.predict_proba(np.array([[2.9, 0.0], [0.1, 0.0]]))[:, 1]
    assert np.all((probs > 0) & (probs < 1)) and probs[0] > probs[1]


def test_listwise_ranker_refuses_degenerate_data_and_unfitted_use():
    with pytest.raises(ValueError):
        ListwiseRanker().fit(np.array([[1.0], [2.0]]), [1, 1], ["a", "a"])
    with pytest.raises(ValueError):
        ListwiseRanker(epochs=0)
    with pytest.raises(RuntimeError):
        ListwiseRanker().decision_function(np.array([[1.0]]))


@pytest.fixture(scope="module")
def ltr_report():
    ds = generate_dataset(seed=42, n_jobs=200, n_candidates=300,
                          jobs_per_candidate=30)
    _model, report = train_and_evaluate(dataset=ds)
    return report


def test_training_report_includes_ltr_comparison(ltr_report):
    ltr = ltr_report["learning_to_rank"]
    assert ltr["algorithm"] == "pairwise_logistic_ranker"
    assert ltr["training_preference_pairs"] > 0
    for split in ("validation_metrics", "test_metrics"):
        assert 0.0 <= ltr[split]["ndcg@10"] <= 1.0
    # The pairwise ranker must at least beat the keyword baseline on the
    # held-out ranking metric it was trained for.
    assert ltr["test_metrics"]["ndcg@10"] > ltr_report["baseline"]["ndcg@10"]


def test_training_report_includes_listwise_comparison(ltr_report):
    lw = ltr_report["listwise_ranking"]
    assert lw["algorithm"] == "listnet_listwise_ranker"
    assert lw["training_groups"] > 0
    assert lw["final_loss"] < lw["initial_loss"]
    for split in ("validation_metrics", "test_metrics"):
        assert 0.0 <= lw[split]["ndcg@10"] <= 1.0
    assert lw["test_metrics"]["ndcg@10"] > ltr_report["baseline"]["ndcg@10"]
