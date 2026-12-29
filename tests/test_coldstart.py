"""Cold-start job split + evaluation: held-out jobs are truly unseen."""

import pytest

from matchrank.coldstart import cold_start_evaluation, split_jobs
from matchrank.data import generate_dataset
from matchrank.features import pairs_for_split, split_candidates


def test_split_jobs_is_deterministic_disjoint_and_sized():
    ids = [f"job-{i:04d}" for i in range(100)]
    seen_a, cold_a = split_jobs(ids)
    seen_b, cold_b = split_jobs(ids)
    assert (seen_a, cold_a) == (seen_b, cold_b)
    assert seen_a.isdisjoint(cold_a)
    assert seen_a | cold_a == set(ids)
    assert len(cold_a) == 20  # 20% of 100


def test_split_jobs_rejects_bad_inputs():
    with pytest.raises(ValueError):
        split_jobs(["job-0000"], fraction=0.2)
    with pytest.raises(ValueError):
        split_jobs(["a", "b"], fraction=0.0)
    with pytest.raises(ValueError):
        split_jobs(["a", "b"], fraction=1.0)


@pytest.fixture(scope="module")
def small_dataset():
    return generate_dataset(seed=42, n_jobs=100, n_candidates=120,
                            jobs_per_candidate=20)


@pytest.fixture(scope="module")
def cold_report(small_dataset):
    return cold_start_evaluation(small_dataset)


def test_cold_evaluation_partitions_every_test_pair(small_dataset, cold_report):
    splits = split_candidates([c.candidate_id for c in small_dataset.candidates])
    n_test = len(pairs_for_split(small_dataset, splits["test"]))
    seen = cold_report["seen_job_test_metrics"]["pairs"]
    cold = cold_report["cold_job_test_metrics"]["pairs"]
    assert cold > 0 and seen > 0
    assert seen + cold == n_test
    assert cold_report["n_jobs_seen"] + cold_report["n_jobs_held_out"] == 100
    assert len(cold_report["held_out_job_ids"]) == cold_report["n_jobs_held_out"]


def test_cold_evaluation_trains_on_seen_jobs_only(small_dataset, cold_report):
    # Each candidate has 20 pairs; with ~20% of jobs cold, the seen-only
    # training set must be strictly smaller than the full training split.
    splits = split_candidates([c.candidate_id for c in small_dataset.candidates])
    full_train = len(pairs_for_split(small_dataset, splits["train"]))
    assert 0 < cold_report["training_pairs_seen_jobs_only"] < full_train


def test_cold_evaluation_metrics_are_valid_and_beat_baseline(cold_report):
    for key in ("seen_job_test_metrics", "cold_job_test_metrics",
                "cold_job_baseline_metrics"):
        metrics = cold_report[key]
        for name in ("ndcg@10", "precision@10", "roc_auc"):
            assert 0.0 <= metrics[name] <= 1.0
    cold = cold_report["cold_job_test_metrics"]["ndcg@10"]
    baseline = cold_report["cold_job_baseline_metrics"]["ndcg@10"]
    assert cold > baseline
    gap = cold_report["ndcg@10_gap_seen_minus_cold"]
    assert gap == pytest.approx(
        cold_report["seen_job_test_metrics"]["ndcg@10"] - cold, abs=1e-9)
    auc_gap = cold_report["roc_auc_gap_seen_minus_cold"]
    assert auc_gap == pytest.approx(
        cold_report["seen_job_test_metrics"]["roc_auc"]
        - cold_report["cold_job_test_metrics"]["roc_auc"], abs=1e-9)


def test_train_report_and_metadata_carry_cold_start(small_dataset):
    from matchrank.model import train_and_evaluate

    model, report = train_and_evaluate(dataset=small_dataset)
    assert report["cold_start"]["n_jobs_held_out"] == 20
    assert model.metadata["cold_start_jobs"] == report["cold_start"]
