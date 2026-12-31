"""Candidate-cluster bootstrap: hand-built fixtures + determinism."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from matchrank.bootstrap import bootstrap_metrics


def _rows(spec):
    """spec: list of (candidate_id, [(grade, label), ...]) -> rows + perfect/reversed scores."""
    rows, perfect, reversed_ = [], [], []
    for cid, pairs in spec:
        cand = SimpleNamespace(candidate_id=cid)
        for grade, label in pairs:
            rows.append((cand, SimpleNamespace(job_id="j"), grade, label))
            perfect.append(grade / 3.0)  # orders every list ideally, AUC 1
            reversed_.append(1.0 - grade / 3.0)
    return rows, perfect, reversed_


SPEC = [
    ("c1", [(3, 1), (2, 1), (0, 0), (1, 0)]),
    ("c2", [(3, 1), (1, 0), (0, 0), (2, 1)]),
    ("c3", [(2, 1), (0, 0), (1, 0), (3, 1)]),
    ("c4", [(0, 0), (3, 1), (2, 1), (1, 0)]),
]


def test_estimate_matches_full_sample_and_perfect_model_ci_is_degenerate():
    rows, perfect, _ = _rows(SPEC)
    out = bootstrap_metrics(rows, perfect, n_boot=50, seed=7)
    assert out["n_candidates"] == 4
    assert out["skipped_replicates"] == 0
    for m, expected in (("ndcg@10", 1.0), ("roc_auc", 1.0),
                        ("precision@10", 0.5)):  # 2 of each candidate's 4 pairs relevant
        s = out["metrics"][m]
        assert s["estimate"] == pytest.approx(expected)
        assert s["ci_low"] == pytest.approx(expected)
        assert s["ci_high"] == pytest.approx(expected)
        assert s["replicates"] == 50


def test_paired_difference_perfect_vs_reversed_is_one():
    rows, perfect, reversed_ = _rows(SPEC)
    out = bootstrap_metrics(rows, perfect, baseline_scores=reversed_,
                            n_boot=50, seed=7)
    diff = out["paired_difference_vs_baseline"]["roc_auc"]
    assert diff["estimate"] == pytest.approx(1.0)
    assert diff["ci_low"] == pytest.approx(1.0)
    assert out["baseline_metrics"]["roc_auc"]["estimate"] == pytest.approx(0.0)


def test_deterministic_for_same_seed_and_intervals_are_ordered():
    rows, perfect, _ = _rows(SPEC)
    noisy = [min(1.0, max(0.0, s - 0.15 * (i % 3))) for i, s in enumerate(perfect)]
    a = bootstrap_metrics(rows, noisy, n_boot=50, seed=3)
    b = bootstrap_metrics(rows, noisy, n_boot=50, seed=3)
    assert a == b
    for s in a["metrics"].values():
        assert 0.0 <= s["ci_low"] <= s["estimate"] or s["ci_low"] <= s["ci_high"]
        assert s["ci_low"] <= s["ci_high"] <= 1.0
        assert s["std_error"] >= 0.0


def test_no_baseline_means_no_paired_difference():
    rows, perfect, _ = _rows(SPEC)
    out = bootstrap_metrics(rows, perfect, n_boot=20, seed=1)
    assert "paired_difference_vs_baseline" not in out
    assert "baseline_metrics" not in out


def test_invalid_inputs_refused():
    rows, perfect, _ = _rows(SPEC)
    with pytest.raises(ValueError):
        bootstrap_metrics([], [])
    with pytest.raises(ValueError):
        bootstrap_metrics(rows, perfect[:-1])
    with pytest.raises(ValueError):
        bootstrap_metrics(rows, perfect, baseline_scores=perfect[:-1])
    with pytest.raises(ValueError):
        bootstrap_metrics(rows, perfect, n_boot=5)
    with pytest.raises(ValueError):
        bootstrap_metrics(rows, perfect, confidence=1.0)
    one = [r for r in rows if r[0].candidate_id == "c1"]
    with pytest.raises(ValueError):
        bootstrap_metrics(one, perfect[:4])
