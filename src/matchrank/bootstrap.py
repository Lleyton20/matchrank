"""Candidate-cluster bootstrap confidence intervals for test metrics.

Pairs that share a candidate are not independent — one candidate's 40
pairs rise and fall together — so resampling individual pairs would
understate uncertainty. This module resamples *candidates* (clusters)
with replacement, keeping every selected candidate's pairs together,
and recomputes the headline metrics on each resample. The percentile
interval over the replicates is the confidence interval.

When baseline scores are supplied, the same resampled candidates are
scored by both systems, giving a *paired* interval for the
model-minus-baseline difference — the honest way to ask whether the
headline gap (e.g. NDCG@10 0.917 vs 0.853) is distinguishable from
resampling noise on this test set. It says nothing about new data from
a different distribution; that is what the cold-start check is for.
"""

from __future__ import annotations

import numpy as np

from .metrics import ranking_metrics, roc_auc

_METRICS = ("ndcg@10", "precision@10", "roc_auc")


def _summarise(values: list[float], estimate: float, confidence: float) -> dict:
    """Percentile interval + standard error for one metric's replicates."""
    arr = np.asarray(values, dtype=float)
    tail = (1.0 - confidence) / 2.0
    return {
        "estimate": float(estimate),
        "ci_low": float(np.quantile(arr, tail)),
        "ci_high": float(np.quantile(arr, 1.0 - tail)),
        "std_error": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "replicates": int(len(arr)),
    }


def bootstrap_metrics(rows: list[tuple], model_scores,
                      baseline_scores=None, n_boot: int = 200,
                      seed: int = 123, confidence: float = 0.95) -> dict:
    """Cluster-bootstrap CIs for the served model's test metrics.

    ``rows`` are (candidate, job, grade, label) test tuples and
    ``model_scores`` / ``baseline_scores`` are the aligned per-row
    scores. Candidates are resampled with replacement (same number of
    candidates per replicate); a replicate whose resampled pairs lack
    either class — where ROC-AUC is undefined — is skipped and counted.
    """
    if not rows:
        raise ValueError("rows must be non-empty")
    model_scores = [float(s) for s in model_scores]
    if len(model_scores) != len(rows):
        raise ValueError("model_scores must align with rows")
    if baseline_scores is not None:
        baseline_scores = [float(s) for s in baseline_scores]
        if len(baseline_scores) != len(rows):
            raise ValueError("baseline_scores must align with rows")
    if n_boot < 10:
        raise ValueError("n_boot must be at least 10")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    # Group row indexes by candidate once; replicates reuse the groups.
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(row[0].candidate_id, []).append(i)
    candidate_ids = sorted(groups)
    if len(candidate_ids) < 2:
        raise ValueError("need at least 2 candidates to bootstrap")

    def evaluate(sampled_ids: list[str], scores: list[float]) -> dict | None:
        by_candidate: dict[str, list[tuple[int, float]]] = {}
        labels: list[int] = []
        picked: list[float] = []
        for draw, cid in enumerate(sampled_ids):
            items = []
            for i in groups[cid]:
                items.append((rows[i][2], scores[i]))
                labels.append(rows[i][3])
                picked.append(scores[i])
            by_candidate[f"{cid}#{draw}"] = items
        if len(set(labels)) < 2:
            return None  # ROC-AUC undefined on a single-class resample
        out = ranking_metrics(by_candidate)
        out["roc_auc"] = roc_auc(labels, picked)
        return out

    full_model = evaluate(candidate_ids, model_scores)
    if full_model is None:
        raise ValueError("test rows must contain both classes")
    full_baseline = (evaluate(candidate_ids, baseline_scores)
                     if baseline_scores is not None else None)

    rng = np.random.default_rng(seed)
    model_reps: dict[str, list[float]] = {m: [] for m in _METRICS}
    diff_reps: dict[str, list[float]] = {m: [] for m in _METRICS}
    skipped = 0
    for _ in range(n_boot):
        sampled = [candidate_ids[i]
                   for i in rng.integers(0, len(candidate_ids),
                                         size=len(candidate_ids))]
        rep_model = evaluate(sampled, model_scores)
        if rep_model is None:
            skipped += 1
            continue
        for m in _METRICS:
            model_reps[m].append(rep_model[m])
        if baseline_scores is not None:
            rep_base = evaluate(sampled, baseline_scores)
            if rep_base is None:
                continue
            for m in _METRICS:
                diff_reps[m].append(rep_model[m] - rep_base[m])

    result = {
        "method": ("candidate-cluster bootstrap, percentile interval; "
                   "candidates resampled with replacement, all of a "
                   "candidate's pairs kept together"),
        "confidence": confidence,
        "n_boot_requested": n_boot,
        "n_candidates": len(candidate_ids),
        "skipped_replicates": skipped,
        "metrics": {m: _summarise(model_reps[m], full_model[m], confidence)
                    for m in _METRICS},
    }
    if full_baseline is not None:
        # Baseline point estimates only here; the paired difference
        # below is the interpretable comparison, so it gets the interval.
        result["baseline_metrics"] = {
            m: {"estimate": float(full_baseline[m])} for m in _METRICS}
        result["paired_difference_vs_baseline"] = {
            m: _summarise(diff_reps[m],
                          full_model[m] - full_baseline[m], confidence)
            for m in _METRICS}
    return result
