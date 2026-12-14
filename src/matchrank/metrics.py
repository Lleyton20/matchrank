"""Ranking and classification metrics, implemented from scratch.

Implemented by hand (not delegated to sklearn) so every number in the
README can be defended line by line in an interview. Each function is
tested against hand-computed cases.
"""

from __future__ import annotations

import math
from collections import defaultdict


def precision_at_k(ranked_grades: list[int], k: int, relevant_grade: int = 2) -> float:
    """Fraction of the top-k ranked items that are relevant (grade >= 2)."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = ranked_grades[:k]
    if not top:
        return 0.0
    return sum(1 for g in top if g >= relevant_grade) / len(top)


def recall_at_k(ranked_grades: list[int], k: int, total_relevant: int,
                relevant_grade: int = 2) -> float:
    """Fraction of all relevant items that appear in the top-k."""
    if k <= 0:
        raise ValueError("k must be positive")
    if total_relevant <= 0:
        return 0.0
    found = sum(1 for g in ranked_grades[:k] if g >= relevant_grade)
    return found / total_relevant


def dcg_at_k(ranked_grades: list[int], k: int) -> float:
    """Discounted cumulative gain with exponential gain (2^grade - 1)."""
    return sum(
        (2 ** grade - 1) / math.log2(rank + 2)
        for rank, grade in enumerate(ranked_grades[:k])
    )


def ndcg_at_k(ranked_grades: list[int], k: int) -> float:
    """DCG normalized by the ideal ordering of the same grades."""
    ideal = sorted(ranked_grades, reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(ranked_grades, k) / idcg


def roc_auc(labels: list[int], scores: list[float]) -> float:
    """ROC-AUC via the rank (Mann-Whitney) formulation, ties handled."""
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must be non-empty and equal length")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based average rank for ties
        for t in range(i, j + 1):
            ranks[order[t]] = avg_rank
        i = j + 1
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC needs both classes present")
    rank_sum_pos = sum(r for r, y in zip(ranks, labels) if y == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def calibration_bins(labels: list[int], probs: list[float], n_bins: int = 10) -> list[dict]:
    """Reliability table: mean predicted vs observed rate per probability bin."""
    bins: list[dict] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs)
               if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if idx:
            bins.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": len(idx),
                "mean_predicted": sum(probs[i] for i in idx) / len(idx),
                "observed_rate": sum(labels[i] for i in idx) / len(idx),
            })
    return bins


def expected_calibration_error(labels: list[int], probs: list[float],
                               n_bins: int = 10) -> float:
    """Weighted mean |predicted - observed| across bins."""
    if not labels:
        return 0.0
    return sum(
        (b["count"] / len(labels)) * abs(b["mean_predicted"] - b["observed_rate"])
        for b in calibration_bins(labels, probs, n_bins)
    )


def ranking_metrics(pairs_by_candidate: dict[str, list[tuple[int, float]]],
                    ks: tuple[int, ...] = (5, 10)) -> dict[str, float]:
    """Mean P@k / R@k / NDCG@k over candidates.

    Input: candidate_id -> list of (grade, score). Candidates with no
    relevant item are excluded from recall/NDCG denominators by returning
    0 for them in those means only when they cannot score; we instead skip
    them for recall and NDCG (standard practice) and report how many were
    scored.
    """
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for items in pairs_by_candidate.values():
        ranked = [g for g, _ in sorted(items, key=lambda x: x[1], reverse=True)]
        total_relevant = sum(1 for g in ranked if g >= 2)
        for k in ks:
            totals[f"precision@{k}"] += precision_at_k(ranked, k)
            counts[f"precision@{k}"] += 1
            if total_relevant > 0:
                totals[f"recall@{k}"] += recall_at_k(ranked, k, total_relevant)
                counts[f"recall@{k}"] += 1
                totals[f"ndcg@{k}"] += ndcg_at_k(ranked, k)
                counts[f"ndcg@{k}"] += 1
    out = {name: totals[name] / counts[name] for name in totals}
    out["candidates_scored"] = float(counts.get(f"precision@{ks[0]}", 0))
    return out
