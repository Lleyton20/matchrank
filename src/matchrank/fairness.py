"""Slice metrics and threshold analysis for the held-out test split.

Why this exists: an overall NDCG/AUC can hide a model that works well for
one kind of candidate and badly for another. This module measures the
model separately on slices of the test pairs — by the candidate's degree,
experience band, and domain — and sweeps the decision threshold so the
precision/recall trade-off is a measured choice, not a default 0.5.

Honesty note (also in the README): the synthetic data has **no protected
attributes** (no race, gender, age, …), so this is *not* a protected-class
fairness audit and must not be described as one. It is the slice/threshold
methodology, run on the candidate attributes the data actually has. A
real hiring tool would need protected-group testing — with the legal and
ethical handling that requires — before any production use.

All metrics are computed from scratch from confusion counts, the same
way ``metrics.py`` hand-builds the ranking metrics, so every number can
be explained line by line. Rates with an empty denominator are ``None``,
never silently 0: "no positives in this slice" is different from
"the model missed every positive in this slice".
"""

from __future__ import annotations


def _confusion(labels: list[int], scores: list[float],
               threshold: float) -> dict[str, int]:
    tp = fp = tn = fn = 0
    for y, s in zip(labels, scores):
        predicted = s >= threshold
        if predicted and y == 1:
            tp += 1
        elif predicted:
            fp += 1
        elif y == 1:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _rates(labels: list[int], scores: list[float], threshold: float) -> dict:
    """Confusion counts + derived rates for one set of pairs."""
    c = _confusion(labels, scores, threshold)
    n = len(labels)
    predicted_pos = c["tp"] + c["fp"]
    actual_pos = c["tp"] + c["fn"]
    actual_neg = c["fp"] + c["tn"]
    precision = c["tp"] / predicted_pos if predicted_pos else None
    recall = c["tp"] / actual_pos if actual_pos else None
    fpr = c["fp"] / actual_neg if actual_neg else None
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "pairs": n,
        "positive_rate": (sum(labels) / n) if n else None,
        "mean_score": (sum(scores) / n) if n else None,
        "selection_rate": (predicted_pos / n) if n else None,
        "precision": precision,
        "recall_tpr": recall,
        "miss_rate": (1.0 - recall) if recall is not None else None,
        "fpr": fpr,
        "f1": f1,
        "false_negatives": c["fn"],
        "false_positives": c["fp"],
    }


def slice_metrics(labels: list[int], scores: list[float],
                  groups: list[str], threshold: float = 0.5) -> dict[str, dict]:
    """Per-group rates at one threshold. Groups with no pairs are omitted."""
    if not (len(labels) == len(scores) == len(groups)):
        raise ValueError("labels, scores and groups must have equal length")
    by_group: dict[str, tuple[list[int], list[float]]] = {}
    for y, s, g in zip(labels, scores, groups):
        bucket = by_group.setdefault(g, ([], []))
        bucket[0].append(y)
        bucket[1].append(float(s))
    return {
        group: _rates(ys, ss, threshold)
        for group, (ys, ss) in sorted(by_group.items())
    }


def group_gaps(slices: dict[str, dict]) -> dict[str, dict]:
    """Largest gap (max − min) across groups for each headline rate.

    ``selection_rate`` gap is the demographic-parity-style difference and
    ``recall_tpr`` gap the equal-opportunity-style difference — named
    "style" because these slices are degree/experience/domain, not
    protected groups. Groups where a rate is ``None`` are skipped for
    that rate; a rate with fewer than two measurable groups is omitted.
    """
    gaps: dict[str, dict] = {}
    for rate in ("selection_rate", "recall_tpr", "fpr", "precision"):
        measured = {g: m[rate] for g, m in slices.items() if m[rate] is not None}
        if len(measured) < 2:
            continue
        high = max(measured, key=lambda g: measured[g])
        low = min(measured, key=lambda g: measured[g])
        gaps[rate] = {
            "gap": measured[high] - measured[low],
            "highest_group": high,
            "lowest_group": low,
        }
    return gaps


def threshold_sweep(labels: list[int], scores: list[float],
                    thresholds: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7),
                    ) -> list[dict]:
    """Overall rates at each candidate threshold, in threshold order.

    As the threshold rises, selection rate and recall can only fall and
    false positives can only shrink — the sweep makes the cost of each
    step explicit so a product can pick its operating point on purpose.
    """
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have equal length")
    return [
        {"threshold": t, **_rates(labels, [float(s) for s in scores], t)}
        for t in thresholds
    ]


def experience_band(years: float) -> str:
    if years < 2:
        return "junior (<2y)"
    if years < 5:
        return "mid (2-5y)"
    return "senior (5y+)"


def fairness_report(test_rows: list[tuple], scores,
                    threshold: float = 0.5) -> dict:
    """Full slice + threshold report for held-out test rows.

    ``test_rows`` are ``(candidate, job, grade, label)`` tuples as built
    by :func:`matchrank.features.pairs_for_split`; ``scores`` are the
    model's probabilities for the same rows, in the same order.
    """
    labels = [r[3] for r in test_rows]
    flat_scores = [float(s) for s in scores]
    groupings = {
        "by_degree": [r[0].degree for r in test_rows],
        "by_experience_band": [experience_band(r[0].years_experience)
                               for r in test_rows],
        "by_candidate_domain": [r[0].domain for r in test_rows],
    }
    report: dict = {"threshold": threshold}
    gaps: dict = {}
    for name, groups in groupings.items():
        slices = slice_metrics(labels, flat_scores, groups, threshold)
        report[name] = slices
        gaps[name] = group_gaps(slices)
    report["gaps"] = gaps
    report["threshold_sweep"] = threshold_sweep(labels, flat_scores)
    report["note"] = (
        "Slices are degree / experience band / candidate domain from "
        "synthetic data. The data has no protected attributes, so this "
        "is slice methodology, not a protected-class fairness audit."
    )
    return report
