"""Drift detection: Population Stability Index (PSI) per feature.

PSI compares a reference distribution (training pairs) with a new batch.
Rule of thumb used in industry: < 0.1 stable, 0.1-0.25 moderate shift,
> 0.25 significant shift worth investigating before trusting predictions.

Usage: python -m matchrank.drift [--shift-ml 4.0]
The demo batch is generated with ML/data roles over-represented, simulating
a traffic mix change, so the report shows real non-zero PSI values.
"""

from __future__ import annotations

import argparse

import numpy as np

from .data import generate_dataset
from .features import FEATURE_NAMES, FeatureBuilder, pairs_for_split, split_candidates


def population_stability_index(reference: np.ndarray, current: np.ndarray,
                               n_bins: int = 10) -> float:
    """PSI between two 1-D samples using reference quantile bins."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.size == 0 or current.size == 0:
        raise ValueError("PSI needs non-empty samples")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:  # near-constant feature: fall back to value shares
        values = np.unique(np.concatenate([reference, current]))
        ref_share = np.array([np.mean(reference == v) for v in values])
        cur_share = np.array([np.mean(current == v) for v in values])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        ref_share = np.histogram(reference, bins=edges)[0] / len(reference)
        cur_share = np.histogram(current, bins=edges)[0] / len(current)
    eps = 1e-4  # smoothing so empty bins do not explode the log ratio
    ref_share = np.clip(ref_share, eps, None)
    cur_share = np.clip(cur_share, eps, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def drift_report(reference_X: np.ndarray, current_X: np.ndarray) -> list[dict]:
    rows = []
    for i, name in enumerate(FEATURE_NAMES):
        psi = population_stability_index(reference_X[:, i], current_X[:, i])
        status = "stable" if psi < 0.1 else "moderate" if psi < 0.25 else "significant"
        rows.append({"feature": name, "psi": psi, "status": status})
    return sorted(rows, key=lambda r: r["psi"], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="MatchRank drift check (PSI)")
    parser.add_argument("--shift-ml", type=float, default=4.0,
                        help="weight multiplier for ml/data roles in the new batch")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    reference_ds = generate_dataset(seed=42)
    splits = split_candidates([c.candidate_id for c in reference_ds.candidates])
    builder = FeatureBuilder().fit(
        [c for c in reference_ds.candidates if c.candidate_id in splits["train"]],
        reference_ds.jobs)
    ref_rows = pairs_for_split(reference_ds, splits["train"])
    reference_X = builder.transform_pairs([(c, j) for c, j, *_ in ref_rows])

    weights = {"ml": args.shift_ml, "data": args.shift_ml}
    current_ds = generate_dataset(seed=args.seed, n_candidates=300,
                                  domain_weights=weights)
    cur_rows = [(current_ds.candidate_by_id()[p.candidate_id],
                 current_ds.job_by_id()[p.job_id])
                for p in current_ds.pairs]
    current_X = builder.transform_pairs(cur_rows)

    print(f"Reference pairs: {len(ref_rows)}  Current pairs: {len(cur_rows)}"
          f"  (ml/data weight x{args.shift_ml:g})")
    print(f"{'feature':<28} {'PSI':>7}  status")
    for row in drift_report(reference_X, current_X):
        print(f"{row['feature']:<28} {row['psi']:>7.3f}  {row['status']}")


if __name__ == "__main__":
    main()
