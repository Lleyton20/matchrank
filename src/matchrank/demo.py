"""One-shot demo: generate -> train -> evaluate -> rank -> drift check.

Usage: python -m matchrank.demo
"""

from __future__ import annotations

import numpy as np

from .data import Candidate, generate_dataset
from .drift import drift_report
from .features import explain, pairs_for_split, split_candidates
from .model import train_and_evaluate

METRIC_ROWS = [
    ("precision@5", "Precision@5"), ("precision@10", "Precision@10"),
    ("recall@10", "Recall@10"), ("ndcg@5", "NDCG@5"), ("ndcg@10", "NDCG@10"),
    ("roc_auc", "ROC-AUC"),
]


def main() -> None:
    print("=" * 72)
    print("MatchRank demo — synthetic data, real pipeline")
    print("=" * 72)
    ds = generate_dataset(seed=42)
    print(f"Generated {len(ds.jobs)} jobs, {len(ds.candidates)} candidates, "
          f"{len(ds.pairs)} labeled pairs (seed 42, hash {ds.data_hash[:12]}…)")

    model, report = train_and_evaluate(dataset=ds)
    print(f"\nModel selection on validation NDCG@10:")
    for name, metrics in report["selection"].items():
        marker = " <- selected" if name == report["selected_model"] else ""
        print(f"  {name:<24} NDCG@10 {metrics['ndcg@10']:.4f}  "
              f"ROC-AUC {metrics['roc_auc']:.4f}{marker}")

    print(f"\nHeld-out test results ({int(report['test']['pairs'])} pairs, "
          f"{int(report['test']['candidates_scored'])} unseen candidates):")
    print(f"  {'metric':<16} {'MatchRank':>10} {'keyword baseline':>18}")
    for key, label in METRIC_ROWS:
        print(f"  {label:<16} {report['test'][key]:>10.4f} "
              f"{report['baseline'][key]:>18.4f}")
    print(f"  {'Calibration ECE':<16} {report['test']['ece']:>10.4f}")

    candidate = Candidate(
        candidate_id="demo", domain="ml",
        skills={"python": 3, "ml": 2, "sklearn": 2, "sql": 3,
                "etl": 1.5, "docker": 1},
        years_experience=3, location="Atlanta, GA", wants_remote=True,
        degree="bachelor",
        summary=("Machine learning engineer with 3 years of experience. "
                 "Skills: python, ml, sklearn, sql, etl, docker. Trains, "
                 "evaluates, and serves machine learning models."),
    )
    scores = model.predict_pairs([(candidate, job) for job in ds.jobs])
    ranked = sorted(zip(ds.jobs, scores), key=lambda p: p[1], reverse=True)[:5]
    print("\nSample query — ML candidate (writes 'ml', 'sklearn', 'etl'):")
    for rank, (job, score) in enumerate(ranked, start=1):
        why = explain(candidate, job)
        print(f"  {rank}. [{score:.3f}] {job.title} @ {job.company} "
              f"({job.location})")
        print(f"       matched: {', '.join(why['matched_skills']) or '-'}"
              f" | missing core: {', '.join(why['missing_core_skills']) or 'none'}")

    splits = split_candidates([c.candidate_id for c in ds.candidates])
    ref_rows = pairs_for_split(ds, splits["train"])
    reference_X = model.feature_builder.transform_pairs(
        [(c, j) for c, j, *_ in ref_rows])
    shifted = generate_dataset(seed=123, n_candidates=300,
                               domain_weights={"ml": 4.0, "data": 4.0})
    cur_rows = [(shifted.candidate_by_id()[p.candidate_id],
                 shifted.job_by_id()[p.job_id]) for p in shifted.pairs]
    current_X = model.feature_builder.transform_pairs(cur_rows)
    print("\nDrift check (new batch over-weights ML/data roles x4):")
    for row in drift_report(reference_X, current_X)[:5]:
        print(f"  {row['feature']:<28} PSI {row['psi']:.3f}  {row['status']}")
    print("\nDone. Serve it with: uvicorn matchrank.api:app --reload")


if __name__ == "__main__":
    main()
