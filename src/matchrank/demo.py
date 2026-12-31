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

    ltr = report["learning_to_rank"]
    print(f"\nLearning-to-rank comparison (pairwise logistic ranker, "
          f"{ltr['training_preference_pairs']} training preference pairs):")
    print(f"  validation NDCG@10  pairwise {ltr['validation_metrics']['ndcg@10']:.4f}"
          f"  vs pointwise {ltr['pointwise_validation_ndcg@10']:.4f}")
    print(f"  test NDCG@10        pairwise {ltr['test_metrics']['ndcg@10']:.4f}"
          f"  vs pointwise {ltr['pointwise_test_ndcg@10']:.4f}"
          f"  vs keyword baseline {report['baseline']['ndcg@10']:.4f}")
    print(f"  test Precision@10   pairwise {ltr['test_metrics']['precision@10']:.4f}"
          f"  test ROC-AUC (squashed scores) {ltr['test_metrics']['roc_auc']:.4f}")

    lw = report["listwise_ranking"]
    print(f"\nListwise comparison (ListNet ranker, {lw['training_groups']} "
          f"training lists, loss {lw['initial_loss']:.4f} -> {lw['final_loss']:.4f}):")
    print(f"  validation NDCG@10  listwise {lw['validation_metrics']['ndcg@10']:.4f}"
          f"  vs pointwise {lw['pointwise_validation_ndcg@10']:.4f}")
    print(f"  test NDCG@10        listwise {lw['test_metrics']['ndcg@10']:.4f}"
          f"  vs pointwise {lw['pointwise_test_ndcg@10']:.4f}"
          f"  vs keyword baseline {report['baseline']['ndcg@10']:.4f}")
    print(f"  test Precision@10   listwise {lw['test_metrics']['precision@10']:.4f}"
          f"  test ROC-AUC (squashed scores) {lw['test_metrics']['roc_auc']:.4f}")

    cs = report["cold_start"]
    print(f"\nCold-start jobs (retrain without {cs['n_jobs_held_out']} of "
          f"{cs['n_jobs_seen'] + cs['n_jobs_held_out']} jobs — no training "
          f"pair, no TF-IDF/LSA fit text from them):")
    print(f"  test NDCG@10  seen jobs {cs['seen_job_test_metrics']['ndcg@10']:.4f}"
          f"  vs cold jobs {cs['cold_job_test_metrics']['ndcg@10']:.4f}"
          f"  vs cold keyword baseline {cs['cold_job_baseline_metrics']['ndcg@10']:.4f}")
    print(f"  test pairs    seen {int(cs['seen_job_test_metrics']['pairs'])}"
          f"  cold {int(cs['cold_job_test_metrics']['pairs'])}"
          f"  NDCG@10 gap (seen - cold) {cs['ndcg@10_gap_seen_minus_cold']:+.4f}")
    print(f"  test ROC-AUC  seen jobs {cs['seen_job_test_metrics']['roc_auc']:.4f}"
          f"  vs cold jobs {cs['cold_job_test_metrics']['roc_auc']:.4f}"
          f"  (pair-level, list-length independent — the cleaner comparison)")

    boot = report["bootstrap"]
    print(f"\nBootstrap 95% CIs (candidate-cluster, {boot['n_boot_requested']} "
          f"resamples of {boot['n_candidates']} candidates; paired vs baseline):")
    for key, label in (("ndcg@10", "NDCG@10"), ("precision@10", "Precision@10"),
                       ("roc_auc", "ROC-AUC")):
        s = boot["metrics"][key]
        d = boot["paired_difference_vs_baseline"][key]
        print(f"  {label:<14} {s['estimate']:.4f}  CI [{s['ci_low']:.4f}, "
              f"{s['ci_high']:.4f}]  diff vs baseline {d['estimate']:+.4f}  "
              f"CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")

    fair = report["fairness"]
    print("\nSlice check at threshold 0.5 (selection rate / recall by group):")
    for grouping in ("by_degree", "by_experience_band"):
        for group, m in fair[grouping].items():
            print(f"  {group:<16} sel {m['selection_rate']:.3f}  "
                  f"recall {m['recall_tpr']:.3f}  pairs {m['pairs']}")
    for grouping in ("by_degree", "by_experience_band", "by_candidate_domain"):
        gap = fair["gaps"][grouping]["selection_rate"]
        print(f"  selection-rate gap ({grouping}): {gap['gap']:.3f} "
              f"({gap['lowest_group']} lowest, {gap['highest_group']} highest)")
    print("Threshold sweep (overall):")
    for row in fair["threshold_sweep"]:
        print(f"  t={row['threshold']:.1f}  precision {row['precision']:.3f}  "
              f"recall {row['recall_tpr']:.3f}  FPR {row['fpr']:.3f}  "
              f"FN {row['false_negatives']}  FP {row['false_positives']}")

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
