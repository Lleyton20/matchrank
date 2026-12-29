"""Cold-start job evaluation: does the model rank jobs it never saw?

The main pipeline splits by candidate, so jobs repeat across splits —
ranking new candidates against a *known* catalog. A real catalog also
grows: new postings arrive that no training pair ever touched. This
module measures that second kind of generalization honestly:

- Jobs are split deterministically; ~20% are held out as "cold" jobs.
- No training or validation pair involves a cold job, and the feature
  builder's TF-IDF/LSA fit never sees a cold job's description either
  (otherwise the text features would leak the held-out catalog).
- The served model class (the logistic-regression pipeline from
  ``model._candidates``) is retrained on seen jobs only, then scored on
  the *same* held-out test candidates twice: once on their pairs with
  seen jobs, once on their pairs with cold jobs. Same people, same
  model — the only difference is whether the job was in training.

This is an evaluation, not a second served model: the artifact keeps
training on the full catalog. The cold-start numbers live in
``metadata.json`` under ``cold_start_jobs`` so the gap (if any) is
measured and stated, never assumed.
"""

from __future__ import annotations

import random

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import Dataset
from .features import FeatureBuilder, baseline_score, pairs_for_split, split_candidates

COLD_JOB_FRACTION = 0.2
COLD_JOB_SEED = 11


def split_jobs(job_ids: list[str], seed: int = COLD_JOB_SEED,
               fraction: float = COLD_JOB_FRACTION,
               ) -> tuple[set[str], set[str]]:
    """Deterministic (seen, cold) job-id split.

    ``fraction`` is the share of jobs held out as cold; it must leave at
    least one job on each side.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between 0 and 1")
    ids = sorted(job_ids)
    if len(ids) < 2:
        raise ValueError("need at least 2 jobs to split")
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_cold = min(len(ids) - 1, max(1, int(len(ids) * fraction)))
    cold = set(ids[:n_cold])
    return set(ids[n_cold:]), cold


def cold_start_evaluation(dataset: Dataset) -> dict:
    """Retrain on seen jobs only; compare test metrics seen vs cold jobs."""
    from .model import _evaluate  # lazy: model imports this module

    splits = split_candidates([c.candidate_id for c in dataset.candidates])
    seen_ids, cold_ids = split_jobs([j.job_id for j in dataset.jobs])
    seen_jobs = [j for j in dataset.jobs if j.job_id in seen_ids]

    rows = {name: pairs_for_split(dataset, ids)
            for name, ids in splits.items()}
    train_rows = [r for r in rows["train"] if r[1].job_id in seen_ids]
    if not train_rows:
        raise ValueError("no training pairs left after holding out cold jobs")

    train_candidates = [c for c in dataset.candidates
                        if c.candidate_id in splits["train"]]
    builder = FeatureBuilder().fit(train_candidates, seen_jobs)
    X_train = builder.transform_pairs([(c, j) for c, j, *_ in train_rows])
    y_train = np.array([r[3] for r in train_rows])
    estimator = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, alpha=1.0)),
    ])
    estimator.fit(X_train, y_train)

    def evaluate(subset: list[tuple]) -> tuple[dict, dict]:
        scores = estimator.predict_proba(
            builder.transform_pairs([(c, j) for c, j, *_ in subset]))[:, 1]
        base = np.array([baseline_score(c, j) for c, j, *_ in subset])
        return _evaluate(subset, scores), _evaluate(subset, base)

    seen_test = [r for r in rows["test"] if r[1].job_id in seen_ids]
    cold_test = [r for r in rows["test"] if r[1].job_id in cold_ids]
    seen_metrics, _ = evaluate(seen_test)
    cold_metrics, cold_baseline = evaluate(cold_test)
    return {
        "method": (
            "Jobs split deterministically (seed 11, 20% held out). The "
            "logistic-regression pipeline is retrained with no training "
            "pair and no TF-IDF/LSA fit text from a cold job, then the "
            "same held-out test candidates are scored on seen-job pairs "
            "and cold-job pairs."
        ),
        "held_out_job_ids": sorted(cold_ids),
        "n_jobs_seen": len(seen_ids),
        "n_jobs_held_out": len(cold_ids),
        "training_pairs_seen_jobs_only": len(train_rows),
        "seen_job_test_metrics": seen_metrics,
        "cold_job_test_metrics": cold_metrics,
        "cold_job_baseline_metrics": cold_baseline,
        "ndcg@10_gap_seen_minus_cold": (
            seen_metrics["ndcg@10"] - cold_metrics["ndcg@10"]),
        "roc_auc_gap_seen_minus_cold": (
            seen_metrics["roc_auc"] - cold_metrics["roc_auc"]),
        "note": (
            "Cold jobs are new postings from the same role templates, so "
            "this measures catalog growth within known role types — not "
            "wholly new kinds of jobs. Per-candidate cold lists are "
            "shorter (~8 pairs vs ~32 seen), which inflates @10 ranking "
            "metrics on the cold side; ROC-AUC is pair-level and "
            "list-length independent, so it is the cleaner seen-vs-cold "
            "comparison. The served artifact still trains on the full "
            "catalog; this is a measured evaluation only."
        ),
    }
