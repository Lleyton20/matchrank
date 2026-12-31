"""Training, model selection, evaluation, and artifact versioning."""

from __future__ import annotations

import json
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import __version__
from .data import Dataset, generate_dataset
from .features import (
    FEATURE_NAMES, FeatureBuilder, baseline_score, pairs_for_split,
    split_candidates,
)
from .bootstrap import bootstrap_metrics
from .coldstart import cold_start_evaluation
from .fairness import fairness_report
from .metrics import (
    calibration_bins, expected_calibration_error, ranking_metrics, roc_auc,
)
from .ranking import ListwiseRanker, PairwiseLogisticRanker

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"


@dataclass
class TrainedModel:
    estimator: object
    feature_builder: FeatureBuilder
    metadata: dict = field(default_factory=dict)

    def predict_pairs(self, pairs: list[tuple]) -> np.ndarray:
        """Match probability for (candidate, job) tuples."""
        X = self.feature_builder.transform_pairs([(c, j) for c, j, *_ in pairs])
        return self.estimator.predict_proba(X)[:, 1]


def _candidates() -> dict[str, object]:
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, alpha=1.0)),
        ]),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=0.1, random_state=7,
        ),
    }


def _evaluate(rows: list[tuple], scores: np.ndarray) -> dict:
    """Ranking + classification metrics for one scored split."""
    labels = [r[3] for r in rows]
    by_candidate: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for (cand, _job, grade, _label), score in zip(rows, scores):
        by_candidate[cand.candidate_id].append((grade, float(score)))
    out = ranking_metrics(by_candidate)
    out["roc_auc"] = roc_auc(labels, [float(s) for s in scores])
    out["positive_rate"] = sum(labels) / len(labels)
    out["pairs"] = float(len(rows))
    return out


def train_and_evaluate(dataset: Dataset | None = None, seed: int = 42,
                       ) -> tuple[TrainedModel, dict]:
    """Full pipeline: split by candidate, fit features on train, select the
    model on validation NDCG@10, report untouched test metrics vs baseline."""
    ds = dataset or generate_dataset(seed=seed)
    splits = split_candidates([c.candidate_id for c in ds.candidates])
    rows = {name: pairs_for_split(ds, ids) for name, ids in splits.items()}

    train_candidates = [c for c in ds.candidates if c.candidate_id in splits["train"]]
    builder = FeatureBuilder().fit(train_candidates, ds.jobs)
    X = {name: builder.transform_pairs([(c, j) for c, j, *_ in r])
         for name, r in rows.items()}
    y_train = np.array([r[3] for r in rows["train"]])

    # Model selection on validation only; test stays untouched until the end.
    selection: dict[str, dict] = {}
    fitted: dict[str, object] = {}
    for name, estimator in _candidates().items():
        estimator.fit(X["train"], y_train)
        fitted[name] = estimator
        val_scores = estimator.predict_proba(X["validation"])[:, 1]
        selection[name] = _evaluate(rows["validation"], val_scores)
    best_name = max(selection, key=lambda n: selection[n]["ndcg@10"])
    estimator = fitted[best_name]

    # Learning-to-rank comparison: a pairwise ranker trained on
    # within-candidate grade preferences (see ranking.py). It is
    # evaluated on the same validation/test splits but does NOT replace
    # the selected pointwise model in the served artifact — its scores
    # are ranking scores, not calibrated probabilities.
    ranker = PairwiseLogisticRanker().fit(
        X["train"],
        [r[2] for r in rows["train"]],
        [r[0].candidate_id for r in rows["train"]],
    )
    ltr_validation = _evaluate(
        rows["validation"],
        ranker.predict_proba(X["validation"])[:, 1])
    ltr_test_scores = ranker.predict_proba(X["test"])[:, 1]
    ltr_test = _evaluate(rows["test"], ltr_test_scores)
    learning_to_rank = {
        "algorithm": "pairwise_logistic_ranker",
        "training_preference_pairs": ranker.n_training_pairs_,
        "validation_metrics": ltr_validation,
        "test_metrics": ltr_test,
        "pointwise_selected_model": best_name,
        "pointwise_validation_ndcg@10": selection[best_name]["ndcg@10"],
        "pointwise_test_ndcg@10": None,  # filled below, after test eval
        "note": ("Pairwise scores are ranking scores; the sigmoid-squashed "
                 "values used for ROC-AUC here are not calibrated "
                 "probabilities."),
    }

    # Listwise comparison: a ListNet ranker trained on each candidate's
    # whole list at once (see ranking.py). Also a comparison only — it
    # does NOT replace the served pointwise model.
    listwise = ListwiseRanker().fit(
        X["train"],
        [r[2] for r in rows["train"]],
        [r[0].candidate_id for r in rows["train"]],
    )
    listwise_ranking = {
        "algorithm": "listnet_listwise_ranker",
        "training_groups": listwise.n_groups_,
        "initial_loss": listwise.initial_loss_,
        "final_loss": listwise.final_loss_,
        "validation_metrics": _evaluate(
            rows["validation"],
            listwise.predict_proba(X["validation"])[:, 1]),
        "test_metrics": _evaluate(
            rows["test"], listwise.predict_proba(X["test"])[:, 1]),
        "pointwise_selected_model": best_name,
        "pointwise_validation_ndcg@10": selection[best_name]["ndcg@10"],
        "pointwise_test_ndcg@10": None,  # filled below, after test eval
        "note": ("Listwise scores are ranking scores; the sigmoid-squashed "
                 "values used for ROC-AUC here are not calibrated "
                 "probabilities."),
    }

    test_scores = estimator.predict_proba(X["test"])[:, 1]
    test_metrics = _evaluate(rows["test"], test_scores)
    learning_to_rank["pointwise_test_ndcg@10"] = test_metrics["ndcg@10"]
    listwise_ranking["pointwise_test_ndcg@10"] = test_metrics["ndcg@10"]
    test_labels = [r[3] for r in rows["test"]]
    test_metrics["ece"] = expected_calibration_error(
        test_labels, [float(s) for s in test_scores])
    baseline_scores = np.array([baseline_score(c, j) for c, j, *_ in rows["test"]])
    baseline_metrics = _evaluate(rows["test"], baseline_scores)
    slices = fairness_report(rows["test"], test_scores)
    # Cold-start check: a separate retrain that never sees ~20% of jobs
    # (no training pair, no TF-IDF/LSA fit text), scored on the same
    # test candidates against seen vs held-out jobs. Evaluation only —
    # the served estimator above still trains on the full catalog.
    cold_start = cold_start_evaluation(ds)
    # Uncertainty on the headline numbers: candidate-cluster bootstrap
    # (pairs sharing a candidate are not independent), with a paired
    # interval for the model-minus-baseline difference.
    bootstrap = bootstrap_metrics(rows["test"], test_scores,
                                  baseline_scores=baseline_scores)

    metadata = {
        "model_name": "matchrank",
        "model_version": f"{__version__}+{ds.data_hash[:8]}",
        "algorithm": best_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_seed": ds.seed,
        "data_hash": ds.data_hash,
        "data_note": "Synthetic data; labels from a transparent ground-truth function + noise.",
        "n_jobs": len(ds.jobs),
        "n_candidates": len(ds.candidates),
        "n_pairs": len(ds.pairs),
        "split_sizes": {k: len(v) for k, v in rows.items()},
        "feature_names": list(FEATURE_NAMES),
        "validation_metrics_by_model": selection,
        "test_metrics": test_metrics,
        "baseline_test_metrics": baseline_metrics,
        "calibration_bins": calibration_bins(
            test_labels, [float(s) for s in test_scores]),
        "slice_metrics": {
            k: slices[k] for k in
            ("by_degree", "by_experience_band", "by_candidate_domain", "gaps")
        },
        "threshold_sweep": slices["threshold_sweep"],
        "learning_to_rank": learning_to_rank,
        "listwise_ranking": listwise_ranking,
        "cold_start_jobs": cold_start,
        "bootstrap_ci": bootstrap,
    }
    model = TrainedModel(estimator=estimator, feature_builder=builder,
                         metadata=metadata)
    report = {
        "selected_model": best_name,
        "selection": selection,
        "test": test_metrics,
        "baseline": baseline_metrics,
        "calibration": metadata["calibration_bins"],
        "error_analysis": error_analysis(ds, rows["test"], test_scores,
                                         baseline_scores),
        "fairness": slices,
        "learning_to_rank": learning_to_rank,
        "listwise_ranking": listwise_ranking,
        "cold_start": cold_start,
        "bootstrap": bootstrap,
    }
    return model, report


def error_analysis(dataset: Dataset, test_rows: list[tuple],
                   model_scores: np.ndarray,
                   baseline_scores: np.ndarray) -> dict:
    """Where does it fail? Measured slices, not anecdotes."""
    from .data import UNMAPPED_ALIASES

    def slice_stats(mask: list[bool]) -> dict:
        idx = [i for i, m in enumerate(mask) if m]
        if not idx:
            return {"pairs": 0}
        labels = [test_rows[i][3] for i in idx]
        return {
            "pairs": len(idx),
            "positive_rate": sum(labels) / len(labels),
            "model_mean_score": float(np.mean([model_scores[i] for i in idx])),
            "baseline_mean_score": float(np.mean([baseline_scores[i] for i in idx])),
            "model_miss_rate_at_0.5": float(np.mean(
                [1.0 if (y == 1 and model_scores[i] < 0.5) else 0.0
                 for i, y in zip(idx, labels) if y == 1] or [0.0])),
        }

    # Relevant pairs where a needed core skill is written with an alias the
    # canonicalizer does not know (golang, py, tf, rn, k8).
    synonym_mask = []
    for cand, job, _grade, _label in test_rows:
        needed = set(job.core_skills)
        hidden = {UNMAPPED_ALIASES[a] for a in cand.skills if a in UNMAPPED_ALIASES}
        synonym_mask.append(bool(hidden & needed))
    cross_domain = [c.domain != j.domain for c, j, *_ in test_rows]
    underqualified = [c.years_experience < j.min_years for c, j, *_ in test_rows]
    false_neg = [(test_rows[i], float(model_scores[i]))
                 for i in range(len(test_rows))
                 if test_rows[i][3] == 1 and model_scores[i] < 0.5]
    false_pos = [(test_rows[i], float(model_scores[i]))
                 for i in range(len(test_rows))
                 if test_rows[i][3] == 0 and model_scores[i] >= 0.5]
    return {
        "unmapped_synonym_pairs": slice_stats(synonym_mask),
        "cross_domain_pairs": slice_stats(cross_domain),
        "underqualified_pairs": slice_stats(underqualified),
        "false_negatives_at_0.5": len(false_neg),
        "false_positives_at_0.5": len(false_pos),
        "test_pairs": len(test_rows),
    }


def save_artifact(model: TrainedModel, directory: Path = ARTIFACT_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    artifact_path = directory / "matchrank_model.pkl"
    with artifact_path.open("wb") as fh:
        pickle.dump({"estimator": model.estimator,
                     "feature_builder": model.feature_builder,
                     "metadata": model.metadata}, fh)
    (directory / "metadata.json").write_text(
        json.dumps(model.metadata, indent=2, default=float))
    return artifact_path


def load_artifact(directory: Path = ARTIFACT_DIR) -> TrainedModel | None:
    artifact_path = directory / "matchrank_model.pkl"
    if not artifact_path.exists():
        return None
    with artifact_path.open("rb") as fh:
        bundle = pickle.load(fh)  # local artifact produced by train.py only
    return TrainedModel(estimator=bundle["estimator"],
                        feature_builder=bundle["feature_builder"],
                        metadata=bundle["metadata"])
