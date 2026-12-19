"""Learning-to-rank: pairwise logistic ranker.

The main MatchRank models are *pointwise*: each (candidate, job) pair is
classified independently as relevant / not relevant, and ranking a
candidate's jobs means sorting those independent scores. That ignores the
actual task — for one candidate, is job A better than job B?

This module implements the pairwise alternative from scratch on top of
scikit-learn primitives:

- For each candidate, every ordered pair of jobs where the first job has
  a strictly higher grade than the second contributes one training
  example: the feature difference ``x_better - x_worse`` with label 1.
  The mirrored difference with label 0 is added too, so the classifier
  sees both directions and cannot learn a constant offset
  (``fit_intercept=False`` for the same reason).
- The learned weight vector scores a job as ``w · x`` (after the same
  standardisation the pointwise pipeline uses). If A truly outranks B,
  then ``w · (x_A - x_B) > 0``, so sorting by ``w · x`` recovers the
  preference order.
- Pairs are capped per candidate (deterministic sampling, seed 7) so a
  candidate with many jobs cannot dominate training or blow it up
  quadratically without bound.

Honest scope: the score is a ranking score, not a probability.
``predict_proba`` squashes it through a sigmoid only so the existing
threshold / slice machinery can consume it; those squashed values are
NOT calibrated and must not be read as match probabilities.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def build_pairwise_differences(
    X: np.ndarray,
    grades: list[int] | np.ndarray,
    groups: list[str] | np.ndarray,
    max_pairs_per_candidate: int = 200,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Build antisymmetric pairwise training data.

    Returns ``(X_pair, y)`` where each preference (better, worse) appears
    twice: ``x_better - x_worse`` labelled 1 and its negation labelled 0.
    Pairs with equal grades carry no preference and are excluded.
    """
    X = np.asarray(X, dtype=float)
    grades_arr = np.asarray(grades)
    groups_arr = np.asarray(groups)
    if X.ndim != 2 or len(grades_arr) != len(X) or len(groups_arr) != len(X):
        raise ValueError("X, grades and groups must align on the pair axis")
    if max_pairs_per_candidate <= 0:
        raise ValueError("max_pairs_per_candidate must be positive")
    rng = np.random.default_rng(seed)
    diffs: list[np.ndarray] = []
    for group in sorted(set(groups_arr.tolist())):
        idx = np.flatnonzero(groups_arr == group)
        prefs: list[tuple[int, int]] = [
            (int(i), int(j))
            for i in idx for j in idx
            if grades_arr[i] > grades_arr[j]
        ]
        if len(prefs) > max_pairs_per_candidate:
            chosen = rng.choice(len(prefs), size=max_pairs_per_candidate,
                                replace=False)
            prefs = [prefs[int(k)] for k in sorted(chosen.tolist())]
        for better, worse in prefs:
            diffs.append(X[better] - X[worse])
    if not diffs:
        return np.empty((0, X.shape[1])), np.empty((0,), dtype=int)
    forward = np.asarray(diffs, dtype=float)
    X_pair = np.vstack([forward, -forward])
    y = np.concatenate([np.ones(len(forward), dtype=int),
                        np.zeros(len(forward), dtype=int)])
    return X_pair, y


class PairwiseLogisticRanker:
    """Pairwise logistic learning-to-rank over standardised features."""

    def __init__(self, max_pairs_per_candidate: int = 200,
                 seed: int = 7, alpha: float = 1.0) -> None:
        self.max_pairs_per_candidate = max_pairs_per_candidate
        self.seed = seed
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.classifier = LogisticRegression(
            max_iter=1000, alpha=alpha, fit_intercept=False,
            random_state=seed)
        self.n_training_pairs_: int = 0
        self._fitted = False

    def fit(self, X: np.ndarray, grades: list[int] | np.ndarray,
            groups: list[str] | np.ndarray) -> "PairwiseLogisticRanker":
        X = np.asarray(X, dtype=float)
        X_std = self.scaler.fit_transform(X)
        X_pair, y = build_pairwise_differences(
            X_std, grades, groups,
            max_pairs_per_candidate=self.max_pairs_per_candidate,
            seed=self.seed)
        if len(y) == 0:
            raise ValueError("no preference pairs: every group has one grade")
        self.n_training_pairs_ = int(len(y) // 2)
        self.classifier.fit(X_pair, y)
        self._fitted = True
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Ranking score w · x_std — higher means a better match."""
        if not self._fitted:
            raise RuntimeError("PairwiseLogisticRanker must be fit first")
        X_std = self.scaler.transform(np.asarray(X, dtype=float))
        return X_std @ self.classifier.coef_[0]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Sigmoid-squashed scores in a predict_proba-shaped array.

        Compatibility shim only — see the module docstring: these are
        not calibrated probabilities.
        """
        scores = self.decision_function(X)
        p = 1.0 / (1.0 + np.exp(-scores))
        return np.column_stack([1.0 - p, p])

    @property
    def weights(self) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("PairwiseLogisticRanker must be fit first")
        return self.classifier.coef_[0]
