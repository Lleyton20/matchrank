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

This module also implements the *listwise* alternative (ListNet):
instead of pairs, each candidate's whole list is one training example.
Grades become a target probability distribution over the list
(softmax over grades) and the model's scores become a predicted
distribution (softmax over scores); training minimises the
cross-entropy between the two by full-batch gradient descent,
implemented from scratch with NumPy. Same honest scope: a ranking
score, not a calibrated probability.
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


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / exp.sum()


def listwise_targets(grades: list[int] | np.ndarray) -> np.ndarray:
    """Target distribution over one candidate's list: softmax(grades).

    Higher grades get exponentially more mass; equal grades get equal
    mass. The result sums to 1.
    """
    g = np.asarray(grades, dtype=float)
    if g.ndim != 1 or len(g) == 0:
        raise ValueError("grades must be a non-empty 1-D sequence")
    return _softmax(g)


def listwise_loss(X: np.ndarray, grades: list[int] | np.ndarray,
                  groups: list[str] | np.ndarray, weights: np.ndarray,
                  l2: float = 0.0) -> float:
    """Mean ListNet cross-entropy over groups, plus optional L2 penalty."""
    X = np.asarray(X, dtype=float)
    grades_arr = np.asarray(grades)
    groups_arr = np.asarray(groups)
    if X.ndim != 2 or len(grades_arr) != len(X) or len(groups_arr) != len(X):
        raise ValueError("X, grades and groups must align on the pair axis")
    w = np.asarray(weights, dtype=float)
    total, n_groups = 0.0, 0
    for group in sorted(set(groups_arr.tolist())):
        idx = np.flatnonzero(groups_arr == group)
        target = listwise_targets(grades_arr[idx])
        pred = _softmax(X[idx] @ w)
        total += float(-np.sum(target * np.log(np.clip(pred, 1e-12, None))))
        n_groups += 1
    if n_groups == 0:
        raise ValueError("no groups to score")
    return total / n_groups + 0.5 * l2 * float(w @ w)


class ListwiseRanker:
    """ListNet listwise ranker over standardised features.

    Trained by full-batch gradient descent from scratch: for each
    candidate group the gradient of the cross-entropy is
    ``X_group^T (softmax(scores) - softmax(grades))``, averaged over
    groups, plus an L2 term. Deterministic — weights start at zero and
    there is no sampling.
    """

    def __init__(self, epochs: int = 300, learning_rate: float = 0.5,
                 l2: float = 1e-4) -> None:
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.l2 = l2
        self.scaler = StandardScaler()
        self.weights_: np.ndarray | None = None
        self.n_groups_: int = 0
        self.initial_loss_: float | None = None
        self.final_loss_: float | None = None
        self._fitted = False

    def fit(self, X: np.ndarray, grades: list[int] | np.ndarray,
            groups: list[str] | np.ndarray) -> "ListwiseRanker":
        X = np.asarray(X, dtype=float)
        grades_arr = np.asarray(grades)
        groups_arr = np.asarray(groups)
        if X.ndim != 2 or len(grades_arr) != len(X) or len(groups_arr) != len(X):
            raise ValueError("X, grades and groups must align on the pair axis")
        group_idx = [np.flatnonzero(groups_arr == g)
                     for g in sorted(set(groups_arr.tolist()))]
        if not any(len(idx) > 1 and len(set(grades_arr[idx].tolist())) > 1
                   for idx in group_idx):
            raise ValueError(
                "no group has differing grades: nothing to learn to rank")
        X_std = self.scaler.fit_transform(X)
        w = np.zeros(X.shape[1], dtype=float)
        self.initial_loss_ = listwise_loss(X_std, grades_arr, groups_arr, w, self.l2)
        for _ in range(self.epochs):
            grad = self.l2 * w
            for idx in group_idx:
                pred = _softmax(X_std[idx] @ w)
                target = listwise_targets(grades_arr[idx])
                grad += X_std[idx].T @ (pred - target) / len(group_idx)
            w -= self.learning_rate * grad
        self.weights_ = w
        self.n_groups_ = len(group_idx)
        self.final_loss_ = listwise_loss(X_std, grades_arr, groups_arr, w, self.l2)
        self._fitted = True
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Ranking score w · x_std — higher means a better match."""
        if not self._fitted:
            raise RuntimeError("ListwiseRanker must be fit first")
        X_std = self.scaler.transform(np.asarray(X, dtype=float))
        return X_std @ self.weights_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Sigmoid-squashed scores — compatibility shim only, NOT
        calibrated probabilities (see the module docstring)."""
        scores = self.decision_function(X)
        p = 1.0 / (1.0 + np.exp(-scores))
        return np.column_stack([1.0 - p, p])

    @property
    def weights(self) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("ListwiseRanker must be fit first")
        return self.weights_
