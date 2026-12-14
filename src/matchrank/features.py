"""Feature pipeline: structured skill-overlap features + TF-IDF text cosine.

Leakage controls (also documented in the README):
- Train/validation/test splits are by candidate, so no candidate appears
  in two splits; the model must generalize to unseen people.
- The TF-IDF vectorizer is fit on training texts only and then frozen.
- Feature standardization lives inside the sklearn pipeline, fit on train.
"""

from __future__ import annotations

import random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import DEGREE_RANK, Candidate, Dataset, Job, canonicalize

FEATURE_NAMES: tuple[str, ...] = (
    "exact_overlap_ratio",      # baseline signal: written skills ∩ job skills
    "exact_core_coverage",
    "canonical_core_coverage",  # alias-aware core coverage
    "canonical_nice_coverage",
    "proficiency_weighted_core",
    "missing_core_count",
    "jaccard_canonical",
    "tfidf_cosine",
    "experience_gap",
    "underqualified",
    "overqualified",
    "domain_match",
    "degree_gap",
    "location_fit",
    "candidate_skill_count",
    "job_skill_count",
    "title_token_overlap",
)


def split_candidates(candidate_ids: list[str], seed: int = 7,
                     fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
                     ) -> dict[str, set[str]]:
    """Group split by candidate: disjoint train/validation/test id sets."""
    ids = sorted(candidate_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * fractions[0])
    n_val = int(n * fractions[1])
    return {
        "train": set(ids[:n_train]),
        "validation": set(ids[n_train:n_train + n_val]),
        "test": set(ids[n_train + n_val:]),
    }


class FeatureBuilder:
    """Fits TF-IDF on training texts; transforms candidate-job pairs."""

    def __init__(self, max_features: int = 4000) -> None:
        self.vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), max_features=max_features,
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, candidates: list[Candidate], jobs: list[Job]) -> "FeatureBuilder":
        texts = [c.summary for c in candidates] + [j.description for j in jobs]
        self.vectorizer.fit(texts)
        self._fitted = True
        return self

    def _tfidf_cosines(self, candidates: list[Candidate], jobs: list[Job]) -> np.ndarray:
        cand_vecs = self.vectorizer.transform([c.summary for c in candidates])
        job_vecs = self.vectorizer.transform([j.description for j in jobs])
        # Rows are L2-normalized by TfidfVectorizer, so dot = cosine.
        return np.asarray(cand_vecs.multiply(job_vecs).sum(axis=1)).ravel()

    def transform_pairs(self, pairs: list[tuple[Candidate, Job]]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FeatureBuilder must be fit before transform")
        cosines = self._tfidf_cosines([c for c, _ in pairs], [j for _, j in pairs])
        rows = [self._pair_features(c, j, float(cos))
                for (c, j), cos in zip(pairs, cosines)]
        return np.asarray(rows, dtype=float)

    @staticmethod
    def _pair_features(cand: Candidate, job: Job, tfidf_cosine: float) -> list[float]:
        written = set(cand.skills)
        canon = cand.canonical_skills
        canon_set = set(canon)
        job_skills = set(job.all_skills)
        core, nice = set(job.core_skills), set(job.nice_skills)

        exact_overlap = len(written & job_skills) / max(1, len(job_skills))
        exact_core = len(written & core) / max(1, len(core))
        canon_core = len(canon_set & core) / max(1, len(core))
        canon_nice = len(canon_set & nice) / max(1, len(nice)) if nice else 0.0
        proficiency = (
            sum(0.65 + 0.35 * min(1.0, canon[s] / 3.0) for s in core if s in canon)
            / max(1, len(core))
        )
        missing_core = len(core - canon_set)
        union = canon_set | job_skills
        jaccard = len(canon_set & job_skills) / max(1, len(union))
        exp_gap = cand.years_experience - job.min_years
        location_fit = 1.0 if (job.remote or cand.location == job.location
                               or not cand.wants_remote) else 0.0
        title_tokens = set(job.title.lower().split())
        summary_tokens = set(cand.summary.lower().replace(",", " ").split())
        title_overlap = len(title_tokens & summary_tokens) / max(1, len(title_tokens))
        return [
            exact_overlap,
            exact_core,
            canon_core,
            canon_nice,
            proficiency,
            float(missing_core),
            jaccard,
            tfidf_cosine,
            exp_gap,
            1.0 if exp_gap < 0 else 0.0,
            1.0 if exp_gap > 6 else 0.0,
            1.0 if cand.domain == job.domain else 0.0,
            float(DEGREE_RANK[cand.degree] - DEGREE_RANK[job.min_degree]),
            location_fit,
            float(len(written)),
            float(len(job_skills)),
            title_overlap,
        ]


def baseline_score(candidate: Candidate, job: Job) -> float:
    """Keyword-overlap baseline: exact written-skill overlap ratio only.

    This is what a naive ATS keyword filter does. It cannot see aliases,
    proficiency, experience fit, or domain — the model must beat it.
    """
    written = set(candidate.skills)
    job_skills = set(job.all_skills)
    return len(written & job_skills) / max(1, len(job_skills))


def pairs_for_split(dataset: Dataset, candidate_ids: set[str],
                    ) -> list[tuple[Candidate, Job, int, int]]:
    """(candidate, job, grade, label) rows for one split."""
    cand_by_id = dataset.candidate_by_id()
    job_by_id = dataset.job_by_id()
    return [
        (cand_by_id[p.candidate_id], job_by_id[p.job_id], p.grade, p.label)
        for p in dataset.pairs if p.candidate_id in candidate_ids
    ]


def explain(candidate: Candidate, job: Job, top_n: int = 4) -> dict:
    """Human-readable explanation: matched/missing skills and fit reasons."""
    canon = candidate.canonical_skills
    matched_core = [s for s in job.core_skills if s in canon]
    matched_nice = [s for s in job.nice_skills if s in canon]
    missing_core = [s for s in job.core_skills if s not in canon]
    # Rank matched skills by proficiency so the strongest evidence leads.
    matched = sorted(matched_core + matched_nice,
                     key=lambda s: canon.get(s, 0.0), reverse=True)
    reasons: list[str] = []
    if matched_core:
        reasons.append(
            f"Covers {len(matched_core)} of {len(job.core_skills)} core skills"
            f" ({', '.join(matched_core[:top_n])})"
        )
    if missing_core:
        reasons.append(f"Missing core skills: {', '.join(missing_core)}")
    exp_gap = candidate.years_experience - job.min_years
    if exp_gap >= 0:
        reasons.append(
            f"Experience fits: {candidate.years_experience:g} years vs "
            f"{job.min_years:g} required"
        )
    else:
        reasons.append(
            f"Below experience bar: {candidate.years_experience:g} years vs "
            f"{job.min_years:g} required"
        )
    if candidate.domain == job.domain:
        reasons.append(f"Same domain ({job.domain})")
    if job.remote:
        reasons.append("Role is remote")
    elif candidate.location == job.location:
        reasons.append(f"Same location ({job.location})")
    return {
        "matched_skills": matched[:top_n],
        "missing_core_skills": missing_core,
        "reasons": reasons,
    }
