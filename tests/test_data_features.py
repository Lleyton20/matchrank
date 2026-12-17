import numpy as np
import pytest

from matchrank.data import (
    Candidate, Job, canonicalize, generate_dataset, grade_from_score,
    ground_truth_score,
)
from matchrank.features import (
    FEATURE_NAMES, FeatureBuilder, baseline_score, explain, split_candidates,
)


def make_candidate(**overrides) -> Candidate:
    base = dict(
        candidate_id="c1", domain="ml",
        skills={"python": 3, "ml": 2, "sklearn": 2, "sql": 3},
        years_experience=3.0, location="Atlanta, GA", wants_remote=True,
        degree="bachelor",
        summary="Machine learning engineer. Skills: python, ml, sklearn, sql.",
    )
    base.update(overrides)
    return Candidate(**base)


def make_job(**overrides) -> Job:
    base = dict(
        job_id="j1", title="Machine Learning Engineer", company="Fernway",
        domain="ml",
        core_skills=["python", "machine learning", "scikit-learn", "sql"],
        nice_skills=["docker"], min_years=2.0, location="Remote",
        remote=True, min_degree="bachelor",
        description="Trains machine learning models. Required skills: python, "
                    "machine learning, scikit-learn, sql.",
    )
    base.update(overrides)
    return Job(**base)


def test_dataset_is_deterministic_and_hashed():
    a = generate_dataset(seed=42, n_jobs=40, n_candidates=50, jobs_per_candidate=10)
    b = generate_dataset(seed=42, n_jobs=40, n_candidates=50, jobs_per_candidate=10)
    assert a.data_hash == b.data_hash
    assert len(a.pairs) == 500
    c = generate_dataset(seed=43, n_jobs=40, n_candidates=50, jobs_per_candidate=10)
    assert c.data_hash != a.data_hash


def test_labels_follow_grades():
    ds = generate_dataset(seed=1, n_jobs=40, n_candidates=60, jobs_per_candidate=10)
    for pair in ds.pairs:
        assert pair.label == int(pair.grade >= 2)
        assert 0 <= pair.grade <= 3


def test_canonicalize_known_and_unknown_aliases():
    assert canonicalize("k8s") == "kubernetes"
    assert canonicalize("ML") == "machine learning"
    assert canonicalize("golang") == "golang"  # deliberately unmapped


def test_ground_truth_rewards_core_coverage_and_experience():
    strong = ground_truth_score(make_candidate(), make_job())
    weak = ground_truth_score(
        make_candidate(skills={"css": 1}, domain="frontend",
                       years_experience=0.5), make_job())
    assert strong > 0.78
    assert weak < strong
    assert grade_from_score(strong) == 3


def test_split_is_disjoint_and_complete():
    ids = [f"cand-{i}" for i in range(100)]
    splits = split_candidates(ids)
    assert splits["train"].isdisjoint(splits["validation"])
    assert splits["train"].isdisjoint(splits["test"])
    assert splits["validation"].isdisjoint(splits["test"])
    assert len(splits["train"] | splits["validation"] | splits["test"]) == 100


def test_feature_builder_shapes_and_alias_awareness():
    cand, job = make_candidate(), make_job()
    builder = FeatureBuilder().fit([cand], [job])
    X = builder.transform_pairs([(cand, job)])
    assert X.shape == (1, len(FEATURE_NAMES))
    row = dict(zip(FEATURE_NAMES, X[0]))
    # Candidate wrote ml/sklearn: exact coverage misses them, canonical sees them.
    assert row["exact_core_coverage"] == pytest.approx(0.5)
    assert row["canonical_core_coverage"] == pytest.approx(1.0)
    assert row["missing_core_count"] == 0
    assert 0.0 <= row["tfidf_cosine"] <= 1.0


def test_feature_builder_requires_fit():
    with pytest.raises(RuntimeError):
        FeatureBuilder().transform_pairs([(make_candidate(), make_job())])


def test_tfidf_vocabulary_comes_from_training_texts_only():
    train_cand = make_candidate(summary="python sql machine learning")
    builder = FeatureBuilder().fit([train_cand], [make_job()])
    assert "unseenword" not in builder.vectorizer.vocabulary_


def test_lsa_cosine_range_and_identical_texts():
    cand, job = make_candidate(), make_job()
    builder = FeatureBuilder().fit([cand], [job])
    X = builder.transform_pairs([(cand, job)])
    row = dict(zip(FEATURE_NAMES, X[0]))
    assert -1.0 <= row["lsa_cosine"] <= 1.0
    # A text compared with itself sits at the top of the cosine range.
    same = FeatureBuilder().fit([cand], [job]).transform_pairs(
        [(make_candidate(summary="python sql machine learning"),
          make_job(description="python sql machine learning"))])
    same_row = dict(zip(FEATURE_NAMES, same[0]))
    assert same_row["lsa_cosine"] == pytest.approx(1.0, abs=1e-6)


def test_lsa_is_deterministic_and_train_only():
    ds = generate_dataset(seed=3, n_jobs=60, n_candidates=80, jobs_per_candidate=12)
    train = ds.candidates[:40]
    b1 = FeatureBuilder().fit(train, ds.jobs)
    b2 = FeatureBuilder().fit(train, ds.jobs)
    assert b1.svd is not None
    # SVD was fit on the training vocabulary only.
    assert b1.svd.components_.shape[1] == len(b1.vectorizer.vocabulary_)
    pairs = [(ds.candidate_by_id()[p.candidate_id], ds.job_by_id()[p.job_id])
             for p in ds.pairs[:50]]
    X1, X2 = b1.transform_pairs(pairs), b2.transform_pairs(pairs)
    assert np.allclose(X1, X2)
    lsa = X1[:, FEATURE_NAMES.index("lsa_cosine")]
    assert np.isfinite(lsa).all()
    assert ((lsa >= -1.0) & (lsa <= 1.0)).all()


def test_lsa_falls_back_when_corpus_too_small():
    # One text total: no SVD can be fit; lsa_cosine is a constant 0.0
    # instead of an error.
    cand = make_candidate()
    builder = FeatureBuilder().fit([cand], [])
    assert builder.svd is None
    X = builder.transform_pairs([(cand, make_job())])
    row = dict(zip(FEATURE_NAMES, X[0]))
    assert row["lsa_cosine"] == 0.0


def test_baseline_is_exact_overlap_only():
    cand, job = make_candidate(), make_job()
    # written {python, ml, sklearn, sql} vs job skills incl. docker: 2 exact hits / 5
    assert baseline_score(cand, job) == pytest.approx(2 / 5)


def test_explain_reports_matched_and_missing():
    why = explain(make_candidate(), make_job(
        core_skills=["python", "pytorch"], nice_skills=[]))
    assert "python" in why["matched_skills"]
    assert why["missing_core_skills"] == ["pytorch"]
    assert any("Missing core" in r for r in why["reasons"])


def test_features_are_finite_on_generated_data():
    ds = generate_dataset(seed=3, n_jobs=60, n_candidates=80, jobs_per_candidate=12)
    builder = FeatureBuilder().fit(ds.candidates, ds.jobs)
    pairs = [(ds.candidate_by_id()[p.candidate_id], ds.job_by_id()[p.job_id])
             for p in ds.pairs[:200]]
    X = builder.transform_pairs(pairs)
    assert np.isfinite(X).all()
