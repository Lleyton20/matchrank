# MatchRank

**Job matching that sees past keywords.** MatchRank ranks job postings for a
candidate with a trained ML model — skill coverage, proficiency, experience
fit, and text similarity — and explains every ranking in plain English. It is
built the way ML job descriptions ask for: a real training pipeline, honest
held-out evaluation against a baseline, model versioning, a serving API, and
drift detection.

> **Honest scope:** the data is synthetic (generated from role templates with
> a transparent ground-truth labeling function + noise). The pipeline,
> evaluation, serving, and drift machinery are real; the numbers prove the
> system works end to end, not that it would perform this well on real
> hiring data. See [Limitations](#limitations).

## Demo (one command)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
PYTHONPATH=src .venv/bin/python -m matchrank.demo
```

Real output from that command (seed 42):

```text
Generated 420 jobs, 650 candidates, 26000 labeled pairs (seed 42, hash ee85b9fc0ee0…)

Model selection on validation NDCG@10:
  logistic_regression      NDCG@10 0.9130  ROC-AUC 0.9801 <- selected
  hist_gradient_boosting   NDCG@10 0.9124  ROC-AUC 0.9815

Held-out test results (5200 pairs, 130 unseen candidates):
  metric            MatchRank   keyword baseline
  Precision@5          0.9492             0.8954
  Precision@10         0.8962             0.8538
  Recall@10            0.6253             0.5840
  NDCG@5               0.8982             0.8142
  NDCG@10              0.9176             0.8530
  ROC-AUC              0.9812             0.9465
  Calibration ECE      0.0081

Sample query — ML candidate (writes 'ml', 'sklearn', 'etl'):
  1. [0.999] Machine Learning Engineer @ Fernway (Chicago, IL)
       matched: python, sql, scikit-learn, data pipelines | missing core: none
  ...

Drift check (new batch over-weights ML/data roles x4):
  tfidf_cosine                 PSI 0.104  moderate
  title_token_overlap          PSI 0.030  stable
  ...
```

## Results

Held-out test split: 130 candidates the model never saw, 5,200
candidate–job pairs, 39.4% relevant. The baseline is exact keyword overlap
(what a naive ATS filter does). Logistic regression and histogram gradient
boosting were compared on the validation split; logistic regression won on
NDCG@10 (0.9130 vs 0.9124) and was selected — the simpler, more interpretable
model, which also makes explanations defensible.

| Metric | MatchRank | Keyword baseline |
|---|---:|---:|
| Precision@5 | **0.949** | 0.895 |
| Precision@10 | **0.896** | 0.854 |
| Recall@10 | **0.625** | 0.584 |
| NDCG@5 | **0.898** | 0.814 |
| NDCG@10 | **0.918** | 0.853 |
| ROC-AUC | **0.981** | 0.946 |
| Calibration (ECE) | **0.008** | — |

Calibration is checked, not assumed: predicted probabilities track observed
rates closely (e.g. the 0.9–1.0 bin predicts 0.982 and observes 0.978 across
1,471 pairs; ECE 0.008 overall).

### Error analysis (measured, not anecdotal)

- **Unmapped synonyms are the biggest failure slice.** 477 test pairs where a
  needed core skill is written with an alias the canonicalizer doesn't know
  (`golang`, `py`, `tf`, `rn`, `k8`): the model misses 20.1% of the relevant
  ones at a 0.5 threshold. Fix path: expand the alias map / learn embeddings.
- **Cross-domain pairs** (2,320): only 2.1% are relevant; the model scores
  them 0.017 on average vs the baseline's 0.105 — it has learned domain and
  experience fit, not just keywords.
- At a 0.5 threshold overall: 180 false negatives and 218 false positives out
  of 5,200 test pairs.

## Architecture

```mermaid
flowchart LR
    A[Synthetic generator<br/>jobs + candidates + labels] --> B[Split by candidate<br/>train / validation / test]
    B --> C[Feature pipeline<br/>skill overlap + TF-IDF cosine]
    C --> D[Model selection<br/>logistic regression vs<br/>gradient boosting]
    D --> E[Versioned artifact<br/>model + metadata.json]
    E --> F[FastAPI /match<br/>ranked jobs + explanations]
    C --> G[Drift check<br/>PSI per feature]
    D --> H[Evaluation harness<br/>P@k R@k NDCG AUC ECE]
```

- **Data** (`data.py`) — 10 role templates across backend, frontend, ML, data,
  mobile, DevOps, security. Candidates write aliases (`k8s`, `ml`, `postgres`)
  the way real resumes do. Labels come from a documented ground-truth function
  (core-skill coverage weighted by proficiency, experience/domain/degree/
  location fit) plus Gaussian noise, graded 0–3.
- **Features** (`features.py`) — 17 features: exact vs alias-aware skill
  coverage, proficiency-weighted coverage, missing-core count, Jaccard,
  TF-IDF cosine between candidate summary and job description (1–2 grams,
  sublinear TF), experience gap, domain/degree/location fit. Leakage
  controls: splits are **by candidate**, TF-IDF is fit on training texts
  only, scaling lives inside the sklearn pipeline.
- **Model** (`model.py`) — scikit-learn logistic regression (selected) vs
  histogram gradient boosting, chosen on validation NDCG@10. Artifact is
  versioned (`1.0.0+<data-hash>`) with `metadata.json`: training date, data
  hash, split sizes, feature names, validation/test/baseline metrics,
  calibration bins.
- **Metrics** (`metrics.py`) — Precision@k, Recall@k, NDCG@k, ROC-AUC,
  calibration/ECE implemented from scratch and unit-tested against
  hand-computed cases, so every number can be explained line by line.
- **Serving** (`api.py`) — `POST /match` takes a candidate (and optionally
  jobs; otherwise ranks the built-in catalog) and returns ranked jobs with
  scores, matched/missing skills, and plain-English reasons. `GET /model-info`
  exposes version, data hash, and test metrics. Trains the default model on
  first use if no artifact exists, so it runs from a clean checkout.
- **Drift** (`drift.py`) — Population Stability Index per feature between
  training pairs and a new batch, with stable/moderate/significant bands.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt

PYTHONPATH=src .venv/bin/python -m matchrank.demo     # train + evaluate + rank + drift
PYTHONPATH=src .venv/bin/python -m matchrank.train    # save versioned artifact to artifacts/
PYTHONPATH=src .venv/bin/python -m matchrank.drift    # PSI drift report on a shifted batch
PYTHONPATH=src .venv/bin/uvicorn matchrank.api:app --reload   # serve on :8000
.venv/bin/python -m pytest -q                          # test suite
```

Example request:

```bash
curl -X POST localhost:8000/match -H 'Content-Type: application/json' -d '{
  "candidate": {"skills": {"python": 3, "ml": 2, "sklearn": 2, "sql": 3},
                "years_experience": 3, "domain": "ml"},
  "top_k": 5
}'
```

## What this demonstrates (mapped to ML/AI intern job descriptions)

| JD demand | Where it lives here |
|---|---|
| Python + scikit-learn modeling | Logistic regression & gradient boosting, selected on validation |
| Feature engineering / NLP basics | TF-IDF text features + structured skill-overlap features |
| Train/validation/test discipline, leakage awareness | Candidate-group splits, train-only vectorizer/scaler |
| Ranking & classification evaluation | P@k, R@k, NDCG, ROC-AUC, calibration/ECE, baseline comparison |
| Error analysis | Measured failure slices (synonyms, cross-domain, underqualified) |
| Model serving / APIs | FastAPI `/match` with explanations and input validation |
| MLOps basics | Versioned artifacts, metadata (data hash, metrics), drift detection (PSI), CI |
| Testing | Unit tests for metrics (hand-computed), features, API contract, drift |

## Limitations

- **Synthetic data.** Labels come from a known function, so absolute metrics
  are optimistic. The value is the end-to-end system and honest evaluation
  methodology, not the headline numbers.
- **Jobs repeat across splits** (candidates don't). Ranking new candidates
  against a known catalog is the intended use; cold-start jobs are untested.
- **Alias map is hand-built** and incomplete by design — the synonym failure
  slice above is the measured cost. Embeddings would be the next step.
- **No fairness audit.** Real hiring tools need bias testing across protected
  groups before any production use; this demo must not be used for real
  hiring decisions.
- Single-node, in-memory catalog; no auth, rate limiting, or persistence.

## Roadmap

- Sentence-embedding features to close the synonym gap, evaluated the same way
- Learning-to-rank objective (pairwise/listwise) vs the current classifier
- Fairness slice metrics and threshold analysis
- Docker packaging and a hosted demo

## License

MIT — see [LICENSE](LICENSE).
