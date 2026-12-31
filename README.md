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
  logistic_regression      NDCG@10 0.9119  ROC-AUC 0.9801 <- selected
  hist_gradient_boosting   NDCG@10 0.9115  ROC-AUC 0.9818

Held-out test results (5200 pairs, 130 unseen candidates):
  metric            MatchRank   keyword baseline
  Precision@5          0.9462             0.8954
  Precision@10         0.8962             0.8538
  Recall@10            0.6253             0.5840
  NDCG@5               0.8952             0.8142
  NDCG@10              0.9174             0.8530
  ROC-AUC              0.9811             0.9465
  Calibration ECE      0.0085

Learning-to-rank comparison (pairwise logistic ranker, 77944 training preference pairs):
  validation NDCG@10  pairwise 0.9146  vs pointwise 0.9119
  test NDCG@10        pairwise 0.9168  vs pointwise 0.9174  vs keyword baseline 0.8530
  test Precision@10   pairwise 0.8962  test ROC-AUC (squashed scores) 0.9814

Listwise comparison (ListNet ranker, 390 training lists, loss 3.6889 -> 3.4049):
  validation NDCG@10  listwise 0.9118  vs pointwise 0.9119
  test NDCG@10        listwise 0.9120  vs pointwise 0.9174  vs keyword baseline 0.8530
  test Precision@10   listwise 0.8954  test ROC-AUC (squashed scores) 0.9763

Bootstrap 95% CIs (candidate-cluster, 200 resamples of 130 candidates; paired vs baseline):
  NDCG@10        0.9174  CI [0.9034, 0.9302]  diff vs baseline +0.0644  CI [+0.0489, +0.0799]
  Precision@10   0.8962  CI [0.8630, 0.9300]  diff vs baseline +0.0423  CI [+0.0300, +0.0554]
  ROC-AUC        0.9811  CI [0.9772, 0.9851]  diff vs baseline +0.0346  CI [+0.0261, +0.0414]

Cold-start jobs (retrain without 84 of 420 jobs — no training pair, no TF-IDF/LSA fit text from them):
  test NDCG@10  seen jobs 0.9300  vs cold jobs 0.9711  vs cold keyword baseline 0.9329
  test pairs    seen 4179  cold 1021  NDCG@10 gap (seen - cold) -0.0411
  test ROC-AUC  seen jobs 0.9830  vs cold jobs 0.9721  (pair-level, list-length independent — the cleaner comparison)

Slice check at threshold 0.5 (selection rate / recall by group):
  junior (<2y)     sel 0.312  recall 0.873  pairs 1600
  senior (5y+)     sel 0.465  recall 0.937  pairs 1880
  ...
Threshold sweep (overall):
  t=0.3  precision 0.845  recall 0.959  FPR 0.114  FN 84  FP 360
  t=0.5  precision 0.896  recall 0.913  FPR 0.069  FN 178  FP 217
  t=0.7  precision 0.937  recall 0.839  FPR 0.037  FN 329  FP 116

Sample query — ML candidate (writes 'ml', 'sklearn', 'etl'):
  1. [0.999] Machine Learning Engineer @ Fernway (Chicago, IL)
       matched: python, sql, scikit-learn, data pipelines | missing core: none
  ...

Drift check (new batch over-weights ML/data roles x4):
  lsa_cosine                   PSI 0.137  moderate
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
| Precision@5 | **0.946** | 0.895 |
| Precision@10 | **0.896** | 0.854 |
| Recall@10 | **0.625** | 0.584 |
| NDCG@5 | **0.895** | 0.814 |
| NDCG@10 | **0.917** | 0.853 |
| ROC-AUC | **0.981** | 0.946 |
| Calibration (ECE) | **0.008** | — |

Calibration is checked, not assumed: predicted probabilities track observed
rates closely (e.g. the 0.9–1.0 bin predicts 0.982 and observes 0.978 across
1,465 pairs; ECE 0.008 overall).

### Uncertainty (bootstrap confidence intervals)

Point metrics hide how much of a gap is resampling noise, so `bootstrap.py`
resamples the 130 test **candidates** with replacement (200 replicates,
keeping each candidate's pairs together — pairs sharing a candidate are
not independent, so a pair-level bootstrap would understate the width)
and recomputes the headline metrics each time. The paired difference
resamples the same candidates for both systems:

| Metric | Estimate | 95% CI | Diff vs baseline | Paired 95% CI |
|---|---:|---:|---:|---:|
| NDCG@10 | 0.917 | [0.903, 0.930] | +0.064 | [+0.049, +0.080] |
| Precision@10 | 0.896 | [0.863, 0.930] | +0.042 | [+0.030, +0.055] |
| ROC-AUC | 0.981 | [0.977, 0.985] | +0.035 | [+0.026, +0.041] |

Every paired interval excludes zero: on this test set the model's lead
over the keyword baseline is larger than candidate-resampling noise.
That is a statement about this synthetic test set, not about new data
from a different distribution — the cold-start check below covers the
unseen-jobs direction. Stored in `metadata.json` (`bootstrap_ci`).

### Error analysis (measured, not anecdotal)

- **Unmapped synonyms are the biggest failure slice.** 477 test pairs where a
  needed core skill is written with an alias the canonicalizer doesn't know
  (`golang`, `py`, `tf`, `rn`, `k8`): the model misses 20.1% of the relevant
  ones at a 0.5 threshold. Fix path: expand the alias map / learn embeddings.
- **LSA was tried against that slice — and did not fix it (measured).** The
  pipeline now also computes an LSA cosine (TF-IDF → 30-component
  TruncatedSVD, fit on training texts only). Headline ranking was unchanged
  within noise (NDCG@10 0.917 vs 0.918 without it) and the synonym miss rate
  stayed at 20.1%. The reason is structural: the unmapped aliases appear
  only in candidate summaries, never in job descriptions, so there is no
  co-occurrence bridge for LSA to learn them from. The feature is kept —
  the model gives it a real positive weight (+0.26 standardized) and it
  is the honest baseline a neural embedding would have to beat — but the
  README does not claim it closed the gap. It didn't.
- **Cross-domain pairs** (2,320): only 2.1% are relevant; the model scores
  them 0.017 on average vs the baseline's 0.105 — it has learned domain and
  experience fit, not just keywords.
- At a 0.5 threshold overall: 178 false negatives and 217 false positives out
  of 5,200 test pairs.

### Slice check + threshold analysis (measured on the same test split)

Overall metrics can hide a model that works for one kind of candidate and
not another, so `fairness.py` re-measures the test split by candidate
degree, experience band, and domain, and sweeps the decision threshold.
Rates with an empty denominator report as undefined, never as 0.

- **Experience is the widest slice gap.** At 0.5, juniors (<2y) are
  selected at 0.312 with recall 0.873, vs seniors (5y+) at 0.465 / 0.937 —
  a 0.154 selection-rate gap. Part of that gap is in the ground truth
  itself (the labeling function rewards experience and proficiency fit),
  which is exactly why the slice check exists: it makes the effect
  visible and quantified instead of hidden inside the overall NDCG.
  Degree slices are close (selection-rate gap 0.046, bachelor lowest,
  PhD highest); candidate-domain gap is 0.197 (mobile lowest, ML highest).
- **The 0.5 threshold is a choice, and now a measured one:**

  | Threshold | Precision | Recall | FPR | FN | FP |
  |---:|---:|---:|---:|---:|---:|
  | 0.3 | 0.845 | 0.959 | 0.114 | 84 | 360 |
  | 0.5 | 0.896 | 0.913 | 0.069 | 178 | 217 |
  | 0.7 | 0.937 | 0.839 | 0.037 | 329 | 116 |

  Lowering the threshold to 0.3 nearly halves missed matches (FN 178 → 84)
  at the cost of more false alarms — the right operating point depends on
  whether the product serves candidates (favor recall) or recruiters
  (favor precision). Full sweep (0.3–0.7) is in the demo output and in
  `metadata.json` (`threshold_sweep`, `slice_metrics`).

> **Not a protected-class fairness audit.** The synthetic data has no
> protected attributes (race, gender, age, …), so these slices are the
> methodology — per-group rates and gaps, computed from scratch — run on
> the attributes the data actually has. A real hiring tool would need
> protected-group testing, with the legal/ethical handling that
> requires, before any production use.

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
- **Features** (`features.py`) — 18 features: exact vs alias-aware skill
  coverage, proficiency-weighted coverage, missing-core count, Jaccard,
  TF-IDF cosine between candidate summary and job description (1–2 grams,
  sublinear TF), an LSA cosine (the same TF-IDF matrix projected through
  a 30-component TruncatedSVD), experience gap, domain/degree/location
  fit. Leakage controls: splits are **by candidate**, TF-IDF and the SVD
  are fit on training texts only, scaling lives inside the sklearn
  pipeline.
- **Model** (`model.py`) — scikit-learn logistic regression (selected) vs
  histogram gradient boosting, chosen on validation NDCG@10. Artifact is
  versioned (`1.0.0+<data-hash>`) with `metadata.json`: training date, data
  hash, split sizes, feature names, validation/test/baseline metrics,
  calibration bins, slice metrics, and the threshold sweep.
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
- **Learning-to-rank comparisons** (`ranking.py`) — a pairwise logistic
  ranker trained on within-candidate grade preferences (feature
  differences, mirrored both directions, capped per candidate), scored
  as `w · x`, and a listwise ListNet ranker trained on each candidate's
  whole list at once (softmax over grades vs softmax over scores,
  cross-entropy minimised by from-scratch gradient descent). Both are
  evaluated on the same splits as the pointwise models and are
  comparisons, not the served model: their scores are ranking scores,
  not calibrated probabilities.
- **Bootstrap CIs** (`bootstrap.py`) — candidate-cluster bootstrap
  (200 resamples) for NDCG@10 / Precision@10 / ROC-AUC, with a paired
  model-minus-baseline interval on the same resampled candidates.
  Stored in `metadata.json` and printed by the demo.
- **Cold-start evaluation** (`coldstart.py`) — a deterministic 20%
  job holdout: the model class is retrained with no training pair and
  no TF-IDF/LSA fit text from the held-out jobs, then the same test
  candidates are scored on seen vs cold jobs (ROC-AUC 0.983 vs 0.972).
  Stored in `metadata.json` and printed by the demo.
- **Slice + threshold analysis** (`fairness.py`) — per-group selection
  rate, precision, recall/TPR, FPR and max−min gaps by degree, experience
  band, and candidate domain, plus a threshold sweep (precision/recall/
  FPR/FN/FP per operating point), all from scratch on confusion counts.
  Stored in `metadata.json` and printed by the demo.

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

Or with Docker (no local Python setup needed):

```bash
docker compose up --build        # serves the API on :8000
curl localhost:8000/health       # {"status":"ok"}
curl localhost:8000/model-info   # version, data hash, held-out test metrics
```

The image is pinned `python:3.12-slim`, runs as a non-root user, carries a
`/health` HEALTHCHECK, and bakes in no secrets (the service has none). The
trained artifact (`*.pkl`) is not committed to git, so the container does
not assume one: the API trains the default seeded model on first use, or
you can mount a locally trained `artifacts/` directory over `/app/artifacts`
(read-only volume shown, commented, in `docker-compose.yml`). Packaging is
covered by tests asserting the pinned base, non-root user, healthcheck
target, and no-secrets properties. Honest limit: no Docker daemon exists in
the build environment this was written in, so `docker compose up` was
validated statically (packaging tests + Compose YAML parse) plus the full
Python test/demo suite — the first run on a Docker machine is the live proof.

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
| Feature engineering / NLP basics | TF-IDF + LSA (SVD) text features + structured skill-overlap features, with the LSA result measured honestly against the synonym slice |
| Train/validation/test discipline, leakage awareness | Candidate-group splits, train-only vectorizer/scaler |
| Ranking & classification evaluation | P@k, R@k, NDCG, ROC-AUC, calibration/ECE, baseline comparison |
| Learning-to-rank | Pairwise logistic ranker on within-candidate preferences and a listwise ListNet ranker on whole lists, both measured against the pointwise models on validation + test NDCG (neither beats it, reported honestly) |
| Error analysis | Measured failure slices (synonyms, cross-domain, underqualified) |
| Responsible ML: slice fairness + threshold analysis | Per-group rates/gaps by degree, experience, domain; threshold sweep with FN/FP costs (not a protected-class audit — synthetic data has none) |
| Model serving / APIs | FastAPI `/match` with explanations and input validation |
| MLOps basics | Versioned artifacts, metadata (data hash, metrics), drift detection (PSI), CI |
| Containers / deployment | Pinned non-root Docker image + one-command Compose stack serving the API, healthchecked, packaging covered by tests |
| Testing | Unit tests for metrics (hand-computed), features, API contract, drift |

### Learning-to-rank comparison (measured, same held-out test split)

The served models are pointwise classifiers — each pair is scored on its
own. `ranking.py` trains the pairwise alternative: for each candidate,
jobs with a higher grade than another job contribute the feature
difference as a positive preference example (mirrored as a negative), and
a logistic model with no intercept learns weights so `w · x` orders a
candidate's jobs. 77,944 preference pairs were built from the training
split (capped at 200 per candidate).

| Model | Validation NDCG@10 | Test NDCG@10 | Test Precision@10 |
|---|---:|---:|---:|
| Pairwise logistic ranker | **0.915** | 0.917 | 0.896 |
| Pointwise logistic regression (served) | 0.912 | **0.917** | 0.896 |
| Keyword baseline | — | 0.853 | 0.854 |

The honest read: a near-tie. The pairwise objective edges the pointwise
model on validation (+0.003) and lands 0.001 below it on test — within
noise, with identical Precision@10. That makes sense here: the labels
come from a per-pair ground-truth function, so there is little
cross-pair structure for a pairwise loss to exploit beyond what the
pointwise model already sees. The pairwise ranker therefore stays a
measured comparison in `metadata.json` (`learning_to_rank`), not the
served model — its scores are not calibrated probabilities, and swapping
the served model for a tie would trade calibration for nothing.

### Listwise comparison (measured, same held-out test split)

The listwise alternative optimises each candidate's whole list at once:
ListNet turns the grades into a target distribution (softmax over
grades) and the model's scores into a predicted distribution (softmax
over scores), and gradient descent — implemented from scratch with
NumPy, full-batch, deterministic from zero weights — minimises the
cross-entropy between them over 390 training lists (loss 3.689 → 3.405).

| Model | Validation NDCG@10 | Test NDCG@10 | Test Precision@10 |
|---|---:|---:|---:|
| Listwise ListNet ranker | 0.912 | 0.912 | 0.895 |
| Pointwise logistic regression (served) | 0.912 | **0.917** | 0.896 |
| Keyword baseline | — | 0.853 | 0.854 |

The honest read: the listwise model ties the pointwise model on
validation (0.9118 vs 0.9119) and lands 0.005 below it on test — it
comfortably beats the keyword baseline but does not beat the served
model, for the same structural reason as the pairwise result: per-pair
ground-truth labels leave little whole-list structure for a listwise
loss to exploit. It stays a measured comparison in `metadata.json`
(`listwise_ranking`), not the served model.

### Cold-start jobs (measured: new postings the model never trained on)

The main split is by candidate, so jobs repeat across splits. Real
catalogs grow, so `coldstart.py` measures the other direction: 84 of
420 jobs (20%, deterministic split) are held out completely — no
training pair involves them and the TF-IDF/LSA fit never sees their
descriptions — the logistic-regression pipeline is retrained on seen
jobs only (12,457 training pairs), and the same 130 test candidates are
scored on seen-job pairs (4,179) and cold-job pairs (1,021).

| Test subset | NDCG@10 | ROC-AUC |
|---|---:|---:|
| Seen jobs (retrain) | 0.930 | 0.983 |
| **Cold jobs (never trained on)** | 0.971 | 0.972 |
| Cold jobs, keyword baseline | 0.933 | 0.935 |

Read the ROC-AUC column, not the NDCG column: each candidate's cold
list is short (~8 pairs vs ~32 seen), which inflates @10 ranking
metrics on the cold side. ROC-AUC is pair-level and list-length
independent, and it shows a small, real cold-start cost — 0.972 vs
0.983 (−0.011) — while still beating the keyword baseline on cold jobs
(0.935). Cold jobs here are new postings from the same role templates,
so this measures catalog growth within known role types, not wholly
new kinds of jobs. The served artifact still trains on the full
catalog; this lives in `metadata.json` (`cold_start_jobs`) as a
measured evaluation only.

## Limitations

- **Synthetic data.** Labels come from a known function, so absolute metrics
  are optimistic. The value is the end-to-end system and honest evaluation
  methodology, not the headline numbers.
- **Jobs repeat across splits** (candidates don't) in the main evaluation.
  Cold-start jobs are now measured separately (see above): a retrain that
  never sees 20% of jobs loses 0.011 ROC-AUC on them (0.972 vs 0.983) —
  but those cold jobs come from the same role templates, so wholly new
  kinds of jobs remain untested.
- **Alias map is hand-built** and incomplete by design — the synonym failure
  slice above is the measured cost. LSA embeddings were added and measured
  against that slice and did not move it (see Error analysis for why);
  pretrained sentence embeddings are the remaining next step.
- **Slice analysis is not a protected-class fairness audit.** Slices cover
  degree, experience band, and domain — the attributes synthetic data has.
  Real hiring tools need bias testing across protected groups before any
  production use; this demo must not be used for real hiring decisions.
- **Bootstrap CIs measure test-set resampling noise only.** They say the
  lead over the baseline is not an artefact of which candidates landed
  in the test split; they do not bound performance on real hiring data
  or a shifted distribution.
- Single-node, in-memory catalog; no auth, rate limiting, or persistence.

## Roadmap

- Pretrained sentence-embedding features to close the synonym gap,
  evaluated the same way (LSA baseline now exists and did not close it)
- A hosted demo (Docker packaging shipped 2026-12-20; hosting still needs a host)

## License

MIT — see [LICENSE](LICENSE).
