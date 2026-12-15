# MatchRank walkthrough — explaining it in an interview

## The 30-second version

"MatchRank ranks jobs for a candidate. I built the whole ML lifecycle around
it: a synthetic data generator with transparent labeling, a feature pipeline
combining skill-overlap features with TF-IDF text similarity, model selection
between logistic regression and gradient boosting on a validation split,
held-out ranking evaluation against a keyword baseline, a FastAPI serving
endpoint that explains each ranking, and PSI drift detection. The data is
synthetic and I say so up front — the point is demonstrating correct ML
methodology end to end."

## Why this problem

Job matching is a ranking problem I live every week as an applicant. Keyword
filters miss candidates who write "k8s" instead of "Kubernetes" and can't
weigh experience fit or proficiency. That gap is measurable, which makes it a
good ML demo: there is a clear baseline to beat and clear failure modes.

## Data: synthetic, on purpose, labeled honestly

- 10 role templates (backend, frontend, ML, data, mobile, DevOps, security),
  420 jobs, 650 candidates, 40 pairs per candidate = 26,000 labeled pairs.
- Candidates sometimes write aliases (`ml`, `sklearn`, `postgres`) and a few
  aliases the system deliberately doesn't know (`golang`, `py`, `tf`) — that
  creates a real, measurable synonym failure mode instead of a perfect world.
- Labels: a documented ground-truth function (proficiency-weighted core-skill
  coverage 46%, experience fit 16%, domain 14%, nice-to-haves, degree,
  location) + Gaussian noise, graded 0–3, binary at grade ≥ 2.
- If asked "isn't the model just learning your labeling function?" — yes,
  partly, and that's exactly why I don't claim production performance. What
  transfers is the methodology: leakage-safe splits, baseline comparison,
  calibration, error slices, drift checks. With real click/apply data the
  same pipeline would train unchanged.

## Features (17)

Exact keyword overlap (the baseline signal), alias-aware core/nice coverage,
proficiency-weighted coverage, missing-core count, Jaccard, TF-IDF cosine
between candidate summary and job description, experience gap +
under/overqualified flags, domain match, degree gap, location fit, skill
counts, title-token overlap.

Leakage controls to name out loud:
1. Split **by candidate** — the model is tested on people it never saw.
2. TF-IDF vocabulary fit on **training texts only**, then frozen.
3. Standardization inside the sklearn pipeline, fit on train only.
4. Model selection on validation; test touched once, at the end.

Known weakness: jobs appear in multiple splits. That's realistic for ranking
new candidates against a known catalog, and I list it as a limitation.

## Model choice

Logistic regression vs histogram gradient boosting, selected on validation
NDCG@10: 0.9130 vs 0.9124 — logistic regression won and is more interpretable.
Largest standardized coefficients: proficiency-weighted core coverage (+3.47),
domain match (+1.44), experience gap (+1.07), nice-to-have coverage (+0.82).
Exact keyword overlap actually gets a small negative weight once the
alias-aware features are present — the model learned keywords alone mislead.

## Evaluation

Metrics implemented from scratch (P@k, R@k, NDCG with exponential gain,
ROC-AUC via Mann-Whitney ranks with tie handling, calibration bins + ECE),
each unit-tested on hand-computed cases. Held-out test (130 unseen
candidates, 5,200 pairs): NDCG@10 0.918 vs baseline 0.853, Precision@5 0.949
vs 0.895, ROC-AUC 0.981 vs 0.946, ECE 0.008. Calibration: the 0.9–1.0 bin
predicts 0.982, observes 0.978 — probabilities mean what they say, which
matters if a product thresholds on them.

## Error analysis (the part interviewers respect)

- Unmapped synonyms: 477 test pairs, 20.1% of relevant ones missed at 0.5.
  Next step would be embeddings or a learned alias map.
- Cross-domain: model averages 0.017 on pairs that are 2.1% relevant, vs
  baseline 0.105 — it learned fit, not just keywords.
- 180 false negatives / 218 false positives at 0.5 on 5,200 pairs; threshold
  choice is a product decision (recall for candidates vs precision for
  recruiters), and ranking metrics matter more than the 0.5 cut.

## Serving and MLOps

- FastAPI `POST /match`: candidate in, ranked jobs out with score, matched
  and missing skills, plain-English reasons. Pydantic validation (422 on bad
  input). `GET /model-info` exposes version, data hash, test metrics.
- Artifact versioning: `1.0.0+<data-hash-prefix>` plus `metadata.json` with
  training date, data hash, split sizes, feature list, all metrics. You can
  always answer "which model, trained on what, how well did it do?"
- Drift: PSI per feature between training distribution and a new batch;
  <0.1 stable, 0.1–0.25 moderate, >0.25 significant. Demo batch with ML/data
  roles over-weighted ×4 flags `tfidf_cosine` at PSI 0.104 (moderate) first —
  text mix shifts before structured features do.
- CI runs the test suite plus the full demo (train + evaluate + rank +
  drift) on every push.

## Slice check + threshold analysis (added later)

Overall metrics hid *who* the model works for, so I added `fairness.py`:
per-group selection rate, precision, recall, and FPR by degree, experience
band, and candidate domain — computed from scratch on confusion counts,
with undefined rates (empty denominator) reported as such, never as 0 —
plus a sweep of the decision threshold.

What it found on the test split, and how to say it honestly:

- Juniors (<2y) are selected at 0.309 / recall 0.866 vs seniors (5y+) at
  0.466 / 0.938 — a 0.157 selection-rate gap. Say the next part out loud:
  part of that gap is built into the ground truth (the labeling function
  rewards experience fit), so the slice check is measuring a real property
  of the data-generating process, not discovering discrimination. Its job
  is to make the effect visible and quantified.
- Degree slices are tight (gap 0.046); domain gap is 0.201 (mobile lowest).
- Threshold sweep: at 0.3, recall 0.959 with 84 missed matches; at 0.7,
  precision 0.937 but 326 missed. "0.5 is a product decision, not a
  default" is the interview line — candidates want recall, recruiters
  want precision.
- **Never call this a fairness audit of protected groups.** The synthetic
  data has no protected attributes. This is slice/threshold methodology;
  a real hiring system would need protected-group testing first, and the
  README says this demo must not be used for real hiring decisions.

## What I'd do next

1. Sentence embeddings for skill/text similarity to close the synonym gap,
   measured against the same harness.
2. Learning-to-rank (pairwise) instead of pointwise classification.
3. Real feedback data (clicks/applies) with position-bias correction.

## Numbers to have memorized

26,000 pairs · 130 unseen test candidates · NDCG@10 0.918 vs 0.853 baseline ·
ROC-AUC 0.981 vs 0.946 · ECE 0.008 · synonym slice miss rate 20.1% ·
junior-vs-senior selection gap 0.157 · threshold 0.3 → FN 84 vs 0.7 → FN 326 ·
17 features · PSI drift threshold 0.25.
