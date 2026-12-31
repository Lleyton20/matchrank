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

## Features (18)

Exact keyword overlap (the baseline signal), alias-aware core/nice coverage,
proficiency-weighted coverage, missing-core count, Jaccard, TF-IDF cosine
between candidate summary and job description, LSA cosine (that TF-IDF
matrix projected through a 30-component TruncatedSVD), experience gap +
under/overqualified flags, domain match, degree gap, location fit, skill
counts, title-token overlap.

Leakage controls to name out loud:
1. Split **by candidate** — the model is tested on people it never saw.
2. TF-IDF vocabulary fit on **training texts only**, then frozen.
3. The SVD is fit on **training texts only**, then frozen — same rule.
4. Standardization inside the sklearn pipeline, fit on train only.
5. Model selection on validation; test touched once, at the end.

Known weakness: jobs appear in multiple splits. That's realistic for ranking
new candidates against a known catalog, and I list it as a limitation — and
the cold-start evaluation (below) now measures the held-out-job direction
separately instead of leaving it untested.

## Model choice

Logistic regression vs histogram gradient boosting, selected on validation
NDCG@10: 0.9119 vs 0.9115 — logistic regression won and is more interpretable.
Largest standardized coefficients: proficiency-weighted core coverage (+3.46),
domain match (+1.44), experience gap (+1.07), nice-to-have coverage (+0.82).
The LSA cosine earns a real but modest +0.26; plain TF-IDF cosine drops to
+0.05 once LSA is present — the latent projection carries most of what the
raw text overlap was contributing.
Exact keyword overlap actually gets a small negative weight once the
alias-aware features are present — the model learned keywords alone mislead.

## Evaluation

Metrics implemented from scratch (P@k, R@k, NDCG with exponential gain,
ROC-AUC via Mann-Whitney ranks with tie handling, calibration bins + ECE),
each unit-tested on hand-computed cases. Held-out test (130 unseen
candidates, 5,200 pairs): NDCG@10 0.917 vs baseline 0.853, Precision@5 0.946
vs 0.895, ROC-AUC 0.981 vs 0.946, ECE 0.008. Calibration: the 0.9–1.0 bin
predicts 0.982, observes 0.978 — probabilities mean what they say, which
matters if a product thresholds on them.

## Error analysis (the part interviewers respect)

- Unmapped synonyms: 477 test pairs, 20.1% of relevant ones missed at 0.5.
  Next step would be embeddings or a learned alias map.
- **LSA did not fix that slice — say this before they find it.** I added an
  LSA cosine (TF-IDF → TruncatedSVD, 30 components, train-only fit) as the
  classic first embedding step. Headline NDCG was unchanged within noise
  (0.917 vs 0.918) and the synonym miss rate stayed at 20.1%. Why: `golang`,
  `py`, `tf` appear only in candidate summaries, never in job descriptions,
  so no co-occurrence path links them to `go` / `python` / `tensorflow` for
  LSA to learn. A pretrained sentence embedding could bring that outside
  knowledge; a corpus-internal method cannot. Knowing *why* a technique
  failed on your data is the interview answer.
- Cross-domain: model averages 0.017 on pairs that are 2.1% relevant, vs
  baseline 0.105 — it learned fit, not just keywords.
- 178 false negatives / 217 false positives at 0.5 on 5,200 pairs; threshold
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
  roles over-weighted ×4 flags `lsa_cosine` at PSI 0.137 (moderate) first,
  then `tfidf_cosine` at 0.104 — text mix shifts before structured
  features do.
- CI runs the test suite plus the full demo (train + evaluate + rank +
  drift) on every push.

## Slice check + threshold analysis (added later)

Overall metrics hid *who* the model works for, so I added `fairness.py`:
per-group selection rate, precision, recall, and FPR by degree, experience
band, and candidate domain — computed from scratch on confusion counts,
with undefined rates (empty denominator) reported as such, never as 0 —
plus a sweep of the decision threshold.

What it found on the test split, and how to say it honestly:

- Juniors (<2y) are selected at 0.312 / recall 0.873 vs seniors (5y+) at
  0.465 / 0.937 — a 0.154 selection-rate gap. Say the next part out loud:
  part of that gap is built into the ground truth (the labeling function
  rewards experience fit), so the slice check is measuring a real property
  of the data-generating process, not discovering discrimination. Its job
  is to make the effect visible and quantified.
- Degree slices are tight (gap 0.046); domain gap is 0.197 (mobile lowest).
- Threshold sweep: at 0.3, recall 0.959 with 84 missed matches; at 0.7,
  precision 0.937 but 329 missed. "0.5 is a product decision, not a
  default" is the interview line — candidates want recall, recruiters
  want precision.
- **Never call this a fairness audit of protected groups.** The synthetic
  data has no protected attributes. This is slice/threshold methodology;
  a real hiring system would need protected-group testing first, and the
  README says this demo must not be used for real hiring decisions.

## Learning-to-rank comparison (added later)

The pointwise models score each pair alone; ranking is the actual task,
so I built the pairwise version in `ranking.py`: for each candidate,
a higher-graded job minus a lower-graded job is a positive training
example, its mirror image is the negative, pairs are capped at 200 per
candidate (77,944 preference pairs from the training split), and a
no-intercept logistic model learns weights scored as `w · x`.

Say the result plainly: **a near-tie.** Validation NDCG@10 0.915 vs the
pointwise model's 0.912; test NDCG@10 0.917 vs 0.917 (pairwise 0.9168,
pointwise 0.9174), Precision@10 identical at 0.896. Why: the labels come
from a per-pair ground-truth function, so there is little cross-pair
structure for a pairwise loss to exploit. The ranker stays a measured
comparison in `metadata.json`, not the served model — its scores are
ranking scores, and the sigmoid squash used for ROC-AUC is not a
calibrated probability. Swapping in a tie would trade calibration for
nothing; knowing when *not* to swap is the interview answer.

## Listwise comparison (added later)

Pairwise looks at two jobs at a time; listwise looks at a candidate's
whole list. I added a ListNet ranker in `ranking.py`: grades become a
target distribution (softmax over grades), scores become a predicted
distribution (softmax over scores), and full-batch gradient descent —
written from scratch with NumPy, weights starting at zero, so it is
fully deterministic — minimises the cross-entropy over 390 training
lists (loss 3.689 → 3.405).

Say the result plainly: **it does not beat the served model.**
Validation NDCG@10 0.9118 vs pointwise 0.9119 — a tie — and test
0.9120 vs 0.9174, Precision@10 0.895 vs 0.896. It beats the keyword
baseline (0.853) easily. The explanation is the same as the pairwise
one: labels come from a per-pair ground-truth function, so there is
little whole-list structure for a listwise loss to exploit. Three
ranking objectives have now been measured on the same splits and the
simple pointwise model still wins — that is a finding, not a failure,
and the listwise ranker stays a comparison in `metadata.json`
(`listwise_ranking`), not the served model.

## Cold-start jobs (added later)

The main split is by candidate, so an interviewer can fairly ask:
"your jobs repeat across splits — what happens with a posting the
model never saw?" Now there is a measured answer. `coldstart.py`
holds out 84 of 420 jobs deterministically: no training pair touches
them and the TF-IDF/LSA fit never sees their descriptions (that second
part matters — otherwise the text features leak the held-out catalog).
The logistic-regression pipeline retrains on seen jobs only (12,457
training pairs) and the same 130 test candidates are scored on
seen-job pairs (4,179) and cold-job pairs (1,021).

Say the result with the caveat first: **compare ROC-AUC, not NDCG.**
Each candidate's cold list is only ~8 pairs (vs ~32 seen), which
inflates @10 metrics on the cold side — cold NDCG@10 reads 0.971 vs
seen 0.930 for that reason alone. ROC-AUC is pair-level and doesn't
care about list length: seen 0.983 vs cold 0.972, a small real cost of
−0.011, and cold still beats the keyword baseline's 0.935 AUC. Also
say the scope plainly: cold jobs are new postings from the same role
templates — catalog growth within known role types, not wholly new
kinds of jobs. The served model still trains on the full catalog; this
is an evaluation in `metadata.json` (`cold_start_jobs`), not a second
model.

## Bootstrap confidence intervals (added later)

A point estimate like NDCG 0.917 vs baseline 0.853 invites the question
"is that gap real, or luck of the split?" — so `bootstrap.py` answers it
with a **candidate-cluster bootstrap**: resample the 130 test candidates
with replacement 200 times, keep each candidate's pairs together (pairs
sharing a candidate are not independent — resampling pairs would make
the interval too narrow), and recompute NDCG@10, Precision@10, and
ROC-AUC on every resample. The 2.5th–97.5th percentiles are the 95% CI.

The comparison that matters is **paired**: the same resampled candidates
are scored by the model and the keyword baseline, so the difference
interval removes candidate-difficulty noise. Results: NDCG@10 0.917,
CI [0.903, 0.930], paired diff +0.064 [+0.049, +0.080]; Precision@10
diff +0.042 [+0.030, +0.055]; ROC-AUC diff +0.035 [+0.026, +0.041].
Every paired interval excludes zero — say exactly that, and then say
the limit: this bounds resampling noise on *this* synthetic test set,
not performance on real or shifted data (cold-start covers unseen jobs;
nothing here covers real hiring data). Duplicate candidate draws get
distinct keys in the implementation, or a candidate drawn twice would
silently merge into one longer list and corrupt the ranking metrics.

## Docker packaging (added 2026-12-20)

`docker compose up --build` serves the API on :8000 from a pinned
`python:3.12-slim` image running as a non-root user, with a HEALTHCHECK on
the real `/health` route and no secrets baked in. The interview point:
the trained `.pkl` is gitignored, so the image deliberately does not copy
one in — the API trains the default seeded model on first use (its
documented behaviour), or a locally trained `artifacts/` directory can be
mounted read-only over `/app/artifacts`. Packaging properties (pinned
base, non-root, healthcheck, no secrets, no assumed artifact) are asserted
by 8 tests in `tests/test_packaging.py`. Honest limit: the build sandbox
has no Docker daemon, so the image build was validated statically, not
executed — say that plainly if asked.

## What I'd do next

1. Pretrained sentence embeddings for skill/text similarity to close the
   synonym gap, measured against the same harness (LSA baseline exists
   and did not close it — see Error analysis).
2. Real feedback data (clicks/applies) with position-bias correction.

## Numbers to have memorized

26,000 pairs · 130 unseen test candidates · NDCG@10 0.917 vs 0.853 baseline ·
ROC-AUC 0.981 vs 0.946 · ECE 0.008 · synonym slice miss rate 20.1% (LSA did
not move it — aliases are candidate-side only) ·
junior-vs-senior selection gap 0.154 · threshold 0.3 → FN 84 vs 0.7 → FN 329 ·
18 features · PSI drift threshold 0.25 · pairwise LTR: 77,944 preference
pairs, validation NDCG 0.915 / test 0.917 — a near-tie with pointwise, so
the pointwise model stays served · listwise ListNet: 390 training lists,
loss 3.689 → 3.405, validation NDCG 0.912 / test 0.912 — ties validation,
below pointwise on test, so it also stays a comparison · cold-start jobs:
84 of 420 jobs held out of training and the TF-IDF/LSA fit entirely,
ROC-AUC 0.972 on cold jobs vs 0.983 on seen (compare AUC, not NDCG —
cold lists are ~8 pairs long and that inflates @10 metrics) ·
bootstrap CIs: 200 candidate-cluster resamples, NDCG@10 0.917
[0.903, 0.930], paired diff vs baseline +0.064 [+0.049, +0.080] —
no paired interval includes zero.
