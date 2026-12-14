"""FastAPI serving layer: POST /match ranks jobs for a candidate.

If no trained artifact exists yet, the service trains the default seeded
model on first use and caches it, so `uvicorn matchrank.api:app` works
from a clean checkout. In production you would ship the artifact from
`python -m matchrank.train` instead of training at boot.
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .data import Candidate, Job, generate_dataset
from .features import explain
from .model import TrainedModel, load_artifact, train_and_evaluate

app = FastAPI(title="MatchRank", version="1.0.0",
              description="ML job matching: ranked jobs with explanations.")


class CandidateIn(BaseModel):
    skills: dict[str, float] = Field(
        ..., description="Written skill -> years of experience, e.g. {'python': 3}")
    years_experience: float = Field(..., ge=0, le=60)
    domain: str = "backend"
    location: str = "Remote"
    wants_remote: bool = True
    degree: str = "bachelor"
    summary: str = ""


class JobIn(BaseModel):
    job_id: str
    title: str
    company: str = ""
    domain: str = "backend"
    core_skills: list[str]
    nice_skills: list[str] = []
    min_years: float = 0
    location: str = "Remote"
    remote: bool = True
    min_degree: str = "none"
    description: str = ""


class MatchRequest(BaseModel):
    candidate: CandidateIn
    jobs: list[JobIn] | None = Field(
        None, description="Jobs to rank; omit to rank the built-in catalog")
    top_k: int = Field(10, ge=1, le=100)


class MatchResult(BaseModel):
    job_id: str
    title: str
    company: str
    score: float
    matched_skills: list[str]
    missing_core_skills: list[str]
    reasons: list[str]


class MatchResponse(BaseModel):
    model_version: str
    results: list[MatchResult]


@lru_cache(maxsize=1)
def get_model() -> TrainedModel:
    model = load_artifact()
    if model is None:
        model, _report = train_and_evaluate()
    return model


@lru_cache(maxsize=1)
def get_catalog() -> list[Job]:
    return generate_dataset(seed=42).jobs


def _to_candidate(payload: CandidateIn) -> Candidate:
    summary = payload.summary or (
        f"{payload.domain} engineer with {payload.years_experience:g} years "
        f"of experience. Skills: {', '.join(sorted(payload.skills))}."
    )
    return Candidate(
        candidate_id="api-candidate", domain=payload.domain,
        skills={k.lower(): v for k, v in payload.skills.items()},
        years_experience=payload.years_experience, location=payload.location,
        wants_remote=payload.wants_remote, degree=payload.degree,
        summary=summary,
    )


def _to_job(payload: JobIn) -> Job:
    description = payload.description or (
        f"{payload.title}. Required skills: {', '.join(payload.core_skills)}. "
        f"Nice to have: {', '.join(payload.nice_skills)}."
    )
    return Job(
        job_id=payload.job_id, title=payload.title, company=payload.company,
        domain=payload.domain,
        core_skills=[s.lower() for s in payload.core_skills],
        nice_skills=[s.lower() for s in payload.nice_skills],
        min_years=payload.min_years, location=payload.location,
        remote=payload.remote, min_degree=payload.min_degree,
        description=description,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict:
    meta = get_model().metadata
    return {
        "model_version": meta.get("model_version"),
        "algorithm": meta.get("algorithm"),
        "trained_at_utc": meta.get("trained_at_utc"),
        "data_hash": meta.get("data_hash"),
        "test_metrics": meta.get("test_metrics"),
        "data_note": meta.get("data_note"),
    }


@app.post("/match", response_model=MatchResponse)
def match(request: MatchRequest) -> MatchResponse:
    model = get_model()
    candidate = _to_candidate(request.candidate)
    jobs = [_to_job(j) for j in request.jobs] if request.jobs else get_catalog()
    scores = model.predict_pairs([(candidate, job) for job in jobs])
    ranked = sorted(zip(jobs, scores), key=lambda pair: pair[1], reverse=True)
    results = []
    for job, score in ranked[: request.top_k]:
        why = explain(candidate, job)
        results.append(MatchResult(
            job_id=job.job_id, title=job.title, company=job.company,
            score=round(float(score), 4),
            matched_skills=why["matched_skills"],
            missing_core_skills=why["missing_core_skills"],
            reasons=why["reasons"],
        ))
    return MatchResponse(model_version=model.metadata.get("model_version", "unknown"),
                         results=results)
