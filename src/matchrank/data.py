"""Synthetic-but-realistic job/candidate data generation.

Honesty note: every record here is SYNTHETIC. It is generated from role
templates with seeded randomness so the whole pipeline is reproducible.
Relevance labels come from a transparent ground-truth function
(:func:`ground_truth_score`) plus noise, which means the model is partly
learning to recover that function. That is useful for demonstrating an
end-to-end ML system (features, evaluation, serving, drift) and useless
as evidence about real hiring. The README says this plainly.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field

# Canonical skill -> aliases a candidate might write instead. The exact-match
# baseline cannot see through aliases; the feature pipeline can (partially),
# which is one of the gaps the model is meant to close. Some aliases are
# deliberately NOT in this map (see UNMAPPED_ALIASES) so error analysis has
# a real failure mode to measure.
SKILL_ALIASES: dict[str, list[str]] = {
    "javascript": ["js", "ecmascript"],
    "typescript": ["ts"],
    "postgresql": ["postgres", "psql"],
    "kubernetes": ["k8s"],
    "machine learning": ["ml"],
    "natural language processing": ["nlp"],
    "amazon web services": ["aws"],
    "google cloud platform": ["gcp"],
    "continuous integration": ["ci/cd", "cicd"],
    "rest apis": ["restful apis", "rest"],
    "data pipelines": ["etl", "elt"],
    "scikit-learn": ["sklearn"],
}

# Aliases candidates use that the canonicalizer does not know. Pairs whose
# only connection is one of these are a known, measured failure mode.
UNMAPPED_ALIASES: dict[str, str] = {
    "golang": "go",
    "py": "python",
    "tf": "tensorflow",
    "rn": "react native",
    "k8": "kubernetes",
}

ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical for canonical, aliases in SKILL_ALIASES.items() for alias in aliases
}


def canonicalize(skill: str) -> str:
    """Map a written skill to its canonical form when the alias is known."""
    s = skill.strip().lower()
    return ALIAS_TO_CANONICAL.get(s, s)


@dataclass(frozen=True)
class RoleTemplate:
    title: str
    domain: str
    core_skills: tuple[str, ...]
    nice_skills: tuple[str, ...]
    summary: str


ROLES: tuple[RoleTemplate, ...] = (
    RoleTemplate(
        "Backend Software Engineer", "backend",
        ("python", "rest apis", "postgresql", "redis", "docker"),
        ("kubernetes", "amazon web services", "continuous integration", "graphql", "kafka"),
        "Builds and operates server-side services, APIs, and databases that power product features.",
    ),
    RoleTemplate(
        "Frontend Software Engineer", "frontend",
        ("javascript", "typescript", "react", "css", "html"),
        ("next.js", "testing library", "accessibility", "figma", "webpack"),
        "Builds fast, accessible web interfaces and design systems used by customers every day.",
    ),
    RoleTemplate(
        "Machine Learning Engineer", "ml",
        ("python", "machine learning", "scikit-learn", "sql", "data pipelines"),
        ("pytorch", "tensorflow", "natural language processing", "docker", "amazon web services"),
        "Trains, evaluates, and serves machine learning models that ship into production products.",
    ),
    RoleTemplate(
        "Data Scientist", "data",
        ("python", "sql", "statistics", "pandas", "machine learning"),
        ("a/b testing", "tableau", "scikit-learn", "data pipelines", "excel"),
        "Analyzes product and business data, runs experiments, and turns findings into decisions.",
    ),
    RoleTemplate(
        "Data Engineer", "data",
        ("python", "sql", "data pipelines", "apache spark", "amazon web services"),
        ("airflow", "kafka", "dbt", "snowflake", "docker"),
        "Builds reliable data pipelines and warehouses that analytics and ML teams depend on.",
    ),
    RoleTemplate(
        "iOS Engineer", "mobile",
        ("swift", "swiftui", "xcode", "rest apis", "git"),
        ("combine", "core data", "firebase", "uikit", "continuous integration"),
        "Ships native iOS features with polished interfaces and reliable networking.",
    ),
    RoleTemplate(
        "Android Engineer", "mobile",
        ("kotlin", "android sdk", "rest apis", "git", "sql"),
        ("jetpack compose", "firebase", "react native", "continuous integration", "java"),
        "Ships native Android features used by millions of people on diverse devices.",
    ),
    RoleTemplate(
        "DevOps Engineer", "devops",
        ("linux", "docker", "kubernetes", "continuous integration", "amazon web services"),
        ("terraform", "python", "bash", "prometheus", "google cloud platform"),
        "Automates infrastructure, deployments, and observability so teams ship safely.",
    ),
    RoleTemplate(
        "Security Engineer", "security",
        ("network security", "linux", "python", "threat modeling", "incident response"),
        ("siem", "penetration testing", "amazon web services", "kubernetes", "cryptography"),
        "Protects systems and data through detection engineering, reviews, and incident response.",
    ),
    RoleTemplate(
        "Full-Stack Software Engineer", "backend",
        ("typescript", "react", "node.js", "postgresql", "rest apis"),
        ("docker", "amazon web services", "redis", "graphql", "continuous integration"),
        "Builds end-to-end product features across the web frontend and backend services.",
    ),
)

COMPANIES = (
    "Northwind Labs", "Brightpath", "Cedar Health", "Loopwire", "Fernway",
    "Atlas Freight", "Mosaic Bank", "Helio Energy", "Parcelly", "Studyloop",
    "Verdant Foods", "Kinetic Robotics", "Harbor Insurance", "Pixelbay",
    "Summit Learning", "Orbitpay", "Clearline", "Meadow Health",
)
CITIES = ("Atlanta, GA", "Austin, TX", "Chicago, IL", "Denver, CO",
          "New York, NY", "San Francisco, CA", "Seattle, WA", "Remote")
DEGREES = ("none", "bachelor", "master", "phd")
DEGREE_RANK = {d: i for i, d in enumerate(DEGREES)}

ALL_SKILLS = sorted({s for r in ROLES for s in r.core_skills + r.nice_skills})


@dataclass
class Job:
    job_id: str
    title: str
    company: str
    domain: str
    core_skills: list[str]
    nice_skills: list[str]
    min_years: float
    location: str
    remote: bool
    min_degree: str
    description: str

    @property
    def all_skills(self) -> list[str]:
        return self.core_skills + self.nice_skills


@dataclass
class Candidate:
    candidate_id: str
    domain: str
    skills: dict[str, float]  # written skill -> years using it
    years_experience: float
    location: str
    wants_remote: bool
    degree: str
    summary: str

    @property
    def canonical_skills(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for skill, years in self.skills.items():
            canon = canonicalize(skill)
            out[canon] = max(out.get(canon, 0.0), years)
        return out


@dataclass
class Pair:
    candidate_id: str
    job_id: str
    grade: int          # relevance grade 0..3
    label: int          # binary: grade >= 2
    latent_score: float


@dataclass
class Dataset:
    jobs: list[Job]
    candidates: list[Candidate]
    pairs: list[Pair]
    seed: int
    data_hash: str = field(default="")

    def job_by_id(self) -> dict[str, Job]:
        return {j.job_id: j for j in self.jobs}

    def candidate_by_id(self) -> dict[str, Candidate]:
        return {c.candidate_id: c for c in self.candidates}


def _maybe_alias(rng: random.Random, skill: str) -> str:
    """Candidates sometimes write an alias instead of the canonical skill."""
    roll = rng.random()
    aliases = SKILL_ALIASES.get(skill, [])
    if aliases and roll < 0.22:
        return rng.choice(aliases)
    for alias, canonical in UNMAPPED_ALIASES.items():
        if canonical == skill and roll < 0.30:
            return alias
    return skill


def _describe_job(rng: random.Random, role: RoleTemplate, core: list[str],
                  nice: list[str], min_years: float) -> str:
    filler = rng.choice([
        "You will partner with product managers and designers in weekly planning.",
        "We value clear writing, ownership, and pragmatic tradeoffs.",
        "The team runs blameless postmortems and invests in mentorship.",
        "You will mentor junior engineers and review designs with the team.",
    ])
    return (
        f"{role.summary} Required skills: {', '.join(core)}. "
        f"Nice to have: {', '.join(nice)}. "
        f"At least {min_years:g} years of relevant experience. {filler}"
    )


def generate_jobs(rng: random.Random, n_jobs: int, domain_weights: dict[str, float] | None = None) -> list[Job]:
    roles = list(ROLES)
    weights = [ (domain_weights or {}).get(r.domain, 1.0) for r in roles ]
    jobs: list[Job] = []
    for i in range(n_jobs):
        role = rng.choices(roles, weights=weights)[0]
        core = list(role.core_skills)
        # Real postings vary: drop a core skill, promote a nice-to-have.
        if rng.random() < 0.35 and len(core) > 3:
            core.remove(rng.choice(core))
        nice_pool = [s for s in role.nice_skills if s not in core]
        nice = rng.sample(nice_pool, k=min(len(nice_pool), rng.randint(2, 4)))
        if rng.random() < 0.25:
            promoted = rng.choice(nice)
            nice.remove(promoted)
            core.append(promoted)
        min_years = float(rng.choice([0, 1, 2, 3, 5]))
        location = rng.choice(CITIES)
        jobs.append(Job(
            job_id=f"job-{i:04d}",
            title=role.title,
            company=rng.choice(COMPANIES),
            domain=role.domain,
            core_skills=sorted(core),
            nice_skills=sorted(nice),
            min_years=min_years,
            location=location,
            remote=location == "Remote" or rng.random() < 0.35,
            min_degree=rng.choices(DEGREES, weights=[2, 6, 2, 0.5])[0],
            description=_describe_job(rng, role, sorted(core), sorted(nice), min_years),
        ))
    return jobs


def generate_candidates(rng: random.Random, n_candidates: int,
                        domain_weights: dict[str, float] | None = None) -> list[Candidate]:
    roles = list(ROLES)
    weights = [ (domain_weights or {}).get(r.domain, 1.0) for r in roles ]
    candidates: list[Candidate] = []
    for i in range(n_candidates):
        role = rng.choices(roles, weights=weights)[0]
        years = round(rng.choice([0.5, 1, 2, 3, 4, 6, 8]) + rng.uniform(0, 0.9), 1)
        skills: dict[str, float] = {}
        for skill in role.core_skills:
            if rng.random() < 0.82:
                skills[_maybe_alias(rng, skill)] = round(min(years, rng.uniform(0.5, years + 0.5)), 1)
        for skill in role.nice_skills:
            if rng.random() < 0.45:
                skills[_maybe_alias(rng, skill)] = round(rng.uniform(0.3, max(0.6, years)), 1)
        # Cross-domain skills: real people are not single-template.
        for skill in rng.sample(ALL_SKILLS, k=rng.randint(1, 4)):
            if rng.random() < 0.6:
                skills.setdefault(_maybe_alias(rng, skill), round(rng.uniform(0.3, 2.5), 1))
        location = rng.choice(CITIES)
        written = ", ".join(sorted(skills))
        candidates.append(Candidate(
            candidate_id=f"cand-{i:04d}",
            domain=role.domain,
            skills=skills,
            years_experience=years,
            location=location,
            wants_remote=rng.random() < 0.55,
            degree=rng.choices(DEGREES, weights=[1, 7, 2.5, 0.5])[0],
            summary=(
                f"{role.title} with {years:g} years of experience. "
                f"Skills: {written}. {role.summary}"
            ),
        ))
    return candidates


def ground_truth_score(candidate: Candidate, job: Job) -> float:
    """Transparent latent relevance in [0, 1] before noise.

    Weighted core-skill coverage (proficiency-aware), nice-to-have coverage,
    experience fit, domain match, degree and location fit. Synonyms count
    here (a human reviewer would credit "k8s" for Kubernetes) — including
    the unmapped aliases, which the features cannot fully see. That gap is
    intentional: it caps achievable performance and shows up in error
    analysis, like real synonym failures.
    """
    canon = dict(candidate.canonical_skills)
    for alias, canonical in UNMAPPED_ALIASES.items():
        if alias in candidate.skills:
            canon[canonical] = max(canon.get(canonical, 0.0), candidate.skills[alias])

    def coverage(skills: list[str]) -> float:
        if not skills:
            return 1.0
        total = 0.0
        for skill in skills:
            yrs = canon.get(skill)
            if yrs is not None:
                total += 0.65 + 0.35 * min(1.0, yrs / 3.0)  # presence + proficiency
        return total / len(skills)

    core_cov = coverage(job.core_skills)
    nice_cov = coverage(job.nice_skills)
    exp_gap = candidate.years_experience - job.min_years
    exp_fit = 1.0 if exp_gap >= 0 else max(0.0, 1.0 + exp_gap / 3.0)
    if exp_gap > 6:
        exp_fit *= 0.85  # heavily overqualified: slightly less likely to match
    domain_fit = 1.0 if candidate.domain == job.domain else 0.25
    degree_fit = 1.0 if DEGREE_RANK[candidate.degree] >= DEGREE_RANK[job.min_degree] else 0.4
    location_fit = 1.0 if (job.remote or candidate.location == job.location
                            or not candidate.wants_remote) else 0.55
    return (
        0.46 * core_cov + 0.10 * nice_cov + 0.16 * exp_fit
        + 0.14 * domain_fit + 0.06 * degree_fit + 0.08 * location_fit
    )


def grade_from_score(score: float) -> int:
    if score >= 0.78:
        return 3
    if score >= 0.62:
        return 2
    if score >= 0.45:
        return 1
    return 0


def generate_dataset(seed: int = 42, n_jobs: int = 420, n_candidates: int = 650,
                     jobs_per_candidate: int = 40,
                     domain_weights: dict[str, float] | None = None) -> Dataset:
    """Generate jobs, candidates, and labeled candidate-job pairs.

    Each candidate is paired with a mix of same-domain jobs (likely relevant),
    adjacent/random jobs (mostly not), so ranking metrics have signal.
    """
    rng = random.Random(seed)
    jobs = generate_jobs(rng, n_jobs, domain_weights)
    candidates = generate_candidates(rng, n_candidates, domain_weights)
    by_domain: dict[str, list[Job]] = {}
    for job in jobs:
        by_domain.setdefault(job.domain, []).append(job)

    pairs: list[Pair] = []
    for cand in candidates:
        same = by_domain.get(cand.domain, [])
        n_same = min(len(same), jobs_per_candidate // 2)
        chosen = rng.sample(same, k=n_same)
        rest = [j for j in jobs if j not in chosen]
        chosen += rng.sample(rest, k=jobs_per_candidate - n_same)
        rng.shuffle(chosen)
        for job in chosen:
            latent = ground_truth_score(cand, job)
            noisy = min(1.0, max(0.0, latent + rng.gauss(0, 0.055)))
            grade = grade_from_score(noisy)
            pairs.append(Pair(cand.candidate_id, job.job_id, grade,
                              int(grade >= 2), round(noisy, 4)))

    ds = Dataset(jobs=jobs, candidates=candidates, pairs=pairs, seed=seed)
    canonical = json.dumps(
        {"jobs": [asdict(j) for j in jobs],
         "candidates": [asdict(c) for c in candidates],
         "pairs": [asdict(p) for p in pairs]},
        sort_keys=True,
    )
    ds.data_hash = hashlib.sha256(canonical.encode()).hexdigest()
    return ds
