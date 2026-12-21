"""Packaging tests: the Docker image and Compose stack are part of the
product surface, so their safety properties are asserted like code —
pinned base image, non-root user, healthcheck on the real /health route,
no baked-in secrets, and no committed model artifact assumed.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text()
COMPOSE = (ROOT / "docker-compose.yml").read_text()
DOCKERIGNORE = (ROOT / ".dockerignore").read_text()


def test_base_image_is_pinned():
    assert "FROM python:3.12-slim" in DOCKERFILE
    from_line = next(l for l in DOCKERFILE.splitlines() if l.startswith("FROM"))
    assert "latest" not in from_line


def test_runs_as_non_root_user():
    assert "useradd" in DOCKERFILE and "matchrank" in DOCKERFILE
    assert "USER matchrank" in DOCKERFILE
    assert "USER root" not in DOCKERFILE


def test_healthcheck_targets_real_health_route():
    assert "HEALTHCHECK" in DOCKERFILE
    assert "/health" in DOCKERFILE  # api.py serves GET /health
    assert "8000" in DOCKERFILE


def test_serves_the_fastapi_app_with_uvicorn():
    assert 'CMD ["uvicorn", "matchrank.api:app"' in DOCKERFILE
    assert "PYTHONPATH=/app/src" in DOCKERFILE


def test_no_secrets_baked_into_image():
    for marker in ("PASSWORD", "SECRET", "API_KEY", "TOKEN="):
        assert marker not in DOCKERFILE
        assert marker not in COMPOSE


def test_image_does_not_assume_committed_model_artifact():
    # artifacts/*.pkl is gitignored; the API trains on first use instead.
    assert "matchrank_model.pkl" not in DOCKERFILE
    assert "artifacts/*.pkl" in DOCKERIGNORE


def test_dockerignore_keeps_state_and_env_out_of_context():
    for entry in (".venv", ".env", "__pycache__"):
        assert entry in DOCKERIGNORE


def test_compose_wires_service_port_and_healthcheck():
    assert "matchrank:" in COMPOSE
    assert '"8000:8000"' in COMPOSE
    assert "healthcheck:" in COMPOSE
    assert "build: ." in COMPOSE
