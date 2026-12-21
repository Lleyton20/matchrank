# MatchRank serving image: pinned Python, non-root, no baked-in secrets.
# The trained artifact (*.pkl) is not committed to git, so the image does
# not copy one in: the API trains the default seeded model on first use
# (see matchrank.api.get_model), or you can mount a locally trained
# artifacts/ directory over /app/artifacts at run time.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN useradd --create-home --uid 10001 matchrank

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY artifacts/metadata.json ./artifacts/metadata.json

USER matchrank
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "matchrank.api:app", "--host", "0.0.0.0", "--port", "8000"]
