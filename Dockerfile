# Backend image: API (default) or ingestion worker (override the command).
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[rerank,ocr]" \
    && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY configs ./configs
COPY golden ./golden
COPY data/raw ./data/raw

RUN useradd --create-home --uid 1000 app && mkdir -p /app/data/store && chown -R app /app/data
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD curl -fs http://localhost:8000/v1/health || exit 1
CMD ["uvicorn", "hr_assistant.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
