FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    LEASE_BROKER_HOST=0.0.0.0 \
    LEASE_BROKER_PORT=8000 \
    LEASE_BROKER_DB=/app/data/lease_broker.sqlite3 \
    LEASE_BROKER_POLICY=/app/configs/lease_policy.json \
    LEASE_BROKER_SAMPLES=/app/sample_data

WORKDIR /app

COPY src/ /app/src/
COPY configs/ /app/configs/
COPY sample_data/ /app/sample_data/
COPY docs/ /app/docs/
COPY README.md pyproject.toml requirements.txt /app/

RUN mkdir -p /app/data

COPY tests ./tests

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

CMD ["python3", "-m", "lease_rag_broker.server"]
