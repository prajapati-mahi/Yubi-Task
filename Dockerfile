FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.lock pyproject.toml ./
RUN python -m pip install --no-cache-dir --require-hashes --no-deps -r requirements.lock

COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/

RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/output && \
    chown -R appuser:appuser /app

USER appuser

CMD ["sh", "-c", "python -m pytest tests -v && python -m bond_engine price --input data/sample_portfolio.json --curve data/sample_zero_curve.json --demand data/sample_demand.csv --output output/sample_results.json && python -m bond_engine benchmark --n-bonds 10000 --seed 42 --output output/benchmark.json"]
