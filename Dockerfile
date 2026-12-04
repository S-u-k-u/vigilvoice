FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml Makefile README.md SUBMISSION.md ./
COPY policies/ policies/
COPY src/ src/
COPY tests/ tests/

RUN pip install --no-cache-dir --no-deps -e . && \
    groupadd --system vigilvoice && \
    useradd --system --gid vigilvoice --create-home vigilvoice && \
    mkdir -p /app/artifacts && \
    chown -R vigilvoice:vigilvoice /app

USER vigilvoice

EXPOSE 8000

CMD ["python", "-m", "vigilvoice.cli", "evaluate"]
