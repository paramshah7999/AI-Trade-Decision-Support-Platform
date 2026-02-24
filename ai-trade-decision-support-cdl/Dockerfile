FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY data/ ./data/
COPY pyproject.toml README.md ./

ENV PYTHONPATH=/app/src

EXPOSE 8000
CMD ["uvicorn", "ai_tds.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
