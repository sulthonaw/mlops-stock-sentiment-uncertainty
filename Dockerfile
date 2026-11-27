FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serve.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements-serve.txt

COPY src/ ./src/
COPY docker-entrypoint-mlflow.sh /app/docker-entrypoint-mlflow.sh
RUN sed -i 's/\r$//' /app/docker-entrypoint-mlflow.sh \
    && chmod +x /app/docker-entrypoint-mlflow.sh

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
