FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.prod.txt .
RUN pip install --upgrade pip && pip install -r requirements.prod.txt

COPY app ./app
COPY ml ./ml
COPY models/mobilenet_v3 ./models/mobilenet_v3
COPY models/efficientnet_b0/class_mapping.json ./models/efficientnet_b0/class_mapping.json

RUN mkdir -p /app/data && useradd -m appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')" || exit 1

# Use 1 worker to avoid duplicating the PyTorch model in memory
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
