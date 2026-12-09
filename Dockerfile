FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    QYRO_VISION_BACKEND=onnx \
    PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY qyro_app/requirements-deploy.txt /app/qyro_app/requirements-deploy.txt
RUN pip install --no-cache-dir -r /app/qyro_app/requirements-deploy.txt

COPY qyro_app /app/qyro_app
COPY demo_samples /app/demo_samples
COPY models/production/*.onnx /app/models/production/
COPY models/production/production_config.yaml /app/models/production/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 8000)}/api/health')"

CMD ["sh", "-c", "uvicorn qyro_app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
