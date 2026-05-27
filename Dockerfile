FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=5 \
    HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface \
    MODEL_PATH=conanWinner/model_scheduler \
    PORT=5000 \
    HOST=0.0.0.0 \
    DEBUG=False \
    USE_FP16=False

WORKDIR /app

COPY requirements.txt .

# Bước 1: Cài torch CPU-only riêng (file lớn, tách layer để Docker cache)
RUN pip install --no-cache-dir \
    --timeout 300 \
    --retries 5 \
    --index-url https://download.pytorch.org/whl/cpu \
    torch

# Bước 2: Cài các dependencies còn lại
RUN pip install --no-cache-dir \
    --timeout 120 \
    --retries 3 \
    -r requirements.txt

COPY . .

EXPOSE 5000

CMD ["python", "main.py"]
