FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=5 \
    HF_HOME=/app/.cache/huggingface \
    MODEL_ID=conanWinner/vku-schedule-qwen3-0.6b \
    PORT=5000 \
    HOST=0.0.0.0 \
    DEBUG=False

WORKDIR /app

COPY requirements.txt .

# Bước 1: torch CPU riêng một layer (file lớn). 2.6.0 có wheel cp312 cho amd64 và arm64.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.6.0"

# Bước 2: các thư viện còn lại
RUN pip install -r requirements.txt

COPY . .

EXPOSE 5000

# Model (~1,2 GB) được tải từ Hugging Face lần chạy đầu; repo private cần biến HF_TOKEN
CMD ["python", "main.py"]
