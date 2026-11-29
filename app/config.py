import os


def _int(name, default):
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


def _float(name, default):
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else default


class Config:
    # Model chuyển câu -> JSON v2 (VKU-Schedule-TRAIN-MODEL, repo Hugging Face)
    MODEL_ID = os.environ.get("MODEL_ID", "conanWinner/vku-schedule-qwen3-0.6b")
    HF_TOKEN = os.environ.get("HF_TOKEN") or None
    DEVICE = os.environ.get("DEVICE") or None              # mặc định: cuda nếu có, không thì cpu
    MAX_NEW_TOKENS = _int("MAX_NEW_TOKENS", None)          # mặc định: 640 (Qwen) / 800 (ViT5)

    # Các service trong luồng xếp lịch
    GUARDRAILS_URL = os.environ.get("GUARDRAILS_URL", "http://guardrails:8002").rstrip("/")
    SA_MODEL_URL = os.environ.get("SA_MODEL_URL", "http://vku-sa-model:5001").rstrip("/")
    REVIEW_SERVICE_URL = os.environ.get("REVIEW_SERVICE_URL", "http://review-service:8083").rstrip("/")
    SCHEDULER_URL = os.environ.get("SCHEDULER_URL", "http://nsga-ii-service:8001").rstrip("/")
    SCHEDULER_ALGORITHM = os.environ.get("SCHEDULER_ALGORITHM", "cpsat")
    SCHEDULE_K = _int("SCHEDULE_K", 5)
    SCHEDULER_TIME_LIMIT = _float("SCHEDULER_TIME_LIMIT", 10.0)

    # Timeout (giây) khi gọi service khác
    GUARDRAILS_TIMEOUT = _float("GUARDRAILS_TIMEOUT", 15.0)
    SA_TIMEOUT = _float("SA_TIMEOUT", 10.0)
    REVIEW_TIMEOUT = _float("REVIEW_TIMEOUT", 10.0)
    SCHEDULER_TIMEOUT = _float("SCHEDULER_TIMEOUT", 90.0)

    # Cấu hình server
    HOST = os.environ.get("HOST", "0.0.0.0")
    PORT = _int("PORT", 5000)
    DEBUG = os.environ.get("DEBUG", "False").lower() == "true"
