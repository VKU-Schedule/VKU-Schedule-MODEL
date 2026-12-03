"""X-Request-Id: API Gateway gắn vào mỗi request; Text Processing ghi vào log và chuyển tiếp
sang Guardrail, SA, Review, Scheduler để lần một request qua log của nhiều service."""
import logging
import re
import uuid

from flask import g, has_request_context, request

HEADER = "X-Request-Id"
# Chỉ nhận id ngắn, an toàn để ghi log (tránh chèn ký tự xuống dòng vào log)
_VALID = re.compile(r"[A-Za-z0-9._-]{1,64}")
_LOG_FORMAT = "%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"


def current_request_id():
    """Id của request đang xử lý (tự sinh khi gọi thẳng, không qua gateway); None khi ngoài request."""
    if not has_request_context():
        return None
    if "request_id" not in g:
        incoming = request.headers.get(HEADER)
        g.request_id = incoming if incoming and _VALID.fullmatch(incoming) else str(uuid.uuid4())
    return g.request_id


class RequestIdLogFilter(logging.Filter):
    def filter(self, record):
        record.request_id = current_request_id() or "-"
        return True


def configure_logging(logger):
    """Log INFO của package `app` (kể cả app.pipeline) kèm request id; gọi nhiều lần vẫn chỉ 1 handler."""
    if any(getattr(h, "_request_id_handler", False) for h in logger.handlers):
        return
    handler = logging.StreamHandler()
    handler._request_id_handler = True
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.addFilter(RequestIdLogFilter())
    for old in list(logger.handlers):
        logger.removeHandler(old)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
