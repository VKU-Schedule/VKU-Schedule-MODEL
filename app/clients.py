"""HTTP client cho các service mà Text Processing gọi trong luồng xếp lịch."""
import requests

from app.request_id import HEADER as REQUEST_ID_HEADER, current_request_id


class UpstreamError(Exception):
    """Không gọi được service khác, hoặc service đó trả lỗi 5xx / dữ liệu sai."""

    def __init__(self, service, message, status=None, body=None):
        super().__init__(f"{service}: {message}")
        self.service = service
        self.message = message
        self.status = status
        self.body = body


class SchedulerRejected(Exception):
    """Scheduling Service trả 4xx (request sai): trả nguyên lỗi cho client."""

    def __init__(self, status, body):
        super().__init__(f"scheduler {status}")
        self.status = status
        self.body = body


def _request(service, method, url, timeout, **kwargs):
    request_id = current_request_id()
    if request_id:
        kwargs["headers"] = {**(kwargs.get("headers") or {}), REQUEST_ID_HEADER: request_id}
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise UpstreamError(service, f"không kết nối được ({exc.__class__.__name__})") from exc
    return response


def _cap(configured, remaining):
    """Timeout của một lần gọi: giá trị cấu hình, nhưng không quá thời gian còn lại của request."""
    return configured if remaining is None else max(1.0, min(configured, remaining))


def _json(service, response):
    try:
        return response.json()
    except ValueError as exc:
        raise UpstreamError(service, "response không phải JSON", response.status_code, response.text[:500]) from exc


class ServiceClients:
    def __init__(self, config):
        self.config = config

    def validate_prompt(self, prompt, timeout=None):
        """Guardrail POST /api/validate -> {is_valid, severity, message, suggestion, issues}."""
        response = _request("guardrails", "POST", f"{self.config.GUARDRAILS_URL}/api/validate",
                            _cap(self.config.GUARDRAILS_TIMEOUT, timeout), json={"prompt": prompt})
        if response.status_code != 200:
            raise UpstreamError("guardrails", f"HTTP {response.status_code}", response.status_code, response.text[:500])
        return _json("guardrails", response)

    def predict_sentiment(self, text, timeout=None):
        """SA POST /predict -> {sentiment, aspect}."""
        response = _request("sa", "POST", f"{self.config.SA_MODEL_URL}/predict",
                            _cap(self.config.SA_TIMEOUT, timeout), json={"text": text})
        if response.status_code != 200:
            raise UpstreamError("sa", f"HTTP {response.status_code}", response.status_code, response.text[:500])
        data = _json("sa", response)
        if not isinstance(data, dict) or "sentiment" not in data or "aspect" not in data:
            raise UpstreamError("sa", "thiếu sentiment/aspect", response.status_code, data)
        return data

    def review_stats(self, subjects, timeout=None):
        """Review GET /internal/reviews/lecturer-stats -> [{subject, lecturer, aspect, positive, negative, total}]."""
        response = _request("review", "GET", f"{self.config.REVIEW_SERVICE_URL}/internal/reviews/lecturer-stats",
                            _cap(self.config.REVIEW_TIMEOUT, timeout), params=[("subject", s) for s in subjects])
        if response.status_code != 200:
            raise UpstreamError("review", f"HTTP {response.status_code}", response.status_code, response.text[:500])
        data = _json("review", response)
        if not isinstance(data, list):
            raise UpstreamError("review", "response không phải mảng", response.status_code, data)
        return data

    def schedule(self, body, reschedule=False, timeout=None):
        """Scheduling Service POST /api/v2/schedule | /api/v2/reschedule (JSON v2, CP-SAT)."""
        path = "reschedule" if reschedule else "schedule"
        response = _request("scheduler", "POST", f"{self.config.SCHEDULER_URL}/api/v2/{path}",
                            _cap(self.config.SCHEDULER_TIMEOUT, timeout), json=body)
        if 400 <= response.status_code < 500:
            try:
                payload = response.json()
            except ValueError:
                payload = {"error": response.text[:500]}
            raise SchedulerRejected(response.status_code, payload)
        if response.status_code != 200:
            raise UpstreamError("scheduler", f"HTTP {response.status_code}", response.status_code, response.text[:500])
        return _json("scheduler", response)
