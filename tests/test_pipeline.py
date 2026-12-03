"""Luồng xếp lịch với model giả và service giả (không cần torch, không cần mạng)."""
import copy

import pytest

from app import create_app
from app.clients import SchedulerRejected, UpstreamError
from app.config import Config
from app.llm.parser import ModelBusy
from app.llm.postprocess import repair

COURSES = [{"name": "Cơ sở dữ liệu"}, {"name": "Kiến trúc máy tính", "sub_topic": "null"}]
REVIEW_DOC = {"version": "2.0", "constraints": [
    {"avoid": {"day": "thứ 7"}},
    {"prefer": {"review": {"phrase": "giảng viên dạy dễ hiểu"}}},
    {"avoid": {"review": {"phrase": "giảng viên dạy dễ hiểu"}}, "scope": {"course": "Cơ sở dữ liệu"}},
]}


class FakeParser:
    model_id = "fake/model"
    loaded = True

    def __init__(self, doc=None, ok=True):
        self.doc, self.ok, self.calls = doc, ok, []

    def parse(self, sentence, wait=None):
        self.calls.append(sentence)
        self.wait = wait
        if isinstance(self.doc, Exception):
            raise self.doc
        return {"ok": self.ok, "doc": copy.deepcopy(self.doc) if self.ok else None, "steps": ["greedy"], "raw": "", "seconds": 0.1}


class FakeClients:
    def __init__(self, guardrail=None, sa_error=False, review_error=False, scheduler_error=None):
        self.guardrail = guardrail or {"is_valid": True, "severity": "ok"}
        self.sa_error, self.review_error, self.scheduler_error = sa_error, review_error, scheduler_error
        self.calls = {"guardrail": 0, "sa": [], "review": [], "schedule": []}
        self.timeouts = {}

    def validate_prompt(self, prompt, timeout=None):
        self.timeouts["guardrail"] = timeout
        self.calls["guardrail"] += 1
        if isinstance(self.guardrail, Exception):
            raise self.guardrail
        return self.guardrail

    def predict_sentiment(self, text, timeout=None):
        self.timeouts["sa"] = timeout
        self.calls["sa"].append(text)
        if self.sa_error:
            raise UpstreamError("sa", "không kết nối được")
        return {"sentiment": "positive", "aspect": "ky_nang_giang_day"}

    def review_stats(self, subjects, timeout=None):
        self.timeouts["review"] = timeout
        self.calls["review"].append(subjects)
        if self.review_error:
            raise UpstreamError("review", "HTTP 500")
        return [{"subject": "Cơ sở dữ liệu", "lecturer": "Lê Tân", "aspect": "ky_nang_giang_day",
                 "positive": 3, "negative": 0, "total": 3}]

    def schedule(self, body, reschedule=False, timeout=None):
        self.timeouts["schedule"] = timeout
        self.calls["schedule"].append((body, reschedule))
        if self.scheduler_error:
            raise self.scheduler_error
        return {"version": "2.0", "schedules": [], "warnings": ["từ scheduler"], "meta": {"algorithm": body["algorithm"]}}


def client_for(parser, clients):
    return create_app(parser=parser, clients=clients).test_client()


def test_schedule_runs_every_step_and_fills_reviews():
    parser, clients = FakeParser(REVIEW_DOC), FakeClients()
    response = client_for(parser, clients).post("/api/scheduling/schedule",
                                                json={"courses": COURSES, "prompt": "Em không học thứ 7"})
    assert response.status_code == 200
    data = response.get_json()
    assert clients.calls["guardrail"] == 1 and parser.calls == ["Em không học thứ 7"]
    assert clients.calls["sa"] == ["giảng viên dạy dễ hiểu"]          # cache theo phrase
    body, reschedule = clients.calls["schedule"][0]
    assert reschedule is False
    assert body["courses"] == [{"name": "Cơ sở dữ liệu"}, {"name": "Kiến trúc máy tính"}]   # "null" bị bỏ
    assert body["algorithm"] == Config.SCHEDULER_ALGORITHM == "cpsat"
    assert body["k"] == 5 and body["review_stats"][0]["lecturer"] == "Lê Tân"
    reviews = [c[k]["review"] for c in body["preferences"]["constraints"] for k in ("prefer", "avoid")
               if k in c and "review" in c[k]]
    assert all(r["aspect"] == "ky_nang_giang_day" and r["sentiment"] == "positive" for r in reviews)
    assert data["parsed_prompt"] == body["preferences"] and data["prompt"] == "Em không học thứ 7"
    assert data["meta"]["algorithm"] == "cpsat" and "từ scheduler" in data["warnings"]
    assert data["pipeline"]["parser"]["model"] == "fake/model"


def test_review_stats_only_fetched_when_needed():
    clients = FakeClients()
    doc = {"version": "2.0", "constraints": [{"prefer": {"session": "sáng"}}]}
    response = client_for(FakeParser(doc), clients).post("/api/scheduling/schedule",
                                                         json={"courses": COURSES, "prompt": "học sáng"})
    assert response.status_code == 200
    assert clients.calls["sa"] == [] and clients.calls["review"] == []
    assert "review_stats" not in clients.calls["schedule"][0][0]


def test_guardrail_block_returns_422_without_parsing():
    parser = FakeParser(REVIEW_DOC)
    clients = FakeClients(guardrail={"is_valid": False, "severity": "block", "message": "Ngôn từ không phù hợp",
                                     "issues": [{"type": "block", "message": "x"}]})
    response = client_for(parser, clients).post("/api/scheduling/schedule", json={"courses": COURSES, "prompt": "..."})
    assert response.status_code == 422
    assert response.get_json()["error"] == "prompt_blocked"
    assert parser.calls == [] and clients.calls["schedule"] == []


def test_guardrail_down_fails_open_with_warning():
    clients = FakeClients(guardrail=UpstreamError("guardrails", "không kết nối được"))
    response = client_for(FakeParser(REVIEW_DOC), clients).post("/api/scheduling/schedule",
                                                                json={"courses": COURSES, "prompt": "x"})
    assert response.status_code == 200
    assert any("Guardrail" in w for w in response.get_json()["warnings"])


def test_parse_failure_returns_422():
    response = client_for(FakeParser(ok=False), FakeClients()).post("/api/scheduling/schedule",
                                                                    json={"courses": COURSES, "prompt": "abc"})
    assert response.status_code == 422 and response.get_json()["error"] == "parse_failed"


def test_sa_and_review_failures_become_warnings():
    clients = FakeClients(sa_error=True, review_error=True)
    response = client_for(FakeParser(REVIEW_DOC), clients).post("/api/scheduling/schedule",
                                                                json={"courses": COURSES, "prompt": "x"})
    assert response.status_code == 200
    warnings = response.get_json()["warnings"]
    assert any("SA" in w for w in warnings) and any("Review Service" in w for w in warnings)
    assert "review_stats" not in clients.calls["schedule"][0][0]


def test_reschedule_with_saved_preferences_skips_guardrail_and_model():
    parser, clients = FakeParser(REVIEW_DOC), FakeClients()
    saved = {"version": "2.0", "constraints": [{"prefer": {"review": {"phrase": "giảng viên vui tính",
                                                                       "aspect": "hanh_vi", "sentiment": "positive"}}}]}
    response = client_for(parser, clients).post("/api/scheduling/reschedule", json={
        "courses": COURSES, "prompt": "cũ", "preferences": saved,
        "pinned": [{"course": "Cơ sở dữ liệu", "class_index": 2}]})
    assert response.status_code == 200
    assert parser.calls == [] and clients.calls["guardrail"] == 0
    assert clients.calls["sa"] == []                                   # review đã đủ aspect/sentiment
    body, reschedule = clients.calls["schedule"][0]
    assert reschedule is True and body["pinned"] == [{"course": "Cơ sở dữ liệu", "class_index": "2"}]
    assert "review_stats" in body


def test_reschedule_with_new_prompt_runs_model():
    parser, clients = FakeParser(REVIEW_DOC), FakeClients()
    response = client_for(parser, clients).post("/api/scheduling/reschedule",
                                                json={"courses": COURSES, "prompt": "mới", "pinned": []})
    assert response.status_code == 200 and parser.calls == ["mới"]
    assert clients.calls["schedule"][0][1] is True


def test_legacy_v1_preferences_pass_through():
    clients = FakeClients()
    v1 = {"defaults": {"period": {"value": [1, 2], "like": True}}, "periods": []}
    response = client_for(FakeParser(), clients).post("/api/scheduling/reschedule",
                                                      json={"courses": COURSES, "preferences": v1, "pinned": []})
    assert response.status_code == 200
    assert clients.calls["schedule"][0][0]["preferences"] == v1


@pytest.mark.parametrize("error,status", [
    (UpstreamError("scheduler", "không kết nối được"), 502),
    (SchedulerRejected(400, {"error": "Thiếu 'courses'"}), 400),
])
def test_scheduler_errors(error, status):
    response = client_for(FakeParser(REVIEW_DOC), FakeClients(scheduler_error=error)).post(
        "/api/scheduling/schedule", json={"courses": COURSES, "prompt": "x"})
    assert response.status_code == status


@pytest.mark.parametrize("payload", [{}, {"courses": [], "prompt": "x"}, {"courses": COURSES}, {"courses": [{"x": 1}], "prompt": "x"}])
def test_bad_requests(payload):
    response = client_for(FakeParser(REVIEW_DOC), FakeClients()).post("/api/scheduling/schedule", json=payload)
    assert response.status_code == 400


def test_model_not_loaded_returns_503():
    response = client_for(None, FakeClients()).post("/api/scheduling/schedule", json={"courses": COURSES, "prompt": "x"})
    assert response.status_code == 503


def test_health_and_old_route_removed():
    client = client_for(FakeParser(), FakeClients())
    assert client.get("/health").get_json() == {"status": "ok", "model_loaded": True, "model_id": "fake/model"}
    assert client.post("/api/convert", json={}).status_code == 404


def test_postprocess_repair_matches_training_repo():
    doc, notes = repair('{"constraints":[{"prefer":{"review":{"phrase":"giảng viên dạy dễ hiểu","aspect":"x",'
                        '"sentiment":"positive"}},"level":"normal"}]}', "x")
    assert doc["constraints"] == [{"prefer": {"review": {"phrase": "giảng viên dạy dễ hiểu"}}}]
    assert repair('{"constraints": [', "x")[0] is None
    assert repair('{"version":"2.0","constraints":[{"prefer":{"start_time":{"min":"8"}}}]}', "x")[0][
        "constraints"][0]["prefer"]["start_time"] == {"min": "08:00"}


def test_request_id_is_forwarded_to_downstream_services(monkeypatch):
    """ServiceClients thật: X-Request-Id của request (do gateway gắn) đi kèm mọi lời gọi xuống service khác."""
    import requests

    from app.clients import ServiceClients

    sent = []

    class Response:
        status_code = 200

        def __init__(self, url):
            self.url = url

        def json(self):
            if self.url.endswith("/api/validate"):
                return {"is_valid": True, "severity": "ok"}
            if self.url.endswith("/predict"):
                return {"sentiment": "positive", "aspect": "ky_nang_giang_day"}
            if "lecturer-stats" in self.url:
                return []
            return {"version": "2.0", "schedules": []}

    def fake_request(method, url, timeout=None, **kwargs):
        sent.append((url, (kwargs.get("headers") or {}).get("X-Request-Id")))
        return Response(url)

    monkeypatch.setattr(requests, "request", fake_request)
    client = create_app(parser=FakeParser(REVIEW_DOC), clients=ServiceClients(Config)).test_client()
    response = client.post("/api/scheduling/schedule", headers={"X-Request-Id": "abc-123"},
                           json={"courses": COURSES, "prompt": "Em không học thứ 7"})

    assert response.status_code == 200
    assert [url.rsplit("/", 1)[-1] for url, _ in sent] == ["validate", "predict", "lecturer-stats", "schedule"]
    assert {request_id for _, request_id in sent} == {"abc-123"}


def test_unsafe_request_id_is_replaced(monkeypatch):
    from app.request_id import current_request_id

    app = create_app(parser=FakeParser(), clients=FakeClients())
    with app.test_request_context(headers={"X-Request-Id": "bad id; x" + "y" * 80}):
        assert len(current_request_id()) == 36
    with app.test_request_context(headers={"X-Request-Id": "abc-123"}):
        assert current_request_id() == "abc-123"


def test_model_busy_returns_503_without_scheduling():
    clients = FakeClients()
    response = client_for(FakeParser(ModelBusy("bận")), clients).post(
        "/api/scheduling/schedule", json={"courses": COURSES, "prompt": "học sáng"})
    assert response.status_code == 503
    assert response.get_json()["error"] == "model_busy"
    assert clients.calls["schedule"] == []


def test_every_step_stays_within_request_budget():
    """Tổng thời gian nhỏ hơn timeout 180 s của gateway: mỗi bước chỉ dùng phần thời gian còn lại."""
    parser, clients = FakeParser(REVIEW_DOC), FakeClients()
    response = client_for(parser, clients).post("/api/scheduling/schedule",
                                                json={"courses": COURSES, "prompt": "Em không học thứ 7"})
    assert response.status_code == 200
    reserve = Config.SCHEDULER_TIME_LIMIT + 5
    assert parser.wait <= Config.MODEL_QUEUE_TIMEOUT
    for step in ("guardrail", "sa", "review"):
        assert clients.timeouts[step] <= Config.REQUEST_BUDGET - reserve
    assert Config.SCHEDULER_TIME_LIMIT + 5 <= clients.timeouts["schedule"] <= Config.REQUEST_BUDGET
    assert Config.REQUEST_BUDGET < 180


def test_out_of_time_returns_503_instead_of_gateway_timeout(monkeypatch):
    monkeypatch.setattr(Config, "REQUEST_BUDGET", 1.0)
    clients = FakeClients()
    response = client_for(FakeParser(REVIEW_DOC), clients).post(
        "/api/scheduling/schedule", json={"courses": COURSES, "prompt": "học sáng"})
    assert response.status_code == 503
    assert response.get_json()["error"] == "deadline_exceeded"
    assert clients.calls["schedule"] == []
