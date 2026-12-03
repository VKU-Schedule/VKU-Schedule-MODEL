"""Luồng xếp lịch của Text Processing Service (theo hình "cụm xếp lịch"):

    0   Guardrail POST /api/validate: chặn prompt xấu / lạc đề
    2-3 Model (Qwen3-0.6B): prompt -> JSON v2
    4-5 SA POST /predict: điền aspect + sentiment cho mỗi `review.phrase`;
        Review Service: số review theo (môn, giảng viên, aspect) = `review_stats`
    6   Scheduling Service POST /api/v2/schedule | reschedule (CP-SAT)

Hợp đồng với Scheduling Service: VKU-Schedule-SERVER-NSGA2/docs/specs/json_v2/design.md mục 10 và 17.1.
"""
import copy
import json
import logging
import time
from contextlib import contextmanager

from app.clients import UpstreamError
from app.llm.parser import ModelBusy

_EMPTY_SUB_TOPICS = {"", "null", "none", "undefined"}

log = logging.getLogger(__name__)


@contextmanager
def _timed(step):
    """Log mỗi bước kèm thời gian (request id do handler của logger `app` thêm vào)."""
    started = time.monotonic()
    try:
        yield
    except Exception as exc:
        log.info("%s failed after %.0f ms: %s", step, (time.monotonic() - started) * 1000, exc.__class__.__name__)
        raise
    log.info("%s done in %.0f ms", step, (time.monotonic() - started) * 1000)


class PipelineError(Exception):
    def __init__(self, status, body):
        super().__init__(body.get("error"))
        self.status = status
        self.body = body


def _bad_request(message):
    return PipelineError(400, {"error": message})


_SCHEDULER_MARGIN = 5.0  # giây ngoài time_limit của solver: mạng + đọc dữ liệu + trả kết quả


def _too_slow():
    return PipelineError(503, {"error": "deadline_exceeded",
                               "message": "Hệ thống đang xử lý quá lâu, vui lòng thử lại sau ít phút"})


def normalize_courses(raw):
    """[{name, sub_topic?}] (hoặc chuỗi tên) -> danh sách không trùng; sub_topic rỗng / "null" bị bỏ."""
    if not isinstance(raw, list) or not raw:
        raise _bad_request("Thiếu 'courses' (mảng các môn {name, sub_topic})")
    courses, seen = [], set()
    for item in raw:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
            raise _bad_request("Mỗi phần tử của 'courses' cần 'name' là chuỗi")
        name = item["name"].strip()
        sub_topic = item.get("sub_topic")
        sub_topic = sub_topic.strip() if isinstance(sub_topic, str) else None
        if not sub_topic or sub_topic.lower() in _EMPTY_SUB_TOPICS:
            sub_topic = None
        key = (name, sub_topic)
        if key in seen:
            continue
        seen.add(key)
        courses.append({"name": name, "sub_topic": sub_topic} if sub_topic else {"name": name})
    return courses


def normalize_pinned(raw):
    """[{course, class_index}]; `course` là "tên @ sub_topic" khi môn có sub_topic (khớp scheduler)."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise _bad_request("'pinned' phải là mảng")
    pinned = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("course"), str) or item.get("class_index") in (None, ""):
            raise _bad_request("Mỗi phần tử của 'pinned' cần 'course' và 'class_index'")
        pinned.append({"course": item["course"].strip(), "class_index": str(item["class_index"])})
    return pinned


def review_conditions(doc):
    """Các object `review` nằm trong prefer/avoid của tài liệu v2 (tài liệu v1 không có)."""
    if not isinstance(doc, dict) or not isinstance(doc.get("constraints"), list):
        return []
    found = []
    for constraint in doc["constraints"]:
        if not isinstance(constraint, dict):
            continue
        for kind in ("prefer", "avoid"):
            condition = constraint.get(kind)
            if isinstance(condition, dict) and isinstance(condition.get("review"), dict):
                found.append(condition["review"])
    return found


class SchedulingPipeline:
    def __init__(self, parser, clients, config):
        self.parser = parser
        self.clients = clients
        self.config = config

    def _left(self, deadline):
        """Số giây còn lại cho các bước trước Scheduling Service (đã chừa thời gian cho solver); None = không giới hạn."""
        if deadline is None:
            return None
        return deadline - time.monotonic() - (self.config.SCHEDULER_TIME_LIMIT + _SCHEDULER_MARGIN)

    # ---------------------------------------------------------------- bước 0
    def check_prompt(self, prompt, info, warnings, deadline=None):
        left = self._left(deadline)
        if left is not None and left <= 0:
            raise _too_slow()
        try:
            result = self.clients.validate_prompt(prompt, timeout=left)
        except UpstreamError as exc:
            info["guardrail"] = {"checked": False, "error": exc.message}
            warnings.append("Không kiểm tra được nội dung yêu cầu (Guardrail không phản hồi), vẫn tiếp tục xếp lịch")
            return
        info["guardrail"] = {"checked": True, "is_valid": result.get("is_valid", True),
                             "severity": result.get("severity")}
        if result.get("is_valid") is False:
            raise PipelineError(422, {
                "error": "prompt_blocked",
                "message": result.get("message") or "Yêu cầu không hợp lệ, vui lòng viết lại",
                "suggestion": result.get("suggestion"),
                "issues": result.get("issues") or [],
            })
        if result.get("severity") == "warn" and result.get("message"):
            warnings.append(result["message"])

    # -------------------------------------------------------------- bước 2-3
    def parse_prompt(self, prompt, info, deadline=None):
        if self.parser is None or not self.parser.loaded:
            raise PipelineError(503, {"error": "model_not_loaded", "message": "Model đang được nạp, thử lại sau"})
        left = self._left(deadline)
        wait = self.config.MODEL_QUEUE_TIMEOUT if left is None else min(self.config.MODEL_QUEUE_TIMEOUT, left)
        try:
            result = self.parser.parse(prompt, wait=wait)
        except ValueError as exc:
            raise _bad_request(str(exc))
        except ModelBusy:
            raise PipelineError(503, {"error": "model_busy",
                                      "message": "Hệ thống đang xử lý nhiều yêu cầu, vui lòng thử lại sau ít phút"})
        info["parser"] = {"model": self.parser.model_id, "steps": result["steps"], "seconds": result["seconds"]}
        if not result["ok"]:
            raise PipelineError(422, {
                "error": "parse_failed",
                "message": "Hệ thống chưa hiểu yêu cầu này, vui lòng diễn đạt lại rõ hơn",
                "steps": result["steps"],
            })
        return result["doc"]

    # -------------------------------------------------------------- bước 4-5
    def enrich_reviews(self, doc, info, warnings, deadline=None):
        """Điền aspect/sentiment từ SA cho các `review` còn thiếu (sửa trực tiếp `doc`)."""
        reviews = review_conditions(doc)
        cache, filled = {}, 0
        for review in reviews:
            if review.get("aspect") and review.get("sentiment"):
                continue
            phrase = review.get("phrase")
            if not isinstance(phrase, str) or not phrase.strip():
                continue
            if phrase not in cache:
                left = self._left(deadline)
                try:
                    if left is not None and left <= 0:
                        raise UpstreamError("sa", "hết thời gian")
                    cache[phrase] = self.clients.predict_sentiment(phrase, timeout=left)
                except UpstreamError as exc:
                    warnings.append(f"Không phân tích được mô tả giảng viên (SA: {exc.message}); "
                                    "ràng buộc về giảng viên sẽ bị bỏ qua")
                    info["sa"] = {"error": exc.message}
                    break
            review["aspect"] = cache[phrase]["aspect"]
            review["sentiment"] = cache[phrase]["sentiment"]
            filled += 1
        if reviews:
            info.setdefault("sa", {})["filled"] = filled
        return bool(reviews)

    def fetch_review_stats(self, courses, info, warnings, deadline=None):
        subjects = sorted({course["name"] for course in courses})
        left = self._left(deadline)
        try:
            if left is not None and left <= 0:
                raise UpstreamError("review", "hết thời gian")
            stats = self.clients.review_stats(subjects, timeout=left)
        except UpstreamError as exc:
            warnings.append(f"Không lấy được số liệu review (Review Service: {exc.message}); "
                            "ràng buộc về giảng viên sẽ bị bỏ qua")
            info["review_stats"] = {"error": exc.message}
            return None
        info["review_stats"] = {"rows": len(stats)}
        return stats

    # ---------------------------------------------------------------- bước 6
    def run(self, courses, prompt, pinned=None, preferences=None):
        """pinned=None: xếp lịch mới; pinned=list: xếp lại lịch. preferences: tài liệu đã lưu (bỏ qua 0 và 2-3)."""
        started = time.monotonic()
        deadline = started + self.config.REQUEST_BUDGET
        courses = normalize_courses(courses)
        reschedule = pinned is not None
        pinned = normalize_pinned(pinned) if reschedule else None
        prompt = prompt if isinstance(prompt, str) else ""
        info, warnings = {}, []

        if isinstance(preferences, str) and preferences.strip():
            try:
                preferences = json.loads(preferences)
            except ValueError:
                raise _bad_request("'preferences' không phải JSON hợp lệ")
        if isinstance(preferences, dict) and preferences:
            doc = copy.deepcopy(preferences)
            info["guardrail"] = {"checked": False, "reason": "dùng preferences đã lưu"}
            info["parser"] = {"skipped": True, "reason": "dùng preferences đã lưu"}
        else:
            if not prompt.strip():
                raise _bad_request("Thiếu 'prompt'")
            with _timed("guardrail"):
                self.check_prompt(prompt, info, warnings, deadline)
            with _timed("parse"):
                doc = self.parse_prompt(prompt, info, deadline)

        body = {"courses": courses, "preferences": doc, "k": self.config.SCHEDULE_K,
                "algorithm": self.config.SCHEDULER_ALGORITHM, "time_limit": self.config.SCHEDULER_TIME_LIMIT}
        with _timed("sa"):
            has_reviews = self.enrich_reviews(doc, info, warnings, deadline)
        if has_reviews:
            with _timed("review_stats"):
                stats = self.fetch_review_stats(courses, info, warnings, deadline)
            if stats is not None:
                body["review_stats"] = stats
        if reschedule:
            body["pinned"] = pinned

        remaining = deadline - time.monotonic()
        if remaining < self.config.SCHEDULER_TIME_LIMIT + _SCHEDULER_MARGIN:
            raise _too_slow()
        with _timed("scheduler"):
            result = self.clients.schedule(body, reschedule=reschedule, timeout=remaining)
        result["warnings"] = warnings + list(result.get("warnings") or [])
        info["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
        result.update({"prompt": prompt, "parsed_prompt": doc, "pipeline": info})
        log.info("%s ok: %d courses, %d schedules, %d warnings, %s ms", "reschedule" if reschedule else "schedule",
                 len(courses), len(result.get("schedules") or []), len(result["warnings"]), info["elapsed_ms"])
        return result

    def parse_only(self, prompt):
        """Chỉ bước 2-5 (không Guardrail, không xếp lịch): để debug model."""
        info, warnings = {}, []
        doc = self.parse_prompt(prompt, info)
        self.enrich_reviews(doc, info, warnings)
        return {"ok": True, "doc": doc, "warnings": warnings, "pipeline": info}
