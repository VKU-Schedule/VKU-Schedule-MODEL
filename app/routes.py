from flask import Blueprint, current_app, jsonify, request

from app.clients import SchedulerRejected, UpstreamError
from app.pipeline import PipelineError

main_bp = Blueprint('main', __name__)

_COURSES_SCHEMA = """
            courses:
              type: array
              description: Các môn đã chọn; sub_topic tuỳ chọn
              items:
                type: object
                properties:
                  name:
                    type: string
                  sub_topic:
                    type: string
              example:
                - name: "Cơ sở dữ liệu"
                - name: "Lập trình hướng đối tượng"
                - name: "Kiến trúc máy tính"
            prompt:
              type: string
              description: Yêu cầu bằng tiếng Việt
              example: "Em muốn học buổi sáng, không học thứ 7, thích giảng viên dạy dễ hiểu"
"""

_RESPONSES = """
    responses:
      200:
        description: "Response v2 của Scheduling Service (schedules, constraints, unsupported, warnings, infeasible, meta) + prompt, parsed_prompt, pipeline"
      400:
        description: Request sai
      422:
        description: "Guardrail chặn prompt (error = prompt_blocked) hoặc model không hiểu prompt (error = parse_failed)"
      502:
        description: Không gọi được Scheduling Service
      503:
        description: Model đang được nạp
"""


def _body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise PipelineError(400, {"error": "Body phải là JSON object"})
    return data


def _run(fn):
    try:
        return jsonify(fn()), 200
    except PipelineError as exc:
        current_app.logger.info("%s %s -> %s %s", request.method, request.path, exc.status, exc.body.get("error"))
        return jsonify(exc.body), exc.status
    except SchedulerRejected as exc:
        current_app.logger.warning("scheduler rejected the request: %s %s", exc.status, exc.body)
        return jsonify(exc.body), exc.status
    except UpstreamError as exc:
        current_app.logger.warning("upstream error: %s", exc)
        return jsonify({"error": f"Lỗi khi gọi {exc.service}", "details": exc.message}), 502


@main_bp.route('/api/scheduling/schedule', methods=['POST'])
def schedule():
    def run():
        data = _body()
        return current_app.pipeline.run(data.get("courses"), data.get("prompt"))
    return _run(run)


@main_bp.route('/api/scheduling/reschedule', methods=['POST'])
def reschedule():
    def run():
        data = _body()
        return current_app.pipeline.run(data.get("courses"), data.get("prompt"),
                                        pinned=data.get("pinned") or [], preferences=data.get("preferences"))
    return _run(run)


@main_bp.route('/api/scheduling/parse', methods=['POST'])
def parse():
    """
    Chỉ chuyển prompt -> JSON v2 (đã điền review từ SA), không xếp lịch. Dùng để debug, gateway không mở ra ngoài.
    ---
    tags:
      - Scheduling
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required: [prompt]
          properties:
            prompt:
              type: string
              example: "Em không học thứ 7, thích giảng viên nhiệt tình"
    responses:
      200:
        description: "{ok, doc, warnings, pipeline}"
      422:
        description: Model không hiểu prompt
    """
    def run():
        return current_app.pipeline.parse_only(_body().get("prompt"))
    return _run(run)


schedule.__doc__ = """
    Xếp lịch mới: Guardrail -> model -> SA / review_stats -> Scheduling Service (CP-SAT)
    ---
    tags:
      - Scheduling
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required: [courses, prompt]
          properties:""" + _COURSES_SCHEMA + _RESPONSES

reschedule.__doc__ = """
    Xếp lại lịch: môn trong 'pinned' giữ lớp đã đăng ký. Có 'preferences' (prompt không đổi) thì bỏ qua Guardrail và model.
    ---
    tags:
      - Scheduling
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required: [courses, pinned]
          properties:""" + _COURSES_SCHEMA + """
            pinned:
              type: array
              description: Lớp đăng ký thành công; course = "tên @ sub_topic" khi môn có sub_topic
              items:
                type: object
                properties:
                  course:
                    type: string
                  class_index:
                    type: string
              example:
                - {course: "Cơ sở dữ liệu", class_index: "5"}
            preferences:
              type: object
              description: parsed_prompt đã lưu (v2, hoặc v1 cũ); gửi khi prompt không đổi
""" + _RESPONSES


@main_bp.route('/health', methods=['GET'])
def health_check():
    """
    Health check
    ---
    tags:
      - Health
    responses:
      200:
        description: "{status, model_loaded, model_id}"
    """
    parser = current_app.pipeline.parser
    return jsonify({
        "status": "ok",
        "model_loaded": bool(parser and parser.loaded),
        "model_id": parser.model_id if parser else None,
    })
