# Text Processing Service

Service điều phối "cụm xếp lịch" của VKU SmartScheduler. Nhận yêu cầu tiếng Việt của sinh viên cùng danh sách môn, rồi:

| Bước | Việc | Service |
|---|---|---|
| 0 | Kiểm tra prompt (xúc phạm, lạc đề, prompt injection). Bị chặn → 422 | Guardrail `POST /api/validate` |
| 2–3 | Prompt → JSON v2 bằng model của `VKU-Schedule-TRAIN-MODEL` (mặc định Qwen3-0.6B) | trong service này |
| 4–5 | Mỗi `review.phrase` → `aspect` + `sentiment`; lấy `review_stats` theo môn | SA `POST /predict`, Review `GET /internal/reviews/lecturer-stats` |
| 6 | Xếp lịch, trả 5 lịch đa dạng | Scheduling Service `POST /api/v2/schedule` / `reschedule` (CP-SAT) |

Guardrail, SA hoặc Review không phản hồi thì vẫn xếp lịch và thêm `warnings`. Scheduling Service lỗi thì trả 502.

## API

- `POST /api/scheduling/schedule` — body `{courses: [{name, sub_topic?}], prompt}`.
- `POST /api/scheduling/reschedule` — body `{courses, pinned: [{course, class_index}], prompt, preferences?}`.
  - `courses` là **tất cả** môn của lịch.
  - `pinned` là các lớp đăng ký thành công; `course` = `"tên @ sub_topic"` khi môn có sub_topic.
  - Có `preferences` (parsed_prompt đã lưu, v2 hoặc v1 cũ) thì bỏ qua Guardrail và model.
- `POST /api/scheduling/parse` — body `{prompt}` → `{ok, doc, warnings, pipeline}`. Chỉ để debug; API Gateway không mở route này.
- `GET /health`, Swagger tại `/api-docs`.

Response của schedule / reschedule là response v2 của Scheduling Service (`schedules[].classes`, `penalty`, `constraints`, `unsupported`, `warnings`, `infeasible`, `meta`; xem `VKU-Schedule-SERVER-NSGA2/docs/specs/json_v2/design.md` mục 10), cộng thêm `prompt`, `parsed_prompt` (JSON v2 đã điền review) và `pipeline` (kết quả từng bước, thời gian).

Lỗi:

| Mã | Khi nào | Body |
|---|---|---|
| 400 | request sai | `{error}` |
| 422 | Guardrail chặn | `{error: "prompt_blocked", message, suggestion, issues}` |
| 422 | Model không hiểu | `{error: "parse_failed", message, steps}` |
| 502 | không gọi được Scheduling Service | `{error, details}` |
| 503 | model chưa nạp xong | `{error: "model_not_loaded"}` |

## Model

- `app/llm/parser.py` dùng đúng cách sinh lúc train (chat template + `SYSTEM_PROMPT`, greedy cho Qwen; beam 4 cho ViT5).
- `app/llm/postprocess.py` và `app/llm/schema.json` chép từ `VKU-Schedule-TRAIN-MODEL@af658e3` (`scripts/postprocess.py`, `kaggle_dataset/schema.json`). Khi repo train đổi hai file đó thì chép lại.
- Đổi model bằng `MODEL_ID`, ví dụ `conanWinner/vku-schedule-vit5-base` (public). Qwen3.5 cần transformers 5 nên chưa hỗ trợ.
- Repo Qwen trên Hugging Face đang private, nên cần `HF_TOKEN`.
- Chạy trên CPU (fp32) mất vài giây đến vài chục giây mỗi câu. Lần chạy đầu tải khoảng 1,2 GB.

## Cấu hình (biến môi trường)

| Biến | Mặc định |
|---|---|
| `MODEL_ID` | `conanWinner/vku-schedule-qwen3-0.6b` |
| `HF_TOKEN` | — |
| `DEVICE` | `cuda` nếu có, không thì `cpu` |
| `MAX_NEW_TOKENS` | 640 (Qwen) / 800 (ViT5) |
| `GUARDRAILS_URL` | `http://guardrails:8002` |
| `SA_MODEL_URL` | `http://vku-sa-model:5001` |
| `REVIEW_SERVICE_URL` | `http://review-service:8083` |
| `SCHEDULER_URL` | `http://nsga-ii-service:8001` |
| `SCHEDULER_ALGORITHM` | `cpsat` |
| `SCHEDULE_K` | 5 |
| `SCHEDULER_TIME_LIMIT` | 10 (giây) |
| `PORT` | 5000 |

## Chạy

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.6.0
pip install -r requirements.txt
HF_TOKEN=... python main.py
```

Test (không cần torch hay model; Guardrail, SA, Review, Scheduler đều được giả lập):

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest
```

`pyproject.toml` và `uv.lock` là bản cũ (ViT5 v1), không dùng nữa. Dùng `requirements.txt`.
