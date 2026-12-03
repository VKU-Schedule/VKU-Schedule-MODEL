"""Câu tiếng Việt -> JSON v2 bằng model của VKU-Schedule-TRAIN-MODEL (mặc định Qwen3-0.6B).

Cách sinh giống lúc train và chấm (VKU-Schedule-TRAIN-MODEL@af658e3):
- causal (Qwen): chat template [system: SYSTEM_PROMPT, user: câu], enable_thinking=False, greedy,
  dừng ở eos + <|im_end|> (scripts/train_compact_models.py: messages, stop_ids, _generate);
- seq2seq (ViT5-base): câu gốc, beam 4.
Sau đó postprocess.repair() sửa các dạng tương đương và kiểm schema (scripts/vku_parse.py).
Không có bước sinh lại theo schema (constrained retry): model trả lỗi thì ok=False.
"""
import threading
import time

from app.llm.postprocess import repair

SYSTEM_PROMPT = (
    "Bạn chuyển câu yêu cầu xếp lịch của sinh viên thành JSON v2. "
    "Chỉ trả về một JSON object hợp lệ, không markdown, không giải thích."
)
MAX_CHARS = 2000


class ModelBusy(Exception):
    """Đợi lượt dùng model quá thời gian cho phép (model chỉ chạy một câu một lúc)."""


class ScheduleParser:
    def __init__(self, model_id, token=None, device=None, max_new_tokens=None, num_beams=None):
        self.model_id = model_id
        self.token = token or None
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams
        self.model = None
        self.tokenizer = None
        self.causal = None
        self._lock = threading.Lock()

    @property
    def loaded(self):
        return self.model is not None

    def load(self):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device == "cuda" else torch.float32
        config = AutoConfig.from_pretrained(self.model_id, token=self.token)
        self.causal = not getattr(config, "is_encoder_decoder", False)
        cls = AutoModelForCausalLM if self.causal else AutoModelForSeq2SeqLM
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=self.token)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model = cls.from_pretrained(self.model_id, token=self.token, dtype=dtype)
        self.model = model.to(device).eval()
        self.device = device
        if self.max_new_tokens is None:
            self.max_new_tokens = 640 if self.causal else 800
        if self.num_beams is None:
            self.num_beams = 1 if self.causal else 4
        return self

    def _stop_ids(self):
        configured = self.model.generation_config.eos_token_id
        configured = configured if isinstance(configured, list) else [configured]
        ids = {self.tokenizer.eos_token_id, *configured}
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end != self.tokenizer.unk_token_id:
            ids.add(im_end)
        return sorted(ids - {None})

    def _generate(self, sentence, wait=None):
        import torch

        if self.causal:
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": sentence}]
            inputs = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=False,
                return_tensors="pt", return_dict=True)
        else:
            inputs = self.tokenizer(sentence, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        stop = self._stop_ids()
        if not self._lock.acquire(timeout=-1 if wait is None else max(0.0, wait)):
            raise ModelBusy(f"model bận quá {wait:.0f} s")
        try:
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=self.num_beams,
                    use_cache=True, pad_token_id=self.tokenizer.pad_token_id, eos_token_id=stop)
        finally:
            self._lock.release()
        ids = output[0, inputs["input_ids"].shape[1]:] if self.causal else output[0]
        ids = ids.tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        return text, not (set(stop) & set(ids))

    def parse(self, sentence, wait=None):
        """-> {ok, doc, steps, raw, seconds}; ValueError khi câu rỗng hoặc quá dài.
        wait: số giây tối đa chờ lượt dùng model (None = chờ mãi); quá thì ModelBusy."""
        if not self.loaded:
            raise RuntimeError("model chưa được nạp")
        started = time.monotonic()
        sentence = " ".join(str(sentence or "").split())
        if not sentence:
            raise ValueError("Câu yêu cầu đang trống")
        if len(sentence) > MAX_CHARS:
            raise ValueError(f"Câu yêu cầu dài quá {MAX_CHARS} ký tự")
        raw, hit_limit = self._generate(sentence, wait)
        doc, notes = repair(raw, sentence)
        steps = ["greedy" if self.num_beams == 1 else f"beam{self.num_beams}"]
        steps += (["hit_token_limit"] if hit_limit else []) + notes
        return {"ok": doc is not None, "doc": doc, "steps": steps, "raw": raw,
                "seconds": round(time.monotonic() - started, 3)}
