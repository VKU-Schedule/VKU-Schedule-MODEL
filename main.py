import sys

from app import create_app
from app.config import Config
from app.llm.parser import ScheduleParser

if __name__ == '__main__':
    print(f"Loading model {Config.MODEL_ID}...", flush=True)
    try:
        parser = ScheduleParser(Config.MODEL_ID, token=Config.HF_TOKEN, device=Config.DEVICE,
                                max_new_tokens=Config.MAX_NEW_TOKENS).load()
    except Exception as exc:  # noqa: BLE001 — sai token / không tải được model thì dừng hẳn
        print(f"Failed to load model {Config.MODEL_ID}: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"Model loaded on {parser.device} ({'causal' if parser.causal else 'seq2seq'})", flush=True)

    app = create_app(parser=parser)
    print(f"Starting server on {Config.HOST}:{Config.PORT}...", flush=True)
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG, threaded=True)
