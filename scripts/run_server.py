"""Launch the web application.

    python scripts/run_server.py [--model small] [--port 8765]

Then open http://127.0.0.1:8765 in a browser.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn  # noqa: E402

from backend.config import Config  # noqa: E402
from backend.server import TranscriptServer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="override config default (large-v3-turbo)")
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--language", default=None,
                    help="force language code (id/en); default auto-detect")
    args = ap.parse_args()

    cfg = Config()
    if args.model:
        cfg.asr.model_size = args.model
    cfg.asr.beam_size = args.beam
    cfg.asr.language = args.language
    cfg.host = args.host
    cfg.port = args.port

    server = TranscriptServer(cfg)
    print(f"open http://{args.host}:{args.port} in your browser")
    uvicorn.run(server.app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
