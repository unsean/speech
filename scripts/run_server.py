"""Launch the web application.

    python scripts/run_server.py [--model small] [--port 8765]

Then open http://127.0.0.1:8765 in a browser.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESTART_EXIT_CODE = 42


def _run_child(args) -> int:
    import uvicorn
    from backend.config import Config, apply_user_prefs
    from backend.server import TranscriptServer

    cfg = apply_user_prefs(Config())
    if args.model:
        cfg.asr.model_size = args.model
    if args.beam is not None:
        cfg.asr.beam_size = args.beam
    if args.language is not None:
        cfg.asr.language = args.language
    cfg.host = args.host
    cfg.port = args.port

    server = TranscriptServer(cfg)
    uv_cfg = uvicorn.Config(server.app, host=args.host, port=args.port, log_level="warning")
    uv_server = uvicorn.Server(uv_cfg)
    server._uvicorn_server = uv_server
    print(f"open http://{args.host}:{args.port} in your browser", flush=True)
    uv_server.run()
    return RESTART_EXIT_CODE if server.restart_requested else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="override config default (large-v3-turbo)")
    ap.add_argument("--beam", type=int, default=None,
                    help="override config default beam size (2)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--language", default=None,
                    help="force language code (id/en); default auto-detect")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        sys.exit(_run_child(args))

    child_cmd = [sys.executable, str(Path(__file__).resolve()), "--child", *sys.argv[1:]]
    while True:
        proc = subprocess.Popen(child_cmd)
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            break
        if code != RESTART_EXIT_CODE:
            sys.exit(code)
        print("[supervisor] restarting backend process...", flush=True)


if __name__ == "__main__":
    main()
