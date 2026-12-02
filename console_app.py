"""M2 verification: console-mode streaming transcription.

Speak into the mic; watch partial -> final transcription in the terminal.
No web server involved - this tests the exact same Pipeline the server uses.

Usage:
    python console_app.py [--kinds mic] [--model small]
"""

from __future__ import annotations

import argparse
import time

from backend.config import Config
from backend.pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kinds", default="mic",
                        help="comma-separated: mic,loopback")
    parser.add_argument("--model", default=None)
    parser.add_argument("--beam", type=int, default=3)
    args = parser.parse_args()

    cfg = Config()
    if args.model:
        cfg.asr.model_size = args.model
    cfg.asr.beam_size = args.beam

    def printer(evt: dict) -> None:
        t = evt.get("type")
        if t == "partial":
            print(f"\r\033[K  … {evt.get('text', '')}", end="", flush=True)
        elif t == "final":
            ts = time.strftime("%H:%M:%S",
                               time.localtime(evt.get("wallclock_start", time.time())))
            print(f"\r\033[K[{ts}] {evt.get('speaker_display', '?')}: "
                  f"{evt.get('text', '')}  "
                  f"(lang={evt.get('language')}, "
                  f"fin={evt.get('finalization_latency_ms', 0):.0f}ms)")
        elif t == "capture_status":
            print(f"[capture] {evt}")
        elif t == "dropped":
            pass

    pipeline = Pipeline(cfg, on_event=printer)
    print("loading models (first run downloads weights)...")
    pipeline.load_models(progress=lambda m: print(f"  {m}"))

    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    result = pipeline.start(kinds)
    print(f"capture: {result}")
    if result.get("errors"):
        print("WARNING - some sources failed:", result["errors"])
    print("\nListening. Speak now. Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nstopping...")
    finally:
        pipeline.shutdown()
        lat = pipeline.session.latency_summary()
        print(f"latency summary: {lat}")


if __name__ == "__main__":
    main()
