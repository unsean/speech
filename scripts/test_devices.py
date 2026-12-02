"""Enumerate audio capture devices and verify streams open correctly.

Run this first on a new machine:
    python scripts/test_devices.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.audio_capture import CaptureManager, list_devices  # noqa: E402


def main() -> None:
    print("=== capture-capable devices ===")
    try:
        devs = list_devices()
    except Exception as exc:
        print(f"FAILED to enumerate: {exc}")
        sys.exit(1)
    for d in devs:
        kind = "LOOPBACK" if d["loopback"] else "input   "
        print(f"  [{d['index']:>2}] {kind} {d['rate']}Hz ch{d['channels']}  {d['name']}")

    print("\n=== probing default devices ===")
    probe = CaptureManager.probe()
    for kind, dev in probe.items():
        if dev:
            print(f"  {kind:<9}: {dev['name']} ({int(dev['defaultSampleRate'])}Hz)")
        else:
            print(f"  {kind:<9}: NOT FOUND")

    print("\n=== open-stream test (2 seconds each) ===")
    mgr = CaptureManager()
    received = {}

    def cb_factory(kind):
        def cb(pcm, wc):
            received.setdefault(kind, []).append(float(np.sqrt(np.mean(pcm ** 2))))
        return cb

    kinds = [k for k, v in probe.items() if v]
    if not kinds:
        print("no devices to test")
        sys.exit(1)
    res = mgr.start(kinds, cb_factory)
    print(f"  started: {res['started']}  errors: {res['errors']}")
    time.sleep(2.0)
    mgr.stop_all()

    for kind, rms_vals in received.items():
        if rms_vals:
            print(f"  {kind:<9}: {len(rms_vals)} blocks captured, "
                  f"mean RMS={np.mean(rms_vals):.5f} "
                  f"(>0 means signal present)")
        else:
            print(f"  {kind:<9}: no data received")
    print("\nNOTE: mic RMS ~0 is normal in a silent room. loopback RMS is 0 unless")
    print("audio is playing. Play a YouTube video and rerun to verify loopback.")


if __name__ == "__main__":
    main()
