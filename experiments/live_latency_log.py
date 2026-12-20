"""Live latency log: play varied sentences through the speakers into the
RUNNING app (loopback capture) and record per-utterance finalization latency
exactly as the UI's lightning readout computes it (finalization_latency_ms).

This exercises the deployed live system end-to-end - no offline harness.

Usage:  .venv/Scripts/python.exe experiments/live_latency_log.py
Output: experiments/results/live_latency_log.json + printed table
"""

import asyncio
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import websockets

BASE = "http://127.0.0.1:8765"
ROOT = Path(__file__).resolve().parent.parent

# 5 utterances, different lengths and languages
CLIPS = [
    ("id/006.wav", "Indonesian", "short (5.2s)"),
    ("en/004.wav", "English", "short (4.3s)"),
    ("codeswitch/000.wav", "mixed ID-EN", "short (5.3s)"),
    ("en/000.wav", "English", "long (10.6s)"),
    ("id/010.wav", "Indonesian", "long (16.0s)"),
]


def csrf():
    html = urllib.request.urlopen(BASE + "/", timeout=8).read().decode()
    return re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)


def post(path):
    req = urllib.request.Request(
        BASE + path, method="POST",
        headers={"X-CSRF-Token": csrf(), "Origin": BASE})
    try:
        return urllib.request.urlopen(req, timeout=10).read().decode()
    except urllib.error.HTTPError as e:
        return e.read().decode()


async def main():
    events = []

    async def listen():
        async with websockets.connect("ws://127.0.0.1:8765/ws",
                                      additional_headers={"Origin": BASE}) as ws:
            async for raw in ws:
                try:
                    ev = json.loads(raw)
                except Exception:
                    continue
                if ev.get("type") == "final":
                    events.append(ev)

    task = asyncio.create_task(listen())

    await asyncio.sleep(1)
    print(post("/api/start?kinds=loopback")[:70])
    await asyncio.sleep(1)

    play_log = []
    for rel, lang, length in CLIPS:
        data, sr = sf.read(str(ROOT / "experiments" / "datasets" / rel),
                           dtype="float32")
        peak = np.max(np.abs(data)) or 1.0
        data = data / peak * 0.9  # normalize so quiet clips still trigger VAD
        t0 = time.time()
        sd.play(data, sr)
        print(f"playing {rel} ({lang}, {length}) ...")
        sd.wait()
        play_log.append({"clip": rel, "lang": lang, "length": length,
                         "t_start": t0, "t_end": time.time(),
                         "audio_s": len(data) / sr})
        # let the VAD close the utterance and the final land before the next clip
        await asyncio.sleep(9)

    # trailing silence so the last final lands
    await asyncio.sleep(4)
    print(post("/api/stop")[:40])
    task.cancel()

    # match finals to clips by wallclock
    rows = []
    used = set()
    for pl in play_log:
        cands = [(i, ev) for i, ev in enumerate(events)
                 if i not in used
                 and ev.get("wallclock_end", 0) >= pl["t_start"] - 2
                 and ev.get("wallclock_start", 0) <= pl["t_end"] + 5]
        if not cands:
            rows.append({**pl, "text": "(no final captured)"})
            continue
        # long clips can split into multiple finals - merge the group
        idxs, evs = zip(*cands)
        for i in idxs:
            used.add(i)
        lat = [ev.get("finalization_latency_ms") for ev in evs]
        inf = [ev.get("inference_ms") for ev in evs]
        rtf = [ev.get("rtf") for ev in evs]
        rows.append({**pl,
                     "text": " / ".join((ev.get("text") or "")[:60] for ev in evs),
                     "n_finals": len(evs),
                     "latency_ms": [round(x, 1) for x in lat if x is not None],
                     "inference_ms": [round(x, 1) for x in inf if x is not None],
                     "rtf": [round(x, 3) for x in rtf if x is not None]})

    all_lat = [x for r in rows for x in (r.get("latency_ms") or [])]
    out = {
        "hardware": "RTX 4070 laptop GPU, large-v3-turbo int8_float16, live app loopback",
        "rows": rows,
        "latency_mean_ms": round(sum(all_lat) / len(all_lat), 1) if all_lat else None,
        "latency_min_ms": round(min(all_lat), 1) if all_lat else None,
        "latency_max_ms": round(max(all_lat), 1) if all_lat else None,
        "n_utterances": len(rows),
        "n_finals": len(all_lat),
    }
    res = ROOT / "experiments" / "results" / "live_latency_log.json"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nclip | lang | length | finals | finalization latency ms | text")
    for r in rows:
        print(f"{r['clip']} | {r['lang']} | {r['length']} | {r.get('n_finals', 0)} "
              f"| {r.get('latency_ms')} | {(r.get('text') or '')[:50]}")
    print(f"\nmean {out['latency_mean_ms']} ms, "
          f"range {out['latency_min_ms']}-{out['latency_max_ms']} ms "
          f"over {out['n_finals']} finals")
    print("leftover unmatched finals:", len(events) - len(used))


asyncio.run(main())
