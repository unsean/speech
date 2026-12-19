"""Realtime verification: play no-pause two-voice audio through the speakers,
capture via the real WASAPI loopback path, collect websocket events."""
import sys, time, json, threading
sys.path.insert(0, '.')
import numpy as np
import soundfile as sf
import urllib.request

def csrf_token():
    # POST routes require the token the server embeds in its page
    import re
    html = urllib.request.urlopen("http://localhost:8765/", timeout=5).read().decode()
    return re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

def post(path):
    req = urllib.request.Request("http://localhost:8765" + path, method="POST",
                                 headers={"X-CSRF-Token": csrf_token()})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=5).read())
    except Exception as e:
        return {"error": str(e)}

def load(f):
    d, sr = sf.read(f)
    if d.ndim > 1: d = d.mean(axis=1)
    return d.astype(np.float32)

def trim_silence(d):
    rms = float(np.sqrt(np.mean(d**2)))
    thr = max(0.002, rms * 0.3)
    w = 800
    start = 0
    for i in range(0, len(d) - w, w):
        if float(np.sqrt(np.mean(d[i:i+w]**2))) > thr:
            start = i; break
    end = len(d)
    for i in range(len(d) - w, 0, -w):
        if float(np.sqrt(np.mean(d[i:i+w]**2))) > thr:
            end = min(len(d), i + w); break
    return d[start:end]

# build test wav: two voices, 0.15s junction (no real pause)
a = trim_silence(load('experiments/datasets/speaker_calib/spk0.wav'))[:int(5.5*16000)]
b = trim_silence(load('experiments/datasets/speaker_calib/spk1.wav'))[:int(5.0*16000)]
combo = np.concatenate([a, np.zeros(2400, dtype=np.float32), b]).astype(np.float32)
sf.write('experiments/datasets/_rt_test.wav', combo, 16000)
print(f"test wav {len(combo)/16000:.1f}s written")

# ws listener
events = []
ws_error = []
def ws_reader():
    try:
        import websocket
        ws = websocket.create_connection("ws://localhost:8765/ws", timeout=30)
        t_end = time.time() + 30
        while time.time() < t_end:
            try:
                events.append(json.loads(ws.recv()))
            except Exception:
                break
        ws.close()
    except Exception as e:
        ws_error.append(str(e))

t = threading.Thread(target=ws_reader, daemon=True)
t.start()
time.sleep(0.5)

print("start capture:", post("/api/start"))
time.sleep(0.5)

# play audio through speakers (wasapi output)
import sounddevice as sd
sd.play(combo, 16000)
sd.wait()
print("playback done, waiting for finals...")
time.sleep(7)
post("/api/stop")
t.join(timeout=3)

finals = [e for e in events if e.get("type") == "final"]
partials = [e for e in events if e.get("type") == "partial"]
levels = [e for e in events if e.get("type") == "level"]
print(f"\nevents: {len(events)} total, {len(finals)} finals, {len(partials)} partials, {len(levels)} levels")
for f in finals:
    print(f"  [{f.get('speaker_label')}] sim={round(f.get('speaker_similarity') or 0, 2)} split={bool(f.get('split_of_segment'))} text: {f.get('text','')[:50]!r}")
nspk = len({f.get('speaker_label') for f in finals})
nsplit = sum(1 for f in finals if f.get('split_of_segment'))
print(f"\ndistinct speakers: {nspk}, split finals: {nsplit}")
ok = nsplit >= 2 and nspk >= 2
print("REALTIME SPLIT TEST:", "PASS" if ok else "REVIEW")
