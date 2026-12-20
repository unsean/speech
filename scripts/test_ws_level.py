"""WS test client: verifies level events + transcript events flow end-to-end."""
import asyncio, json, sys
import websockets
import urllib.request

def post(path):
    # POST routes require the token the server embeds in its page
    import re
    html = urllib.request.urlopen("http://127.0.0.1:8765/", timeout=10).read().decode()
    token = re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)
    return urllib.request.urlopen(
        urllib.request.Request("http://127.0.0.1:8765" + path, method="POST",
                               headers={"X-CSRF-Token": token}),
        timeout=10).read().decode()

async def main():
    counts = {"level_mic": 0, "level_loopback": 0, "partial": 0, "final": 0, "state": 0}
    levels_seen = {"mic": [], "loopback": []}
    finals = []

    done = asyncio.Event()

    async def ws_reader():
        async with websockets.connect("ws://127.0.0.1:8765/ws") as ws:
            while not done.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                ev = json.loads(raw)
                t = ev["type"]
                if t == "level":
                    key = "level_" + ev["channel"]
                    counts[key] = counts.get(key, 0) + 1
                    levels_seen.setdefault(ev["channel"], []).append(ev["rms"])
                elif t in counts:
                    counts[t] += 1
                if t == "final":
                    finals.append((ev.get("speaker_label","?"), ev["text"][:60]))
                if t == "state":
                    print(f"  state event: {ev['state']} channels={ev.get('channels')}")

    async def player():
        await asyncio.sleep(2)
        # start loopback-only capture
        r = await asyncio.to_thread(post, "/api/start?kinds=loopback")
        print("start:", r)
        await asyncio.sleep(1)
        # play audio through speakers -> loopback captures it
        import subprocess
        proc = subprocess.Popen([
            sys.executable, "scripts/play_test_audio.py",
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        await asyncio.sleep(14)
        proc.terminate()
        await asyncio.to_thread(post, "/api/stop")
        await asyncio.sleep(1)
        done.set()

    await asyncio.gather(ws_reader(), player())
    print("\n=== event counts ===")
    for k, v in counts.items():
        print(f"  {k}: {v}")
    for ch, levels in levels_seen.items():
        nonzero = [l for l in levels if l > 0.001]
        print(f"  {ch}: {len(levels)} level events, {len(nonzero)} with signal, max rms {max(levels) if levels else 0:.4f}")
    print("\nfinals:", finals[:5])
    ok = counts["level_loopback"] > 20 and counts["partial"] > 0 and counts["final"] > 0
    print("\nRESULT:", "PASS" if ok else "FAIL")

asyncio.run(main())
