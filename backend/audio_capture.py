"""Audio capture: microphone + Windows WASAPI loopback (system audio).

WASAPI loopback captures the digital audio stream that Windows sends to the
output device - i.e. exactly what the user hears from Zoom/Meet/Discord.
Because the tap is digital, there is no acoustic noise, no echo of the room,
and no dependency on speaker volume. PyAudioWPatch is a PyAudio fork that
exposes this Windows-only capability.

Both sources are opened in blocking mode and drained by a dedicated thread
per device. Blocks are converted to mono float32 and resampled to 16 kHz
(Whisper's native rate) with polyphase filtering (scipy resample_poly).
"""

from __future__ import annotations

import queue
import threading
import time
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

TARGET_RATE = 16000


def list_devices() -> list[dict]:
    """Enumerate capture-capable devices (for diagnostics / UI).

    Mic devices are numbered in sounddevice's index space, loopback devices
    in PyAudioWPatch's - the two backends are independent native stacks.
    """
    import pyaudiowpatch as pyaudio

    out = []
    try:
        import sounddevice as sd
        # WASAPI entries only: the same physical mic is otherwise listed once
        # per host API (MME/DirectSound/WASAPI), triplicating the dropdown.
        wasapi = next(i for i, h in enumerate(sd.query_hostapis())
                      if "WASAPI" in h["name"])
        for i, d in enumerate(sd.query_devices()):
            if d.get("max_input_channels", 0) > 0 and d.get("hostapi") == wasapi:
                out.append({
                    "index": i,
                    "name": d["name"],
                    "rate": int(d["default_samplerate"]),
                    "channels": d["max_input_channels"],
                    "loopback": False,
                    "api": "sounddevice",
                })
    except Exception:
        pass
    with pyaudio.PyAudio() as p:
        for i in range(p.get_device_count()):
            d = p.get_device_info_by_index(i)
            if d.get("maxInputChannels", 0) > 0 and d.get("isLoopbackDevice"):
                out.append({
                    "index": i,
                    "name": d["name"],
                    "rate": int(d["defaultSampleRate"]),
                    "channels": d["maxInputChannels"],
                    "loopback": True,
                    "api": "pyaudiowpatch",
                })
    return out


def _loopback_devices(p):
    """Iterate loopback devices; method name differs across PyAudioWPatch versions."""
    gen = getattr(p, "get_loopback_device_info_generator", None) \
        or getattr(p, "get_loopback_capture_device_generator", None)
    if gen is None:
        return
    yield from gen()


def find_loopback_device(p) -> dict | None:
    """The loopback device mirroring the default output (speakers/headphones)."""
    import pyaudiowpatch as pyaudio

    try:
        wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    except OSError:
        return None
    try:
        default_out = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
    except OSError:
        return None
    if default_out.get("isLoopbackDevice"):
        return default_out
    for loopback in _loopback_devices(p):
        if default_out["name"] in loopback["name"]:
            return loopback
    # fallback: any loopback device
    for loopback in _loopback_devices(p):
        return loopback
    return None


def find_mic_device(p) -> dict | None:
    try:
        idx = p.get_default_input_device_info()["index"]
        return p.get_device_info_by_index(idx)
    except OSError:
        for i in range(p.get_device_count()):
            d = p.get_device_info_by_index(i)
            if d.get("maxInputChannels", 0) > 0 and not d.get("isLoopbackDevice"):
                return d
    return None


class CaptureSource(threading.Thread):
    """Blocking-read capture thread for one device.

    Emits (mono_float32_16k, end_wallclock) to the callback.
    """

    def __init__(self, device: dict, kind: str, callback, block_ms: int = 100):
        super().__init__(daemon=True, name=f"capture-{kind}")
        self.device = device
        self.kind = kind
        self.callback = callback
        self.block_ms = block_ms
        self._stop_event = threading.Event()
        self.error: str | None = None

        self.rate = int(device["defaultSampleRate"])
        self.channels = max(1, min(2, int(device["maxInputChannels"])))
        frac = Fraction(TARGET_RATE, self.rate)  # exact rational ratio
        self._up, self._down = frac.numerator, frac.denominator

    def stop(self) -> None:
        self._stop_event.set()

    def _convert(self, raw: bytes) -> np.ndarray:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if self.channels == 2:
            pcm = pcm.reshape(-1, 2).mean(axis=1)
        if self.rate != TARGET_RATE:
            pcm = resample_poly(pcm, self._up, self._down).astype(np.float32)
        return np.ascontiguousarray(pcm, dtype=np.float32)

    def run(self) -> None:
        import pyaudiowpatch as pyaudio

        pa = None
        stream = None
        try:
            pa = pyaudio.PyAudio()
            frames = int(self.rate * self.block_ms / 1000)
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=self.channels,
                rate=self.rate,
                input=True,
                input_device_index=self.device["index"],
                frames_per_buffer=frames,
            )
            # Poll get_read_available() instead of blocking in read().
            # WASAPI loopback streams produce NO data while the system is
            # silent, so a blocking read() would sleep forever - and a thread
            # stuck inside the native read crashes the process at shutdown.
            # Polling adds at most ~15 ms on top of the 100 ms block cadence.
            accumulated = b""
            # WASAPI loopback simply delivers NOTHING while the system is
            # silent - not even zero-filled frames. Downstream, though, the
            # VAD only closes an utterance when it consumes enough trailing
            # silence: without fabricated silence the final transcript of
            # everything someone just said would stall until the NEXT person
            # starts speaking (observed end-to-end: 9 partials, 0 finals).
            # We therefore clock out silence blocks at the capture cadence
            # whenever the hardware starves us.
            block_seconds = self.block_ms / 1000.0
            silence_samples = round(frames * TARGET_RATE / self.rate)
            last_emit = time.time()
            while not self._stop_event.is_set():
                try:
                    avail = stream.get_read_available()
                except OSError:
                    break
                if avail <= 0:
                    now = time.time()
                    if now - last_emit >= block_seconds:
                        self.callback(np.zeros(silence_samples, dtype=np.float32), now)
                        last_emit = now
                    else:
                        time.sleep(0.015)
                    continue
                try:
                    take = min(avail, frames)
                    raw = stream.read(take, exception_on_overflow=False)
                except OSError:
                    break
                end_wallclock = time.time()
                last_emit = end_wallclock
                accumulated += raw
                # emit in whole-block units so downstream timing is uniform
                block_bytes = frames * self.channels * 2
                while len(accumulated) >= block_bytes:
                    piece, accumulated = accumulated[:block_bytes], accumulated[block_bytes:]
                    pcm = self._convert(piece)
                    if len(pcm):
                        self.callback(pcm, end_wallclock)
        except Exception as exc:  # device unplugged, driver error, ...
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                if stream is not None:
                    stream.stop_stream()
                    stream.close()
            except Exception:
                pass
            if pa is not None:
                pa.terminate()


class MicCaptureSource(threading.Thread):
    """Microphone capture via sounddevice - an independent PortAudio stack.

    Running the mic through sounddevice (rather than a second PyAudio
    instance) is deliberate: two concurrent PyAudioWPatch instances in
    separate threads share native state that is not thread-safe, which
    crashed the process within seconds when both channels were live.
    The callback+queue pattern keeps the audio callback tiny and moves all
    conversion work onto this thread.
    """

    def __init__(self, device_index: int | None, name: str, rate: int,
                 channels: int, kind: str, callback, block_ms: int = 100):
        super().__init__(daemon=True, name=f"capture-{kind}")
        self.device_index = device_index  # None -> system default input
        self.device = {"name": name, "index": device_index if device_index is not None else -1}
        self.kind = kind
        self.callback = callback
        self.block_ms = block_ms
        self._stop_event = threading.Event()
        self.error: str | None = None

        self.rate = rate
        self.channels = max(1, min(2, channels))
        frac = Fraction(TARGET_RATE, self.rate)
        self._up, self._down = frac.numerator, frac.denominator

    def stop(self) -> None:
        self._stop_event.set()

    def _convert(self, raw: bytes) -> np.ndarray:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if self.channels == 2:
            pcm = pcm.reshape(-1, 2).mean(axis=1)
        if self.rate != TARGET_RATE:
            pcm = resample_poly(pcm, self._up, self._down).astype(np.float32)
        return np.ascontiguousarray(pcm, dtype=np.float32)

    def run(self) -> None:
        import sounddevice as sd

        q: queue.Queue[bytes] = queue.Queue()
        frames = int(self.rate * self.block_ms / 1000)

        def cb(indata, frames_count, time_info, status):
            q.put(bytes(indata))

        try:
            stream = sd.RawInputStream(
                samplerate=self.rate, channels=self.channels, dtype="int16",
                blocksize=frames, device=self.device_index, callback=cb)
            with stream:
                accumulated = b""
                while not self._stop_event.is_set():
                    try:
                        raw = q.get(timeout=0.3)
                    except queue.Empty:
                        continue
                    end_wallclock = time.time()
                    accumulated += raw
                    block_bytes = frames * self.channels * 2
                    while len(accumulated) >= block_bytes:
                        piece, accumulated = accumulated[:block_bytes], accumulated[block_bytes:]
                        pcm = self._convert(piece)
                        if len(pcm):
                            self.callback(pcm, end_wallclock)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"


def find_mic_device_sd() -> dict | None:
    """Default input device in sounddevice numbering."""
    import sounddevice as sd

    # index None = let sounddevice open the system default input. This is
    # deliberate: the native WASAPI entry for the Realtek array errors out
    # on this driver (WDM-KS ioctl failure), while the default host-API
    # path is proven stable. Rate/channels are still probed from the
    # default device so the resampler is configured correctly.
    try:
        idx = sd.default.device[0]
        if idx is None or idx < 0:
            raise ValueError("no default")
        d = sd.query_devices(idx)
        return {"index": None, "name": d["name"],
                "rate": int(d["default_samplerate"]),
                "channels": int(d["max_input_channels"])}
    except Exception:
        for i, d in enumerate(sd.query_devices()):
            if d.get("max_input_channels", 0) > 0:
                return {"index": i, "name": d["name"],
                        "rate": int(d["default_samplerate"]),
                        "channels": int(d["max_input_channels"])}
    return None


class CaptureManager:
    """Owns the capture sources; exposes device probing helpers."""

    def __init__(self):
        self.sources: dict[str, CaptureSource] = {}

    @staticmethod
    def probe() -> dict:
        """Return mic/loopback device dicts (or None) without starting capture."""
        import pyaudiowpatch as pyaudio

        with pyaudio.PyAudio() as p:
            loopback = find_loopback_device(p)
        return {"mic": find_mic_device_sd(), "loopback": loopback}

    def start(self, kinds: list[str], callback_for, block_ms: int = 100,
              device_overrides: dict | None = None) -> dict:
        """Start capture threads. callback_for(kind) -> callable.

        The mic and the loopback are deliberately opened through two
        independent native backends (sounddevice vs PyAudioWPatch): two
        concurrent PyAudio instances in separate threads crashed the process
        because the patched PortAudio build is not thread-safe across
        instances.
        """
        import pyaudiowpatch as pyaudio

        started, errors = [], {}
        mic_dev = find_mic_device_sd() if "mic" in kinds else None
        loopback_dev = None
        with pyaudio.PyAudio() as p:
            if "loopback" in kinds:
                loopback_dev = find_loopback_device(p)
                idx = (device_overrides or {}).get("loopback")
                if idx is not None:
                    try:
                        loopback_dev = p.get_device_info_by_index(int(idx))
                    except OSError:
                        pass
        # mic override uses sounddevice's index space
        mic_idx = (device_overrides or {}).get("mic")
        if mic_idx is not None:
            try:
                import sounddevice as sd
                d = sd.query_devices(int(mic_idx))
                mic_dev = {"index": int(mic_idx), "name": d["name"],
                           "rate": int(d["default_samplerate"]),
                           "channels": int(d["max_input_channels"])}
            except Exception:
                pass

        names = {"mic": mic_dev["name"] if mic_dev else None,
                 "loopback": loopback_dev["name"] if loopback_dev else None}

        for kind in kinds:
            if kind == "mic":
                if mic_dev is None:
                    errors[kind] = "no mic device found"
                    continue
                src = MicCaptureSource(mic_dev["index"], mic_dev["name"],
                                       mic_dev["rate"], mic_dev["channels"],
                                       kind, callback_for(kind), block_ms)
            else:
                if loopback_dev is None:
                    errors[kind] = "no loopback device found"
                    continue
                src = CaptureSource(loopback_dev, kind, callback_for(kind), block_ms)
            self.sources[kind] = src
            src.start()
            started.append(kind)
        return {"started": started, "errors": errors, "devices": names}

    def stop_all(self) -> None:
        for src in self.sources.values():
            src.stop()
        for src in self.sources.values():
            src.join(timeout=2.0)
        self.sources.clear()

    def status(self) -> dict:
        return {
            kind: {"alive": s.is_alive(), "error": s.error,
                   "device": s.device["name"], "rate": s.rate}
            for kind, s in self.sources.items()
        }
