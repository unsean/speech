"""FastAPI server: WebSocket live transcript + REST control + static frontend.

Concurrency bridge: pipeline events originate on the inference worker
thread. ``loop.call_soon_threadsafe`` hands them to the asyncio event loop,
which broadcasts to all connected WebSocket clients. JSON messages are small
(text + metadata), so the broadcast cost is negligible.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .config import Config
from .pipeline import Pipeline

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class TranscriptServer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.pipeline = Pipeline(cfg, on_event=self._on_pipeline_event)
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.models_ready = False
        self.models_error: str | None = None
        self.restart_requested = False
        self._uvicorn_server = None

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            self.loop = asyncio.get_running_loop()

            def load():
                def progress(m):
                    print(f"[models] {m}", flush=True)
                    self._on_pipeline_event({"type": "model_status", "message": m,
                                             "ready": False})
                try:
                    self.pipeline.load_models(progress=progress)
                    self.models_ready = True
                    hw = self.pipeline.hardware_status()
                    self._on_pipeline_event({"type": "hardware_status", "hardware": hw})
                    self._on_pipeline_event({
                        "type": "model_status",
                        "message": "models ready",
                        "ready": True,
                        "model_size": self.cfg.asr.model_size,
                        "compute_type": self.cfg.asr.compute_type,
                        "hardware": hw,
                    })
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    self.models_error = f"{type(exc).__name__}: {exc}"
                    self._on_pipeline_event({"type": "model_status",
                                             "message": self.models_error,
                                             "ready": False, "error": True})
            # load in a thread so the event loop stays responsive
            await asyncio.to_thread(load)
            yield

        self.app = FastAPI(title="Bilingual Meeting Transcription",
                           lifespan=lifespan)
        self._register_routes()

    def _reload_models_sync(self) -> None:
        def progress(m):
            self._on_pipeline_event({"type": "model_status", "message": m, "ready": False})
        try:
            self.pipeline.load_models(progress=progress)
            self.models_ready = True
            self._on_pipeline_event({"type": "model_status", "message": "models ready", "ready": True})
        except Exception as exc:
            self.models_error = f"{type(exc).__name__}: {exc}"
            self._on_pipeline_event({"type": "model_status", "message": self.models_error,
                                     "ready": False, "error": True})

    # ---------------------------------------------------------- websocket

    def _on_pipeline_event(self, msg: dict) -> None:
        """Called on worker/capture threads - bridge into asyncio."""
        if self.loop is not None and self.loop.is_running():
            self.loop.call_soon_threadsafe(
                lambda m=msg: asyncio.create_task(self.broadcast(m)))

    async def broadcast(self, msg: dict) -> None:
        if not self.clients:
            return
        payload = json.dumps(msg, default=str)
        dead = []
        for ws in self.clients:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    # -------------------------------------------------------------- routes

    def _register_routes(self) -> None:
        app = self.app

        @app.websocket("/ws")
        async def ws_endpoint(ws: WebSocket):
            await ws.accept()
            self.clients.add(ws)
            # sync the new client with current session state
            snap = self.pipeline.session.snapshot()
            await ws.send_text(json.dumps({
                "type": "sync",
                "segments": snap["segments"],
                "speaker_names": snap["speaker_names"],
                "models_ready": self.models_ready,
                "capture": self.pipeline.capture.status(),
                "latency": self.pipeline.session.latency_summary(),
                "hardware": self.pipeline.hardware_status(),
                "config": f"{self.cfg.asr.model_size} · lang: {self.cfg.asr.language or 'auto'}",
            }, default=str))
            try:
                while True:
                    # clients only send control pings; keep connection alive
                    await ws.receive_text()
            except WebSocketDisconnect:
                pass
            finally:
                self.clients.discard(ws)

        @app.websocket("/ws/audio/{channel}")
        async def ws_audio_endpoint(ws: WebSocket, channel: str):
            await ws.accept()
            import numpy as np
            try:
                while True:
                    raw = await ws.receive_bytes()
                    if not raw:
                        continue
                    pcm = np.frombuffer(raw, dtype=np.float32).copy()
                    self.pipeline.feed_external(channel, pcm, time.time())
            except WebSocketDisconnect:
                pass

        @app.get("/api/status")
        async def status():
            return {
                "models_ready": self.models_ready,
                "models_error": self.models_error,
                "running": self.pipeline.running,
                "capture": self.pipeline.capture.status(),
                "latency": self.pipeline.session.latency_summary(),
                "hardware": self.pipeline.hardware_status(),
                "config": {
                    "model_size": self.cfg.asr.model_size,
                    "compute_type": self.cfg.asr.compute_type,
                    "device": self.cfg.asr.device,
                    "language": self.cfg.asr.language or "auto",
                    "beam_size": self.cfg.asr.beam_size,
                },
            }

        @app.post("/api/start")
        async def start(kinds: str = "mic,loopback",
                        external_channels: str = "",
                        mic_device: int | None = None,
                        loopback_device: int | None = None,
                        loopback_pid: int | None = None,
                        loopback_proc_name: str | None = None):
            if not self.models_ready:
                return JSONResponse({"error": "models not ready yet",
                                     "detail": self.models_error}, status_code=409)
            if self.pipeline.running:
                return {"ok": True, "already": True}
            kind_list = [k.strip() for k in kinds.split(",") if k.strip()]
            ext_list = [k.strip() for k in external_channels.split(",") if k.strip()]
            overrides = {k: v for k, v in
                         {"mic": mic_device,
                          "loopback": loopback_device,
                          "loopback_pid": loopback_pid,
                          "loopback_proc_name": loopback_proc_name}.items()
                         if v is not None}
            result = await asyncio.to_thread(
                self.pipeline.start, kind_list, overrides, ext_list)
            return {"ok": True, **result}

        @app.get("/api/devices")
        async def devices():
            from .audio_capture import list_devices
            try:
                return {"devices": await asyncio.to_thread(list_devices)}
            except Exception as exc:
                return JSONResponse({"error": str(exc)}, status_code=500)

        @app.get("/api/audio-sessions")
        async def audio_sessions():
            from .audio_capture import list_audio_sessions
            try:
                return await asyncio.to_thread(list_audio_sessions)
            except Exception as exc:
                return {"supported": False, "build": 0, "sessions": [], "error": str(exc)}

        @app.get("/api/hardware")
        async def get_hardware():
            return {"ok": True, "hardware": self.pipeline.hardware_status()}

        @app.post("/api/hardware")
        async def set_hardware(use_gpu: bool | None = None, payload: dict | None = Body(default=None)):
            if use_gpu is None and isinstance(payload, dict) and "use_gpu" in payload:
                use_gpu = bool(payload["use_gpu"])
            if use_gpu is None:
                return JSONResponse({"error": "missing use_gpu boolean"}, status_code=400)

            if self.pipeline.running:
                await asyncio.to_thread(self.pipeline.stop)
            self.models_ready = False
            self.models_error = None

            target_label = "GPU (CUDA)" if use_gpu else "CPU"
            await self.broadcast({
                "type": "hardware_status",
                "switching": True,
                "message": f"Switching to {target_label}…",
                "hardware": self.pipeline.hardware_status(),
            })
            await self.broadcast({
                "type": "model_status",
                "message": f"switching to {target_label}…",
                "ready": False,
            })

            def do_switch():
                def progress(m):
                    self._on_pipeline_event({
                        "type": "model_status", "message": m, "ready": False,
                    })
                try:
                    hw = self.pipeline.switch_hardware(bool(use_gpu), progress=progress)
                    self.models_ready = True
                    self._on_pipeline_event({
                        "type": "hardware_status",
                        "switching": False,
                        "hardware": hw,
                    })
                    self._on_pipeline_event({
                        "type": "model_status",
                        "message": "models ready",
                        "ready": True,
                        "model_size": self.cfg.asr.model_size,
                        "compute_type": self.cfg.asr.compute_type,
                        "hardware": hw,
                    })
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    self.models_error = f"{type(exc).__name__}: {exc}"
                    self._on_pipeline_event({
                        "type": "hardware_status",
                        "switching": False,
                        "error": self.models_error,
                        "hardware": self.pipeline.hardware_status(),
                    })
                    self._on_pipeline_event({
                        "type": "model_status",
                        "message": self.models_error,
                        "ready": False,
                        "error": True,
                    })

            asyncio.create_task(asyncio.to_thread(do_switch))
            return {"ok": True, "switching": True, "requested_gpu": bool(use_gpu)}

        @app.post("/api/model")
        async def switch_model(model_size: str, compute_type: str = "int8_float16"):
            allowed_models = ("tiny", "base", "small", "medium", "large-v3-turbo")
            allowed_compute = ("float16", "int8_float16", "int8", "float32")
            if model_size not in allowed_models or compute_type not in allowed_compute:
                return JSONResponse({"error": "invalid model_size or compute_type"}, status_code=400)
            if self.pipeline.running:
                await asyncio.to_thread(self.pipeline.stop)
            self.models_ready = False
            self.models_error = None
            await self.broadcast({
                "type": "model_status",
                "message": f"loading {model_size} ({compute_type})…",
                "ready": False,
                "model_size": model_size,
                "compute_type": compute_type,
            })

            def swap():
                def progress(m):
                    self._on_pipeline_event({
                        "type": "model_status", "message": m, "ready": False,
                        "model_size": model_size, "compute_type": compute_type,
                    })
                try:
                    self.pipeline.reload_asr(model_size, compute_type, progress=progress)
                    self.models_ready = True
                    hw = self.pipeline.hardware_status()
                    self._on_pipeline_event({
                        "type": "hardware_status",
                        "switching": False,
                        "hardware": hw,
                    })
                    self._on_pipeline_event({
                        "type": "model_status",
                        "message": "models ready",
                        "ready": True,
                        "model_size": self.cfg.asr.model_size,
                        "compute_type": self.cfg.asr.compute_type,
                        "hardware": hw,
                    })
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    self.models_error = f"{type(exc).__name__}: {exc}"
                    self._on_pipeline_event({
                        "type": "model_status",
                        "message": self.models_error,
                        "ready": False,
                        "error": True,
                    })

            asyncio.create_task(asyncio.to_thread(swap))
            return {"ok": True, "model_size": model_size, "compute_type": compute_type}

        @app.post("/api/stop")
        async def stop():
            # stop() joins capture threads (up to ~2s each) - blocking the
            # event loop that long would freeze every connected client
            await asyncio.to_thread(self.pipeline.stop)
            return {"ok": True}

        @app.post("/api/restart")
        async def restart():
            self.restart_requested = True
            self.models_ready = False
            await self.broadcast({"type": "model_status", "message": "restarting backend…", "ready": False})
            await asyncio.to_thread(self.pipeline.shutdown)
            if self._uvicorn_server is not None:
                self._uvicorn_server.should_exit = True
                return {"ok": True, "mode": "process"}
            # Fallback when launched directly without run_server.py supervisor
            self.restart_requested = False
            self.pipeline = Pipeline(self.cfg, on_event=self._on_pipeline_event)
            asyncio.create_task(asyncio.to_thread(self._reload_models_sync))
            return {"ok": True, "mode": "in_process"}

        @app.post("/api/speakers/reset")
        async def speakers_reset():
            n = await asyncio.to_thread(self.pipeline.reset_speakers)
            return {"ok": True, "next": n}

        @app.post("/api/speakers/merge")
        async def speakers_merge(source: str, target: str):
            if not source or not target or source == target:
                return JSONResponse({"error": "invalid speaker labels"}, status_code=400)
            if source == "You" or target == "You":
                return JSONResponse({"error": "cannot merge mic channel 'You'"}, status_code=400)
            res = await asyncio.to_thread(self.pipeline.merge_speakers, source, target)
            return {"ok": True, **res}

        @app.post("/api/rename")
        async def rename(label: str, name: str):
            self.pipeline.session.rename_speaker(label, name)
            await self.broadcast({"type": "rename", "label": label,
                                  "name": name})
            return {"ok": True}

        @app.get("/api/export.txt")
        async def export_txt():
            # timestamped filename: repeated exports no longer overwrite
            # each other in the downloads folder
            stamp = time.strftime("%Y%m%d-%H%M%S")
            return PlainTextResponse(
                self.pipeline.session.export_txt(),
                headers={"Content-Disposition":
                         f"attachment; filename=transcript-{stamp}.txt"})

        @app.get("/api/latency")
        async def latency():
            return self.pipeline.session.latency_summary()

        # static frontend
        self.app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)),
                       name="static")

        @app.get("/")
        async def index():
            return FileResponse(str(FRONTEND_DIR / "index.html"))


def create_app(cfg: Config | None = None) -> FastAPI:
    return TranscriptServer(cfg or Config()).app
