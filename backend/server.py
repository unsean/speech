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

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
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
                    self._on_pipeline_event({"type": "model_status",
                                             "message": "models ready", "ready": True})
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

        @app.get("/api/status")
        async def status():
            return {
                "models_ready": self.models_ready,
                "models_error": self.models_error,
                "running": self.pipeline.running,
                "capture": self.pipeline.capture.status(),
                "latency": self.pipeline.session.latency_summary(),
                "config": {
                    "model_size": self.cfg.asr.model_size,
                    "language": self.cfg.asr.language or "auto",
                    "beam_size": self.cfg.asr.beam_size,
                },
            }

        @app.post("/api/start")
        async def start(kinds: str = "mic,loopback",
                        mic_device: int | None = None,
                        loopback_device: int | None = None):
            if not self.models_ready:
                return JSONResponse({"error": "models not ready yet",
                                     "detail": self.models_error}, status_code=409)
            if self.pipeline.running:
                return {"ok": True, "already": True}
            kind_list = [k.strip() for k in kinds.split(",") if k.strip()]
            overrides = {k: v for k, v in
                         {"mic": mic_device, "loopback": loopback_device}.items()
                         if v is not None}
            result = await asyncio.to_thread(self.pipeline.start, kind_list, overrides)
            return {"ok": True, **result}

        @app.get("/api/devices")
        async def devices():
            from .audio_capture import list_devices
            try:
                return {"devices": await asyncio.to_thread(list_devices)}
            except Exception as exc:
                return JSONResponse({"error": str(exc)}, status_code=500)

        @app.post("/api/stop")
        async def stop():
            # stop() joins capture threads (up to ~2s each) - blocking the
            # event loop that long would freeze every connected client
            await asyncio.to_thread(self.pipeline.stop)
            return {"ok": True}

        @app.post("/api/speakers/reset")
        async def speakers_reset():
            n = await asyncio.to_thread(self.pipeline.reset_speakers)
            return {"ok": True, "next": n}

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
