"""FastAPI server: WebSocket live transcript + REST control + static frontend.

Concurrency bridge: pipeline events originate on the inference worker
thread. ``loop.call_soon_threadsafe`` hands them to the asyncio event loop,
which broadcasts to all connected WebSocket clients. JSON messages are small
(text + metadata), so the broadcast cost is negligible.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import re
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import (Body, Depends, FastAPI, HTTPException, Request, WebSocket,
                     WebSocketDisconnect)
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .config import Config
from .pipeline import Pipeline

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
# unexported transcript carried across /api/restart (one-shot, see Session)
BACKUP_PATH = Path(__file__).resolve().parent / "session_backup.json"
# speaker labels reach the DOM and the export file: generated labels are
# SPEAKER_NN / UNKNOWN / the mic label, so anything outside this is refused
LABEL_RE = re.compile(r"^[A-Za-z0-9_ -]{1,32}$")
MAX_AUDIO_FRAME_BYTES = 1 << 20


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
        # state-changing routes require this token in X-CSRF-Token. It is
        # only readable by the page this server serves, so another site open
        # in the same browser cannot restart, reconfigure or start capture.
        self.csrf_token = secrets.token_urlsafe(32)
        self._audio_sockets: dict[str, WebSocket] = {}
        restored = self.pipeline.session.restore_backup(BACKUP_PATH)
        if restored:
            print(f"[server] restored {restored} transcript segments "
                  f"from before the restart", flush=True)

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

    def _engine_restored(self, err: str) -> bool:
        """After a failed model/hardware switch: did the rollback leave a
        working engine? Sets the readiness flags accordingly."""
        restored = (self.pipeline.asr is not None
                    and self.pipeline.worker is not None)
        self.models_ready = restored
        if not restored:
            self.models_error = err
        return restored

    # ------------------------------------------------------------- access

    def _origin_ok(self, origin: str | None, scope) -> bool:
        """True when an Origin/Referer value names this server itself.
        The allowed hosts are fixed (not taken from the Host header), so a
        DNS-rebound hostname pointing at 127.0.0.1 is refused as well."""
        if not origin:
            return False
        try:
            u = urlsplit(origin)
            port = u.port or (443 if u.scheme in ("https", "wss") else 80)
        except ValueError:
            return False
        hosts = {"127.0.0.1", "localhost", "::1", *self.cfg.allowed_hosts}
        if self.cfg.host not in ("0.0.0.0", "::", ""):
            hosts.add(self.cfg.host)
        server = scope.get("server") or (self.cfg.host, self.cfg.port)
        return (u.hostname or "") in hosts and port == server[1]

    async def _require_trusted(self, request: Request) -> None:
        """Dependency for routes that change backend state or expose local
        details: same-origin caller holding the CSRF token."""
        origin = request.headers.get("origin") or request.headers.get("referer")
        if origin and not self._origin_ok(origin, request.scope):
            raise HTTPException(status_code=403, detail="cross-origin request refused")
        token = request.headers.get("x-csrf-token") or ""
        if not hmac.compare_digest(token.encode(), self.csrf_token.encode()):
            raise HTTPException(status_code=403, detail="missing or invalid CSRF token")

    def _ws_origin_ok(self, ws: WebSocket) -> bool:
        # browsers always send Origin on WebSocket handshakes; WebSockets are
        # not covered by the same-origin policy, so it is checked here
        origin = ws.headers.get("origin")
        return not origin or self._origin_ok(origin, ws.scope)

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
        guard = [Depends(self._require_trusted)]

        @app.websocket("/ws")
        async def ws_endpoint(ws: WebSocket):
            if not self._ws_origin_ok(ws):
                await ws.close(code=1008)
                return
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
        async def ws_audio_endpoint(ws: WebSocket, channel: str, token: str = ""):
            # audio lands in the live transcript, so the socket must come
            # from our own page, carry the token /api/start handed out for
            # this session, and name a channel that start registered as
            # browser-fed
            pipeline = self.pipeline
            expected = pipeline.audio_token
            if (not self._ws_origin_ok(ws)
                    or not expected
                    or not hmac.compare_digest(token.encode(), expected.encode())
                    or channel not in pipeline.external_channels):
                await ws.close(code=1008)
                return
            await ws.accept()
            import numpy as np
            self._audio_sockets[channel] = ws
            try:
                while True:
                    raw = await ws.receive_bytes()
                    if not raw or len(raw) % 4 or len(raw) > MAX_AUDIO_FRAME_BYTES:
                        continue
                    pcm = np.frombuffer(raw, dtype=np.float32).copy()
                    pipeline.feed_external(channel, pcm, time.time())
            except WebSocketDisconnect:
                pass
            finally:
                # the feeding page went away (reload, tab closed, share
                # ended): finalize what it sent and release the channel so
                # the pipeline does not sit 'running' with nothing feeding it.
                # Skipped when a newer socket or a newer session owns the
                # channel by now.
                if self._audio_sockets.get(channel) is ws:
                    del self._audio_sockets[channel]
                    if pipeline.audio_token == expected:
                        await asyncio.to_thread(pipeline.remove_external, channel)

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

        @app.post("/api/start", dependencies=guard)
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
                out = {"ok": True, "already": True}
                if self.pipeline.audio_token:
                    out["audio_token"] = self.pipeline.audio_token
                return out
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

        @app.get("/api/audio-sessions", dependencies=guard)
        async def audio_sessions():
            from .audio_capture import list_audio_sessions
            try:
                return await asyncio.to_thread(list_audio_sessions)
            except Exception as exc:
                return {"supported": False, "build": 0, "sessions": [], "error": str(exc)}

        @app.get("/api/hardware")
        async def get_hardware():
            return {"ok": True, "hardware": self.pipeline.hardware_status()}

        @app.post("/api/hardware", dependencies=guard)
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
                    err = f"{type(exc).__name__}: {exc}"
                    # the pipeline rolls back to the previous engine; when
                    # that worked, transcription is available again
                    restored = self._engine_restored(err)
                    hw = self.pipeline.hardware_status()
                    self._on_pipeline_event({
                        "type": "hardware_status",
                        "switching": False,
                        "error": err,
                        "hardware": hw,
                    })
                    self._on_pipeline_event({
                        "type": "model_status",
                        "message": "models ready" if restored else err,
                        "ready": restored,
                        "error": not restored,
                        "model_size": self.cfg.asr.model_size,
                        "compute_type": self.cfg.asr.compute_type,
                        "hardware": hw,
                    })

            asyncio.create_task(asyncio.to_thread(do_switch))
            return {"ok": True, "switching": True, "requested_gpu": bool(use_gpu)}

        @app.post("/api/model", dependencies=guard)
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
                    err = f"{type(exc).__name__}: {exc}"
                    restored = self._engine_restored(err)
                    self._on_pipeline_event({
                        "type": "model_status",
                        "message": err,
                        "ready": restored,
                        "error": True,
                        "restored": restored,
                        "model_size": self.cfg.asr.model_size,
                        "compute_type": self.cfg.asr.compute_type,
                        "hardware": self.pipeline.hardware_status(),
                    })

            asyncio.create_task(asyncio.to_thread(swap))
            return {"ok": True, "model_size": model_size, "compute_type": compute_type}

        @app.post("/api/stop", dependencies=guard)
        async def stop():
            # stop() joins capture threads (up to ~2s each) - blocking the
            # event loop that long would freeze every connected client
            await asyncio.to_thread(self.pipeline.stop)
            return {"ok": True}

        @app.post("/api/restart", dependencies=guard)
        async def restart():
            # write the backup BEFORE tearing anything down: if this write
            # fails the restart is aborted and nothing is lost. Without the
            # pre-write, a disk error after shutdown() meant the transcript
            # was gone from memory AND never reached disk.
            try:
                await asyncio.to_thread(self.pipeline.session.save_backup, BACKUP_PATH)
            except Exception as exc:
                err = f"transcript backup failed - restart aborted: {exc}"
                print(f"[server] {err}", flush=True)
                return JSONResponse(status_code=500, content={"ok": False, "error": err})
            self.restart_requested = True
            self.models_ready = False
            await self.broadcast({"type": "model_status", "message": "restarting backend…", "ready": False})
            # shutdown() finalizes open utterances and drains the worker, so
            # the rewrite below also carries the closing lines; if it fails,
            # the pre-shutdown backup still holds everything but the final
            # utterance instead of nothing at all
            await asyncio.to_thread(self.pipeline.shutdown)
            try:
                await asyncio.to_thread(self.pipeline.session.save_backup, BACKUP_PATH)
            except Exception as exc:
                print(f"[server] post-shutdown backup rewrite failed: {exc}", flush=True)
            if self._uvicorn_server is not None:
                self._uvicorn_server.should_exit = True
                return {"ok": True, "mode": "process"}
            # Fallback when launched directly without run_server.py supervisor
            self.restart_requested = False
            self.pipeline = Pipeline(self.cfg, on_event=self._on_pipeline_event)
            self.pipeline.session.restore_backup(BACKUP_PATH)
            asyncio.create_task(asyncio.to_thread(self._reload_models_sync))
            return {"ok": True, "mode": "in_process"}

        @app.post("/api/speakers/reset", dependencies=guard)
        async def speakers_reset():
            n = await asyncio.to_thread(self.pipeline.reset_speakers)
            return {"ok": True, "next": n}

        @app.post("/api/speakers/merge", dependencies=guard)
        async def speakers_merge(source: str, target: str):
            if not source or not target or source == target:
                return JSONResponse({"error": "invalid speaker labels"}, status_code=400)
            if source == "You" or target == "You":
                return JSONResponse({"error": "cannot merge mic channel 'You'"}, status_code=400)
            if not LABEL_RE.match(source) or not LABEL_RE.match(target):
                return JSONResponse({"error": "invalid speaker labels"}, status_code=400)
            # only labels this session actually produced: an arbitrary target
            # would be written into every merged transcript row
            known = (set(self.pipeline.clusterer.labels())
                     | self.pipeline.session.known_labels())
            if source not in known or target not in known:
                return JSONResponse({"error": "unknown speaker label"}, status_code=400)
            if target == "UNKNOWN":
                # the unattributed bucket has no voice cluster to merge into;
                # the source voice would return under its old label
                return JSONResponse(
                    {"error": "cannot merge into UNKNOWN - pick a named speaker"},
                    status_code=400)
            res = await asyncio.to_thread(self.pipeline.merge_speakers, source, target)
            return {"ok": True, **res}

        @app.post("/api/speakers/delete", dependencies=guard)
        async def speakers_delete(label: str):
            if not label or not LABEL_RE.match(label):
                return JSONResponse({"error": "invalid speaker label"}, status_code=400)
            if label == "You":
                return JSONResponse({"error": "cannot delete the mic channel 'You'"},
                                    status_code=400)
            # only labels this session actually produced - deleting a label
            # that does not exist would silently do nothing
            known = (set(self.pipeline.clusterer.labels())
                     | self.pipeline.session.known_labels())
            if label not in known:
                return JSONResponse({"error": "unknown speaker label"}, status_code=400)
            res = await asyncio.to_thread(self.pipeline.delete_speaker, label)
            return {"ok": True, **res}

        @app.post("/api/rename", dependencies=guard)
        async def rename(label: str, name: str):
            if not LABEL_RE.match(label) or len(name) > 64:
                return JSONResponse({"error": "invalid label or name"}, status_code=400)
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
            # the CSRF token travels in the page itself: same-origin script
            # reads it, other origins cannot read this response
            html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
            meta = f'  <meta name="csrf-token" content="{self.csrf_token}">\n</head>'
            return HTMLResponse(html.replace("</head>", meta, 1),
                                headers={"Cache-Control": "no-store"})


def create_app(cfg: Config | None = None) -> FastAPI:
    return TranscriptServer(cfg or Config()).app
