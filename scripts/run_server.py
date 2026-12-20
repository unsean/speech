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


def _lan_ipv4_hosts() -> list[str]:
    """This machine's LAN IPv4 addresses."""
    import socket
    hosts = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            hosts.add(info[4][0])
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.0.2.1", 80))  # no traffic is actually sent
        hosts.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    return sorted(h for h in hosts if not h.startswith("127."))


def _acquire_single_instance_lock():
    """Hold an OS-level file lock for the process lifetime. A second server
    instance cannot acquire it and refuses to start: two concurrent servers
    both write user_prefs.json (silently reverting each other's model/GPU
    choices) and fight over the port. The OS releases the lock when the
    process dies, so a crashed server never leaves a stale lock behind."""
    import os
    lock_path = Path(__file__).resolve().parent.parent / "backend" / ".server.lock"
    try:
        fh = open(lock_path, "a+b")
    except OSError:
        return None
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def _run_child(args) -> int:
    import uvicorn

    # the Windows console is cp1252: printing transcripts containing
    # non-Latin characters raises UnicodeEncodeError *inside the pipeline
    # event path* and kills the segment being processed
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    _instance_lock = _acquire_single_instance_lock()
    if _instance_lock is None:
        print("ERROR: another server instance is already running. Close it "
              "first (or use the restart button / /api/restart) - refusing "
              "to start a second one.", flush=True)
        return 1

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
    extra_hosts = list(args.allowed_host or [])
    lan_hosts = _lan_ipv4_hosts() if args.host in ("0.0.0.0", "::") else []
    if lan_hosts:
        # binding wildcard is a deliberate choice to serve the LAN: the UI
        # must actually work when opened at the machine's LAN address, so
        # its own interface IPs join the origin allowlist (rebound foreign
        # hostnames still fail the check)
        extra_hosts.extend(h for h in lan_hosts if h not in extra_hosts)
    cfg.allowed_hosts = extra_hosts

    server = TranscriptServer(cfg)
    uv_cfg = uvicorn.Config(server.app, host=args.host, port=args.port, log_level="warning")
    uv_server = uvicorn.Server(uv_cfg)
    server._uvicorn_server = uv_server
    print(f"open http://{args.host}:{args.port} in your browser", flush=True)
    if lan_hosts:
        print(f"LAN access: http://{lan_hosts[0]}:{args.port}", flush=True)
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
    ap.add_argument("--allowed-host", action="append", default=[],
                    help="extra hostname/IP allowed to drive the backend "
                         "(repeatable); use when serving the UI to other machines")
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
