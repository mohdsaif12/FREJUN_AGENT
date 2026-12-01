"""Demo console: type a candidate name, talk to the agent in the browser, see the
record it collected.

    uv run python -m demo_ui.server        # then open http://127.0.0.1:8787

What it does:
  * mints a LiveKit token whose embedded room config carries the per-call brief
    (candidate name, role, whether compensation may be asked), so no phone number
    or SIP trunk is needed - the browser is the caller;
  * starts the agent worker as a child process, unless --no-agent;
  * receives the agent's record over HTTP (voice_agent/reporting.py) and serves it
    back to the page, so the captured fields appear as the call happens.

Deliberately stdlib-only (no FastAPI) so the demo adds no dependencies, and
deliberately in-memory: records are lost on restart, which is correct for a demo
and must not be mistaken for the platform's persistence layer.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

HERE = Path(__file__).resolve().parent
INDEX = HERE / "index.html"

# call_id -> snapshot dict, newest state only.
_calls: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()

_CALL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


# ---------------------------------------------------------------------------
# LiveKit
# ---------------------------------------------------------------------------


def _livekit_env() -> tuple[str, str, str]:
    url = os.getenv("LIVEKIT_URL", "").strip()
    key = os.getenv("LIVEKIT_API_KEY", "").strip()
    secret = os.getenv("LIVEKIT_API_SECRET", "").strip()
    if not (url and key and secret):
        raise RuntimeError(
            "LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set in .env "
            "- the browser caller joins a LiveKit room."
        )
    return url, key, secret


def mint_call(brief_meta: dict[str, Any]) -> dict[str, Any]:
    """Create a room identity + token for one screening call.

    The brief travels in the token's room configuration rather than in a separate
    room-create call: the room is created on connect with that metadata already
    attached, which is what the agent reads. When AGENT_NAME is set the same
    payload is also attached as explicit dispatch metadata, so the call works
    whether the worker is auto-dispatched or named.
    """
    from livekit.api import AccessToken, VideoGrants
    from livekit.protocol.agent_dispatch import RoomAgentDispatch
    from livekit.protocol.room import RoomConfiguration

    url, key, secret = _livekit_env()
    call_id = f"screen-{int(time.time())}-{secrets.token_hex(3)}"
    payload = json.dumps(brief_meta)

    agents = []
    agent_name = os.getenv("AGENT_NAME", "").strip()
    if agent_name:
        agents.append(RoomAgentDispatch(agent_name=agent_name, metadata=payload))

    grants = VideoGrants(
        room_join=True,
        room=call_id,
        can_publish=True,
        can_subscribe=True,
        can_publish_data=True,
    )
    token = (
        AccessToken(key, secret)
        .with_identity("recruiter-console")
        .with_name("Recruiter console")
        .with_grants(grants)
        .with_room_config(
            RoomConfiguration(
                name=call_id,
                metadata=payload,
                # Tear the room down promptly once the browser leaves: the
                # agent's final record is published on session shutdown, and a
                # long timeout here means the demo waits to see it.
                empty_timeout=10,
                departure_timeout=2,
                agents=agents,
            )
        )
        .with_ttl(timedelta(hours=1))
        .to_jwt()
    )
    return {"call_id": call_id, "url": url, "token": token}


# ---------------------------------------------------------------------------
# Agent worker child process
# ---------------------------------------------------------------------------


class Worker:
    """The agent worker, run as a child process so the demo is one command."""

    def __init__(self, results_url: str, enabled: bool) -> None:
        self.enabled = enabled
        # Always a plain-HTTP loopback address: the agent posts its record here,
        # and an agent that had to trust a self-signed certificate to do so would
        # be a worse trade than keeping that one hop on localhost.
        self.results_url = results_url
        self.proc: subprocess.Popen[bytes] | None = None
        self.log_path = ROOT / "demo-ui-agent.log"
        self._log = None

    def start(self) -> None:
        if not self.enabled:
            return
        env = dict(os.environ)
        env["DEMO_RESULTS_URL"] = self.results_url
        # Unbuffered, or the log file stays empty until the process exits and the
        # status panel has nothing to show.
        env["PYTHONUNBUFFERED"] = "1"
        self._log = open(self.log_path, "wb")
        creationflags = 0
        if os.name == "nt":
            # Own process group: the dev watcher spawns children, and this is what
            # lets the whole tree be killed on shutdown.
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "voice_agent.agent", "dev"],
            cwd=str(ROOT),
            env=env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        print(f"agent worker started (pid {self.proc.pid}), logging to {self.log_path}")

    def status(self) -> dict[str, Any]:
        if not self.enabled:
            return {"managed": False, "running": None}
        running = self.proc is not None and self.proc.poll() is None
        tail = ""
        if not running and self.log_path.exists():
            tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        return {
            "managed": True,
            "running": running,
            "pid": self.proc.pid if self.proc else None,
            "log": str(self.log_path),
            "tail": tail,
        }

    def stop(self) -> None:
        if not self.proc or self.proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                )
            else:
                self.proc.terminate()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
        finally:
            if self._log:
                self._log.close()


WORKER: Worker | None = None


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

EMPTY_RECORD: dict[str, Any] = {
    "candidate_name": None,
    "total_experience_years": None,
    "relevant_experience_years": None,
    "current_role": None,
    "current_employer": None,
    "key_skills": [],
    "current_location": None,
    "notice_period": None,
    "earliest_start_date": None,
    "willing_to_relocate": None,
    "current_compensation": None,
    "expected_compensation": None,
    "interested": None,
    "qualification_status": None,
    "qualification_reasons": [],
    "open_questions": [],
}


class Handler(BaseHTTPRequestHandler):
    server_version = "TaskShiftDemoUI/1.0"
    protocol_version = "HTTP/1.1"

    # --- plumbing ---------------------------------------------------------

    def log_message(self, fmt: str, *args: Any) -> None:
        # The page polls every second; logging that drowns out everything useful.
        path = self.path or ""
        if path.startswith("/api/calls/") or path == "/api/status":
            return
        super().log_message(fmt, *args)

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 1_000_000:
            return {}
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    # --- routes -----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/status":
            self._json(200, {"worker": (WORKER.status() if WORKER else {"managed": False})})
            return
        if path.startswith("/api/calls/"):
            call_id = path[len("/api/calls/") :].strip("/")
            if not _CALL_ID_RE.match(call_id):
                self._json(400, {"error": "bad call id"})
                return
            with _lock:
                record = _calls.get(call_id)
            if record is None:
                self._json(
                    200,
                    {"call_id": call_id, "status": "waiting", "candidate": dict(EMPTY_RECORD)},
                )
                return
            self._json(200, record)
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]

        if path == "/api/calls":
            self._start_call()
            return

        if path.startswith("/api/calls/") and path.endswith("/snapshot"):
            call_id = path[len("/api/calls/") : -len("/snapshot")].strip("/")
            self._save_snapshot(call_id)
            return

        self._json(404, {"error": "not found"})

    def _start_call(self) -> None:
        body = self._read_json()
        name = str(body.get("candidate_name") or "").strip()[:80]
        if not name:
            self._json(400, {"error": "A candidate name is required."})
            return

        brief: dict[str, Any] = {}
        for field_name in ("job_role", "company_name", "job_location"):
            value = str(body.get(field_name) or "").strip()[:120]
            if value:
                brief[field_name] = value
        # Salary questions are off by default in the brief (some jurisdictions
        # ban them), so the demo turns them on explicitly rather than by accident.
        brief["ask_compensation"] = bool(body.get("ask_compensation", True))

        meta = {"candidate_name": name, "brief": brief}
        try:
            call = mint_call(meta)
        except Exception as exc:
            self._json(500, {"error": str(exc)})
            return

        with _lock:
            _calls[call["call_id"]] = {
                "call_id": call["call_id"],
                "status": "dialling",
                "requested": meta,
                "candidate": dict(EMPTY_RECORD, candidate_name=name),
                "transcript": [],
                "final": False,
            }
        self._json(200, call)

    def _save_snapshot(self, call_id: str) -> None:
        if not _CALL_ID_RE.match(call_id):
            self._json(400, {"error": "bad call id"})
            return
        payload = self._read_json()
        with _lock:
            record = dict(_calls.get(call_id, {}))
            record.update(payload)
            record["call_id"] = call_id
            record["status"] = "ended" if payload.get("final") else "in_progress"
            record["updated_at"] = time.time()
            _calls[call_id] = record
        self._json(200, {"ok": True})


def lan_ip() -> str:
    """This machine's address on the local network.

    Found by asking the routing table which interface would reach the internet,
    which is the one a phone on the same Wi-Fi can also reach. No packet is sent.
    """
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def ensure_cert(cert_dir: Path, host_ip: str) -> tuple[Path, Path]:
    """A self-signed certificate for the LAN address, generated with openssl.

    A phone will not grant microphone access over plain http: getUserMedia needs
    a secure context, and only localhost is exempt. So serving the page to a
    phone means TLS, and on a LAN that means a self-signed certificate the
    browser warns about once.

    The IP goes in subjectAltName because browsers ignore the legacy common name.
    """
    import shutil

    cert_dir.mkdir(parents=True, exist_ok=True)
    cert = cert_dir / f"demo-{host_ip}.crt"
    key = cert_dir / f"demo-{host_ip}.key"
    if cert.exists() and key.exists():
        return cert, key

    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError(
            "openssl was not found on PATH, so no HTTPS certificate can be made.\n"
            "Either install openssl (Git for Windows ships one), or run without "
            "--https and open the console on this machine instead."
        )
    subprocess.run(
        [
            openssl, "req", "-x509", "-newkey", "rsa:2048", "-sha256",
            "-days", "365", "-nodes",
            "-keyout", str(key), "-out", str(cert),
            "-subj", f"/CN={host_ip}",
            "-addext", f"subjectAltName=IP:{host_ip},IP:127.0.0.1,DNS:localhost",
        ],
        check=True,
        capture_output=True,
    )
    print(f"generated a self-signed certificate at {cert}")
    return cert, key


def main() -> None:
    global WORKER
    parser = argparse.ArgumentParser(description="TaskShift screening demo console")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="interface to bind; 0.0.0.0 to reach it from a phone on the same Wi-Fi",
    )
    parser.add_argument(
        "--https",
        action="store_true",
        help="serve over TLS with a self-signed certificate. Required for any "
        "device other than this one: browsers refuse microphone access over "
        "plain http except on localhost.",
    )
    parser.add_argument(
        "--no-agent",
        action="store_true",
        help="do not start the agent worker; run it yourself with "
        "DEMO_RESULTS_URL=http://127.0.0.1:<reporting port> set",
    )
    args = parser.parse_args()

    try:
        _livekit_env()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2)

    ip = lan_ip()
    scheme = "https" if args.https else "http"

    # The page is served over TLS, but the agent reports over plain HTTP on
    # loopback. Under --https that is a second listener on the next port up,
    # sharing this process's record store.
    reporting_port = args.port + 1 if args.https else args.port
    reporting_url = f"http://127.0.0.1:{reporting_port}"

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    if args.https:
        import ssl

        cert, key = ensure_cert(HERE / ".certs", ip)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=str(cert), keyfile=str(key))
        httpd.socket = context.wrap_socket(httpd.socket, server_side=True)

        reporter = ThreadingHTTPServer(("127.0.0.1", reporting_port), Handler)
        reporter.daemon_threads = True
        threading.Thread(target=reporter.serve_forever, daemon=True).start()

    WORKER = Worker(reporting_url, enabled=not args.no_agent)
    WORKER.start()

    print(f"demo console on {scheme}://127.0.0.1:{args.port}")
    if args.host not in ("127.0.0.1", "localhost"):
        print(f"               on {scheme}://{ip}:{args.port}   <- open this on your phone")
        if args.https:
            print(
                "\nYour phone will warn that the certificate is not trusted - it is\n"
                "self-signed, which is expected on a LAN. Tap Advanced, then proceed.\n"
                "Then allow the microphone when asked."
            )
        else:
            print(
                "\nWARNING: without --https the phone's browser will refuse microphone\n"
                "access, so the call cannot start. Restart with --https."
            )
    print("\n(ctrl-c to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping...")
    finally:
        httpd.server_close()
        WORKER.stop()


if __name__ == "__main__":
    main()
