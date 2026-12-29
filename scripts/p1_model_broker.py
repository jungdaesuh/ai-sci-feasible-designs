#!/usr/bin/env python
"""Host-only fixed-model broker for the offline P1 harness.

Only mount the socket directory into the isolated case, at /broker. Keep this
process, its credentials and its durable transcript directory outside the case.
The protocol accepts text conversations, never provider URLs, tools or sessions.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import socketserver
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from uuid import uuid4

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from harness.auth import (  # noqa: E402 - direct script execution
    _AUTH_FILE,
    AuthRefreshError,
    CodexCredentials,
    load_codex_credentials,
)
from harness.decision_client import (  # noqa: E402
    P1_BROKER_MODEL,
    P1_BROKER_REASONING_EFFORT,
    CodexAuthError,
    OpenAICodexClient,
)

_MAX_REQUEST_BYTES = 8 * 1024 * 1024
_MAX_REQUESTS = 4096
_MAX_TRANSCRIPT_BYTES = 1024**3
_TERMINAL_OVERHEAD = 4096
_IDENTITY = {"model": P1_BROKER_MODEL, "reasoning_effort": P1_BROKER_REASONING_EFFORT}


def _provider() -> OpenAICodexClient:
    # Endpoint and authentication use the standard host client; no caller knobs.
    return OpenAICodexClient(
        model=P1_BROKER_MODEL,
        reasoning_effort=P1_BROKER_REASONING_EFFORT,
        _credential_loader=_load_host_credentials,
    )


def _load_host_credentials(path: Path) -> CodexCredentials:
    """Classify credential-file failures only at the host loading boundary."""
    try:
        return load_codex_credentials(path)
    except (OSError, ValueError, TypeError):
        raise CodexAuthError("host credential file unavailable or malformed") from None


def _check_auth() -> None:
    _load_host_credentials(_AUTH_FILE)


def _validate_invoke(payload: object) -> dict:
    if not isinstance(payload, dict) or set(payload) != {
        "messages",
        "instructions",
        "log_label",
    }:
        raise ValueError("expected messages, instructions and log_label only")
    messages = payload["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    for message in messages:
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] not in ("system", "user", "assistant")
            or not isinstance(message["content"], str)
        ):
            raise ValueError("messages must contain only text and allowed roles")
    if not isinstance(payload["instructions"], str):
        raise TypeError("instructions must be text")
    label = payload["log_label"]
    if not isinstance(label, str) or len(label) > 256:
        raise ValueError("log_label must be text of at most 256 characters")
    return payload


def _write_transcript(path: Path, encoded: bytes) -> None:
    """Publish complete private records so live monitors never read partial JSON."""
    pending = path.with_suffix(".pending")
    descriptor = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


class BrokerServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """Serve fresh fixed-model calls, bounded by one host-wide concurrency limit.

    Each accepted call writes a private JSON transcript before provider access,
    then records its outcome and reported usage. Socket filesystem permissions
    control access. Factories are an in-process test seam, never wire options.
    """

    daemon_threads = False
    request_queue_size = 64

    def __init__(
        self,
        socket_path: Path,
        run_dir: Path,
        *,
        max_concurrent: int = 4,
        max_requests: int = _MAX_REQUESTS,
        max_transcript_bytes: int = _MAX_TRANSCRIPT_BYTES,
        provider_factory: Callable[[], OpenAICodexClient] = _provider,
        auth_check: Callable[[], None] = _check_auth,
    ) -> None:
        for name, value in (
            ("max_concurrent", max_concurrent),
            ("max_requests", max_requests),
            ("max_transcript_bytes", max_transcript_bytes),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if os.environ.get("P1_BROKER_SOCKET"):
            raise ValueError("host broker must not inherit P1_BROKER_SOCKET")
        if run_dir.resolve().is_relative_to(socket_path.parent.resolve()):
            raise ValueError("transcripts must be outside the mounted socket directory")
        self.run_dir = run_dir
        self.provider_factory = provider_factory
        self.auth_check = auth_check
        self.slots = threading.BoundedSemaphore(max_concurrent)
        self.run_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        socket_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        self._budget_lock = threading.Lock()
        self._requests_left = max_requests
        self._bytes_left = max_transcript_bytes
        # One broker owns the run directory. Include interrupted writes on restart.
        self._run_fd = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(self._run_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for entry in run_dir.iterdir():
                if entry.suffix in (".json", ".pending"):
                    self._requests_left -= 1
                    self._bytes_left -= entry.stat().st_size
            super().__init__(str(socket_path), _Handler)
            self._socket_path = socket_path
            self._socket_inode = socket_path.stat().st_ino
            os.chmod(socket_path, 0o600)
        except BaseException:
            if hasattr(self, "socket"):
                self.server_close()
            else:
                os.close(self._run_fd)
            raise

    def process_request(self, request: socket.socket, client_address: str) -> None:
        """Backpressure the accept loop before spawning a handler or reading headers."""
        request.settimeout(30)
        self.slots.acquire()
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(
        self, request: socket.socket, client_address: str
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def start_record(self, path: Path, record: dict) -> int | None:
        """Reserve both the running record and its atomic terminal replacement."""
        encoded = json.dumps(record).encode()
        reserved = 2 * len(encoded) + _TERMINAL_OVERHEAD
        with self._budget_lock:
            if self._requests_left < 1 or self._bytes_left < reserved:
                return None
            self._requests_left -= 1
            self._bytes_left -= reserved
        _write_transcript(path, encoded)
        return len(encoded)

    def finish_record(self, path: Path, record: dict, running_size: int) -> None:
        """Keep enough space to settle a call even if its answer exceeds the cap."""
        encoded = json.dumps(record).encode()
        with self._budget_lock:
            available = self._bytes_left + running_size + _TERMINAL_OVERHEAD
            if len(encoded) > available:
                record.pop("content", None)
                record.update(status="failed", error_type="TranscriptLimitExceeded")
                encoded = json.dumps(record).encode()
            if len(encoded) > available:
                raise ValueError("terminal record exceeds reservation")
            _write_transcript(path, encoded)
            self._bytes_left = available + running_size - len(encoded)

    def server_close(self) -> None:
        # ThreadingMixIn joins accepted calls before we release the run lock.
        super().server_close()
        if self._run_fd is not None:
            os.close(self._run_fd)
            self._run_fd = None
        if hasattr(self, "_socket_inode"):
            try:
                if self._socket_path.stat().st_ino == self._socket_inode:
                    self._socket_path.unlink()
            except FileNotFoundError:
                pass


class _Handler(BaseHTTPRequestHandler):
    server: BrokerServer

    def log_message(self, format: str, *args: object) -> None:
        # HTTP diagnostics must not expose message text or host error strings.
        return

    def _reply(self, status: int, payload: dict) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_POST(self) -> None:
        if self.path not in ("/invoke", "/preflight"):
            self._reply(404, {"error": "unknown operation"})
            return
        try:
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
                raise ValueError("one content length is required")
            length = int(lengths[0])
            if not 0 < length <= _MAX_REQUEST_BYTES:
                raise ValueError("request size out of bounds")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("incomplete body")
            payload = json.loads(raw)
            if self.path == "/preflight":
                if payload != {}:
                    raise ValueError("preflight accepts no options")
            else:
                payload = _validate_invoke(payload)
        except (ValueError, TypeError, OSError):
            self._reply(400, {"error": "invalid broker request"})
            return
        if self.path == "/preflight":
            try:
                self.server.auth_check()
            except (OSError, ValueError, CodexAuthError):
                self._reply(401, {"error": "host authentication unavailable"})
                return
            self._reply(200, _IDENTITY)
            return
        self._invoke(payload)

    def _invoke(self, payload: dict) -> None:
        request_id = uuid4().hex
        transcript_path = self.server.run_dir / f"{request_id}.json"
        record = {
            "request_id": request_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            **_IDENTITY,
            "request": payload,
            "status": "running",
            "usage": {"total_tokens": None},
            "cost_usd": None,
            "cost_status": "subscription_endpoint_does_not_report_cost",
        }
        running_size = self.server.start_record(transcript_path, record)
        if running_size is None:
            self._reply(429, {"error": "broker run limit reached"})
            return
        started = time.monotonic()
        failure_status = 502
        failure_payload = {"error": "model invocation failed", "request_id": request_id}
        try:
            client = self.server.provider_factory()
            try:
                content = client.invoke(
                    payload["messages"],
                    instructions=payload["instructions"],
                    log_label=payload["log_label"],
                )
                usage = {"total_tokens": client.last_total_tokens}
            finally:
                client.close()
            record.update(status="completed", content=content, usage=usage)
        except Exception as exc:  # noqa: BLE001 - sanitize every provider failure
            # Preserve type for host diagnosis, never host exception messages:
            # provider errors can contain request headers, paths or credentials.
            record.update(status="failed", error_type=type(exc).__name__)
            # Preserve terminal authentication categories without provider text.
            # Other failures retain the transient invocation-failure contract.
            if isinstance(exc, (CodexAuthError, AuthRefreshError)):
                failure_status = 401
                failure_payload = {
                    "error": "host authentication failed",
                    "error_type": (
                        "oauth_refresh_failed"
                        if isinstance(exc, AuthRefreshError)
                        else "codex_auth_failed"
                    ),
                    "request_id": request_id,
                }
        record["elapsed_seconds"] = time.monotonic() - started
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        self.server.finish_record(transcript_path, record, running_size)
        if record["status"] == "failed":
            self._reply(failure_status, failure_payload)
        else:
            self._reply(
                200,
                {
                    **_IDENTITY,
                    "request_id": request_id,
                    "content": record["content"],
                    "usage": record["usage"],
                    "cost_usd": None,
                },
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--max-requests", type=int, default=_MAX_REQUESTS)
    parser.add_argument(
        "--max-transcript-bytes", type=int, default=_MAX_TRANSCRIPT_BYTES
    )
    args = parser.parse_args()
    if args.run_dir.resolve().is_relative_to(_REPO_ROOT):
        parser.error("transcripts must be stored outside the source checkout")
    _check_auth()
    with BrokerServer(
        args.socket,
        args.run_dir,
        max_concurrent=args.max_concurrent,
        max_requests=args.max_requests,
        max_transcript_bytes=args.max_transcript_bytes,
    ) as server:

        def stop(signum: int, frame: object) -> None:
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        print(
            json.dumps({"status": "ready", "socket": str(args.socket), **_IDENTITY}),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
