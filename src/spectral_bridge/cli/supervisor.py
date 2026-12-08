"""Run every agent of a manifest in one process, and answer on a control socket.

One ``RelayClient`` per agent, in one asyncio loop; built-in adapters are
spawned and restarted when they exit. An agent that stops on its own (its key
refused, say) stops alone: the others keep running.

The control socket is a Unix socket, readable only by its owner, speaking
newline-delimited JSON: one request line, then one or more answer lines.

- ``{"cmd": "snapshot"}`` → one line: the fleet and every agent;
- ``{"cmd": "logs", "agents": [...], "lines": 100, "follow": false}`` →
  one line per log entry, then, when following, each new one;
- ``{"cmd": "down"}`` → ``{"ok": true}``, then a graceful shutdown.

Nothing listens on the network: file permissions are the authentication.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import socket
import statistics
import sys
import tempfile
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

from spectral_bridge.cli.adapters import AdapterError, SpawnedAdapter, watch_adapter
from spectral_bridge.cli.manifest import AgentSpec, Manifest
from spectral_bridge.client import RelayClient
from spectral_bridge.events import (
    CloseReason,
    Event,
    RequestFinished,
    RequestRecord,
    State,
    StateChanged,
)

logger = logging.getLogger("spectral_bridge.supervisor")

# request records kept per agent, and log entries kept for the whole fleet
RECORDS_PER_AGENT = 2000
LOG_ENTRIES = 5000
# the window ps reports rates and latencies over
WINDOW_SECONDS = 300.0

#: agent states beyond the client's own: before the client exists, and after
#: it stopped without being asked to
STARTING = "starting"
STOPPED = "stopped"


def socket_dir() -> Path:
    """Where control sockets live: private to this user."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        return Path(runtime) / "spectral-bridge"
    uid = os.getuid() if hasattr(os, "getuid") else os.getlogin()
    return Path(tempfile.gettempdir()) / f"spectral-bridge-{uid}"


def socket_path(name: str) -> Path:
    return socket_dir() / f"{name}.sock"


class AgentRuntime:
    """One agent: its spec, client, adapter, and what it has done so far."""

    def __init__(self, spec: AgentSpec) -> None:
        self.spec = spec
        self.adapter = (
            SpawnedAdapter(
                spec.adapter,
                spec.target or "",
                spec.port,
                request_timeout=spec.request_timeout,
                name=spec.name,
            )
            if spec.adapter is not None
            else None
        )
        self.client: RelayClient | None = None
        self.state = STARTING
        self.close_reason: str | None = None
        self.detail: str | None = None
        self.connected_since: float | None = None
        self.adapter_restarts = 0
        self.requests_total = 0
        self.errors_total = 0
        self.records: deque[RequestRecord] = deque(maxlen=RECORDS_PER_AGENT)
        self.last_error: RequestRecord | None = None
        self.log = logging.getLogger("spectral_bridge.client").getChild(spec.name)

    @property
    def adapter_url(self) -> str:
        if self.adapter is not None:
            return self.adapter.url
        return self.spec.adapter_url or ""

    def on_event(self, event: Event) -> None:
        if isinstance(event, StateChanged):
            self.detail = event.detail
            if event.state == State.CONNECTED:
                self.connected_since = time.time()
            elif event.state != State.DRAINING:
                self.connected_since = None
            if event.state == State.CLOSED:
                reason = event.close_reason
                self.close_reason = reason.value if reason is not None else None
                asked = reason in (CloseReason.SHUTDOWN, CloseReason.CANCELLED)
                self.state = State.CLOSED.value if asked else STOPPED
            else:
                self.state = event.state.value
        elif isinstance(event, RequestFinished):
            record = event.record
            self.records.append(record)
            self.requests_total += 1
            if not record.ok:
                self.errors_total += 1
                self.last_error = record

    def stop_alone(self, reason: str, detail: str) -> None:
        """Mark the agent stopped for a reason of the supervisor's own."""
        self.state, self.close_reason, self.detail = STOPPED, reason, detail

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        recent = [r for r in self.records if r.finished_at and now - r.finished_at <= WINDOW_SECONDS]
        last_minute = [r for r in recent if now - r.started_at <= 60]
        durations = sorted(
            (r.finished_at - r.started_at) * 1000 for r in recent if r.finished_at
        )
        errors = [r for r in recent if not r.ok]
        tokens = sum((r.input_tokens or 0) + (r.output_tokens or 0) for r in last_minute)
        last = self.last_error
        return {
            "name": self.spec.name,
            "state": self.state,
            "close_reason": self.close_reason,
            "detail": self.detail,
            "adapter": {
                "kind": self.spec.adapter or "external",
                "url": self.adapter_url,
                "target": self.spec.target,
                "restarts": self.adapter_restarts,
            },
            "key_env": self.spec.key_env,
            "request_timeout": self.spec.request_timeout,
            "uptime_s": round(now - self.connected_since, 1)
            if self.connected_since
            else None,
            "in_flight": len(self.client.in_flight) if self.client else 0,
            "requests_total": self.requests_total,
            "errors_total": self.errors_total,
            "window_s": WINDOW_SECONDS,
            "requests_window": len(recent),
            "errors_window": len(errors),
            "req_per_min": len(last_minute),
            "tok_per_min": tokens,
            "p50_ms": round(_quantile(durations, 0.5), 1) if durations else None,
            "p95_ms": round(_quantile(durations, 0.95), 1) if durations else None,
            "last_error": None
            if last is None
            else {
                "request_id": last.request_id,
                "at": last.finished_at,
                "status": last.status,
                "origin": last.error_origin.value if last.error_origin else None,
                "message": last.message,
            },
        }


def _quantile(sorted_values: list[float], q: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    # inclusive: the median of [1, 2] is 1.5, the p95 never exceeds the max
    return statistics.quantiles(sorted_values, n=100, method="inclusive")[
        round(q * 100) - 1
    ]


class _FleetLogHandler(logging.Handler):
    """Keeps the fleet's log lines for ``logs``, and hands them to followers.

    Adapter output is re-logged from reader threads, so entries reach the
    loop through ``call_soon_threadsafe``.
    """

    def __init__(self, supervisor: Supervisor) -> None:
        super().__init__(level=logging.INFO)
        self.supervisor = supervisor

    def emit(self, record: logging.LogRecord) -> None:
        try:
            entry = log_entry(record)
        except Exception:  # pragma: no cover - never let logging raise
            self.handleError(record)
            return
        self.supervisor.logs.append(entry)
        loop = self.supervisor.loop
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self.supervisor.publish_log, entry)


def log_entry(record: logging.LogRecord) -> dict[str, Any]:
    """A log record as a ``logs`` entry: which agent, which side, what."""
    parts = record.name.split(".")
    agent, source = None, "supervisor"
    if parts[:2] == ["spectral_bridge", "client"]:
        source = "bridge"
        agent = parts[2] if len(parts) > 2 else None
    elif parts[:2] == ["spectral_bridge", "adapter"]:
        source = "adapter"
        agent = parts[2] if len(parts) > 2 else None
    return {
        "ts": record.created,
        "agent": agent,
        "source": source,
        "level": record.levelname,
        "message": record.getMessage(),
    }


class Supervisor:
    def __init__(self, manifest: Manifest, *, socket_file: Path | None = None) -> None:
        self.manifest = manifest
        self.agents = {spec.name: AgentRuntime(spec) for spec in manifest.agents}
        self.socket_file = socket_file or socket_path(manifest.name)
        self.logs: deque[dict[str, Any]] = deque(maxlen=LOG_ENTRIES)
        self.loop: asyncio.AbstractEventLoop | None = None
        self.started_at = time.time()
        self._followers: set[asyncio.Queue] = set()
        self._stopping = False
        self._server: asyncio.AbstractServer | None = None

    # ── running ──────────────────────────────────────────────────────────────

    async def run(self) -> None:
        """Run every agent until all have stopped, or a shutdown has drained them."""
        self.loop = asyncio.get_running_loop()
        handler = _FleetLogHandler(self)
        root = logging.getLogger("spectral_bridge")
        root.addHandler(handler)
        # `logs` shows INFO lines (connected, restarted...) whatever the
        # embedding application set
        old_level = root.level
        if root.getEffectiveLevel() > logging.INFO:
            root.setLevel(logging.INFO)
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                self.loop.add_signal_handler(sig, self.shutdown)
        try:
            await self._serve_control()
            logger.info(
                "supervising %d agents, control socket %s",
                len(self.agents),
                self.socket_file,
            )
            await asyncio.gather(*(self._run_agent(a) for a in self.agents.values()))
        finally:
            for sig in (signal.SIGTERM, signal.SIGINT):
                with contextlib.suppress(NotImplementedError, RuntimeError):
                    self.loop.remove_signal_handler(sig)
            await self._close_control()
            for queue in list(self._followers):
                queue.put_nowait(None)
            root.removeHandler(handler)
            root.setLevel(old_level)

    def shutdown(self) -> None:
        """Drain every agent, then stop. Called again, stops at once."""
        if not self._stopping:
            logger.info("shutting down %d agents", len(self.agents))
        self._stopping = True
        for agent in self.agents.values():
            if agent.client is not None and agent.client.state != State.CLOSED:
                agent.client.shutdown()

    @property
    def stopped_on_their_own(self) -> list[AgentRuntime]:
        return [a for a in self.agents.values() if a.state == STOPPED]

    async def _run_agent(self, agent: AgentRuntime) -> None:
        spec = agent.spec
        if agent.adapter is not None:
            try:
                await asyncio.to_thread(agent.adapter.start)
                await asyncio.to_thread(agent.adapter.wait_ready)
            except AdapterError as exc:
                agent.log.error("adapter did not start: %s", exc)
                agent.stop_alone("adapter", str(exc))
                await asyncio.to_thread(agent.adapter.stop)
                return
            agent.log.info("adapter ready on %s", agent.adapter.url)
        if self._stopping:
            agent.state = State.CLOSED.value
            if agent.adapter is not None:
                await asyncio.to_thread(agent.adapter.stop)
            return
        try:
            client = RelayClient(
                self.manifest.relay_url,
                spec.api_key,
                agent.adapter_url,
                request_timeout=spec.request_timeout,
                shutdown_grace=spec.shutdown_grace,
                max_ws_message_bytes=spec.max_ws_message_bytes,
                on_event=agent.on_event,
                name=spec.name,
                insecure_relay=self.manifest.insecure_relay,
            )
        except ValueError as exc:
            agent.log.error("%s", exc)
            agent.stop_alone("config", str(exc))
            if agent.adapter is not None:
                await asyncio.to_thread(agent.adapter.stop)
            return
        agent.client = client

        watcher = None
        gave_up: list[str] = []
        if agent.adapter is not None:

            def give_up(reason: str) -> None:
                gave_up.append(reason)
                client.shutdown()

            def restarted() -> None:
                agent.adapter_restarts += 1

            watcher = asyncio.create_task(
                watch_adapter(agent.adapter, give_up, agent.log, restarted)
            )
        try:
            await client.run()
        finally:
            if watcher is not None:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
            if agent.adapter is not None:
                await asyncio.to_thread(agent.adapter.stop)
        if gave_up:
            agent.stop_alone("adapter", gave_up[0])

    # ── control socket ───────────────────────────────────────────────────────

    async def _serve_control(self) -> None:
        if sys.platform == "win32":
            raise SupervisorError(
                "up needs Unix sockets, which Windows does not have here: run "
                "one `spectral-bridge start` per agent, or use WSL"
            )
        path = self.socket_file
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(path.parent, 0o700)
        if path.exists():
            if _socket_answers(path):
                raise SupervisorError(
                    f"a supervisor named {self.manifest.name!r} is already "
                    f"running ({path}): stop it with `spectral-bridge down`, or "
                    "set another name in the manifest"
                )
            path.unlink()  # left by a supervisor that did not exit cleanly
        old_umask = os.umask(0o177)
        try:
            self._server = await asyncio.start_unix_server(
                self._handle_control, path=str(path), limit=1 << 20
            )
        finally:
            os.umask(old_umask)

    async def _close_control(self) -> None:
        if self._server is None:
            return  # never served: the socket, if any, is someone else's
        self._server.close()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._server.wait_closed(), 2)
        with contextlib.suppress(FileNotFoundError):
            self.socket_file.unlink()

    async def _handle_control(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=5)
            try:
                request = json.loads(line)
                cmd = request.get("cmd") if isinstance(request, dict) else None
            except ValueError:
                request, cmd = {}, None
            if cmd == "snapshot":
                await _send(writer, self.snapshot())
            elif cmd == "logs":
                await self._send_logs(request, writer)
            elif cmd == "down":
                await _send(writer, {"ok": True})
                self.shutdown()
            else:
                await _send(writer, {"ok": False, "error": f"unknown command {cmd!r}"})
        except (ConnectionError, asyncio.TimeoutError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _send_logs(
        self, request: dict[str, Any], writer: asyncio.StreamWriter
    ) -> None:
        wanted = set(request.get("agents") or [])
        unknown = wanted - set(self.agents)
        if unknown:
            await _send(
                writer, {"ok": False, "error": f"no agent {', '.join(sorted(unknown))}"}
            )
            return

        def keep(entry: dict[str, Any]) -> bool:
            return not wanted or entry["agent"] in wanted

        lines = request.get("lines", 100)
        backlog = [e for e in list(self.logs) if keep(e)]
        if isinstance(lines, int) and lines >= 0:
            backlog = backlog[-lines:] if lines else []
        queue: asyncio.Queue = asyncio.Queue(maxsize=10_000)
        follow = bool(request.get("follow"))
        if follow:
            self._followers.add(queue)
        try:
            for entry in backlog:
                await _send(writer, entry)
            while follow:
                entry = await queue.get()
                if entry is None:
                    return
                if keep(entry):
                    await _send(writer, entry)
        finally:
            self._followers.discard(queue)

    def publish_log(self, entry: dict[str, Any]) -> None:
        for queue in self._followers:
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(entry)

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        return {
            "ok": True,
            "fleet": {
                "name": self.manifest.name,
                "manifest": str(self.manifest.path),
                "relay_url": self.manifest.relay_url,
                "pid": os.getpid(),
                "started_at": self.started_at,
                "stopping": self._stopping,
            },
            "agents": [a.snapshot(now) for a in self.agents.values()],
        }


class SupervisorError(Exception):
    """The supervisor cannot start: the message says why."""


async def _send(writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
    writer.write(json.dumps(payload, default=_json_default).encode() + b"\n")
    await writer.drain()


def _json_default(value: object) -> object:
    if hasattr(value, "value"):
        return value.value  # enums
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)  # type: ignore[arg-type]
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def _socket_answers(path: Path) -> bool:
    """Whether a live process listens on the Unix socket at ``path``."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        try:
            sock.connect(str(path))
        except OSError:
            return False
    return True
