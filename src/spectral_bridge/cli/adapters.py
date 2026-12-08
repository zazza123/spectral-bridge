"""Built-in adapters, spawned and watched by the CLI."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from typing import IO, Callable

import httpx

API_KEY_ENV = "SPECTRAL_BRIDGE_API_KEY"
NONCE_ENV = "SPECTRAL_BRIDGE_ADAPTER_NONCE"

ADAPTERS = {
    "pass-through": {
        "module": "spectral_bridge_passthrough.app:app",
        "env_key": "TARGET_URL",
        "timeout_env": "TARGET_TIMEOUT",
    },
}

adapter_logger = logging.getLogger("spectral_bridge.adapter")

# a crashed adapter is restarted after these delays (seconds); more than
# ADAPTER_MAX_RESTARTS exits within ADAPTER_RESTART_WINDOW and it is given up
ADAPTER_RESTART_BACKOFF = [1, 2, 4, 8, 15]
ADAPTER_MAX_RESTARTS = 5
ADAPTER_RESTART_WINDOW = 60.0

# uvicorn's default log format: "WARNING:  message"
_UVICORN_LEVEL_PREFIX = re.compile(r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL):\s+")


class AdapterError(Exception):
    """The adapter could not be started, or is not the one we started."""


def target_timeout_for(request_timeout: float) -> float:
    """How long the adapter waits for its target: a little under the client's
    own timeout, so a slow target is reported by the adapter (target_timeout)
    before the client gives up on the adapter (adapter_timeout)."""
    margin = min(5.0, request_timeout * 0.1)
    return round(request_timeout - margin, 3)


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Whether something already listens on ``host:port``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        # as uvicorn binds: a port in TIME_WAIT is free, one with a listener is not
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            if exc.errno in (errno.EADDRINUSE, errno.EACCES):
                return True
            raise
    return False


def free_port(host: str = "127.0.0.1") -> int:
    """A port nothing listens on right now, picked by the OS."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


class SpawnedAdapter:
    """A built-in adapter running as a uvicorn subprocess on a loopback port.

    Each spawn gets a fresh nonce that the adapter echoes on ``/health``, so
    ``wait_ready`` knows it reached this process, and not another one that
    happens to listen on the same port.
    """

    def __init__(
        self,
        adapter: str,
        target: str,
        port: int,
        *,
        request_timeout: float | None = None,
        name: str | None = None,
    ) -> None:
        if adapter not in ADAPTERS:
            raise AdapterError(f"unknown adapter {adapter!r}")
        self.adapter = adapter
        self.target = target
        self.requested_port = port
        self.port = port
        self.request_timeout = request_timeout
        self.proc: subprocess.Popen | None = None
        self._nonce = ""
        # several adapters in one process log apart: spectral_bridge.adapter.<name>
        self.log = adapter_logger.getChild(name) if name else adapter_logger

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        """Spawn the adapter. Refuses a port that something already listens on."""
        if self.requested_port == 0:
            # picked once: a restart keeps the port the relay client knows
            self.port = self.requested_port = free_port()
        elif port_in_use(self.requested_port):
            raise AdapterError(
                f"port {self.requested_port} is already in use, maybe by another "
                "adapter: pick another with --port, or --port 0 for a free one"
            )
        spec = ADAPTERS[self.adapter]
        self._nonce = secrets.token_hex(16)
        env = {**os.environ, spec["env_key"]: self.target, NONCE_ENV: self._nonce}
        env.pop(API_KEY_ENV, None)
        if self.request_timeout is not None:
            env[spec["timeout_env"]] = f"{target_timeout_for(self.request_timeout):g}"

        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                spec["module"],
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--log-level",
                "warning",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        # the pipe must be drained for the adapter's whole life: once full
        # (~64 KiB) the adapter blocks on its next log write
        threading.Thread(
            target=_relog_adapter_output,
            args=(self.proc.stdout, self.log),
            daemon=True,
        ).start()

    def wait_ready(self, timeout: float = 10.0) -> None:
        """Block until this adapter answers ``/health`` with its own nonce."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            code = self.exit_code()
            if code is not None:
                raise AdapterError(
                    f"adapter process exited with code {code}, see its logs above"
                )
            try:
                r = httpx.get(f"{self.url}/health", timeout=2)
            except (httpx.ConnectError, httpx.TimeoutException):
                r = None
            if r is not None and r.status_code == 200:
                if _nonce_of(r) == self._nonce:
                    return
                # someone else answers on our port: ours will fail to bind
                raise AdapterError(
                    f"port {self.port} answers, but not as the adapter just "
                    "started: another process is listening there"
                )
            time.sleep(0.2)
        raise AdapterError("adapter did not become ready in time")

    def exit_code(self) -> int | None:
        """The adapter's exit code once it has exited, else ``None``."""
        if self.proc is None:
            return -1
        return self.proc.poll()

    def restart(self, timeout: float = 10.0) -> None:
        self.stop()
        self.start()
        self.wait_ready(timeout)

    def stop(self, timeout: float = 5.0) -> None:
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=timeout)


def _nonce_of(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return None
    nonce = body.get("nonce") if isinstance(body, dict) else None
    return nonce if isinstance(nonce, str) else None


def _relog_adapter_output(
    stream: IO[str], log: logging.Logger = adapter_logger
) -> None:
    """Re-log each line the adapter prints, under the adapter's logger."""
    # unprefixed lines (e.g. traceback frames) keep the previous line's level
    level = logging.WARNING
    for line in stream:
        line = line.rstrip()
        if not line:
            continue
        match = _UVICORN_LEVEL_PREFIX.match(line)
        if match:
            level = getattr(logging, match[1])
            line = line[match.end() :]
        log.log(level, "%s", line)


async def watch_adapter(
    adapter: SpawnedAdapter,
    give_up: Callable[[str], None],
    log: logging.Logger,
    on_restart: Callable[[], None] | None = None,
) -> None:
    """Restart the adapter whenever it exits, with backoff.

    Requests that arrive meanwhile fail fast with 503 adapter unavailable, as
    they would without supervision, but the adapter comes back. An adapter
    that keeps exiting is given up: ``give_up`` is called with the reason.
    """
    exits: deque[float] = deque()
    while True:
        await asyncio.sleep(0.5)
        code = adapter.exit_code()
        if code is None:
            continue
        now = time.monotonic()
        exits.append(now)
        while exits and now - exits[0] > ADAPTER_RESTART_WINDOW:
            exits.popleft()
        if len(exits) > ADAPTER_MAX_RESTARTS:
            log.error("adapter keeps exiting, stopping")
            give_up(
                f"the adapter exited {len(exits)} times in "
                f"{ADAPTER_RESTART_WINDOW:g}s: see its logs"
            )
            return
        delay = ADAPTER_RESTART_BACKOFF[
            min(len(exits) - 1, len(ADAPTER_RESTART_BACKOFF) - 1)
        ]
        log.error("adapter exited with code %s, restarting in %ds", code, delay)
        await asyncio.sleep(delay)
        try:
            await asyncio.to_thread(adapter.restart)
        except AdapterError as exc:
            log.error("adapter restart failed: %s", exc)
            continue
        log.info("adapter restarted")
        if on_restart is not None:
            on_restart()
