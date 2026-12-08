import asyncio
import socket
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

import spectral_bridge.cli.adapters as adapters_mod
import spectral_bridge.cli.main as main_mod
from spectral_bridge.cli.adapters import (
    AdapterError,
    SpawnedAdapter,
    free_port,
    port_in_use,
    target_timeout_for,
)
from spectral_bridge.cli.main import cli


@pytest.fixture
def listener():
    """A socket listening on a loopback port, as another adapter would."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    yield sock.getsockname()[1]
    sock.close()


# ── Ports ─────────────────────────────────────────────────────────────────────


def test_port_in_use_sees_a_listener(listener):
    assert port_in_use(listener)


def test_free_port_is_free():
    assert not port_in_use(free_port())


@pytest.mark.parametrize(
    "request_timeout, expected", [(600, 595), (300, 295), (10, 9), (1, 0.9)]
)
def test_target_timeout_stays_under_the_client(request_timeout, expected):
    assert target_timeout_for(request_timeout) == expected


def test_start_refuses_a_port_in_use(listener):
    """The bug this fixes: a second `start` on a busy port reached the first
    adapter's /health, said "adapter ready", and sent its traffic there."""
    adapter = SpawnedAdapter("pass-through", "http://target.test", listener)
    with pytest.raises(AdapterError, match="already in use"):
        adapter.start()
    assert adapter.proc is None


def test_cli_start_refuses_a_port_in_use(monkeypatch, listener):
    monkeypatch.setenv("SPECTRAL_BRIDGE_API_KEY", "key")
    result = CliRunner().invoke(
        cli,
        [
            "start",
            "--adapter",
            "pass-through",
            "--target",
            "http://target.test",
            "--port",
            str(listener),
        ],
    )
    assert result.exit_code == 1
    assert "already in use" in result.stderr


# ── Spawning ──────────────────────────────────────────────────────────────────


def test_spawned_adapter_answers_with_its_nonce():
    adapter = SpawnedAdapter(
        "pass-through", "http://target.test", 0, request_timeout=120
    )
    try:
        adapter.start()
        assert adapter.port != 0
        adapter.wait_ready(timeout=20)
        assert adapter.exit_code() is None
    finally:
        adapter.stop()
    assert adapter.exit_code() == -1


def test_wait_ready_refuses_another_process_on_the_port():
    """If another adapter answers on the port, wait_ready says so rather than
    reporting ready."""
    other = SpawnedAdapter("pass-through", "http://other.test", 0)
    other.start()
    try:
        other.wait_ready(timeout=20)
        ours = SpawnedAdapter("pass-through", "http://ours.test", other.port)
        # as if ours had been spawned and not yet failed to bind
        ours.proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"]
        )
        ours._nonce = "ours"
        try:
            with pytest.raises(AdapterError, match="another process"):
                ours.wait_ready(timeout=5)
        finally:
            ours.stop()
    finally:
        other.stop()


# ── Supervision ───────────────────────────────────────────────────────────────


class _FakeAdapter:
    """An adapter that exits as told, and counts restarts."""

    def __init__(self, exits: int):
        self.exits_left = exits
        self.restarts = 0

    def exit_code(self):
        return 1 if self.exits_left > 0 else None

    def restart(self, timeout: float = 10.0):
        self.restarts += 1
        self.exits_left -= 1


async def test_exited_adapter_is_restarted(monkeypatch):
    monkeypatch.setattr(adapters_mod, "ADAPTER_RESTART_BACKOFF", [0])
    adapter, client, gave_up = _FakeAdapter(exits=2), MagicMock(), []
    task = asyncio.create_task(main_mod._supervise_adapter(adapter, client, gave_up))
    for _ in range(50):
        await asyncio.sleep(0.1)
        if adapter.restarts == 2:
            break
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert adapter.restarts == 2
    assert not gave_up and not client.shutdown.called


async def test_adapter_that_keeps_exiting_stops_the_bridge(monkeypatch):
    monkeypatch.setattr(adapters_mod, "ADAPTER_RESTART_BACKOFF", [0])
    monkeypatch.setattr(adapters_mod, "ADAPTER_MAX_RESTARTS", 2)
    adapter, client, gave_up = _FakeAdapter(exits=100), MagicMock(), []
    await asyncio.wait_for(
        main_mod._supervise_adapter(adapter, client, gave_up), timeout=10
    )
    assert adapter.restarts == 2
    assert client.shutdown.called
    assert "exited 3 times" in gave_up[0]


async def test_failed_restart_is_retried(monkeypatch):
    monkeypatch.setattr(adapters_mod, "ADAPTER_RESTART_BACKOFF", [0])
    adapter, client, gave_up = _FakeAdapter(exits=1), MagicMock(), []
    calls = 0
    real_restart = adapter.restart

    def flaky_restart(timeout: float = 10.0):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise AdapterError("port busy")
        real_restart()

    adapter.restart = flaky_restart
    task = asyncio.create_task(main_mod._supervise_adapter(adapter, client, gave_up))
    for _ in range(50):
        await asyncio.sleep(0.1)
        if adapter.restarts == 1:
            break
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert calls == 2 and adapter.restarts == 1


# ── Exit codes ────────────────────────────────────────────────────────────────


def test_start_relay_exits_1_when_the_key_is_refused(monkeypatch):
    monkeypatch.setenv("SPECTRAL_BRIDGE_API_KEY", "key")

    def run(coro):
        coro.close()
        return main_mod._CLOSE_HINTS[main_mod.CloseReason.AUTHENTICATION]

    with patch("spectral_bridge.cli.main.RelayClient"), patch(
        "spectral_bridge.cli.main.asyncio.run", side_effect=run
    ):
        result = CliRunner().invoke(
            cli, ["start-relay", "--adapter-url", "http://localhost:8000"]
        )
    assert result.exit_code == 1
    assert "check SPECTRAL_BRIDGE_API_KEY" in result.stderr


def test_start_relay_exits_0_after_a_shutdown(monkeypatch):
    monkeypatch.setenv("SPECTRAL_BRIDGE_API_KEY", "key")
    with patch("spectral_bridge.cli.main.RelayClient"), patch(
        "spectral_bridge.cli.main.asyncio.run",
        side_effect=lambda coro: coro.close(),
    ):
        result = CliRunner().invoke(
            cli, ["start-relay", "--adapter-url", "http://localhost:8000"]
        )
    assert result.exit_code == 0, result.output


async def test_killed_adapter_comes_back_on_its_port(monkeypatch):
    """End to end: a real adapter killed under the bridge is respawned on the
    same port and answers again with a new nonce."""
    monkeypatch.setattr(adapters_mod, "ADAPTER_RESTART_BACKOFF", [0])
    adapter = SpawnedAdapter("pass-through", "http://target.test", 0)
    adapter.start()
    try:
        await asyncio.to_thread(adapter.wait_ready, 20)
        port, first = adapter.port, adapter.proc
        task = asyncio.create_task(
            main_mod._supervise_adapter(adapter, MagicMock(), [])
        )
        first.kill()
        for _ in range(200):
            await asyncio.sleep(0.1)
            if adapter.proc is not None and adapter.proc is not first:
                if adapter.exit_code() is None:
                    break
        await asyncio.to_thread(adapter.wait_ready, 20)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert adapter.port == port and adapter.proc is not first
    finally:
        adapter.stop()
