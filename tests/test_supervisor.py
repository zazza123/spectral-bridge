import asyncio
import json
import logging
import shutil
import tempfile
import threading
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from spectral_bridge.cli import control
from spectral_bridge.cli.main import cli
from spectral_bridge.cli.manifest import parse
from spectral_bridge.cli.supervisor import (
    Supervisor,
    SupervisorError,
    _quantile,
    log_entry,
    socket_path,
)

CONNECTED = json.dumps({"type": "connected", "protocol": 2})
REQUEST = {
    "type": "request",
    "request_id": "req-1",
    "payload": {
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": {},
        "body": {"messages": [{"role": "user", "content": "hi"}]},
    },
}


@pytest.fixture
def runtime_dir(monkeypatch):
    """A short private XDG_RUNTIME_DIR: Unix socket paths are limited to ~100 bytes."""
    path = tempfile.mkdtemp(prefix="sb-", dir="/tmp")
    monkeypatch.setenv("XDG_RUNTIME_DIR", path)
    yield Path(path)
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
async def relay_url(make_relay_server):
    """A relay that refuses the key "bad", and sends one request to the others."""

    async def relay(ws):
        if ws.request.headers.get("Authorization") == "Bearer bad":
            await ws.close(code=4001, reason="unauthorized")
            return
        await ws.send(CONNECTED)
        await ws.send(json.dumps(REQUEST))
        async for raw in ws:
            frame = json.loads(raw)
            if frame["type"] == "response":
                await ws.send(json.dumps({"type": "ack", "request_id": frame["request_id"]}))

    return await make_relay_server(relay)


def _manifest(relay_url: str, agents: dict, env: dict, name: str = "test"):
    raw = {"name": name, "relay_url": relay_url, "insecure_relay": True, "agents": agents}
    return parse(raw, Path("bridge.toml"), env)


async def _snapshot(name: str = "test") -> dict:
    return await asyncio.to_thread(control.call, socket_path(name), {"cmd": "snapshot"})


async def _until(check, name: str = "test", timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        try:
            snapshot = await _snapshot(name)
            if check(snapshot):
                return snapshot
        except control.Unreachable:
            pass
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.1)


def _by_name(snapshot: dict) -> dict:
    return {a["name"]: a for a in snapshot["agents"]}


async def _down(supervisor_task, name: str = "test"):
    answer = await asyncio.to_thread(control.call, socket_path(name), {"cmd": "down"})
    assert answer == {"ok": True}
    await asyncio.wait_for(supervisor_task, timeout=20)


async def test_agents_connect_serve_and_go_down(runtime_dir, relay_url, adapter_url):
    manifest = _manifest(
        relay_url,
        {
            "one": {"key_env": "K1", "adapter_url": adapter_url},
            "two": {"key_env": "K2", "adapter_url": adapter_url},
        },
        {"K1": "good-1", "K2": "good-2"},
    )
    supervisor = Supervisor(manifest)
    task = asyncio.create_task(supervisor.run())

    snapshot = await _until(
        lambda s: all(
            a["state"] == "connected" and a["requests_total"] == 1 for a in s["agents"]
        )
    )
    one = _by_name(snapshot)["one"]
    assert one["adapter"]["kind"] == "external"
    assert one["errors_total"] == 0 and one["req_per_min"] == 1
    assert one["p50_ms"] is not None and one["uptime_s"] is not None
    assert snapshot["fleet"]["name"] == "test"
    assert oct(socket_path("test").stat().st_mode & 0o777) == "0o600"

    await _down(task)
    assert not socket_path("test").exists()
    assert {a.state for a in supervisor.agents.values()} == {"closed"}
    assert supervisor.stopped_on_their_own == []


async def test_a_refused_key_stops_that_agent_alone(runtime_dir, relay_url, adapter_url):
    manifest = _manifest(
        relay_url,
        {
            "good": {"key_env": "K1", "adapter_url": adapter_url},
            "legacy": {"key_env": "K_LEGACY", "adapter_url": adapter_url},
        },
        {"K1": "good-1", "K_LEGACY": "bad"},
    )
    supervisor = Supervisor(manifest)
    task = asyncio.create_task(supervisor.run())
    snapshot = await _until(
        lambda s: {a["state"] for a in s["agents"]} == {"connected", "stopped"}
    )
    legacy = _by_name(snapshot)["legacy"]
    assert legacy["close_reason"] == "authentication"

    result = await asyncio.to_thread(
        CliRunner().invoke, cli, ["ps", "--name", "test"], env={"COLUMNS": "200"}
    )
    assert result.exit_code == 1
    assert "key refused: check K_LEGACY" in result.output
    assert result.output.index("legacy") < result.output.index("good")

    as_json = await asyncio.to_thread(
        CliRunner().invoke, cli, ["ps", "--name", "test", "--json"]
    )
    assert json.loads(as_json.output)["fleet"]["name"] == "test"

    await _down(task)
    assert [a.spec.name for a in supervisor.stopped_on_their_own] == ["legacy"]


async def test_spawned_adapter_is_run_and_stopped(runtime_dir, relay_url, echo_target_url):
    manifest = _manifest(
        relay_url,
        {"spawned": {"key_env": "K1", "adapter": "pass-through", "target": echo_target_url}},
        {"K1": "good-1"},
    )
    supervisor = Supervisor(manifest)
    task = asyncio.create_task(supervisor.run())
    snapshot = await _until(
        lambda s: s["agents"][0]["state"] == "connected"
        and s["agents"][0]["requests_total"] == 1,
        timeout=40,
    )
    agent = snapshot["agents"][0]
    assert agent["adapter"]["kind"] == "pass-through"
    assert agent["errors_total"] == 0
    adapter = supervisor.agents["spawned"].adapter
    await _down(task)
    assert adapter is not None and adapter.proc is None


async def test_logs_backlog_follow_and_filter(runtime_dir, relay_url, adapter_url):
    manifest = _manifest(
        relay_url,
        {
            "one": {"key_env": "K1", "adapter_url": adapter_url},
            "two": {"key_env": "K2", "adapter_url": adapter_url},
        },
        {"K1": "good-1", "K2": "good-2"},
    )
    task = asyncio.create_task(Supervisor(manifest).run())
    await _until(lambda s: all(a["state"] == "connected" for a in s["agents"]))

    backlog = await asyncio.to_thread(
        lambda: list(
            control.stream(
                socket_path("test"), {"cmd": "logs", "agents": ["one"], "lines": 50}
            )
        )
    )
    assert any(e["message"] == "connected to relay" for e in backlog)
    assert {e["agent"] for e in backlog} == {"one"}

    followed: list[dict] = []
    got = threading.Event()

    def follow():
        try:
            for entry in control.stream(
                socket_path("test"),
                {"cmd": "logs", "agents": ["two"], "lines": 0, "follow": True},
                timeout=None,
            ):
                followed.append(entry)
                if entry["message"] == "hello from two":
                    got.set()
        except OSError:
            pass

    thread = threading.Thread(target=follow, daemon=True)
    thread.start()
    await asyncio.sleep(0.3)
    logging.getLogger("spectral_bridge.client.one").info("not for this follower")
    logging.getLogger("spectral_bridge.client.two").info("hello from two")
    assert await asyncio.to_thread(got.wait, 5)
    assert [e["message"] for e in followed] == ["hello from two"]

    result = await asyncio.to_thread(
        CliRunner().invoke, cli, ["logs", "nobody", "--name", "test"]
    )
    assert result.exit_code == 2 and "no agent nobody" in result.output

    await _down(task)
    await asyncio.to_thread(thread.join, 5)
    assert not thread.is_alive()


async def test_a_second_supervisor_with_the_same_name_is_refused(
    runtime_dir, relay_url, adapter_url
):
    manifest = _manifest(
        relay_url,
        {"one": {"key_env": "K1", "adapter_url": adapter_url}},
        {"K1": "good-1"},
    )
    task = asyncio.create_task(Supervisor(manifest).run())
    await _until(lambda s: s["agents"][0]["state"] == "connected")
    with pytest.raises(SupervisorError, match="already running"):
        await Supervisor(manifest).run()
    await _down(task)


async def test_a_stale_socket_is_replaced(runtime_dir, relay_url, adapter_url):
    path = socket_path("test")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")  # left by a supervisor that was killed
    manifest = _manifest(
        relay_url, {"one": {"key_env": "K1", "adapter_url": adapter_url}}, {"K1": "good-1"}
    )
    task = asyncio.create_task(Supervisor(manifest).run())
    await _until(lambda s: s["agents"][0]["state"] == "connected")
    await _down(task)


def test_commands_without_a_supervisor_exit_3(runtime_dir):
    for args in (["ps"], ["logs"], ["down"]):
        result = CliRunner().invoke(cli, [*args, "--name", "ghost"])
        assert result.exit_code == 3, (args, result.output)
        assert "no supervisor named 'ghost'" in result.output


def test_up_with_a_bad_manifest_is_a_usage_error(tmp_path):
    path = tmp_path / "bridge.toml"
    path.write_text('[agents.a]\nkey_env = "UNSET_KEY_FOR_TEST"\nadapter_url = "http://127.0.0.1:1"\n')
    result = CliRunner().invoke(cli, ["up", "-f", str(path)])
    assert result.exit_code == 2
    assert "UNSET_KEY_FOR_TEST is not set" in result.output


def test_log_entry_names_agent_and_side():
    def record(name):
        return logging.LogRecord(name, logging.INFO, "", 0, "msg", None, None)

    assert log_entry(record("spectral_bridge.client.a"))["agent"] == "a"
    assert log_entry(record("spectral_bridge.adapter.a"))["source"] == "adapter"
    entry = log_entry(record("spectral_bridge.supervisor"))
    assert (entry["agent"], entry["source"]) == (None, "supervisor")


@pytest.mark.parametrize(
    "values, q, expected",
    [([5.0], 0.95, 5.0), ([1.0, 2.0], 0.5, 1.5), ([1.0, 2.0, 3.0, 100.0], 0.95, 85.45)],
)
def test_quantile(values, q, expected):
    assert _quantile(values, q) == pytest.approx(expected)


async def test_up_explains_it_needs_unix_sockets_on_windows(monkeypatch, runtime_dir):
    import spectral_bridge.cli.supervisor as supervisor_mod

    monkeypatch.setattr(supervisor_mod.sys, "platform", "win32")
    manifest = _manifest(
        "ws://127.0.0.1:1", {"one": {"key_env": "K1", "adapter_url": "http://127.0.0.1:1"}}, {"K1": "k"}
    )
    with pytest.raises(SupervisorError, match="Unix sockets"):
        await Supervisor(manifest).run()
