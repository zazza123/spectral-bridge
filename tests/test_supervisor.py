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
from spectral_bridge.cli.capture import record_to_dict
from spectral_bridge.cli.main import cli
from spectral_bridge.cli.manifest import parse
from spectral_bridge.cli.supervisor import (
    Supervisor,
    SupervisorError,
    _quantile,
    log_entry,
    socket_path,
)
from spectral_bridge.events import RequestRecord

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
    # the capture store goes there too, never into the real home
    monkeypatch.setenv("XDG_STATE_HOME", path)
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
    assert len(one["per_min"]) == 24 and one["per_min"][-1] == 1 and sum(one["per_min"]) == 1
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
    for args in (["ps"], ["logs"], ["down"], ["monitor"]):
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


# ── Capture, requests and trace ───────────────────────────────────────────────


def _failing_app():
    """An adapter answering 500 with a traceback-ish message, with timing."""

    async def app(scope, receive, send):
        if scope["type"] != "http":
            return
        while (await receive()).get("more_body"):
            pass
        body = json.dumps({"error": {"message": "KeyError: 'slot'"}}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 500,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"server-timing", b"tool;dur=3, model;dur=2"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    return app


@pytest.fixture
async def secret_relay_url(make_relay_server):
    """A relay sending one request whose body holds a field to redact."""

    async def relay(ws):
        await ws.send(CONNECTED)
        frame = json.loads(json.dumps(REQUEST))
        frame["request_id"] = "0c92132f-1111-2222"
        frame["payload"]["body"]["user_email"] = "a@b.c"
        await ws.send(json.dumps(frame))
        async for _ in ws:
            pass

    return await make_relay_server(relay)


async def _run_one(manifest):
    supervisor = Supervisor(manifest)
    task = asyncio.create_task(supervisor.run())
    await _until(lambda s: s["agents"][0]["requests_total"] == 1)
    return supervisor, task


async def test_full_capture_keeps_redacted_bodies_for_trace(
    runtime_dir, secret_relay_url, make_asgi_server
):
    adapter = make_asgi_server(_failing_app())
    manifest = _manifest(
        secret_relay_url,
        {"tool": {"key_env": "K1", "adapter_url": adapter, "capture": "full", "redact": ["user_email"]}},
        {"K1": "good-1"},
    )
    supervisor, task = await _run_one(manifest)
    # in memory, bodies are dropped once handed to the store
    assert supervisor.agents["tool"].records[0].request_body is None

    answer = None
    for _ in range(50):  # the store writes on its own thread
        answer = await asyncio.to_thread(
            control.call, socket_path("test"), {"cmd": "trace", "id": "0c92"}
        )
        if answer["record"].get("request_body"):
            break
        await asyncio.sleep(0.05)
    record = answer["record"]
    assert record["request_id"] == "0c92132f-1111-2222"
    assert (record["status"], record["error_origin"]) == (500, "adapter_http")
    assert record["request_body"]["user_email"] == "[redacted]"
    assert record["request_body"]["messages"][0]["content"] == "hi"
    assert record["response_body"] == {"error": {"message": "KeyError: 'slot'"}}
    assert record["redacted"] == 1 and record["server_timing"] == {"tool": 3.0, "model": 2.0}
    assert answer["deadline"]["binds"] == "bridge"
    assert any("0c92132f" in e["message"] for e in answer["logs"])

    result = await asyncio.to_thread(
        CliRunner().invoke, cli, ["trace", "0c92", "--name", "test"], env={"COLUMNS": "160"}
    )
    assert result.exit_code == 1  # the request failed
    assert "adapter_http" in result.output and "the adapter answered with an error" in result.output
    assert "[redacted]" in result.output and "1 field redacted" in result.output
    assert "tool (Server-Timing)" in result.output

    await _down(task)
    files = list((runtime_dir / "spectral-bridge" / "test" / "captures" / "tool").glob("*.jsonl"))
    assert len(files) == 1 and "a@b.c" not in files[0].read_text()


async def test_metadata_capture_writes_no_bodies(runtime_dir, secret_relay_url, adapter_url):
    manifest = _manifest(
        secret_relay_url,
        {"one": {"key_env": "K1", "adapter_url": adapter_url}},
        {"K1": "good-1"},
    )
    _, task = await _run_one(manifest)
    answer = await asyncio.to_thread(
        control.call, socket_path("test"), {"cmd": "trace", "id": "0c92132f-1111-2222"}
    )
    assert answer["record"]["ok"] and answer["record"].get("request_body") is None
    result = await asyncio.to_thread(
        CliRunner().invoke, cli, ["trace", "--last", "--name", "test"], env={"COLUMNS": "160"}
    )
    assert result.exit_code == 0
    assert "not captured (capture = metadata)" in result.output
    await _down(task)
    stored = (runtime_dir / "spectral-bridge" / "test" / "captures" / "one").glob("*.jsonl")
    (path,) = list(stored)
    line = json.loads(path.read_text())
    assert line["request_body"] is None and line["status"] == 200


async def test_capture_off_writes_nothing(runtime_dir, secret_relay_url, adapter_url):
    manifest = _manifest(
        secret_relay_url,
        {"one": {"key_env": "K1", "adapter_url": adapter_url, "capture": "off"}},
        {"K1": "good-1"},
    )
    _, task = await _run_one(manifest)
    await _down(task)
    assert not list((runtime_dir / "spectral-bridge" / "test" / "captures").glob("*/*.jsonl"))


async def test_requests_lists_and_filters(runtime_dir, relay_url, adapter_url, make_asgi_server):
    failing = make_asgi_server(_failing_app())
    manifest = _manifest(
        relay_url,
        {
            "good": {"key_env": "K1", "adapter_url": adapter_url},
            "bad": {"key_env": "K2", "adapter_url": failing},
        },
        {"K1": "good-1", "K2": "good-2"},
    )
    task = asyncio.create_task(Supervisor(manifest).run())
    await _until(lambda s: all(a["requests_total"] == 1 for a in s["agents"]))

    every = await asyncio.to_thread(
        control.call, socket_path("test"), {"cmd": "requests"}
    )
    assert sorted(r["agent"] for r in every["requests"]) == ["bad", "good"]
    errors = await asyncio.to_thread(
        control.call, socket_path("test"), {"cmd": "requests", "errors": True}
    )
    assert [r["agent"] for r in errors["requests"]] == ["bad"]

    result = await asyncio.to_thread(
        CliRunner().invoke, cli, ["requests", "--errors", "--name", "test"], env={"COLUMNS": "160"}
    )
    assert result.exit_code == 0 and "adapter_http" in result.output and "good" not in result.output

    # both agents answered request "req-1": a prefix that matches two is ambiguous
    result = await asyncio.to_thread(CliRunner().invoke, cli, ["trace", "nope", "--name", "test"])
    assert result.exit_code == 1 and "no request nope" in result.output
    await _down(task)


def test_trace_needs_an_id_or_last(runtime_dir):
    result = CliRunner().invoke(cli, ["trace", "--name", "test"])
    assert result.exit_code == 2 and "--last" in result.output


async def test_the_monitor_source_reads_a_running_supervisor(runtime_dir, relay_url, adapter_url):
    from spectral_bridge.cli.monitor.source import SocketSource, SourceError

    manifest = _manifest(relay_url, {"one": {"key_env": "K1", "adapter_url": adapter_url}}, {"K1": "good"})
    task = asyncio.create_task(Supervisor(manifest).run())
    await _until(lambda s: s["agents"][0]["requests_total"] == 1)
    source = SocketSource(socket_path("test"))

    snapshot = await asyncio.to_thread(source.snapshot)
    assert snapshot["agents"][0]["name"] == "one"
    rows = await asyncio.to_thread(source.requests, ["one"])
    assert [r["request_id"] for r in rows] == ["req-1"]
    answer = await asyncio.to_thread(source.trace, "req-1")
    assert answer["record"]["agent"] == "one"
    with pytest.raises(SourceError, match="no request"):
        await asyncio.to_thread(source.trace, "nope")

    entries, stop = [], threading.Event()

    def collect(entry):
        entries.append(entry)
        if len(entries) >= 2:
            stop.set()

    thread = threading.Thread(target=source.follow_logs, args=(collect, stop), daemon=True)
    thread.start()
    await _down(task)
    await asyncio.to_thread(thread.join, 5)
    assert not thread.is_alive()  # the stream ends with the supervisor
    assert entries and all({"ts", "agent", "message"} <= set(e) for e in entries)
    with pytest.raises(SourceError):
        await asyncio.to_thread(source.snapshot)


async def test_drain_holds_an_agent_and_restart_brings_it_back(runtime_dir, relay_url, adapter_url):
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

    async def ask(cmd, agent):
        return await asyncio.to_thread(control.call, socket_path("test"), {"cmd": cmd, "agent": agent})

    assert (await ask("drain", "one"))["ok"]
    snapshot = await _until(lambda s: _by_name(s)["one"]["state"] == "closed")
    assert "restart one" in _by_name(snapshot)["one"]["detail"]
    assert _by_name(snapshot)["two"]["state"] == "connected"
    assert (await ask("drain", "one")) == {"ok": False, "error": "one is not running"}

    # draining the last one too keeps the supervisor up, waiting for a restart
    assert (await ask("drain", "two"))["ok"]
    await _until(lambda s: all(a["state"] == "closed" for a in s["agents"]))
    await asyncio.sleep(0.3)
    assert not task.done()

    result = await asyncio.to_thread(CliRunner().invoke, cli, ["restart", "one", "--name", "test"])
    assert result.exit_code == 0 and "one: restarting" in result.output
    # the relay sends one request per connection: a second one counts
    await _until(lambda s: _by_name(s)["one"]["state"] == "connected" and _by_name(s)["one"]["requests_total"] == 2)

    assert (await ask("restart", "one"))["ok"]  # while connected: drain, reconnect
    await _until(lambda s: _by_name(s)["one"]["requests_total"] == 3)
    assert (await ask("restart", "nope")) == {"ok": False, "error": "no agent nope"}
    result = await asyncio.to_thread(CliRunner().invoke, cli, ["drain", "nope", "--name", "test"])
    assert result.exit_code == 1 and "no agent nope" in result.output
    await _down(task)


async def test_trace_does_not_take_another_requests_short_log_tag(runtime_dir):
    from spectral_bridge.events import RequestRecord

    manifest = _manifest("ws://127.0.0.1:1", {"one": {"key_env": "K1", "adapter_url": "http://127.0.0.1:1"}}, {"K1": "k"})
    supervisor = Supervisor(manifest)
    agent = supervisor.agents["one"]
    for rid in ("err-500-a", "err-500-b", "abcdefgh-unique"):
        agent.records.append(RequestRecord(request_id=rid, path="/v1/chat/completions", started_at=1.0, status=500, finished_at=2.0))
    for message in ("[err-500-] target returned 500", "adapter returned 500 for err-500-a", "adapter returned 500 for err-500-b", "[abcdefgh] target returned 500"):
        supervisor.logs.append({"ts": 1.0, "agent": "one", "source": "bridge", "level": "WARNING", "message": message})
    answer = supervisor.trace({"id": "err-500-a"})
    assert [e["message"] for e in answer["logs"]] == ["adapter returned 500 for err-500-a"]
    answer = supervisor.trace({"id": "abcdefgh-unique"})
    assert [e["message"] for e in answer["logs"]] == ["[abcdefgh] target returned 500"]
    supervisor.store.close()


def test_conversation_gathers_turns_from_memory_and_the_store(runtime_dir):
    spec = {"one": {"key_env": "K1", "adapter_url": "http://127.0.0.1:1", "capture": "full"}}
    supervisor = Supervisor(_manifest("ws://127.0.0.1:1", spec, {"K1": "good"}))
    agent = supervisor.agents["one"]

    def turn(n, conversation="c-1", started=None):
        record = RequestRecord(f"{conversation}-turn{n}", "/v1/chat/completions", started or 1000.0 + n)
        record.conversation, record.turn, record.status, record.finished_at = conversation, n, 200, 1001.0 + n
        return record

    def store(record, text):
        entry = {**record_to_dict(record), "agent": "one", "capture": "full", "request_body": {"input": text}}
        supervisor.store._append("one", entry)

    store(turn(1), "first")  # only on disk: forgotten by memory
    store(turn(2), "second")
    agent.records.extend([turn(2), turn(3), turn(1, "c-2")])

    answer = supervisor.conversation({"id": "c-1-turn3"})
    assert answer["asked"] == "c-1-turn3"
    records = [t["record"] for t in answer["turns"]]
    assert [r["turn"] for r in records] == [1, 2, 3]
    assert [(r["request_body"] or {}).get("input") for r in records] == ["first", "second", None]
    assert supervisor.conversation({"id": "nope"})["ok"] is False


def test_bodies_in_flight_are_redacted_too(runtime_dir):
    spec = {"one": {"key_env": "K1", "adapter_url": "http://127.0.0.1:1", "capture": "full", "redact": ["password"]}}
    supervisor = Supervisor(_manifest("ws://127.0.0.1:1", spec, {"K1": "good"}))
    record = RequestRecord("live-1", "/v1/responses", 1.0, conversation="live-1", turn=1)
    record.request_body = {"input": "hi", "password": "hunter2"}
    other = RequestRecord("live-2", "/v1/responses", 2.0, conversation="live-1", turn=2)
    other.request_body = {"password": "hunter2"}
    supervisor.agents["one"].client = type("Client", (), {"in_flight": [record, other]})()

    for answer in (
        supervisor.requests({}),
        supervisor.trace({"id": "live-1"}),
        supervisor.conversation({"id": "live-1"}),
    ):
        assert "hunter2" not in json.dumps(answer) and "[redacted]" in json.dumps(answer)
    assert record.request_body["password"] == "hunter2"  # what the adapter gets is untouched
