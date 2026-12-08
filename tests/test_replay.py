import asyncio
import json
import shutil
import tempfile
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from spectral_bridge.cli import control
from spectral_bridge.cli.main import cli
from spectral_bridge.cli.manifest import parse
from spectral_bridge.cli.replay import _compare, load_run, outcome, runs_dir
from spectral_bridge.cli.supervisor import Supervisor, socket_path

CONNECTED = json.dumps({"type": "connected", "protocol": 2})


@pytest.fixture
def runtime_dir(monkeypatch):
    path = tempfile.mkdtemp(prefix="sb-", dir="/tmp")
    monkeypatch.setenv("XDG_RUNTIME_DIR", path)
    monkeypatch.setenv("XDG_STATE_HOME", path)
    yield Path(path)
    shutil.rmtree(path, ignore_errors=True)


class StatefulAdapter:
    """A Responses adapter that keeps answers by id, like a real one: a
    previous_response_id it never returned is refused with 404. Turn 2 fails
    with 500 until ``fixed``."""

    def __init__(self):
        self.known: set[str] = set()
        self.fixed = False
        self.seen: list[dict] = []
        self.count = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return
        raw = b""
        while True:
            message = await receive()
            raw += message.get("body", b"")
            if not message.get("more_body"):
                break
        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        body = json.loads(raw or b"{}")
        self.seen.append({"body": body, "headers": headers})
        previous = body.get("previous_response_id")
        if previous and previous not in self.known:
            status, answer = 404, {"error": {"message": f"response {previous} not found"}}
        elif previous and not self.fixed:
            status, answer = 500, {"error": {"message": "KeyError: 'slot'"}}
        else:
            self.count += 1
            rid = f"resp_{self.count}"
            self.known.add(rid)
            status = 200
            answer = {
                "id": rid,
                "output": [{"type": "message", "content": [{"type": "output_text", "text": f"answer {self.count}"}]}],
                "usage": {"input_tokens": 10, "output_tokens": 3},
            }
        data = json.dumps(answer).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": data})


def _request(rid: str, body: dict) -> str:
    return json.dumps({"type": "request", "request_id": rid, "payload": {
        "method": "POST", "path": "/v1/responses", "headers": {}, "body": body}})


@pytest.fixture
async def chain_relay(make_relay_server):
    """Turn 1, then turn 2 continuing from the id turn 1 was answered with."""

    async def relay(ws):
        await ws.send(CONNECTED)
        await ws.send(_request("turn-one-0001", {"input": "hi", "password": "p"}))
        first = None
        async for raw in ws:
            frame = json.loads(raw)
            if frame["type"] != "response":
                continue
            await ws.send(json.dumps({"type": "ack", "request_id": frame["request_id"]}))
            if first is None:
                first = frame["payload"]["body"]["id"]
                await ws.send(_request("turn-two-0002", {"input": "and?", "previous_response_id": first}))

    return await make_relay_server(relay)


async def _until(check, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        try:
            snapshot = await asyncio.to_thread(control.call, socket_path("test"), {"cmd": "snapshot"})
            if check(snapshot):
                return snapshot
        except control.Unreachable:
            pass
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.1)


async def _invoke(*args):
    return await asyncio.to_thread(CliRunner().invoke, cli, [*args, "--name", "test"], env={"COLUMNS": "200"})


async def test_replay_sends_the_prefix_remaps_ids_and_diff_sees_the_fix(
    runtime_dir, chain_relay, make_asgi_server
):
    adapter = StatefulAdapter()
    url = make_asgi_server(adapter)
    raw = {"name": "test", "relay_url": chain_relay, "insecure_relay": True, "agents": {
        "rag": {"key_env": "K", "adapter_url": url, "capture": "full", "redact": ["password"]}}}
    supervisor = Supervisor(parse(raw, Path("bridge.toml"), {"K": "k"}))
    task = asyncio.create_task(supervisor.run())
    await _until(lambda s: s["agents"][0]["requests_total"] == 2)

    answer = await asyncio.to_thread(control.call, socket_path("test"), {"cmd": "trace", "id": "turn-two"})
    assert answer["chain"] == [{"request_id": "turn-one-0001", "response_id": "resp_1", "found": True}]

    adapter.fixed = True
    seen_before = len(adapter.seen)
    result = await _invoke("replay", "turn-two")
    assert result.exit_code == 0, result.output
    assert "earlier turn" in result.output and "now 200" in result.output and "1 fixed" in result.output

    replayed = adapter.seen[seen_before:]
    assert [s["body"].get("previous_response_id") for s in replayed] == [None, "resp_2"]  # remapped
    assert all(s["headers"]["x-spectral-replay"] == "1" for s in replayed)
    assert all(s["headers"]["x-spectral-request-id"].startswith("rpl-") for s in replayed)
    assert replayed[0]["body"]["password"] == "[redacted]"  # what was captured is what is replayed

    run = load_run("test", None)
    assert oct(next(runs_dir("test").glob("*.json")).stat().st_mode & 0o777) == "0o600"
    assert [outcome(i) for i in run["items"]] == ["ok", "fixed"]

    result = await _invoke("diff")
    assert result.exit_code == 0, result.output
    assert "fixed 1" in result.output and "1 (100%)" in result.output

    result = await _invoke("diff", "--request", "turn-two")
    assert "-status 500" in result.output and "+status 200" in result.output

    result = await _invoke("diff", "--json")
    assert json.loads(result.output)["requests"] == [{"request_id": "turn-two-0002", "change": "fixed"}]

    adapter.fixed = False
    result = await _invoke("replay", "--last", "-e")
    assert result.exit_code == 1 and "still 500" in result.output
    result = await _invoke("diff", run["id"], load_run("test", None)["id"])
    assert "new error 1" in result.output

    await asyncio.to_thread(control.call, socket_path("test"), {"cmd": "down"})
    await asyncio.wait_for(task, 20)


async def test_replay_without_captured_bodies_skips_and_says_why(
    runtime_dir, chain_relay, make_asgi_server
):
    url = make_asgi_server(StatefulAdapter())
    raw = {"name": "test", "relay_url": chain_relay, "insecure_relay": True, "agents": {
        "rag": {"key_env": "K", "adapter_url": url}}}
    task = asyncio.create_task(Supervisor(parse(raw, Path("bridge.toml"), {"K": "k"})).run())
    await _until(lambda s: s["agents"][0]["requests_total"] == 2)
    result = await _invoke("replay", "turn-one")
    assert result.exit_code == 0
    assert 'capture = metadata' in result.output and 'capture = "full"' in result.output
    await asyncio.to_thread(control.call, socket_path("test"), {"cmd": "down"})
    await asyncio.wait_for(task, 20)


def test_replay_needs_something_to_replay(runtime_dir):
    result = CliRunner().invoke(cli, ["replay", "--name", "test"])
    assert result.exit_code == 2 and "--last" in result.output
    result = CliRunner().invoke(cli, ["replay", "--last", "--name", "ghost"])
    assert result.exit_code == 3
    result = CliRunner().invoke(cli, ["diff", "--name", "ghost"])
    assert result.exit_code == 1 and "no replay run" in result.output


@pytest.mark.parametrize(
    "before, after, expected",
    [
        ({"ok": True, "status": 200}, {"ok": True, "status": 200}, "ok"),
        ({"ok": False, "status": 500}, {"ok": True, "status": 200}, "fixed"),
        ({"ok": False, "status": 500, "error_origin": "adapter_http"}, {"ok": False, "status": 500}, "still"),
        ({"ok": False, "status": 504, "error_origin": "target_timeout"}, {"ok": False, "status": 500}, "different"),
        ({"ok": True, "status": 200}, {"ok": False, "status": 500}, "broke"),
        ({"ok": True, "status": 200}, None, "skipped"),
    ],
)
def test_outcomes(before, after, expected):
    assert outcome({"original": before, "replay": after}) == expected


def test_compare_needs_both_answers_to_call_them_same():
    ok = {"ok": True, "captured": True, "body": {"choices": [{"message": {"content": "a"}}]}}
    other = {**ok, "body": {"choices": [{"message": {"content": "b"}}]}}
    assert _compare(ok, ok) == "same"
    assert _compare(ok, other) == "changed"
    assert _compare({**ok, "captured": False, "body": None}, ok) == "unknown"
    assert _compare(None, ok) == "unknown"
