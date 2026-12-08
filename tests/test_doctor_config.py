import json
import socket

import pytest
from click.testing import CliRunner

from spectral_bridge.cli.main import cli

TOML = """\
name = "docs"
relay_url = "{relay}"
insecure_relay = true

[defaults]
request_timeout = 120

[agents.chat]
key_env = "DOC_KEY_CHAT"
adapter = "pass-through"
target = "{target}"
capture = "full"

[agents.own]
key_env = "DOC_KEY_OWN"
adapter_url = "{adapter}"
request_timeout = 30
redact = ["password"]
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def manifest(tmp_path, adapter_url, echo_target_url, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    path = tmp_path / "bridge.toml"
    path.write_text(TOML.format(relay="ws://127.0.0.1:1/connect", target=echo_target_url, adapter=adapter_url))
    return path


def _run(*args, env=None):
    return CliRunner().invoke(cli, list(args), env={"COLUMNS": "200", **(env or {})})


def test_config_show_names_each_source(manifest):
    result = _run("config", "show", "-f", str(manifest), "--json", env={"DOC_KEY_CHAT": "x"})
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    chat = {r["setting"]: r for r in data["agents"]["chat"]}
    own = {r["setting"]: r for r in data["agents"]["own"]}
    assert chat["request_timeout"]["from"] == "bridge.toml:6 [defaults]"
    assert own["request_timeout"]["from"] == "bridge.toml:17"
    assert chat["adapter timeout"]["value"] == "115 s"
    assert chat["key"]["level"] == "ok" and own["key"]["level"] == "fail"  # DOC_KEY_OWN unset
    assert chat["redact"]["level"] == "warn"  # full capture, nothing redacted
    assert own["shutdown_grace"]["from"] == "default"
    assert "x" not in json.dumps(chat["key"])  # never the key itself


def test_config_check_exit_codes(manifest):
    result = _run("config", "check", "-f", str(manifest), env={"DOC_KEY_CHAT": "a"})
    assert result.exit_code == 2 and "DOC_KEY_OWN is not set" in result.output
    result = _run("config", "check", "-f", str(manifest), env={"DOC_KEY_CHAT": "a", "DOC_KEY_OWN": "b"})
    assert result.exit_code == 0 and "2 agent(s)" in result.output


def test_doctor_reports_and_exits_by_severity(manifest):
    env = {"DOC_KEY_CHAT": "a", "DOC_KEY_OWN": "b"}
    result = _run("doctor", "-f", str(manifest), "--json", "--timeout", "2", env=env)
    checks = json.loads(result.output)["checks"]
    by_check = {c["check"]: c for c in checks}
    # nothing listens on the relay port: one failure there, handshakes skipped
    assert by_check["TCP 127.0.0.1:1"]["status"] == "fail"
    assert all(c["status"] == "skip" for c in checks if c["check"] == "relay handshake")
    assert result.exit_code == 1

    result = _run("doctor", "-f", str(manifest), "--no-relay", "--json", env=env)
    checks = json.loads(result.output)["checks"]
    statuses = {c["check"]: c["status"] for c in checks}
    assert result.exit_code == 0, checks
    assert any(k.startswith("target http://") and v == "ok" for k, v in statuses.items())
    assert any(k.startswith("adapter http://") and v == "ok" for k, v in statuses.items())
    assert statuses["capture full, nothing redacted"] == "warn"
    strict = _run("doctor", "-f", str(manifest), "--no-relay", "--strict", env=env)
    assert strict.exit_code == 2


def test_doctor_names_a_missing_key_and_a_dead_target(manifest, tmp_path):
    manifest.write_text(manifest.read_text().replace(
        manifest.read_text().split('target = "')[1].split('"')[0], f"http://127.0.0.1:{_free_port()}"))
    result = _run("doctor", "chat", "-f", str(manifest), "--no-relay")
    assert result.exit_code == 1
    assert "export DOC_KEY_CHAT=" in result.output and "cannot connect" in result.output


async def test_doctor_handshake_names_a_refused_key(manifest, make_relay_server):
    import asyncio

    async def relay(ws):
        if ws.request.headers.get("Authorization") == "Bearer bad":
            await ws.close(code=4001, reason="unauthorized")
            return
        await ws.send(json.dumps({"type": "connected", "protocol": 2}))
        await asyncio.sleep(1)

    url = await make_relay_server(relay)
    manifest.write_text(manifest.read_text().replace("ws://127.0.0.1:1/connect", url))
    env = {"DOC_KEY_CHAT": "bad", "DOC_KEY_OWN": "good", "NO_PROXY": "127.0.0.1"}
    result = await asyncio.to_thread(_run, "doctor", "-f", str(manifest), "--json", "--timeout", "5", env=env)
    shakes = [c for c in json.loads(result.output)["checks"] if c["check"] == "relay handshake with this key"]
    assert [c["status"] for c in shakes] == ["fail", "ok"]
    assert "4001" in shakes[0]["detail"]


def test_doctor_with_an_unreadable_manifest(tmp_path):
    result = _run("doctor", "-f", str(tmp_path / "nope.toml"))
    assert result.exit_code == 1 and "cannot be used" in result.output
