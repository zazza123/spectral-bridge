from pathlib import Path

import pytest

from spectral_bridge.cli.defaults import SPECTRAL_RELAY_URL
from spectral_bridge.cli.manifest import ManifestError, load, parse

ENV = {"KEY_A": "key-a", "KEY_B": "key-b"}


def _parse(raw: dict, env: dict | None = None):
    return parse(raw, Path("bridge.toml"), ENV if env is None else env)


def _agents(**agents) -> dict:
    return {"agents": agents}


SPAWNED = {"key_env": "KEY_A", "adapter": "pass-through", "target": "http://t:8000"}
EXTERNAL = {"key_env": "KEY_B", "adapter_url": "http://127.0.0.1:9100"}


def test_load_reads_a_file(tmp_path):
    path = tmp_path / "bridge.toml"
    path.write_text(
        """
name = "eval"
[defaults]
request_timeout = 300
[agents.support-bot]
key_env = "KEY_A"
adapter = "pass-through"
target = "http://10.0.0.12:8000"
port = 8840
[agents.rag-agent]
key_env = "KEY_B"
adapter_url = "http://127.0.0.1:9100"
request_timeout = 120
"""
    )
    manifest = load(path, ENV)
    assert manifest.name == "eval" and manifest.relay_url == SPECTRAL_RELAY_URL
    support, rag = manifest.agents
    assert (support.name, support.api_key, support.port) == ("support-bot", "key-a", 8840)
    assert support.spawned and support.request_timeout == 300
    assert not rag.spawned and rag.request_timeout == 120


def test_missing_file_says_how_to_fix(tmp_path):
    with pytest.raises(ManifestError, match="not found"):
        load(tmp_path / "nope.toml", ENV)


def test_bad_toml_names_the_file(tmp_path):
    path = tmp_path / "bridge.toml"
    path.write_text("agents = [")
    with pytest.raises(ManifestError, match="bridge.toml"):
        load(path, ENV)


def test_relay_url_from_env_when_the_file_has_none():
    manifest = _parse(
        _agents(a=SPAWNED), {**ENV, "SPECTRAL_BRIDGE_RELAY_URL": " wss://x/connect "}
    )
    assert manifest.relay_url == "wss://x/connect"


def test_port_defaults_to_pick_a_free_one():
    assert _parse(_agents(a=SPAWNED)).agents[0].port == 0


@pytest.mark.parametrize(
    "raw, message",
    [
        ({}, "no agents"),
        ({"agents": {}}, "no agents"),
        ({"agents": {"a": SPAWNED}, "color": "red"}, "unknown setting color"),
        (_agents(a={**SPAWNED, "key": "sk-123"}), "unknown setting key"),
        (_agents(A=SPAWNED), "lowercase"),
        (_agents(a={**SPAWNED, "key_env": "MISSING"}), "MISSING is not set"),
        (_agents(a={"key_env": "KEY_A"}), "either adapter"),
        (_agents(a={**SPAWNED, "adapter_url": "http://127.0.0.1:1"}), "either adapter"),
        (_agents(a={**SPAWNED, "adapter": "magic"}), "unknown adapter"),
        (_agents(a={**SPAWNED, "target": ""}), "needs a target"),
        (_agents(a={**SPAWNED, "port": 70000}), "port must be"),
        (_agents(b={**EXTERNAL, "port": 1}), "not with adapter_url"),
        (_agents(a={**SPAWNED, "request_timeout": 0}), "must be positive"),
        (_agents(a={**SPAWNED, "request_timeout": "1m"}), "number of seconds"),
        ({**_agents(a=SPAWNED), "defaults": {"shutdown_grace": -1}}, "positive"),
        ({**_agents(a=SPAWNED), "insecure_relay": "yes"}, "true or false"),
    ],
)
def test_invalid_manifests_say_what_to_change(raw, message):
    with pytest.raises(ManifestError, match=message):
        _parse(raw)


def test_two_agents_on_one_key_are_refused():
    """The relay keeps one connection per key: two agents on one key would
    drop each other for ever."""
    with pytest.raises(ManifestError, match="same key"):
        _parse(_agents(a=SPAWNED, b={**EXTERNAL, "key_env": "KEY_A"}))


def test_two_agents_on_one_key_through_different_variables_are_refused():
    env = {**ENV, "KEY_C": "key-a"}
    with pytest.raises(ManifestError, match="same key"):
        _parse(_agents(a=SPAWNED, b={**EXTERNAL, "key_env": "KEY_C"}), env)


def test_two_agents_on_one_port_are_refused():
    b = {**SPAWNED, "key_env": "KEY_B"}
    with pytest.raises(ManifestError, match="port 8840"):
        _parse(_agents(a={**SPAWNED, "port": 8840}, b={**b, "port": 8840}))


def test_two_agents_may_both_pick_a_free_port():
    b = {**SPAWNED, "key_env": "KEY_B"}
    assert len(_parse(_agents(a=SPAWNED, b=b)).agents) == 2


def test_capture_settings_and_defaults():
    manifest = _parse(
        {
            "defaults": {"capture": "full", "redact": ["User_Email"]},
            "agents": {"a": SPAWNED, "b": {**EXTERNAL, "capture": "off"}},
        }
    )
    a, b = manifest.agents
    assert (a.capture, a.redact, a.capture_ttl_hours) == ("full", frozenset({"user_email"}), 24.0)
    assert b.capture == "off"


def test_capture_defaults_to_metadata():
    assert _parse(_agents(a=SPAWNED)).agents[0].capture == "metadata"


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"capture": "bodies"}, "capture must be one of"),
        ({"redact": "user_email"}, "list of JSON keys"),
        ({"redact": [""]}, "list of JSON keys"),
        ({"capture_ttl_hours": 0}, "must be positive"),
    ],
)
def test_bad_capture_settings(extra, message):
    with pytest.raises(ManifestError, match=message):
        _parse(_agents(a={**SPAWNED, **extra}))
