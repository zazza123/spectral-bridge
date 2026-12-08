"""``bridge.toml``: the agents ``spectral-bridge up`` runs together.

```toml
# optional: defaults to the Spectral relay (or SPECTRAL_BRIDGE_RELAY_URL)
relay_url = "wss://bridge.spectral.principled.app/connect"

[defaults]                 # optional, for every agent
request_timeout = 600
shutdown_grace = 8
capture = "metadata"       # off | metadata | full (bodies, after redaction)
redact = ["user_email", "api_key"]

[agents.support-bot]
key_env = "SB_KEY_SUPPORT" # the name of the variable holding the key, never the key
adapter = "pass-through"   # a built-in adapter, spawned and supervised
target = "http://10.0.0.12:8000"
port = 8840                # optional: a free port is picked when left out

[agents.rag-agent]
key_env = "SB_KEY_RAG"
adapter_url = "http://127.0.0.1:9100"   # an adapter you run yourself
request_timeout = 300
```

Keys are read from the environment when the manifest is loaded, so the file
can be committed. Two agents may not share a key (the relay would close one
connection for the other, for ever) nor a port.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on 3.10 only
    import tomli as tomllib  # ty: ignore[unresolved-import]

from spectral_bridge.cli.adapters import ADAPTERS
from spectral_bridge.cli.capture import DEFAULT_MODE, DEFAULT_TTL_HOURS, MODES
from spectral_bridge.cli.defaults import SPECTRAL_RELAY_URL
from spectral_bridge.client import (
    DEFAULT_MAX_WS_MESSAGE_BYTES,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_SHUTDOWN_GRACE,
)

DEFAULT_MANIFEST = "bridge.toml"
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")
_TOP_KEYS = {"relay_url", "name", "insecure_relay", "defaults", "agents"}
_TUNABLES = {
    "request_timeout",
    "shutdown_grace",
    "max_ws_message_bytes",
    "capture",
    "redact",
    "capture_ttl_hours",
}
_AGENT_KEYS = {"key_env", "adapter", "target", "port", "adapter_url"} | _TUNABLES


class ManifestError(Exception):
    """The manifest cannot be used: the message says what to change."""


@dataclass(frozen=True)
class AgentSpec:
    name: str
    key_env: str
    api_key: str
    #: a built-in adapter to spawn, with its target and port (0 = pick one)
    adapter: str | None = None
    target: str | None = None
    port: int = 0
    #: or the URL of an adapter run separately
    adapter_url: str | None = None
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    shutdown_grace: float = DEFAULT_SHUTDOWN_GRACE
    max_ws_message_bytes: int = DEFAULT_MAX_WS_MESSAGE_BYTES
    #: what the capture store keeps: off, metadata (default) or full bodies
    capture: str = DEFAULT_MODE
    #: JSON keys replaced with [redacted] in captured bodies, at any depth
    redact: frozenset[str] = frozenset()
    capture_ttl_hours: float = DEFAULT_TTL_HOURS

    @property
    def spawned(self) -> bool:
        return self.adapter is not None


@dataclass(frozen=True)
class Manifest:
    path: Path
    #: names the supervisor and its control socket
    name: str
    relay_url: str
    agents: tuple[AgentSpec, ...]
    #: allow a ws:// relay (development only, as --insecure-relay)
    insecure_relay: bool = False


def load(
    path: str | os.PathLike[str],
    env: dict[str, str] | None = None,
    *,
    require_keys: bool = True,
) -> Manifest:
    """Read and check a manifest, resolving each agent's key from ``env``.

    With ``require_keys=False`` (``config``, ``doctor``) an unset key is left
    empty instead of refused, so the rest of the file can still be checked."""
    path = Path(path)
    env = dict(os.environ) if env is None else env
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ManifestError(
            f"{path} not found: create it, or point at one with -f"
        ) from None
    except tomllib.TOMLDecodeError as exc:
        raise ManifestError(f"{path}: {exc}") from None
    return parse(raw, path, env, require_keys=require_keys)


def read_raw(path: str | os.PathLike[str]) -> dict[str, Any]:
    """The manifest as TOML, unchecked."""
    try:
        return tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ManifestError(f"{path}: {exc}") from None


def parse(
    raw: dict[str, Any], path: Path, env: dict[str, str], *, require_keys: bool = True
) -> Manifest:
    _no_unknown(raw, _TOP_KEYS, "the top level")
    name = raw.get("name", "default")
    if not isinstance(name, str) or not _NAME.match(name):
        raise ManifestError("name: use lowercase letters, digits, - and _")
    relay_url = raw.get("relay_url") or env.get("SPECTRAL_BRIDGE_RELAY_URL")
    relay_url = (relay_url or SPECTRAL_RELAY_URL).strip()
    insecure_relay = raw.get("insecure_relay", False)
    if not isinstance(insecure_relay, bool):
        raise ManifestError("insecure_relay must be true or false")

    defaults = raw.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ManifestError("[defaults] must be a table")
    _no_unknown(defaults, _TUNABLES, "[defaults]")

    agents_raw = raw.get("agents")
    if not isinstance(agents_raw, dict) or not agents_raw:
        raise ManifestError("no agents: add at least one [agents.<name>] table")

    agents = [
        _agent(agent_name, table, defaults, env, require_keys)
        for agent_name, table in agents_raw.items()
    ]
    _no_shared(agents)
    return Manifest(
        path=path,
        name=name,
        relay_url=relay_url,
        agents=tuple(agents),
        insecure_relay=insecure_relay,
    )


def _agent(
    name: str,
    table: Any,
    defaults: dict[str, Any],
    env: dict[str, str],
    require_keys: bool = True,
) -> AgentSpec:
    where = f"[agents.{name}]"
    if not _NAME.match(name):
        raise ManifestError(f"{where}: use lowercase letters, digits, - and _")
    if not isinstance(table, dict):
        raise ManifestError(f"{where} must be a table")
    _no_unknown(table, _AGENT_KEYS, where)

    key_env = table.get("key_env")
    if not isinstance(key_env, str) or not key_env:
        raise ManifestError(f"{where}: set key_env to the variable holding its key")
    api_key = env.get(key_env, "").strip()
    if not api_key and require_keys:
        raise ManifestError(f"{where}: {key_env} is not set")

    adapter, adapter_url = table.get("adapter"), table.get("adapter_url")
    if (adapter is None) == (adapter_url is None):
        raise ManifestError(f"{where}: set either adapter (built-in) or adapter_url")
    target, port = table.get("target"), table.get("port", 0)
    if adapter is not None:
        if adapter not in ADAPTERS:
            known = ", ".join(sorted(ADAPTERS))
            raise ManifestError(f"{where}: unknown adapter {adapter!r} ({known})")
        if not isinstance(target, str) or not target:
            raise ManifestError(f"{where}: adapter {adapter} needs a target url")
        if not isinstance(port, int) or isinstance(port, bool) or not 0 <= port <= 65535:
            raise ManifestError(f"{where}: port must be 0-65535 (0 picks a free one)")
    else:
        if not isinstance(adapter_url, str) or not adapter_url:
            raise ManifestError(f"{where}: adapter_url must be a url")
        if target is not None or "port" in table:
            raise ManifestError(
                f"{where}: target and port are for a built-in adapter, "
                "not with adapter_url"
            )

    tunables = {**defaults, **{k: v for k, v in table.items() if k in _TUNABLES}}
    request_timeout = _positive(tunables, "request_timeout", DEFAULT_REQUEST_TIMEOUT, where)
    shutdown_grace = _positive(
        tunables, "shutdown_grace", DEFAULT_SHUTDOWN_GRACE, where, zero_ok=True
    )
    max_bytes = tunables.get("max_ws_message_bytes", DEFAULT_MAX_WS_MESSAGE_BYTES)
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes < 1:
        raise ManifestError(f"{where}: max_ws_message_bytes must be a positive integer")

    capture = tunables.get("capture", DEFAULT_MODE)
    if capture not in MODES:
        raise ManifestError(f"{where}: capture must be one of {', '.join(MODES)}")
    redact = tunables.get("redact", [])
    if not isinstance(redact, list) or not all(isinstance(k, str) and k for k in redact):
        raise ManifestError(f"{where}: redact must be a list of JSON keys")
    ttl = _positive(tunables, "capture_ttl_hours", DEFAULT_TTL_HOURS, where)

    return AgentSpec(
        name=name,
        key_env=key_env,
        api_key=api_key,
        adapter=adapter,
        target=target,
        port=port if adapter is not None else 0,
        adapter_url=adapter_url,
        request_timeout=request_timeout,
        shutdown_grace=shutdown_grace,
        max_ws_message_bytes=max_bytes,
        capture=capture,
        redact=frozenset(k.lower() for k in redact),
        capture_ttl_hours=ttl,
    )


def _positive(
    table: dict[str, Any], key: str, default: float, where: str, zero_ok: bool = False
) -> float:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"{where}: {key} must be a number of seconds")
    if value < 0 or (value == 0 and not zero_ok):
        raise ManifestError(f"{where}: {key} must be positive")
    return float(value)


def _no_unknown(table: dict[str, Any], known: set[str], where: str) -> None:
    unknown = sorted(set(table) - known)
    if unknown:
        raise ManifestError(f"{where}: unknown setting {', '.join(unknown)}")


def _no_shared(agents: list[AgentSpec]) -> None:
    """Refuse two agents on one key, or one port."""
    by_key: dict[str, str] = {}
    by_port: dict[int, str] = {}
    for agent in agents:
        other = by_key.setdefault(agent.api_key, agent.name) if agent.api_key else agent.name
        if other != agent.name:
            raise ManifestError(
                f"agents {other} and {agent.name} use the same key: the relay "
                "keeps one connection per key and would drop one for the other "
                "for ever"
            )
        if agent.spawned and agent.port:
            other = by_port.setdefault(agent.port, agent.name)
            if other != agent.name:
                raise ManifestError(
                    f"agents {other} and {agent.name} both use port {agent.port}"
                )
