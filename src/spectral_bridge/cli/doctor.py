"""``doctor``: check that each agent of a ``bridge.toml`` can run, and say
how to fix what cannot.

Checks, per agent: the key variable, the relay (DNS, TCP, then the real
handshake with the agent's key: 4001 and 4002 are named), the adapter
(port, ``/health``, the target), timeouts and capture. When a supervisor
runs the fleet, its live state is used instead of a second connection with
the same key, which the relay would treat as a replacement.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import platform
import socket
import sys
import time
from importlib import metadata
from typing import Any
from urllib.parse import urlparse

import click
import httpx
import websockets
from rich.console import Console
from rich.text import Text

from spectral_bridge.cli import control
from spectral_bridge.cli.adapters import port_in_use, target_timeout_for
from spectral_bridge.cli.visuals import clean
from spectral_bridge.cli.config import manifest_option
from spectral_bridge.cli.debug import _INK, _MUTED
from spectral_bridge.cli.fleet import _DIM, _FAIL, _OK, _WARN, EXIT_USAGE
from spectral_bridge.cli.manifest import AgentSpec, Manifest, ManifestError, load
from spectral_bridge.cli.supervisor import socket_path
from spectral_bridge.client import PROTOCOL_VERSION

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"
_MARK = {OK: ("✓", _OK), WARN: ("!", _WARN), FAIL: ("✗", _FAIL), SKIP: ("·", _DIM)}


class Report:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def add(self, section: str, status: str, check: str, detail: str = "", fix: str = "") -> str:
        self.checks.append(
            {"section": section, "status": status, "check": check, "detail": detail, "fix": fix}
        )
        return status

    def count(self, status: str) -> int:
        return sum(c["status"] == status for c in self.checks)


@click.command()
@click.argument("agents", nargs=-1)
@manifest_option
@click.option("--no-relay", is_flag=True, help="Skip the relay checks (no network)")
@click.option("--strict", is_flag=True, help="Exit 2 on warnings too")
@click.option("--timeout", type=float, default=10.0, show_default=True, help="Seconds per network check")
@click.option("--json", "as_json", is_flag=True, help="Every check as JSON")
def doctor(
    agents: tuple[str, ...], manifest: str, no_relay: bool, strict: bool, timeout: float, as_json: bool
) -> None:
    """Check that the agents of a bridge.toml can run, and how to fix them.

    Exits 0 when all is well, 1 on a failure, 2 on warnings with --strict."""
    report = Report()
    _environment(report)
    try:
        loaded = load(manifest, require_keys=False)
    except ManifestError as exc:
        report.add("manifest", FAIL, f"{manifest} cannot be used", str(exc))
        _finish(report, as_json, strict)
        return
    report.add("manifest", OK, f"{loaded.path}", f"fleet {loaded.name}, {len(loaded.agents)} agent(s)")
    specs = [a for a in loaded.agents if not agents or a.name in agents]
    unknown = set(agents) - {a.name for a in loaded.agents}
    if unknown:
        raise click.UsageError(f"no agent {', '.join(sorted(unknown))} in {loaded.path}")
    live = _live_agents(loaded.name)
    reachable = False if no_relay else _relay_route(report, loaded, timeout)
    for spec in specs:
        _agent(report, loaded, spec, live.get(spec.name) if live else None, no_relay, reachable, timeout)
    _finish(report, as_json, strict)


def _finish(report: Report, as_json: bool, strict: bool) -> None:
    if as_json:
        click.echo(json.dumps({"checks": report.checks}))
    else:
        _print(report)
    if report.count(FAIL):
        sys.exit(1)
    if strict and report.count(WARN):
        sys.exit(EXIT_USAGE)


def _print(report: Report) -> None:
    console = Console(highlight=False)
    section = None
    for check in clean(report.checks):
        if check["section"] != section:
            section = check["section"]
            console.print(Text(f"\n  {section}", style=f"bold {_INK}"))
        mark, color = _MARK[check["status"]]
        line = Text(f"    {mark} ", style=f"bold {color}")
        line.append(f"{check['check']:<40} ", style=_DIM if check["status"] == SKIP else _INK)
        line.append(check["detail"], style=_MUTED if check["status"] in (OK, SKIP) else color)
        console.print(line)
        if check["fix"]:
            console.print(Text(f"      → {check['fix']}", style=_MUTED))
    fails, warns = report.count(FAIL), report.count(WARN)
    if not fails and not warns:
        console.print(Text("\n  all good", style=f"bold {_OK}"))
    else:
        parts = [f"{fails} failure{'s' * (fails != 1)}" if fails else "", f"{warns} warning{'s' * (warns != 1)}" if warns else ""]
        console.print(Text("\n  " + ", ".join(p for p in parts if p), style=f"bold {_FAIL if fails else _WARN}"))


# ── checks ────────────────────────────────────────────────────────────────────


def _environment(report: Report) -> None:
    try:
        version = metadata.version("spectral-bridge")
    except metadata.PackageNotFoundError:
        version = "unknown"
    report.add("environment", OK, f"python {platform.python_version()}, spectral-bridge {version}",
               f"protocol v{PROTOCOL_VERSION}")


def _hide_auth(url: str) -> str:
    parsed = urlparse(url)
    if parsed.username or parsed.password:
        return parsed._replace(netloc=f"…@{parsed.hostname}:{parsed.port or ''}".rstrip(":")).geturl()
    return url


def _relay_proxy(relay_url: str) -> str | None:
    """The proxy websockets will use for the relay, as it decides (the
    standard variables, NO_PROXY included)."""
    try:
        from websockets.proxy import get_proxy
        from websockets.uri import parse_uri

        return get_proxy(parse_uri(relay_url))
    except Exception:  # an older websockets, or an odd url: no proxy known
        return None


def _live_agents(fleet: str) -> dict[str, dict[str, Any]] | None:
    try:
        snapshot = control.call(socket_path(fleet), {"cmd": "snapshot"}, timeout=3)
    except (control.Unreachable, OSError, ValueError):
        return None
    return {a["name"]: a for a in snapshot.get("agents", [])}


def _relay_route(report: Report, manifest: Manifest, timeout: float) -> bool:
    """DNS and TCP to the relay; False when it cannot be reached at all."""
    url = urlparse(manifest.relay_url)
    section = "relay"
    if url.scheme not in ("ws", "wss") or not url.hostname:
        report.add(section, FAIL, "relay url", manifest.relay_url, "use wss://host/path")
        return False
    if url.scheme == "ws":
        report.add(section, WARN if not manifest.insecure_relay else OK, "plain ws://",
                   "unencrypted: development only", "" if manifest.insecure_relay else "use wss://")
    host, port = url.hostname, url.port or (443 if url.scheme == "wss" else 80)
    proxy = _relay_proxy(manifest.relay_url)
    proxied = proxy is not None
    if proxy is not None:
        report.add(section, OK, "proxy", f"{_hide_auth(proxy)}, from the environment (HTTPS_PROXY, NO_PROXY)")
    t0 = time.monotonic()
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        report.add(section, OK, f"DNS {host}", f"{addresses[0][4][0]} in {(time.monotonic() - t0) * 1000:.0f} ms")
    except OSError as exc:
        if proxied:
            report.add(section, SKIP, f"DNS {host}", "not resolvable here; the proxy resolves it")
        else:
            report.add(section, FAIL, f"DNS {host}", str(exc), "check the relay url, or set HTTPS_PROXY")
            return False
    if proxied:
        report.add(section, SKIP, f"TCP {host}:{port}", "through the proxy: see the handshake below")
        return True
    t0 = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            pass
        report.add(section, OK, f"TCP {host}:{port}", f"connected in {(time.monotonic() - t0) * 1000:.0f} ms")
    except OSError as exc:
        report.add(section, FAIL, f"TCP {host}:{port}", f"{exc}",
                   "outbound connections may be blocked: set HTTPS_PROXY, or ask to allow wss to this host")
        return False
    return True


async def _handshake(relay_url: str, key: str, timeout: float) -> tuple[str, str, str]:
    """Connect with the key, read the first frame, close at once. A request
    frame that arrives meanwhile is never acked, so the relay sends it again
    to the agent's real connection."""
    headers = {"Authorization": f"Bearer {key}", "Spectral-Bridge-Protocol": str(PROTOCOL_VERSION)}
    t0 = time.monotonic()

    async def first_frame() -> dict[str, Any]:
        async with websockets.connect(relay_url, additional_headers=headers, open_timeout=timeout) as ws:
            frame = json.loads(await ws.recv())
            await ws.close(code=1000, reason="doctor")
            return frame

    try:
        frame = await asyncio.wait_for(first_frame(), timeout)
    except websockets.ConnectionClosed as exc:
        code = exc.rcvd.code if exc.rcvd is not None else None
        if code == 4001:
            return FAIL, "key refused (4001)", "check the key in Spectral, and that it is not revoked"
        if code == 4002:
            return FAIL, f"relay speaks another protocol (4002 {exc.rcvd.reason if exc.rcvd else ''})".strip(), \
                "pip install -U spectral-bridge"
        return FAIL, f"closed before the handshake ({code})", ""
    except (TimeoutError, asyncio.TimeoutError):
        return FAIL, f"no answer in {timeout:g} s", "a proxy or firewall may hold the connection"
    except websockets.InvalidStatus as exc:
        return FAIL, f"HTTP {exc.response.status_code} instead of a WebSocket", "check the relay url and path"
    except (OSError, websockets.InvalidURI, websockets.InvalidHandshake, ValueError) as exc:
        return FAIL, str(exc) or type(exc).__name__, ""
    ms = (time.monotonic() - t0) * 1000
    if frame.get("type") != "connected":
        return FAIL, f"unexpected first frame {frame.get('type')!r}", ""
    if frame.get("protocol") != PROTOCOL_VERSION:
        return FAIL, f"relay protocol {frame.get('protocol')}, this bridge speaks {PROTOCOL_VERSION}", \
            "pip install -U spectral-bridge"
    return OK, f"accepted, protocol v{PROTOCOL_VERSION}, {ms:.0f} ms", ""


def _agent(
    report: Report,
    manifest: Manifest,
    spec: AgentSpec,
    live: dict[str, Any] | None,
    no_relay: bool,
    reachable: bool,
    timeout: float,
) -> None:
    section = f"agent {spec.name}"
    # key
    if not spec.api_key:
        report.add(section, FAIL, f"key ${spec.key_env}", "not set", f"export {spec.key_env}=<the agent's key>")
    else:
        digest = hashlib.sha256(spec.api_key.encode()).hexdigest()[-4:]
        report.add(section, OK, f"key ${spec.key_env}", f"set (sha256 …{digest})")
    # relay, as the agent
    if live is not None:
        state = live["state"]
        if state == "connected":
            report.add(section, OK, "connected (running supervisor)", f"for {live['uptime_s']:.0f} s")
        elif state == "stopped":
            report.add(section, FAIL, "stopped (running supervisor)", live.get("detail") or live.get("close_reason") or "",
                       f"fix it, then `spectral-bridge restart {spec.name}`")
        else:
            report.add(section, WARN, f"{state} (running supervisor)", live.get("detail") or "")
    elif no_relay:
        report.add(section, SKIP, "relay handshake", "--no-relay")
    elif not reachable:
        report.add(section, SKIP, "relay handshake", "the relay cannot be reached: see above")
    elif spec.api_key:
        status, detail, fix = asyncio.run(_handshake(manifest.relay_url, spec.api_key, timeout))
        report.add(section, status, "relay handshake with this key", detail, fix)
    # adapter
    if spec.adapter:
        if live is not None:
            url = live["adapter"]["url"]
            _health(report, section, url, timeout)
        elif spec.port and port_in_use(spec.port):
            report.add(section, FAIL, f"port {spec.port}", "already in use",
                       "another adapter may hold it: pick another port, or leave it out for a free one")
        else:
            report.add(section, OK, f"port {spec.port or 'picked when started'}", "free" if spec.port else "")
        _target(report, section, spec.target or "", timeout)
    else:
        _health(report, section, spec.adapter_url or "", timeout)
    # timeouts
    if spec.adapter == "pass-through":
        report.add(section, OK, "timeouts",
                   f"adapter {target_timeout_for(spec.request_timeout):g} s ← binds · bridge {spec.request_timeout:g} s")
    else:
        report.add(section, WARN, "timeouts",
                   f"bridge {spec.request_timeout:g} s; your adapter's own limit is unknown",
                   "keep the adapter's timeout under request_timeout, and answer 504 with error.type target_timeout")
    # capture
    if spec.capture == "full" and not spec.redact:
        report.add(section, WARN, "capture full, nothing redacted", "bodies are stored as they are",
                   "list sensitive keys in redact = [...]")
    else:
        report.add(section, OK, f"capture {spec.capture}",
                   f"redacting {', '.join(sorted(spec.redact))}" if spec.redact else "")


def _health(report: Report, section: str, url: str, timeout: float) -> None:
    if not url:
        report.add(section, FAIL, "adapter url", "none")
        return
    try:
        resp = httpx.get(url.rstrip("/") + "/health", timeout=timeout)
    except httpx.HTTPError as exc:
        report.add(section, FAIL, f"adapter {url}", f"not answering ({type(exc).__name__})",
                   "start the adapter, or check adapter_url")
        return
    if resp.status_code == 404:
        report.add(section, OK, f"adapter {url}", "reachable (no /health)")
    elif resp.status_code < 400:
        report.add(section, OK, f"adapter {url}", f"/health {resp.status_code} in {resp.elapsed.total_seconds() * 1000:.0f} ms")
    else:
        report.add(section, WARN, f"adapter {url}", f"/health answered {resp.status_code}")


def _target(report: Report, section: str, target: str, timeout: float) -> None:
    parsed = urlparse(target)
    if not parsed.hostname:
        report.add(section, FAIL, "target", target or "none", "set target to the base URL of the model")
        return
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    t0 = time.monotonic()
    try:
        with socket.create_connection((parsed.hostname, port), timeout=timeout):
            pass
    except OSError as exc:
        report.add(section, FAIL, f"target {target}", f"cannot connect ({exc})",
                   "is the model server running, and reachable from this machine?")
        return
    report.add(section, OK, f"target {target}", f"reachable in {(time.monotonic() - t0) * 1000:.0f} ms")


__all__ = ["doctor"]
