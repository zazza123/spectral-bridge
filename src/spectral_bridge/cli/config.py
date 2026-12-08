"""``config show`` and ``config check``: what each agent of a ``bridge.toml``
will run with, and where every value comes from.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.table import Table
from rich.text import Text

from spectral_bridge.cli.adapters import target_timeout_for
from spectral_bridge.cli.debug import _ICE, _INK, _MUTED
from spectral_bridge.cli.fleet import _DIM, _FAIL, _OK, _WARN, EXIT_USAGE
from spectral_bridge.cli.manifest import (
    DEFAULT_MANIFEST,
    AgentSpec,
    Manifest,
    ManifestError,
    load,
    read_raw,
)

_HEADER = re.compile(r"^\s*\[\s*([^\]]+?)\s*\]\s*(#.*)?$")
_KEY = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*=")

manifest_option = click.option(
    "-f",
    "--file",
    "manifest",
    default=DEFAULT_MANIFEST,
    show_default=True,
    help="The manifest",
)


def key_lines(path: Path) -> dict[tuple[str, str], int]:
    """(table, key) → line number, for keys set in the file. The top level
    is table ""; agents are "agents.NAME"."""
    lines: dict[tuple[str, str], int] = {}
    table = ""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return lines
    for number, line in enumerate(text.splitlines(), 1):
        header = _HEADER.match(line)
        if header:
            table = header.group(1).replace('"', "").replace("'", "")
            continue
        key = _KEY.match(line)
        if key:
            lines.setdefault((table, key.group(1)), number)
    return lines


def resolve(manifest: Manifest, spec: AgentSpec, raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Every setting of one agent: value, where it comes from, and a note."""
    lines = key_lines(manifest.path)
    table = f"agents.{spec.name}"
    agent_raw = (raw.get("agents") or {}).get(spec.name) or {}
    defaults_raw = raw.get("defaults") or {}
    name = manifest.path.name

    def source(key: str) -> str:
        if key in agent_raw:
            return f"{name}:{lines.get((table, key), '?')}"
        if key in defaults_raw:
            return f"{name}:{lines.get(('defaults', key), '?')} [defaults]"
        return "default"

    rows: list[dict[str, Any]] = []

    def add(key: str, value: Any, src: str, note: str = "", level: str = "") -> None:
        rows.append({"setting": key, "value": value, "from": src, "note": note, "level": level})

    key_set = bool(spec.api_key)
    add(
        "key",
        f"${spec.key_env}",
        source("key_env"),
        "set in the environment" if key_set else f"{spec.key_env} is not set",
        "ok" if key_set else "fail",
    )
    if spec.adapter:
        add("adapter", spec.adapter, source("adapter"), "spawned and restarted by up")
        add("target", spec.target, source("target"))
        add("port", spec.port or "a free one", source("port"))
    else:
        add("adapter_url", spec.adapter_url, source("adapter_url"), "run by you")
    add("request_timeout", f"{spec.request_timeout:g} s", source("request_timeout"))
    if spec.adapter == "pass-through":
        add(
            "adapter timeout",
            f"{target_timeout_for(spec.request_timeout):g} s",
            "pass-through: request_timeout minus min(5 s, 10 %)",
            "binds first: a slow target answers 504 target_timeout",
        )
    else:
        add(
            "adapter timeout",
            "unknown",
            "your adapter",
            "keep it under request_timeout, or the bridge reports adapter_timeout",
            "warn" if not spec.adapter else "",
        )
    add("shutdown_grace", f"{spec.shutdown_grace:g} s", source("shutdown_grace"))
    add("max_ws_message_bytes", spec.max_ws_message_bytes, source("max_ws_message_bytes"))
    capture_note = {
        "off": "nothing is stored",
        "metadata": "status, timings, tokens; no bodies",
        "full": "bodies too, after redaction",
    }[spec.capture]
    add("capture", spec.capture, source("capture"), capture_note)
    redact = ", ".join(sorted(spec.redact)) or "-"
    unredacted = spec.capture == "full" and not spec.redact
    add(
        "redact",
        redact,
        source("redact"),
        "bodies are stored as they are: list the keys to blank" if unredacted else "",
        "warn" if unredacted else "",
    )
    add("capture_ttl_hours", f"{spec.capture_ttl_hours:g} h", source("capture_ttl_hours"))
    return rows


def _load(manifest: str) -> tuple[Manifest, dict[str, Any]]:
    try:
        return load(manifest, require_keys=False), read_raw(manifest)
    except ManifestError as exc:
        raise click.UsageError(str(exc)) from exc


@click.group()
def config() -> None:
    """What a bridge.toml resolves to: show, check."""


@config.command()
@click.argument("agents", nargs=-1)
@manifest_option
@click.option("--json", "as_json", is_flag=True, help="As JSON")
def show(agents: tuple[str, ...], manifest: str, as_json: bool) -> None:
    """Each agent's settings, with the line or default they come from."""
    loaded, raw = _load(manifest)
    specs = _pick(loaded, agents)
    resolved = {spec.name: resolve(loaded, spec, raw) for spec in specs}
    if as_json:
        click.echo(json.dumps({
            "manifest": str(loaded.path),
            "name": loaded.name,
            "relay_url": loaded.relay_url,
            "agents": resolved,
        }, default=str))
        return
    console = Console(highlight=False)
    console.print(Text.assemble(
        ("fleet ", _DIM), (loaded.name, f"bold {_INK}"), ("   relay ", _DIM), (loaded.relay_url, _INK),
        ("   (insecure ws allowed)" if loaded.insecure_relay else "", _WARN),
    ))
    for name, rows in resolved.items():
        table = Table(box=None, pad_edge=False, padding=(0, 3), header_style=f"bold {_MUTED}")
        for column in ("SETTING", "VALUE", "FROM", ""):
            table.add_column(column)
        for row in rows:
            style = {"ok": _OK, "warn": _WARN, "fail": _FAIL}.get(row["level"], _MUTED)
            mark = {"ok": "✓ ", "warn": "! ", "fail": "✗ "}.get(row["level"], "")
            table.add_row(
                Text(row["setting"], style=_ICE),
                Text(str(row["value"]), style=_INK),
                Text(row["from"], style=_DIM),
                Text(mark + row["note"], style=style),
            )
        console.print(Text(f"\n{name}", style=f"bold {_INK}"))
        console.print(table)


@config.command()
@manifest_option
def check(manifest: str) -> None:
    """Check the manifest without starting anything: exit 0 if it can run,
    2 if not (keys unset, bad values)."""
    try:
        loaded = load(manifest)
    except ManifestError as exc:
        click.echo(Text(f"✗ {exc}").plain, err=True)
        sys.exit(EXIT_USAGE)
    click.echo(f"✓ {loaded.path}: {len(loaded.agents)} agent(s), fleet {loaded.name}")


def _pick(manifest: Manifest, names: tuple[str, ...]) -> list[AgentSpec]:
    by_name = {a.name: a for a in manifest.agents}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise click.UsageError(f"no agent {', '.join(unknown)} in {manifest.path}")
    return [by_name[n] for n in names] if names else list(manifest.agents)


__all__ = ["check", "config", "key_lines", "manifest_option", "resolve", "show"]
