"""Commands for several agents at once: ``up``, ``ps``, ``logs`` and ``down``.

``up`` runs a supervisor for the agents of a ``bridge.toml``; the others talk
to it through its control socket, so they work from any terminal, while it
runs in the foreground elsewhere or detached.

Exit codes, for scripts: 0 every agent connected (or, for ``down``, stopped),
1 an agent is not connected, 2 a usage or manifest error, 3 no supervisor
answers.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.table import Table
from rich.text import Text

from spectral_bridge.cli import control
from spectral_bridge.cli.manifest import DEFAULT_MANIFEST, ManifestError, load
from spectral_bridge.cli.supervisor import (
    STOPPED,
    Supervisor,
    SupervisorError,
    socket_dir,
    socket_path,
)
from spectral_bridge.cli.visuals import clean, visible

EXIT_NOT_CONNECTED = 1
EXIT_USAGE = 2
EXIT_UNREACHABLE = 3

# the site palette also used by the monitor: red only for what failed
_OK, _WARN, _FAIL, _DIM = "#72e3c9", "#f5b445", "#f26b6b", "#6f7f96"
_STATE_STYLE = {
    "connected": ("●", _OK),
    "connecting": ("◌", _WARN),
    "reconnecting": ("◑", _WARN),
    "starting": ("◌", _WARN),
    "draining": ("◐", _WARN),
    "closed": ("○", _DIM),
    STOPPED: ("■", _FAIL),
}
_FIX = {
    "authentication": "key refused: check {key_env}",
    "protocol_version": "relay speaks another protocol: upgrade spectral-bridge",
    "frame_too_large": "a frame was over max_ws_message_bytes",
    "error": "crashed: see `spectral-bridge logs {name}`",
}

name_option = click.option(
    "--name",
    "fleet",
    default="default",
    show_default=True,
    help="Which supervisor: the name set in its manifest",
)


def _load(manifest: str):
    try:
        return load(manifest)
    except ManifestError as exc:
        raise click.UsageError(str(exc)) from exc


def _snapshot(fleet: str) -> dict[str, Any]:
    try:
        return control.call(socket_path(fleet), {"cmd": "snapshot"})
    except (control.Unreachable, OSError) as exc:
        raise _unreachable(fleet) from exc


def _unreachable(fleet: str) -> click.ClickException:
    exc = click.ClickException(
        f"no supervisor named {fleet!r} is running: start one with "
        "`spectral-bridge up`"
    )
    exc.exit_code = EXIT_UNREACHABLE
    return exc


def _exit_code(snapshot: dict[str, Any]) -> int:
    states = {agent["state"] for agent in snapshot["agents"]}
    return 0 if states == {"connected"} else EXIT_NOT_CONNECTED


# ── up ────────────────────────────────────────────────────────────────────────


@click.command()
@click.option(
    "-f",
    "--file",
    "manifest",
    default=DEFAULT_MANIFEST,
    show_default=True,
    help="The manifest listing the agents",
)
@click.option(
    "-d",
    "--detach",
    is_flag=True,
    help="Run in the background; follow it with ps, logs and down",
)
@click.option(
    "--wait",
    "wait_s",
    type=click.FloatRange(min=0),
    default=30.0,
    show_default=True,
    help="With --detach, seconds to wait for every agent to connect",
)
def up(manifest: str, detach: bool, wait_s: float) -> None:
    """Start every agent in the manifest, and supervise them."""
    spec = _load(manifest)
    if detach:
        _detach(spec, manifest, wait_s)
        return

    supervisor = Supervisor(spec)
    try:
        asyncio.run(supervisor.run())
    except SupervisorError as exc:
        raise click.ClickException(str(exc)) from exc
    except KeyboardInterrupt:
        pass
    stopped = supervisor.stopped_on_their_own
    if stopped:
        names = ", ".join(a.spec.name for a in stopped)
        exc = click.ClickException(f"stopped on their own: {names}")
        exc.exit_code = EXIT_NOT_CONNECTED
        raise exc


def _detach(spec, manifest: str, wait_s: float) -> None:
    path = socket_path(spec.name)
    try:
        control.call(path, {"cmd": "snapshot"}, timeout=2)
    except (control.Unreachable, OSError):
        pass
    else:
        raise click.ClickException(
            f"a supervisor named {spec.name!r} is already running: "
            "`spectral-bridge down` first, or set another name in the manifest"
        )
    log_file = _state_dir() / f"{spec.name}.log"
    with open(log_file, "ab") as out:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "spectral_bridge.cli.main",
                "up",
                "-f",
                str(Path(manifest).resolve()),
            ],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "COLUMNS": "160"},
        )

    deadline = time.monotonic() + wait_s
    snapshot = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise click.ClickException(
                f"the supervisor exited with code {proc.returncode}: see {log_file}"
            )
        try:
            snapshot = control.call(path, {"cmd": "snapshot"}, timeout=2)
        except (control.Unreachable, OSError):
            snapshot = None
        if snapshot and all(
            a["state"] in ("connected", STOPPED) for a in snapshot["agents"]
        ):
            break
        time.sleep(0.3)

    console = Console()
    if snapshot is None:
        raise click.ClickException(
            f"the supervisor did not answer within {wait_s:g}s: see {log_file}"
        )
    console.print(_ps_table(snapshot))
    console.print(
        Text.assemble(
            ("detached", "bold"),
            (f" (pid {proc.pid}, log {log_file}); follow with ", _DIM),
            ("spectral-bridge logs -f", "bold"),
            (", stop with ", _DIM),
            ("spectral-bridge down", "bold"),
        )
    )
    code = _exit_code(snapshot)
    if code:
        sys.exit(code)


def _state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    path = Path(base) / "spectral-bridge"
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


# ── ps ────────────────────────────────────────────────────────────────────────


@click.command()
@name_option
@click.option("--json", "as_json", is_flag=True, help="Print the snapshot as JSON")
def ps(fleet: str, as_json: bool) -> None:
    """One row per agent: state, traffic, latency, errors."""
    snapshot = _snapshot(fleet)
    if as_json:
        click.echo(json.dumps(snapshot, indent=2))
    else:
        Console().print(_ps_table(snapshot))
    code = _exit_code(snapshot)
    if code:
        sys.exit(code)


def _ps_table(snapshot: dict[str, Any]) -> Table:
    snapshot = clean(snapshot)
    table = Table(box=None, pad_edge=False, header_style="bold")
    for column, justify in (
        ("", "left"),
        ("AGENT", "left"),
        ("STATE", "left"),
        ("ADAPTER", "left"),
        ("UPTIME", "right"),
        ("REQ/MIN", "right"),
        ("IN FLIGHT", "right"),
        ("P95", "right"),
        ("ERR 5M", "right"),
        ("LAST ERROR", "left"),
    ):
        table.add_column(column, justify=justify)  # type: ignore[arg-type]
    order = {STOPPED: 0, "reconnecting": 1, "connecting": 2, "starting": 2}
    agents = sorted(snapshot["agents"], key=lambda a: (order.get(a["state"], 3), a["name"]))
    for agent in agents:
        glyph, style = _STATE_STYLE.get(agent["state"], ("?", _DIM))
        adapter = agent["adapter"]
        where = adapter["url"].removeprefix("http://")
        restarts = adapter["restarts"]
        if restarts:
            where += f" ({restarts} restart{'s' if restarts > 1 else ''})"
        share = (
            agent["errors_window"] / agent["requests_window"]
            if agent["requests_window"]
            else 0.0
        )
        table.add_row(
            Text(glyph, style=style),
            Text(agent["name"], style="bold"),
            Text(agent["state"], style=style),
            f"{adapter['kind']} {where}",
            _duration(agent["uptime_s"]),
            str(agent["req_per_min"]),
            str(agent["in_flight"]),
            _ms(agent["p95_ms"]),
            Text(f"{share:.1%}", style=_FAIL if share >= 0.02 else ""),
            _last_error(agent),
        )
    return table


def _last_error(agent: dict[str, Any]) -> Text:
    if agent["state"] == STOPPED:
        fix = _FIX.get(agent["close_reason"] or "", agent["detail"] or "")
        return Text(fix.format(key_env=agent["key_env"], name=agent["name"]), style=_FAIL)
    last = agent["last_error"]
    if not last:
        return Text("-", style=_DIM)
    ago = _duration(time.time() - last["at"]) if last["at"] else "?"
    return Text.assemble(
        (f"{ago} ago ", _DIM),
        (f"{last['status']} {last['origin'] or ''}", _FAIL),
    )


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


def _ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.0f}ms" if value < 1000 else f"{value / 1000:.1f}s"


# ── logs ──────────────────────────────────────────────────────────────────────


@click.command()
@click.argument("agents", nargs=-1)
@name_option
@click.option("-f", "--follow", is_flag=True, help="Keep printing new lines")
@click.option(
    "-n",
    "--lines",
    type=click.IntRange(min=0),
    default=100,
    show_default=True,
    help="How many past lines to print first",
)
@click.option("--json", "as_json", is_flag=True, help="One JSON object per line")
def logs(fleet: str, agents: tuple[str, ...], follow: bool, lines: int, as_json: bool) -> None:
    """The fleet's logs, bridge and adapter interleaved, for some or all agents."""
    request = {"cmd": "logs", "agents": list(agents), "lines": lines, "follow": follow}
    console = Console(highlight=False)
    try:
        for entry in control.stream(
            socket_path(fleet), request, timeout=None if follow else 5.0
        ):
            if entry.get("ok") is False:
                raise click.UsageError(entry.get("error", "refused"))
            if as_json:
                click.echo(json.dumps(entry))
            else:
                console.print(_log_line(entry))
    except (control.Unreachable, FileNotFoundError, ConnectionRefusedError) as exc:
        raise _unreachable(fleet) from exc
    except KeyboardInterrupt:
        pass


def _log_line(entry: dict[str, Any]) -> Text:
    entry = clean(entry)
    level = entry["level"]
    style = _FAIL if level in ("ERROR", "CRITICAL") else _WARN if level == "WARNING" else ""
    who = entry["agent"] or "supervisor"
    side = "" if entry["source"] == "supervisor" else f" {entry['source']}"
    return Text.assemble(
        (time.strftime("%H:%M:%S ", time.localtime(entry["ts"])), _DIM),
        (f"{who}{side}".ljust(24), "bold"),
        ("| ", _DIM),
        (entry["message"], style),
    )


# ── down ──────────────────────────────────────────────────────────────────────


@click.command()
@name_option
@click.option(
    "--timeout",
    type=click.FloatRange(min=0),
    default=60.0,
    show_default=True,
    help="Seconds to wait for the agents to drain and the supervisor to exit",
)
def down(fleet: str, timeout: float) -> None:
    """Drain every agent and stop the supervisor."""
    path = socket_path(fleet)
    try:
        control.call(path, {"cmd": "down"})
    except (control.Unreachable, OSError) as exc:
        raise _unreachable(fleet) from exc
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not path.exists():
            click.echo(f"{fleet}: stopped")
            return
        time.sleep(0.2)
    raise click.ClickException(
        f"{fleet} is still draining after {timeout:g}s: "
        "run `spectral-bridge down` again to stop it at once"
    )


# ── drain, restart ────────────────────────────────────────────────────────────


def _agent_command(fleet: str, cmd: str, agent: str) -> dict[str, Any]:
    try:
        answer = control.call(socket_path(fleet), {"cmd": cmd, "agent": agent})
    except (control.Unreachable, OSError) as exc:
        raise _unreachable(fleet) from exc
    if not answer.get("ok"):
        raise click.ClickException(visible(answer.get("error") or f"{cmd} refused"))
    return answer


@click.command()
@click.argument("agent")
@name_option
def drain(fleet: str, agent: str) -> None:
    """Let one agent finish what is in flight, then disconnect it.

    The others keep running; `restart AGENT` reconnects it."""
    answer = _agent_command(fleet, "drain", agent)
    click.echo(f"{agent}: draining, {answer['in_flight']} in flight")


@click.command()
@click.argument("agent")
@name_option
def restart(fleet: str, agent: str) -> None:
    """Drain one agent, restart its adapter if spawned, and reconnect it.

    Also starts an agent that was drained or had stopped."""
    answer = _agent_command(fleet, "restart", agent)
    waiting = f", after {answer['in_flight']} in flight" if answer["in_flight"] else ""
    click.echo(f"{agent}: restarting{waiting}")


__all__ = ["down", "drain", "logs", "ps", "restart", "socket_dir", "up"]
