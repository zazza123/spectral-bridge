"""Commands for one request at a time: ``requests`` and ``trace``.

Both ask a running supervisor (``up``) through its control socket: recent
requests come from memory, older ones from the capture store.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import click
from rich.console import Console, Group
from rich.table import Table
from rich.text import Text

from spectral_bridge.cli import control
from spectral_bridge.cli.fleet import (
    _DIM,
    _FAIL,
    _OK,
    _WARN,
    _ms,
    _unreachable,
    name_option,
)
from spectral_bridge.cli.supervisor import socket_path
from spectral_bridge.cli.visuals import clean, visible

_INK, _MUTED, _ICE = "#e8eef5", "#98a4b4", "#dff2fe"
# never amber or red here: they mean waiting and failed
_SEGMENT_STYLES = [_OK, _ICE, "#a6e8da", "#3fb39b", _MUTED]

#: what each error origin means, and where to look
EXPLAIN = {
    "adapter_http": "the adapter answered with an error",
    "adapter_connect": "the adapter could not be reached: is it running?",
    "adapter_timeout": "the adapter did not answer within the bridge's timeout",
    "adapter_invalid": "the adapter answered with a body that is not JSON",
    "target_timeout": "the adapter's target did not answer in time",
    "target_connect": "the adapter could not reach its target",
    "bridge_refused": "refused by the bridge without calling the adapter "
    "(unknown path, or shutting down)",
    "frame_too_large": "the answer was over the relay's frame limit, "
    "and was replaced with a 502",
    "client_error": "a bug in spectral-bridge: see `spectral-bridge logs`",
}


def _ask(fleet: str, request: dict[str, Any]) -> dict[str, Any]:
    try:
        answer = control.call(socket_path(fleet), request, timeout=10)
    except (control.Unreachable, OSError) as exc:
        raise _unreachable(fleet) from exc
    if answer.get("ok") is False:
        message = answer["error"]
        if answer.get("ids"):
            message += "\n  " + "\n  ".join(answer["ids"][:10])
        raise click.ClickException(visible(message))
    return answer


# ── requests ──────────────────────────────────────────────────────────────────


@click.command()
@click.argument("agents", nargs=-1)
@name_option
@click.option("-e", "--errors", is_flag=True, help="Only failed requests")
@click.option(
    "-n",
    "--limit",
    type=click.IntRange(min=1),
    default=20,
    show_default=True,
    help="How many, newest first",
)
@click.option("--json", "as_json", is_flag=True, help="One JSON object per request")
def requests(
    fleet: str, agents: tuple[str, ...], errors: bool, limit: int, as_json: bool
) -> None:
    """Recent requests, newest first: what trace takes an id from."""
    answer = _ask(
        fleet,
        {"cmd": "requests", "agents": list(agents), "errors": errors, "limit": limit},
    )
    rows = answer["requests"]
    if as_json:
        for row in rows:
            click.echo(json.dumps(row))
        return
    if not rows:
        click.echo("no requests yet" + (" that failed" if errors else ""))
        return
    Console().print(_requests_table(rows))


def _requests_table(rows: list[dict[str, Any]]) -> Table:
    table = Table(box=None, pad_edge=False, header_style="bold")
    for column, justify in (
        ("TIME", "left"),
        ("AGENT", "left"),
        ("REQUEST", "left"),
        ("PATH", "left"),
        ("STATUS", "right"),
        ("ORIGIN", "left"),
        ("LATENCY", "right"),
        ("TOKENS", "right"),
    ):
        table.add_column(column, justify=justify)  # type: ignore[arg-type]
    now = time.time()
    for row in clean(rows):
        status = row["status"]
        if status is None:
            status_text = Text("…", style=_WARN)
            latency = f"{_ms((now - row['started_at']) * 1000)} so far"
        else:
            status_text = Text(str(status), style=_OK if row["ok"] else _FAIL)
            latency = _ms(_total_ms(row))
        tokens = (
            f"{row['input_tokens']}→{row['output_tokens']}"
            if row["input_tokens"] is not None
            else "-"
        )
        table.add_row(
            Text(time.strftime("%H:%M:%S", time.localtime(row["started_at"])), style=_DIM),
            Text(row["agent"]),
            Text(row["request_id"][:8], style="bold"),
            Text(row["path"].removeprefix("/v1/")),
            status_text,
            Text(row["error_origin"] or ("in flight" if status is None else "ok"),
                 style=_FAIL if row["error_origin"] else _DIM),
            latency,
            tokens,
        )
    return table


def _total_ms(row: dict[str, Any]) -> float | None:
    if row.get("finished_at") is None:
        return None
    return (row["finished_at"] - row["started_at"]) * 1000


# ── trace ─────────────────────────────────────────────────────────────────────


@click.command()
@click.argument("request_id", required=False)
@name_option
@click.option("--last", is_flag=True, help="The newest request instead of an id")
@click.option("-e", "--errors", is_flag=True, help="With --last, the newest failed one")
@click.option("--agent", help="With --last, only this agent's requests")
@click.option("-b", "--body", is_flag=True, help="Print captured bodies in full")
@click.option("--json", "as_json", is_flag=True, help="Print the trace as JSON")
def trace(
    fleet: str,
    request_id: str | None,
    last: bool,
    errors: bool,
    agent: str | None,
    body: bool,
    as_json: bool,
) -> None:
    """Everything about one request: outcome, timeouts, timing, tokens,
    bodies (when captured) and the log lines that mention it."""
    if (request_id is None) == (not last):
        raise click.UsageError("give a request id, or --last")
    if last:
        listed = _ask(
            fleet,
            {
                "cmd": "requests",
                "agents": [agent] if agent else [],
                "errors": errors,
                "limit": 1,
            },
        )["requests"]
        if not listed:
            raise click.ClickException("no requests yet" + (" that failed" if errors else ""))
        request_id = listed[0]["request_id"]
    answer = _ask(fleet, {"cmd": "trace", "id": request_id})
    if as_json:
        click.echo(json.dumps(answer, indent=2))
        return
    Console(highlight=False).print(render_trace(answer, full_bodies=body))
    if answer["record"]["status"] is not None and not answer["record"]["ok"]:
        sys.exit(1)


def render_trace(
    answer: dict[str, Any],
    *,
    full_bodies: bool = False,
    more_hint: str = "-b for all",
    body_lines: int = 12,
) -> Table:
    """The trace as a two-column grid: label, then what we know. Bodies are cut
    to ``body_lines`` unless ``full_bodies``."""
    answer = clean(answer)
    record, deadline = answer["record"], answer.get("deadline")
    grid = Table.grid(padding=(0, 3))
    grid.add_column(style=_DIM, no_wrap=True)
    grid.add_column()

    started = time.strftime("%H:%M:%S", time.localtime(record["started_at"]))
    millis = f"{record['started_at'] % 1:.3f}"[1:]
    grid.add_row(
        "request",
        Text.assemble(
            (record["request_id"], "bold"),
            ("   " + record["agent"], f"bold {_ICE}"),
            (f"   POST {record['path']}", _INK),
            (f"   {started}{millis}", _DIM),
        ),
    )
    grid.add_row("outcome", _outcome(record))
    if deadline:
        grid.add_row("", _deadline_text(deadline))
    chain = _chain(record)
    if chain is not None:
        grid.add_row("chain", chain)
    grid.add_row("", "")
    grid.add_row("timeline", _timeline(record))
    grid.add_row("tokens", _tokens(record))
    grid.add_row("", "")
    grid.add_row("request", _body(record, "request", full_bodies, more_hint, body_lines))
    grid.add_row("response", _body(record, "response", full_bodies, more_hint, body_lines))
    logs = answer.get("logs") or []
    if logs:
        lines = Text()
        for i, entry in enumerate(logs):
            style = _FAIL if entry["level"] in ("ERROR", "CRITICAL") else _WARN if entry["level"] == "WARNING" else _MUTED
            stamp = time.strftime("%H:%M:%S", time.localtime(entry["ts"]))
            lines.append(f"{stamp} {entry['source']:<7} {visible(entry['message'])}", style=style)
            if i < len(logs) - 1:
                lines.append("\n")
        grid.add_row("logs", lines)
    else:
        grid.add_row("logs", Text("no log line mentions this request", style=_DIM))
    return grid


def _outcome(record: dict[str, Any]) -> Text:
    status, origin = record["status"], record["error_origin"]
    if status is None:
        age = _ms((time.time() - record["started_at"]) * 1000)
        return Text(f"… in flight for {age}", style=_WARN)
    if record["ok"]:
        return Text.assemble((f"✓ {status}", f"bold {_OK}"), ("  answered", _MUTED))
    text = Text.assemble(
        (f"✗ {status}  {origin or 'error'}", f"bold {_FAIL}"),
        (f"   {EXPLAIN.get(origin or '', '')}", _INK),
    )
    if record.get("message"):
        text.append(f"\n{visible(record['message'])}", style=_FAIL)
    return text


def _deadline_text(deadline: dict[str, Any]) -> Text:
    bridge, adapter = deadline["bridge_s"], deadline["adapter_s"]
    text = Text()
    if adapter is not None:
        text.append(f"deadline {adapter:g} s ", style=_INK)
        text.append(f"({deadline['adapter_kind']}, binds first)", style=_WARN)
        text.append(f" · bridge {bridge:g} s", style=_DIM)
    else:
        text.append(f"deadline {bridge:g} s ", style=_INK)
        text.append("(bridge)", style=_DIM)
        text.append(
            f" · the {deadline['adapter_kind']} adapter's own limit is not known",
            style=_DIM,
        )
    return text


def _chain(record: dict[str, Any]) -> Text | None:
    previous, current = record.get("previous_response_id"), record.get("response_id")
    if not previous and not current:
        return None
    text = Text()
    text.append(visible(previous or "start"), style=_MUTED)
    text.append(" → ", style=_DIM)
    if current:
        text.append(visible(current), style=_INK)
    elif previous and record["status"] in (400, 404):
        # refused because of the id it continues from; other failures (a
        # timeout, a 500) say nothing about the chain
        text.append("broken", style=f"bold {_FAIL}")
        text.append(
            "  the adapter may not keep responses by the id it returns "
            "(previous_response_id, issue #9)",
            style=_MUTED,
        )
    elif record["status"] is None:
        text.append("waiting for the answer", style=_DIM)
    elif not record["ok"]:
        text.append("no id: the request failed", style=_DIM)
    else:
        text.append("no id returned", style=_WARN)
    return text


def _timeline(record: dict[str, Any], width: int = 40) -> Group | Text:
    total = _total_ms(record)
    adapter = record.get("adapter_ms")
    if total is None:
        return Text("still waiting for the adapter", style=_WARN)
    # an adapter's Server-Timing can exceed what we measured (clock or
    # concurrency): scale to the longest so no bar runs off the axis
    timing_sum = sum((record.get("server_timing") or {}).values())
    scale = width / max(total, adapter or 0, timing_sum, 1)
    rows: list[tuple[str, float, str, float]] = []  # label, ms, style, offset ms
    overhead = max(total - (adapter or 0), 0)
    if adapter is not None:
        rows.append(("adapter", adapter, _OK, 0.0))
        offset = 0.0
        for i, (name, ms) in enumerate((record.get("server_timing") or {}).items()):
            style = _SEGMENT_STYLES[(i + 1) % len(_SEGMENT_STYLES)]
            rows.append((f"  {name} (Server-Timing)", ms, style, offset))
            offset += ms
    rows.append(("bridge and relay", overhead, _DIM, adapter or 0.0))
    lines = []
    for label, ms, style, offset in rows:
        start = min(int(offset * scale), width - 1)
        length = max(1, min(int(round(ms * scale)), width - start))
        bar = Text(" " * start)
        bar.append("▬" * length, style=style)
        lines.append(
            Text.assemble((f"{label:<28}", _MUTED), (f"{_ms(ms):>8}  ", _INK), bar)
        )
    lines.append(Text(f"{'total':<28}{_ms(total):>8}", style=_INK))
    if not record.get("server_timing") and adapter is not None:
        lines.append(Text("no Server-Timing from the adapter: one opaque block", style=_DIM))
    return Group(*lines)


def _tokens(record: dict[str, Any]) -> Text:
    if record.get("input_tokens") is None and record.get("output_tokens") is None:
        return Text("- no usage in the answer", style=_DIM)
    return Text(
        f"{record.get('input_tokens') or 0} in → {record.get('output_tokens') or 0} out",
        style=_INK,
    )


def _body(
    record: dict[str, Any], which: str, full: bool, more_hint: str, keep: int = 12
) -> Text:
    size = record.get(f"{which}_bytes")
    head = Text(f"{_size(size)}  ", style=_INK) if size else Text()
    body = record.get(f"{which}_body")
    if body is None:
        mode = record.get("capture", "metadata")
        head.append(
            f"not captured (capture = {mode}); set capture = \"full\" for this "
            "agent in bridge.toml to keep bodies",
            style=_DIM,
        )
        return head
    text = json.dumps(body, indent=2, ensure_ascii=False)
    lines = text.splitlines()
    if not full and len(lines) > keep:
        more = f"{len(lines) - keep} more lines" if keep else f"{len(lines)} lines of JSON"
        lines = [*lines[:keep], f"… {more}: {more_hint}"]
    style = _FAIL if which == "response" and not record.get("ok", True) else _INK
    head.append(visible("\n".join(lines)), style=style)
    redacted = record.get("redacted")
    if which == "request" and redacted:
        head.append(f"\n{redacted} field{'s' if redacted > 1 else ''} redacted", style=_WARN)
    return head


def _size(value: int | None) -> str:
    if not value:
        return "-"
    if value < 1024:
        return f"{value} B"
    return f"{value / 1024:.1f} KiB" if value < 1024 * 1024 else f"{value / 1048576:.1f} MiB"
