"""``replay`` and ``diff``: send captured requests to an adapter again, and
compare the answers.

Replay talks to the adapter directly, never through the relay, so nothing
reaches the platform twice (PROTOCOL.md §2.5 is not at stake). Each request
carries ``X-Spectral-Replay: 1``, so an agent with real side effects (a
booking tool) can skip them. A Responses turn is replayed after the turns it
continues from, with ``previous_response_id`` remapped to the ids the adapter
returns now: replaying turn 3 alone fails on any adapter that keeps state.

Each replay is saved as a run (``rpl_…``) next to the capture store, so
``diff`` can compare it with the live answers or with another run.
"""

from __future__ import annotations

import copy
import difflib
import json
import os
import secrets
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import click
import httpx
from rich.console import Console
from rich.table import Table
from rich.text import Text

from spectral_bridge.cli import control
from spectral_bridge.cli.capture import state_dir
from spectral_bridge.cli.debug import _ICE, _INK, _MUTED, _ask
from spectral_bridge.cli.fleet import _DIM, _FAIL, _OK, _WARN, _ms, _unreachable, name_option
from spectral_bridge.cli.send import _post, _reply_text
from spectral_bridge.cli.supervisor import socket_path
from spectral_bridge.cli.visuals import clean, visible
from spectral_bridge.client import ADAPTER_CHAT_PATH

REPLAY_HEADER = "X-Spectral-Replay"


def runs_dir(fleet: str) -> Path:
    return state_dir() / fleet / "replays"


def save_run(fleet: str, run: dict[str, Any]) -> Path:
    folder = runs_dir(fleet)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / f"{run['id']}.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(run, fh, ensure_ascii=False)
    return path


def load_run(fleet: str, run_id: str | None) -> dict[str, Any]:
    """A saved run by id or prefix; the newest one without an id."""
    folder = runs_dir(fleet)
    paths = sorted(folder.glob("rpl_*.json"), key=lambda p: p.stat().st_mtime) if folder.exists() else []
    if run_id:
        paths = [p for p in paths if p.stem.startswith(run_id)]
        if len(paths) > 1:
            names = ", ".join(p.stem for p in paths[:10])
            raise click.ClickException(f"{len(paths)} runs start with {run_id}: {names}")
    if not paths:
        raise click.ClickException(
            f"no replay run {run_id or 'yet'} for {fleet!r}: make one with `spectral-bridge replay`"
        )
    return json.loads(paths[-1].read_text(encoding="utf-8"))


# ── replay ────────────────────────────────────────────────────────────────────


@click.command()
@click.argument("ids", nargs=-1)
@name_option
@click.option("--last", is_flag=True, help="The newest request (with -e, the newest failure)")
@click.option("-e", "--errors", is_flag=True, help="Failed requests only")
@click.option(
    "-n",
    "--limit",
    type=click.IntRange(min=1),
    default=None,
    help="With -e: how many of the newest failures (default 20)",
)
@click.option("--agent", "agents", multiple=True, help="Pick requests of this agent only")
@click.option("--to", "to_agent", help="Send to this agent's adapter instead (another version)")
@click.option("--adapter-url", help="Send to this adapter URL instead")
@click.option("--timeout", type=float, default=None, help="Seconds per request (default: the agent's)")
@click.option("--json", "as_json", is_flag=True, help="Print the saved run as JSON")
def replay(
    ids: tuple[str, ...],
    fleet: str,
    last: bool,
    errors: bool,
    limit: int | None,
    agents: tuple[str, ...],
    to_agent: str | None,
    adapter_url: str | None,
    timeout: float | None,
    as_json: bool,
) -> None:
    """Send captured requests to the adapter again, never through the relay.

    \b
      replay 3f9c                  one request, by id or prefix
      replay --last -e             the newest failure
      replay -e -n 50 --to v2      the 50 newest failures, to another agent

    Needs the request bodies: capture = "full" for the agent in bridge.toml.
    Exits 1 if any replayed request fails."""
    if not ids and not last and not errors:
        raise click.UsageError("give request ids, --last, or -e")
    if to_agent and adapter_url:
        raise click.UsageError("give --to or --adapter-url, not both")
    snapshot = _snapshot(fleet)
    by_name = {a["name"]: a for a in snapshot["agents"]}
    for name in (*agents, *([to_agent] if to_agent else [])):
        if name not in by_name:
            raise click.UsageError(f"no agent {name} in supervisor {fleet!r}")

    wanted = list(ids) or _pick(fleet, list(agents), errors, 1 if last else (limit or 20))
    if not wanted:
        click.echo("nothing to replay" + (": no failed requests" if errors else ""))
        return
    traces = [_ask(fleet, {"cmd": "trace", "id": rid}) for rid in wanted]

    console = Console(highlight=False, stderr=as_json)
    run = _replay(fleet, traces, by_name, to_agent, adapter_url, timeout, console)
    path = save_run(fleet, run)
    if as_json:
        click.echo(json.dumps(run, ensure_ascii=False))
    else:
        _print_summary(console, run, path)
    if any(not item["replay"]["ok"] for item in run["items"] if item["replay"]):
        sys.exit(1)


def _snapshot(fleet: str) -> dict[str, Any]:
    try:
        return control.call(socket_path(fleet), {"cmd": "snapshot"})
    except (control.Unreachable, OSError) as exc:
        raise _unreachable(fleet) from exc


def _pick(fleet: str, agents: list[str], errors: bool, limit: int) -> list[str]:
    answer = _ask(fleet, {"cmd": "requests", "agents": agents, "errors": errors, "limit": limit * 4})
    done = [r for r in answer["requests"] if r["status"] is not None]
    return [r["request_id"] for r in done[:limit]]


def _replay(
    fleet: str,
    traces: list[dict[str, Any]],
    by_name: dict[str, dict[str, Any]],
    to_agent: str | None,
    adapter_url: str | None,
    timeout: float | None,
    console: Console,
) -> dict[str, Any]:
    """Replay each traced request after its captured conversation prefix."""
    plan: list[tuple[dict[str, Any], bool]] = []  # (record, is a prefix turn)
    planned: set[str] = set()
    notes: list[str] = []
    for answer in traces:
        record = answer["record"]
        missing = [t for t in answer.get("chain", []) if not t["found"]]
        if missing:
            notes.append(
                f"{record['request_id'][:12]}: an earlier turn ({missing[0]['response_id']}) is not in "
                "memory or the capture store; replayed without it, a stateful adapter may refuse it"
            )
        for turn in answer.get("chain", []):
            if turn["found"] and turn["request_id"] not in planned:
                prefix = _ask(fleet, {"cmd": "trace", "id": turn["request_id"]})["record"]
                plan.append((prefix, True))
                planned.add(turn["request_id"])
        if record["request_id"] not in planned:
            plan.append((record, False))
            planned.add(record["request_id"])
        else:  # it was a prefix of an earlier one: count it as asked for
            plan = [(r, p and r["request_id"] != record["request_id"]) for r, p in plan]

    first_agent = plan[0][0].get("agent", "") if plan else ""
    target_name = to_agent or first_agent
    target_agent = by_name.get(target_name)
    base = (adapter_url or (target_agent or {}).get("adapter", {}).get("url") or "").rstrip("/")
    if not base:
        raise click.UsageError(f"no adapter URL for {target_name}: give --adapter-url")
    seconds = timeout or float((target_agent or {}).get("request_timeout") or 600)

    items: list[dict[str, Any]] = []
    run: dict[str, Any] = {
        "id": f"rpl_{time.strftime('%m%d')}{secrets.token_hex(2)}",
        "fleet": fleet,
        "created_at": time.time(),
        "target": {"agent": None if adapter_url else target_name, "url": base},
        "notes": notes,
        "items": items,
    }
    if not adapter_url:
        console.print(Text.assemble(
            (f"replaying {sum(not p for _, p in plan)} request(s)", f"bold {_INK}"),
            (f" → {target_name} ({base}, {REPLAY_HEADER}: 1", _DIM),
            (f", {sum(p for _, p in plan)} earlier turn(s) first)" if any(p for _, p in plan) else ")", _DIM),
        ))
    remap: dict[str, str] = {}
    with httpx.Client(timeout=seconds) as http:
        for record, is_prefix in plan:
            body = record.get("request_body")
            item: dict[str, Any] = {"original": record, "prefix": is_prefix, "replay": None, "skipped": None}
            if body is None:
                item["skipped"] = (
                    f"body not captured (capture = {record.get('capture', 'metadata')}): "
                    'set capture = "full" for this agent'
                )
                items.append(item)
                continue
            body = copy.deepcopy(body)
            previous = body.get("previous_response_id") if isinstance(body, dict) else None
            if previous and previous in remap:
                body["previous_response_id"] = remap[previous]
            path = record.get("path") or ADAPTER_CHAT_PATH
            result = _post(http, base + path, body, prefix="rpl", headers={REPLAY_HEADER: "1"})
            if record.get("response_id") and result.get("response_id"):
                remap[record["response_id"]] = result["response_id"]
            item["replay"] = result
            item["sent_body"] = body
            items.append(item)
    return run


def outcome(item: dict[str, Any]) -> str:
    """fixed, still (same failure), different (another failure), broke (was
    ok, now fails), ok (ok then and now), skipped."""
    if item["replay"] is None:
        return "skipped"
    before, after = item["original"], item["replay"]
    if after["ok"]:
        return "ok" if before.get("ok") else "fixed"
    if before.get("ok"):
        return "broke"
    same = before.get("status") == after["status"] and (before.get("error_origin") or "adapter_http") == (
        after.get("origin") or "adapter_http"
    )
    return "still" if same else "different"


_MARKS = {
    "fixed": ("✓", _OK, "now {status}"),
    "ok": ("✓", _OK, "still {status}"),
    "still": ("✗", _FAIL, "still {status} {origin}"),
    "different": ("≠", _WARN, "different error: {status} {origin}"),
    "broke": ("✗", _FAIL, "was ok, now {status} {origin}"),
    "skipped": ("·", _DIM, "skipped"),
}


def _print_summary(console: Console, run: dict[str, Any], path: Path) -> None:
    run = clean(run)
    for item in run["items"]:
        record, result = item["original"], item["replay"]
        kind = outcome(item)
        mark, color, template = _MARKS[kind]
        line = Text(f"  {mark} ", style=f"bold {color}")
        line.append(f"{record['request_id'][:12]:<12}  ", style=_ICE)
        if item["prefix"]:
            line.append("earlier turn  ", style=_DIM)
        if result is None:
            line.append(item["skipped"], style=_DIM)
        else:
            line.append(
                template.format(status=result["status"], origin=result.get("origin") or ""),
                style=color if kind != "ok" else _INK,
            )
            line.append(f"  {_ms(result['ms'])}", style=_MUTED)
            was = f"was {record.get('status')} {record.get('error_origin') or ''}".rstrip()
            line.append(f"   {was}", style=_DIM)
            if result.get("message") and not result["ok"]:
                line.append(f"\n      {result['message']}", style=_FAIL)
        console.print(line)
    for note in run["notes"]:
        console.print(Text(f"  ! {note}", style=_WARN))
    counts: dict[str, int] = {}
    for item in run["items"]:
        if not item["prefix"]:
            counts[outcome(item)] = counts.get(outcome(item), 0) + 1
    summary = Text("\n  ")
    for kind, label in (("fixed", "fixed"), ("ok", "ok"), ("still", "still failing"),
                        ("different", "different error"), ("broke", "now failing"), ("skipped", "skipped")):
        if counts.get(kind):
            summary.append(f"{counts[kind]} {label}   ", style=_MARKS[kind][1])
    summary.rstrip()
    console.print(summary)
    console.print(Text.assemble(
        ("  saved as ", _DIM), (run["id"], f"bold {_ICE}"),
        ("\n  compare: ", _DIM), (f"spectral-bridge diff {run['id']}", _ICE),
    ))


# ── diff ──────────────────────────────────────────────────────────────────────


@click.command()
@click.argument("run_id", required=False)
@click.argument("other", required=False)
@name_option
@click.option("--request", "request_id", help="Show one request's answers side by side (unified diff)")
@click.option("--json", "as_json", is_flag=True, help="The comparison as JSON")
def diff(fleet: str, run_id: str | None, other: str | None, request_id: str | None, as_json: bool) -> None:
    """Compare a replay run with the live answers, or with another run.

    \b
      diff                          the newest run against the live answers
      diff rpl_1208a1               that run against the live answers
      diff rpl_1208a1 rpl_1208b2    two runs (say, two versions of an agent)
      diff rpl_1208a1 --request 3f9c   one answer, line by line
    """
    run = load_run(fleet, run_id)
    left_name, right_name = "live", run["id"]
    pairs: list[tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]] = []
    if other:
        other_run = load_run(fleet, other)
        left_name, right_name = run["id"], other_run["id"]
        theirs = {i["original"]["request_id"]: i for i in other_run["items"] if not i["prefix"]}
        for item in run["items"]:
            if not item["prefix"] and item["original"]["request_id"] in theirs:
                mine = theirs[item["original"]["request_id"]]
                pairs.append((item["original"], _side(item["replay"]), _side(mine["replay"])))
    else:
        for item in run["items"]:
            if not item["prefix"]:
                pairs.append((item["original"], _side_live(item["original"]), _side(item["replay"])))
    if not pairs:
        raise click.ClickException("no request in common to compare")

    if request_id:
        _diff_one(pairs, request_id, left_name, right_name)
        return
    table = _stats(pairs)
    kinds = [_compare(a, b) for _, a, b in pairs]
    if as_json:
        click.echo(json.dumps({
            "left": left_name,
            "right": right_name,
            "stats": table,
            "requests": [
                {"request_id": o["request_id"], "change": k} for (o, _, _), k in zip(pairs, kinds)
            ],
        }))
        return
    _print_diff(left_name, right_name, table, pairs, kinds)


def _side(result: dict[str, Any] | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "status": result["status"],
        "ok": result["ok"],
        "origin": result.get("origin"),
        "ms": result["ms"],
        "output_tokens": result.get("output_tokens"),
        "server_timing": result.get("server_timing") or {},
        "body": result.get("body"),
        "captured": True,
    }


def _side_live(record: dict[str, Any]) -> dict[str, Any]:
    finished = record.get("finished_at")
    return {
        "status": record.get("status"),
        "ok": record.get("ok"),
        "origin": record.get("error_origin"),
        "ms": (finished - record["started_at"]) * 1000 if finished else None,
        "output_tokens": record.get("output_tokens"),
        "server_timing": record.get("server_timing") or {},
        "body": record.get("response_body"),
        "captured": record.get("response_body") is not None,
    }


def _compare(a: dict[str, Any] | None, b: dict[str, Any] | None) -> str:
    """same, changed (another answer), fixed, new error, still failing,
    unknown (an answer was not captured or not replayed)."""
    if a is None or b is None:
        return "unknown"
    if not a["ok"] and b["ok"]:
        return "fixed"
    if a["ok"] and not b["ok"]:
        return "new error"
    if not a["ok"]:
        return "still failing"
    if not a["captured"] or not b["captured"]:
        return "unknown"
    return "same" if _reply_text(a["body"]) == _reply_text(b["body"]) else "changed"


def _stats(pairs: list[tuple[Any, Any, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for side, index in (("left", 1), ("right", 2)):
        rows = [p[index] for p in pairs if p[index] is not None]
        ms = sorted(r["ms"] for r in rows if r["ms"] is not None)
        tokens = [r["output_tokens"] for r in rows if r["output_tokens"] is not None]
        timing: dict[str, list[float]] = {}
        for r in rows:
            for key, value in r["server_timing"].items():
                timing.setdefault(key, []).append(value)
        out[side] = {
            "requests": len(rows),
            "errors": sum(not r["ok"] for r in rows),
            "p50_ms": statistics.median(ms) if ms else None,
            "p95_ms": ms[min(len(ms) - 1, round(0.95 * (len(ms) - 1)))] if ms else None,
            "output_tokens_per_request": statistics.mean(tokens) if tokens else None,
            "server_timing_p50": {k: statistics.median(v) for k, v in timing.items()},
        }
    return out


def _print_diff(left: str, right: str, stats: dict[str, Any], pairs: list[Any], kinds: list[str]) -> None:
    console = Console(highlight=False)
    stats = clean(stats)
    a, b = stats["left"], stats["right"]
    table = Table(box=None, pad_edge=False, padding=(0, 3), header_style=f"bold {_MUTED}")
    table.add_column("")
    table.add_column(left, justify="right")
    table.add_column(right, justify="right")
    table.add_column("")

    def errors(s: dict[str, Any]) -> Text:
        share = f" ({s['errors'] / s['requests']:.0%})" if s["requests"] else ""
        return Text(f"{s['errors']}{share}", style=_FAIL if s["errors"] else _OK)

    delta = b["errors"] - a["errors"]
    table.add_row("requests", str(a["requests"]), str(b["requests"]), "")
    table.add_row("errors", errors(a), errors(b), Text(f"{delta:+d}" if delta else "", style=_OK if delta < 0 else _FAIL))
    table.add_row(
        "p50 / p95",
        f"{_ms(a['p50_ms'])} / {_ms(a['p95_ms'])}",
        f"{_ms(b['p50_ms'])} / {_ms(b['p95_ms'])}",
        Text(_faster(a["p50_ms"], b["p50_ms"]), style=_MUTED),
    )
    for key in sorted(set(a["server_timing_p50"]) | set(b["server_timing_p50"])):
        table.add_row(
            Text(f"{key} p50"),
            _ms(a["server_timing_p50"].get(key)),
            _ms(b["server_timing_p50"].get(key)),
            Text("Server-Timing", style=_DIM),
        )
    ta, tb = a["output_tokens_per_request"], b["output_tokens_per_request"]
    table.add_row(
        "tokens out / request",
        f"{ta:.0f}" if ta is not None else "-",
        f"{tb:.0f}" if tb is not None else "-",
        Text(f"{(tb - ta) / ta:+.0%}" if ta and tb is not None else "", style=_MUTED),
    )
    console.print(table)
    counts = {k: kinds.count(k) for k in dict.fromkeys(kinds)}
    styles = {"same": _INK, "changed": _WARN, "fixed": _OK, "new error": _FAIL, "still failing": _FAIL, "unknown": _DIM}
    line = Text("\n  by request   ", style=_DIM)
    for i, (kind, n) in enumerate(counts.items()):
        if i:
            line.append("  ·  ", style=_DIM)
        line.append(f"{kind} {n}", style=styles[kind])
    console.print(line)
    if counts.get("unknown") and left == "live":
        console.print(Text(
            '  unknown: the live answer was not captured (capture = "full" keeps it)', style=_DIM
        ))
    interesting = next((o for (o, _, _), k in zip(pairs, kinds) if k in ("changed", "new error", "fixed")), None)
    if interesting:
        console.print(Text.assemble(
            ("  one answer in full: ", _DIM),
            (f"spectral-bridge diff {right if left == 'live' else left}"
             f"{'' if left == 'live' else ' ' + right} --request {visible(interesting['request_id'][:12])}", _ICE),
        ))


def _faster(a: float | None, b: float | None) -> str:
    if not a or b is None:
        return ""
    change = (b - a) / a
    if abs(change) < 0.05:
        return "about the same"
    return f"{abs(change):.0%} {'faster' if change < 0 else 'slower'}"


def _diff_one(pairs: list[Any], request_id: str, left: str, right: str) -> None:
    found = [p for p in pairs if p[0]["request_id"].startswith(request_id)]
    if not found:
        raise click.ClickException(f"no request {request_id} in this comparison")
    if len(found) > 1:
        raise click.ClickException(f"{len(found)} requests start with {request_id}: give more of the id")
    original, a, b = found[0]
    console = Console(highlight=False)
    console.print(Text.assemble(
        (visible(original["request_id"]), "bold"), (f"   {visible(original.get('agent', ''))}", f"bold {_ICE}"),
        (f"   {_compare(a, b)}", _MUTED),
    ))

    def lines(side: dict[str, Any] | None) -> list[str]:
        if side is None:
            return ["(not replayed)"]
        head = f"status {side['status']}"
        if not side["captured"]:
            return [head, "(answer not captured)"]
        return [head, *json.dumps(side["body"], indent=2, sort_keys=True, ensure_ascii=False).splitlines()]

    changes = list(difflib.unified_diff(lines(a), lines(b), left, right, lineterm=""))
    if not changes:
        console.print(Text("  the same answer on both sides", style=_DIM))
    for line in changes:
        style = _OK if line.startswith("+") else _FAIL if line.startswith("-") else _DIM if line.startswith("@") else _INK
        console.print(Text(visible(line), style=style))


__all__ = ["diff", "replay", "REPLAY_HEADER"]
