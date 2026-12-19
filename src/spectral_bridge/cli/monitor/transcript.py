"""A conversation as people read it: who said what, turn by turn."""

from __future__ import annotations

import time
from typing import Any

from rich.console import Group
from rich.table import Table
from rich.text import Text

from spectral_bridge.cli.fleet import _ms
from spectral_bridge.cli.visuals import ACCENT, AMBER, DIM, ICE, INK, MUTED, RED, visible
from spectral_bridge.conversations import reply_messages, request_messages, split_history

#: role to label and colour; red and amber keep their meaning, failed and waiting
SPEAKERS = {
    "user": ("user", ICE),
    "assistant": ("bot", ACCENT),
    "call": ("bot calls", MUTED),
    "tool": ("tool", MUTED),
    "system": ("system", DIM),
    "developer": ("system", DIM),
    "error": ("error", RED),
    "waiting": ("bot", AMBER),
    "note": ("", DIM),
}


def said(record: dict[str, Any]) -> list[tuple[str, str]]:
    """What is new in this turn, as (role, text): the request, then the answer."""
    body, answer = record.get("request_body"), record.get("response_body")
    lines: list[tuple[str, str]] = []
    if body is None:
        lines.append(("note", 'text not captured: set capture = "full" for this agent in bridge.toml'))
    elif isinstance(body, dict) and body.get("end"):
        lines.append(("note", "end of the conversation"))
    else:
        lines += split_history(request_messages(body))[1]
    if record.get("status") is None:
        lines.append(("waiting", "…"))
    elif not record.get("ok"):
        lines.append(("error", record.get("message") or record.get("error_origin") or "failed"))
    elif isinstance(answer, dict) and isinstance(answer.get("events"), list):
        lines.append(("note", f"answered with {len(answer['events'])} session events"))
    elif answer is not None:
        lines += reply_messages(answer) or [("note", "answered without text")]
    return lines


def before(record: dict[str, Any]) -> list[tuple[str, str]]:
    """The history a request repeats: what was said in the turns before it."""
    return split_history(request_messages(record.get("request_body")))[0]


def speech(lines: list[tuple[str, str]], faded: bool = False) -> Table:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(width=9, no_wrap=True)
    grid.add_column(ratio=1)
    for role, text in lines:
        label, color = SPEAKERS.get(role, (role[:9], MUTED))
        body = color if role in ("error", "note", "call", "tool", "system", "developer") else INK
        grid.add_row(
            Text(visible(label), style=DIM if faded else f"bold {color}"), Text(visible(text) or "(empty)", style=DIM if faded else body)
        )
    return grid


def turn_view(record: dict[str, Any], number: int, pause: float | None) -> Group:
    """One turn: a line of facts, then what was said."""
    head = Text(f"turn {number}", style=f"bold {INK}")
    head.append(time.strftime("   %H:%M:%S", time.localtime(record["started_at"])), style=DIM)
    if pause is not None and pause >= 0.1:
        head.append(f" · {_ms(pause * 1000)} after the last answer", style=DIM)
    if record.get("status") is None:
        head.append("   in flight", style=AMBER)
    else:
        head.append(f"   {record['status']}", style=ACCENT if record["ok"] else f"bold {RED}")
        head.append(f"   {_ms((record['finished_at'] - record['started_at']) * 1000)}", style=INK)
    if record.get("input_tokens") is not None or record.get("output_tokens") is not None:
        head.append(f"   {record.get('input_tokens') or 0}→{record.get('output_tokens') or 0} tokens", style=MUTED)
    return Group(head, speech(said(record)))
