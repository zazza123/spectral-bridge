"""The Textual app behind ``spectral-bridge monitor``.

Three screens, all fed by a ``Source`` polled from a worker thread:

- overview: Boo and the title, fleet tiles, one row per agent, and the
  requests of every agent, newest first;
- agent: one agent's settings and deadline, errors by origin, where the time
  went, requests in flight against their deadline, a latency spectrogram,
  its requests and its log lines;
- trace: everything known about one request (the same view as ``trace``).
"""

from __future__ import annotations

import statistics
import threading
import time
from collections import Counter, deque
from typing import Any

from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.theme import Theme
from textual.widgets import DataTable, Footer, Input, RichLog, Static

from spectral_bridge.cli.adapters import target_timeout_for
from spectral_bridge.cli.debug import EXPLAIN, render_trace
from spectral_bridge.cli.fleet import _STATE_STYLE, _duration, _last_error, _ms
from spectral_bridge.cli.monitor.source import Source, SourceError
from spectral_bridge.cli.visuals import (
    ACCENT,
    ACCENT_DEEP,
    AMBER,
    BG,
    BORDER,
    BRIGHT,
    DIM,
    ICE,
    INK,
    MUTED,
    PANEL,
    RED,
    SURFACE,
    bar,
    ghost,
    render_mode,
    sparkline,
    spectrogram,
    title,
)

THEME = Theme(
    name="spectral",
    primary=ACCENT_DEEP,
    secondary=ICE,
    accent=ACCENT,
    warning=AMBER,
    error=RED,
    success=ACCENT,
    foreground=INK,
    background=BG,
    surface=SURFACE,
    panel=PANEL,
    dark=True,
)

#: Server-Timing parts, in order: never amber or red, which mean waiting and failed
TIMING_COLORS = [ACCENT, ICE, "#a6e8da", MUTED]

#: what Boo says about the fleet
MOOD_LINE = {
    "happy": "all quiet on the spectral front",
    "idle": "nothing in flight",
    "worried": "something is haunting the fleet",
    "down": "an agent has given up the ghost",
    "gone": "the supervisor is gone: is `spectral-bridge up` still running?",
}


# ── helpers on snapshot and request rows ──────────────────────────────────────


def fleet_mood(snapshot: dict[str, Any] | None) -> str:
    if snapshot is None:
        return "gone"
    states = [a["state"] for a in snapshot["agents"]]
    if any(s == "stopped" for s in states):
        return "down"
    if any(s != "connected" for s in states):
        return "worried"
    if not any(a["in_flight"] for a in snapshot["agents"]):
        return "idle"
    return "happy"


def agent_mood(agent: dict[str, Any] | None) -> str:
    if agent is None or agent["state"] == "stopped":
        return "down"
    if agent["state"] != "connected":
        return "worried"
    return "happy" if agent["in_flight"] else "idle"


def deadline_s(agent: dict[str, Any] | None) -> float:
    """The timeout that ends a request first: the pass-through adapter's
    target timeout, else the bridge's own."""
    if agent is None:
        return 600.0
    bridge = float(agent.get("request_timeout") or 600.0)
    if agent["adapter"]["kind"] == "pass-through":
        return target_timeout_for(bridge)
    return bridge


def total_ms(row: dict[str, Any]) -> float | None:
    if row.get("finished_at") is None:
        return None
    return (row["finished_at"] - row["started_at"]) * 1000


def row_key(row: dict[str, Any]) -> str:
    return f"{row.get('agent', '')}/{row['request_id']}/{row['started_at']}"


def matches(row: dict[str, Any], query: str) -> bool:
    """``agent:rag status>=400 origin:adapter_timeout path:responses 3f9c``:
    every word must hold; a bare word matches the start of the request id."""
    for word in query.split():
        key, _, value = word.partition(":")
        if word.startswith("status>="):
            try:
                if row["status"] is None or row["status"] < int(word[8:]):
                    return False
            except ValueError:
                return False
        elif key == "agent" and value:
            if not row.get("agent", "").startswith(value):
                return False
        elif key == "origin" and value:
            if (row.get("error_origin") or "ok") != value:
                return False
        elif key == "path" and value:
            if value not in row["path"]:
                return False
        elif not row["request_id"].startswith(word):
            return False
    return True


def where_bar(row: dict[str, Any], width: int, deadline: float) -> Text:
    """Finished: adapter time (split by Server-Timing) then bridge and relay
    overhead. In flight: how far it is towards its deadline."""
    total = total_ms(row)
    if total is None:
        frac = min((time.time() - row["started_at"]) / max(deadline, 0.001), 1.0)
        color = RED if frac > 0.8 else AMBER if frac > 0.5 else ICE
        n = max(1, round(frac * width))
        return Text.assemble(("▬" * n, color), ("▬" * (width - n), BORDER))
    adapter = row.get("adapter_ms") or 0.0
    timing = row.get("server_timing") or {}
    parts: list[tuple[float, str]] = []
    inner = 0.0
    colors = TIMING_COLORS
    for i, ms in enumerate(timing.values()):
        parts.append((ms, colors[i % len(colors)]))
        inner += ms
    parts.append((max(adapter - inner, 0.0), ACCENT_DEEP))
    parts.append((max(total - adapter, 0.0), DIM))
    scale = width / max(total, adapter, inner, 1.0)
    text, used = Text(), 0
    for ms, color in parts:
        n = min(round(ms * scale), width - used)
        if n <= 0 and ms > 0 and used < width:
            n = 1
        text.append("▬" * n, style=color)
        used += n
    if used < width:
        text.append("▬" * (width - used), style=BORDER)
    return text


def status_text(row: dict[str, Any]) -> Text:
    if row["status"] is None:
        return Text("⋯", style=ICE)
    if row["ok"]:
        return Text(str(row["status"]), style=ACCENT)
    return Text(str(row["status"]), style=f"bold {RED}")


def origin_text(row: dict[str, Any]) -> Text:
    if row["status"] is None:
        return Text("in flight", style=ICE)
    if row["ok"]:
        return Text("ok", style=DIM)
    return Text(row.get("error_origin") or "error", style=RED)


def tokens_text(row: dict[str, Any]) -> Text:
    if row.get("input_tokens") is None and row.get("output_tokens") is None:
        return Text("-", style=DIM)
    return Text(f"{row.get('input_tokens') or 0}→{row.get('output_tokens') or 0}", style=INK)


def log_text(entry: dict[str, Any], show_agent: bool = True) -> Text:
    level = entry.get("level", "INFO")
    style = RED if level in ("ERROR", "CRITICAL") else AMBER if level == "WARNING" else INK
    text = Text(time.strftime("%H:%M:%S ", time.localtime(entry["ts"])), style=DIM)
    if show_agent:
        text.append(f"{(entry.get('agent') or 'supervisor'):<14}", style=ICE)
    source = entry.get("source") or ""
    if source and source != "supervisor":
        text.append(f"{source:<8}", style=MUTED)
    text.append(entry["message"], style=style)
    return text


# ── shared widgets ────────────────────────────────────────────────────────────


def requests_title(table: "RequestsTable") -> Text:
    """The title of a requests box: counts, filter, pause."""
    text = Text("requests", style=f"bold {INK}")
    text.append(" · newest first · ", style=DIM)
    text.append(f"{len(table.shown):,}", style=INK)
    if len(table.shown) != table.seen:
        text.append(f" of {table.seen:,}", style=DIM)
    if table.errors_only:
        text.append(" · errors only", style=f"bold {RED}")
    if table.filter_text:
        text.append(" · / ", style=DIM)
        text.append(table.filter_text, style=f"bold {ICE}")
    if table.paused:
        text.append(" · ❚❚ paused", style=f"bold {AMBER}")
    return text


class FittedTable(DataTable):
    """A table as wide as its box: the ``STRETCH`` column takes the width the
    others leave, and ``OPTIONAL`` columns go, in order, when that is too little."""

    COLUMNS: list[tuple[str, str, int]] = []
    STRETCH = ""
    MIN_STRETCH = 10
    OPTIONAL: tuple[str, ...] = ()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.widths: dict[str, int] = {}

    def wanted(self) -> dict[str, int]:
        return {key: width for key, _, width in self.COLUMNS}

    def on_resize(self) -> None:
        # one cell is always left for the scrollbar, so nothing moves when it appears
        room = self.container_size.width - self.styles.gutter.width - 1
        if room <= 0:
            return
        widths = self.wanted()

        def left() -> int:
            others = sum(width for key, width in widths.items() if key != self.STRETCH)
            return room - others - 2 * self.cell_padding * len(widths)

        for key in self.OPTIONAL:
            if left() >= self.MIN_STRETCH:
                break
            widths.pop(key, None)
        widths[self.STRETCH] = max(self.MIN_STRETCH, left())
        if widths == self.widths:
            return
        self.widths = widths
        self.clear(columns=True)
        for key, label, _ in self.COLUMNS:
            if key in widths:
                self.add_column(Text(label, style=f"bold {MUTED}"), key=key, width=widths[key])
        self.refit()

    def refit(self) -> None:
        """Fill the table again, after its columns changed."""
        self.app.refresh_now()

    def add_cells(self, cells: dict[str, Text], key: str | None = None) -> None:
        self.add_row(*(cells[k] for k in self.widths), key=key)


class RequestsTable(FittedTable):
    BINDINGS = [Binding("enter", "select_cursor", "trace")]
    STRETCH = "where"
    OPTIONAL = ("tokens", "path")
    COLUMNS = [
        ("time", "time", 8),
        ("agent", "agent", 14),
        ("id", "request", 10),
        ("path", "endpoint", 16),
        ("status", "status", 6),
        ("origin", "origin", 16),
        ("latency", "latency", 14),
        ("tokens", "tok in→out", 10),
        ("where", "time split", 22),
    ]

    def __init__(self, only: str | None = None, **kwargs: Any) -> None:
        super().__init__(cursor_type="row", cursor_foreground_priority="renderable", **kwargs)
        self.only = only
        self.errors_only = False
        self.filter_text = ""
        self.paused = False
        self.shown: list[dict[str, Any]] = []
        self.seen = 0

    def wanted(self) -> dict[str, int]:
        widths = super().wanted()
        if self.only:
            del widths["agent"]
        return widths

    def show(self, rows: list[dict[str, Any]], deadlines: dict[str, float]) -> None:
        if not self.widths:
            return  # not laid out yet
        if self.paused:
            return
        self.seen = len(rows)
        keep = [
            r
            for r in rows
            if (not self.errors_only or (r["status"] is not None and not r["ok"]))
            and matches(r, self.filter_text)
        ]
        self.shown = keep[:200]
        current = self.selected()
        self.clear()
        used: set[str] = set()
        for row in self.shown:
            key = row_key(row)
            if key in used:
                continue
            used.add(key)
            self.add_cells(self._cells(row, deadlines.get(row.get("agent", ""), 600.0)), key=key)
        if current is not None:
            for i, row in enumerate(self.shown):
                if row_key(row) == row_key(current):
                    self.move_cursor(row=i, animate=False, scroll=False)
                    break
        self.show_title()

    def show_title(self) -> None:
        if self.parent is not None:
            self.parent.border_title = requests_title(self)

    def _cells(self, row: dict[str, Any], deadline: float) -> dict[str, Text]:
        total = total_ms(row)
        if total is None:
            age = time.time() - row["started_at"]
            latency = Text(f"{_ms(age * 1000):>6}", style=AMBER if age > deadline / 2 else ICE)
            latency.append(f" / {deadline:g}s", style=DIM)
        else:
            latency = Text(f"{_ms(total):>6}", style=INK if row["ok"] else RED)
        return {
            "time": Text(time.strftime("%H:%M:%S", time.localtime(row["started_at"])), style=DIM),
            "agent": Text(row.get("agent", ""), style=ICE),
            "id": Text(row["request_id"][:8], style=f"bold {INK}"),
            "path": Text(row["path"].removeprefix("/v1/"), style=MUTED),
            "status": status_text(row),
            "origin": origin_text(row),
            "latency": latency,
            "tokens": tokens_text(row),
            "where": where_bar(row, self.widths["where"], deadline),
        }

    def selected(self) -> dict[str, Any] | None:
        if not self.shown or self.cursor_row < 0:
            return None
        return self.shown[min(self.cursor_row, len(self.shown) - 1)]


class FilterInput(Input):
    """Shown by ``/``: narrows the requests table as you type."""

    BINDINGS = [Binding("escape", "close", "close filter")]

    def action_close(self) -> None:
        self.display = False
        self.screen.query_one(RequestsTable).focus()


class RequestsScreen(Screen):
    """What the overview and the agent screen share: a requests table with
    filter, errors-only, pause, and enter to trace."""

    BINDINGS = [
        # enter is the table's own: it selects the row (on_data_table_row_selected)
        Binding("e", "errors", "errors"),
        Binding("slash", "filter", "filter"),
        Binding("space", "pause", "pause"),
        Binding("b", "body", "bodies"),
        Binding("R", "replay", "replay"),
        Binding("question_mark", "help", "keys"),
        Binding("q", "app.quit", "quit"),
    ]

    #: which agents' requests to fetch, and how many
    agents: list[str] = []
    limit = 300

    def requests_table(self) -> RequestsTable:
        return self.query_one(RequestsTable)

    def on_screen_resume(self) -> None:
        self.app.refresh_now()  # shown, or back from a trace: fresh data now

    def show_data(self, snapshot: dict[str, Any] | None, rows: list[dict[str, Any]]) -> None:
        deadlines = {a["name"]: deadline_s(a) for a in (snapshot or {}).get("agents", [])}
        self.requests_table().show(rows, deadlines)

    def open_trace(self, full: bool = False) -> None:
        row = self.requests_table().selected()
        if row is not None:
            self.app.push_screen(TraceScreen(row["request_id"], full_bodies=full))

    def action_body(self) -> None:
        self.open_trace(full=True)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if isinstance(event.data_table, RequestsTable):
            self.open_trace()

    def action_errors(self) -> None:
        table = self.requests_table()
        table.errors_only = not table.errors_only
        self.app.refresh_now()

    def action_pause(self) -> None:
        table = self.requests_table()
        table.paused = not table.paused
        table.show_title()

    def action_filter(self) -> None:
        box = self.query_one(FilterInput)
        box.display = True
        box.focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        self.requests_table().filter_text = event.value.strip()
        self.app.refresh_now()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.requests_table().focus()

    def action_help(self) -> None:
        self.app.push_screen(HelpScreen())

    def action_replay(self) -> None:
        row = self.requests_table().selected()
        if row is None:
            return
        if row["status"] is None:
            self.notify("still in flight: replay it once it has an answer", severity="warning")
            return
        self.app.push_screen(ReplayScreen(row["request_id"]))

    def agent_for_command(self) -> str | None:
        """The agent r and d act on."""
        return None

    def action_restart(self) -> None:
        self._confirm("restart")

    def action_drain(self) -> None:
        self._confirm("drain")

    def _confirm(self, cmd: str) -> None:
        name = self.agent_for_command()
        if name is None:
            return
        agent = next((a for a in (self.app.snapshot or {}).get("agents", []) if a["name"] == name), None)
        self.app.push_screen(ConfirmAgentCommand(cmd, name, agent))


# ── overview ──────────────────────────────────────────────────────────────────


class Banner(Static):
    """Boo, the title, and where the fleet runs."""

    frame = 0

    def show(self, snapshot: dict[str, Any] | None, mode: str) -> None:
        self.frame += 1
        mood = fleet_mood(snapshot)
        face = {"gone": "down", "idle": "blink" if self.frame % 7 == 3 else "idle"}.get(mood, mood)
        info = Text("\n\n", no_wrap=True, overflow="ellipsis")
        if snapshot is not None:
            fleet = snapshot["fleet"]
            up = _duration(time.time() - fleet["started_at"]) if fleet.get("started_at") else "-"
            for label, value in (
                ("relay", fleet["relay_url"]),
                ("fleet", fleet["name"]),
                ("file", fleet["manifest"]),
                ("pid", f"{fleet['pid']}   up {up}"),
            ):
                info.append(f"{label:<7}", style=DIM)
                info.append(f"{value}\n", style=INK)
        else:
            info.append("\n\n\n\n")
        info.append("boo    ", style=DIM)
        info.append(MOOD_LINE[mood], style=f"italic {RED if mood == 'gone' else ICE}")
        grid = Table.grid(padding=(0, 3))
        grid.add_column(width=16, vertical="middle")
        grid.add_column(width=65 if mode != "ascii" else 52)
        grid.add_column()
        grid.add_row(ghost(face, self.frame, mode), title("monitor", mode), info)
        self.update(grid)


class Tiles(Static):
    """The fleet in six numbers."""

    def show(self, snapshot: dict[str, Any] | None) -> None:
        if snapshot is None:
            self.update(Text("no answer from the supervisor", style=RED))
            return
        agents = snapshot["agents"]
        connected = sum(a["state"] == "connected" for a in agents)
        stopped = sum(a["state"] == "stopped" for a in agents)
        window = sum(a["requests_window"] for a in agents)
        errors = sum(a["errors_window"] for a in agents)
        p95 = [(a["p95_ms"], a["name"]) for a in agents if a["p95_ms"] is not None]
        slow = max(p95) if p95 else None
        minutes = int((agents[0]["window_s"] if agents else 300) // 60)

        def tile(label: str, value: str, sub: str, color: str) -> Text:
            return Text.assemble(
                (f"{label}\n", MUTED), (value, f"bold {color}"), (f"\n{sub}", DIM)
            )

        grid = Table.grid(padding=(0, 2), expand=True)
        for _ in range(6):
            grid.add_column(ratio=1)
        grid.add_row(
            tile(
                "agents",
                f"{connected}/{len(agents)} connected",
                f"{stopped} stopped" if stopped else "all well" if connected == len(agents) else "waiting",
                ACCENT if connected == len(agents) else RED if stopped else AMBER,
            ),
            tile("throughput", f"{sum(a['req_per_min'] for a in agents)} req/min", "last minute", INK),
            tile("tokens", f"{_tokens(sum(a['tok_per_min'] for a in agents))} tok/min", "from usage in answers", INK),
            tile("in flight", str(sum(a["in_flight"] for a in agents)), "across agents", ICE),
            tile("slowest p95", _ms(slow[0]) if slow else "-", slow[1] if slow else f"last {minutes} min", INK),
            tile(
                f"errors · {minutes} min",
                f"{errors}  ({errors / window:.1%})" if window else str(errors),
                f"{window} requests",
                RED if errors else INK,
            ),
        )
        self.update(grid)


def _tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


class AgentsTable(FittedTable):
    BINDINGS = [Binding("enter", "select_cursor", "open agent")]
    STRETCH = "note"
    MIN_STRETCH = 22
    OPTIONAL = ("tokens", "adapter", "uptime")
    COLUMNS = [
        ("state", "", 2),
        ("agent", "agent", 14),
        ("adapter", "adapter", 22),
        ("uptime", "uptime", 8),
        ("traffic", "req/min · last 24 min", 28),
        ("inflight", "in flight", 9),
        ("p50", "p50", 7),
        ("p95", "p95", 7),
        ("errors", "errors", 7),
        ("tokens", "tok/min", 7),
        ("note", "last error", 40),
    ]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(cursor_type="row", cursor_foreground_priority="renderable", **kwargs)
        self.names: list[str] = []

    def refit(self) -> None:
        self.names = []  # the rows are gone with the columns
        super().refit()

    def show(self, snapshot: dict[str, Any] | None) -> None:
        if not self.widths:
            return  # not laid out yet
        agents = (snapshot or {}).get("agents", [])
        names = [a["name"] for a in agents]
        hi = max((max(a.get("per_min") or [0]) for a in agents), default=0) or 1
        if names != self.names:
            self.clear()
            for a in agents:
                self.add_cells(self._cells(a, hi), key=a["name"])
            self.names = names
            return
        for a in agents:
            cells = self._cells(a, hi)
            for key in self.widths:
                self.update_cell(a["name"], key, cells[key])

    def _cells(self, a: dict[str, Any], hi: float) -> dict[str, Text]:
        glyph, color = _STATE_STYLE.get(a["state"], ("?", DIM))
        connected = a["state"] == "connected"
        if connected:
            uptime = Text(_duration(a["uptime_s"]), style=INK)
        else:
            uptime = Text(a["state"], style=color)
        adapter = Text(a["adapter"]["kind"], style=INK)
        port = (a["adapter"]["url"] or "").rsplit(":", 1)[-1]
        if port.isdigit():
            adapter.append(f" :{port}", style=MUTED)
        if a["adapter"]["restarts"]:
            adapter.append(f" ↻{a['adapter']['restarts']}", style=AMBER)
        spark = sparkline(a.get("per_min") or [], color=ACCENT if connected else color, hi=hi)
        spark.append(f" {a['req_per_min']:>3}", style=INK)
        window = a["requests_window"]
        err = a["errors_window"] / window if window else 0.0
        return {
            "state": Text(glyph, style=f"bold {color}"),
            "agent": Text(a["name"], style=f"bold {INK}"),
            "adapter": adapter,
            "uptime": uptime,
            "traffic": spark,
            "inflight": Text(f"{a['in_flight']:>5}", style=ICE),
            "p50": Text(_ms(a["p50_ms"]), style=INK),
            "p95": Text(_ms(a["p95_ms"]), style=INK),
            "errors": Text(f"{err:.1%}" if window else "-", style=RED if a["errors_window"] else DIM),
            "tokens": Text(_tokens(a["tok_per_min"]) if a["tok_per_min"] else "-", style=INK),
            "note": _last_error(a),
        }

    def selected(self) -> str | None:
        if not self.names or self.cursor_row < 0:
            return None
        return self.names[min(self.cursor_row, len(self.names) - 1)]


class Overview(RequestsScreen):
    BINDINGS = [
        Binding("tab", "app.focus_next", "switch table"),
        Binding("r", "restart", "restart"),
        Binding("d", "drain", "drain"),
    ]

    def agent_for_command(self) -> str | None:
        return self.query_one(AgentsTable).selected()

    def compose(self) -> ComposeResult:
        yield Banner(id="banner")
        yield Tiles(id="tiles")
        yield AgentsTable(id="agents")
        with Vertical(id="requests-box"):
            yield FilterInput(placeholder="agent:name status>=400 origin:adapter_timeout path:responses id", id="filter")
            yield RequestsTable(id="requests")
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        self.query_one(AgentsTable).border_title = "agents"
        self.query_one(FilterInput).display = False
        self.requests_table().focus()

    def show_data(self, snapshot: dict[str, Any] | None, rows: list[dict[str, Any]]) -> None:
        self.query_one(Banner).show(snapshot, self.app.mode)
        self.query_one(Tiles).show(snapshot)
        self.query_one(AgentsTable).show(snapshot)
        super().show_data(snapshot, rows)

    def open_agent(self) -> None:
        name = self.query_one(AgentsTable).selected()
        if name is not None:
            self.app.push_screen(AgentScreen(name))

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        # Textual also calls RequestsScreen's handler, which opens traces
        if isinstance(event.data_table, AgentsTable):
            self.open_agent()


# ── agent ─────────────────────────────────────────────────────────────────────


class AgentHeader(Static):
    frame = 0

    def show(self, agent: dict[str, Any] | None, name: str, mode: str) -> None:
        self.frame += 1
        info = Text("\n")
        info.append(name, style=f"bold {BRIGHT}")
        if agent is None:
            info.append("   not in this fleet any more", style=RED)
            self.update(info)
            return
        glyph, color = _STATE_STYLE.get(agent["state"], ("?", DIM))
        info.append(f"   {glyph} {agent['state']}", style=f"bold {color}")
        if agent["state"] == "connected":
            info.append(f" for {_duration(agent['uptime_s'])}", style=MUTED)
        elif agent["state"] == "stopped":
            info.append("   ")
            info.append_text(_last_error(agent))
        info.append("\n\n")
        adapter = agent["adapter"]
        bridge = float(agent.get("request_timeout") or 600)
        if adapter["kind"] == "pass-through":
            deadline = f"adapter {target_timeout_for(bridge):g} s ← binds first · bridge {bridge:g} s"
        else:
            deadline = f"bridge {bridge:g} s · the {adapter['kind']} adapter's own limit is not known"
        restarts = f"   restarted {adapter['restarts']}×" if adapter["restarts"] else ""
        for label, value in (
            ("adapter", f"{adapter['kind']}  {adapter['url'] or '-'}{restarts}"),
            ("target", adapter["target"] or "managed by the adapter"),
            ("key", f"${agent['key_env']}"),
            ("deadline", deadline),
            ("capture", agent.get("capture") or "metadata"),
        ):
            info.append(f"{label:<10}", style=DIM)
            info.append(f"{value}\n", style=INK)
        mood = agent_mood(agent)
        face = "blink" if mood == "idle" and self.frame % 7 == 3 else mood
        grid = Table.grid(padding=(0, 3))
        grid.add_column(width=16)
        grid.add_column()
        grid.add_row(ghost(face, self.frame, mode), info)
        self.update(grid)


class Breakdown(Static):
    """Errors by origin, and where the time went (median)."""

    MAX_ORIGINS = 3

    def show(self, rows: list[dict[str, Any]], window_s: float) -> None:
        now = time.time()
        self.border_title = f"last {window_s / 60:.0f} min"
        recent = [r for r in rows if r.get("finished_at") and now - r["finished_at"] <= window_s]
        text = Text("errors by origin\n", style=f"bold {INK}")
        room = self.content_size.width - 34  # what is left of a line for the explanation
        failed = Counter((r["status"], r.get("error_origin") or "error") for r in recent if not r["ok"])
        if not failed:
            text.append("none\n", style=DIM)
        top = max(failed.values(), default=1)
        origins = failed.most_common()
        for (status, origin), n in origins[: self.MAX_ORIGINS]:
            text.append(f"{status} {origin:<16}", style=RED)
            text.append_text(bar(n / top, 8, RED))
            text.append(f" {n:>3}  ", style=INK)
            why = EXPLAIN.get(origin, "")
            if len(why) > room:
                why = f"{why[: room - 1]}…" if room > 8 else ""
            text.append(f"{why}\n", style=DIM)
        if len(origins) > self.MAX_ORIGINS:
            rest = sum(n for _, n in origins[self.MAX_ORIGINS :])
            text.append(f"and {rest} more, of other origins\n", style=DIM)
        ok = [r for r in recent if r["ok"]]
        text.append("\nwhere the time went · median\n", style=f"bold {INK}")
        if not ok:
            text.append("no answered requests yet", style=DIM)
            self.update(text)
            return
        totals = [total_ms(r) or 0.0 for r in ok]
        adapters = [r.get("adapter_ms") or 0.0 for r in ok]
        parts: dict[str, list[float]] = {}
        for r in ok:
            for key, ms in (r.get("server_timing") or {}).items():
                parts.setdefault(key, []).append(ms)
        total, adapter = statistics.median(totals), statistics.median(adapters)
        typical = {
            "bridge_ms": 0.0,
            "adapter_ms": adapter,
            "finished_at": 1.0,
            "started_at": 1.0 - total / 1000,
            "server_timing": {k: statistics.median(v) for k, v in parts.items()},
        }
        text.append_text(where_bar(typical, max(20, self.content_size.width), 600))
        text.append("\n")
        for key, values in parts.items():
            text.append(f"{key} {_ms(statistics.median(values))}  ", style=MUTED)
        text.append(f"adapter {_ms(adapter)}  total {_ms(total)}", style=MUTED)
        if not parts:
            text.append("  no Server-Timing from the adapter", style=DIM)
        self.update(text)


class InFlightTable(FittedTable):
    COLUMNS = [
        ("id", "request", 10),
        ("path", "endpoint", 16),
        ("size", "body", 8),
        ("age", "age · towards the deadline", 34),
    ]
    STRETCH = "age"
    MIN_STRETCH = 30
    OPTIONAL = ("size", "path")

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(cursor_type="none", **kwargs)
        # nothing to select here: tab goes from the requests to the logs
        self.can_focus = False

    def show(self, rows: list[dict[str, Any]], deadline: float) -> None:
        if not self.widths:
            return  # not laid out yet
        self.clear()
        now = time.time()
        live = sorted((r for r in rows if r["status"] is None), key=lambda r: r["started_at"])
        for row in live[:20]:
            age = now - row["started_at"]
            frac = min(age / deadline, 1.0)
            color = RED if frac > 0.8 else AMBER if frac > 0.5 else ICE
            line = bar(frac, max(10, self.widths["age"] - 18), color)
            line.append(f" {_ms(age * 1000):>6} / {deadline:g}s", style=INK)
            self.add_cells({
                "id": Text(row["request_id"][:8], style=ICE),
                "path": Text(row["path"].removeprefix("/v1/"), style=INK),
                "size": Text(_size(row.get("request_bytes")), style=MUTED),
                "age": line,
            })


def _size(value: int | None) -> str:
    if not value:
        return "-"
    return f"{value} B" if value < 1024 else f"{value / 1024:.1f} KB"


class Spectro(Static):
    """Latency over time, as wide as the screen: one column is 10 seconds."""

    LABELS = 8  # the latency labels and the axis, left of the columns
    points: list[tuple[float, float]] = []

    def on_mount(self) -> None:
        title = Text("latency spectrogram", style=f"bold {INK}")
        title.append(" · colour = requests per 10 s", style=DIM)
        self.border_title = title

    def show(self, rows: list[dict[str, Any]]) -> None:
        self.points = [(r["finished_at"], total_ms(r) or 0.0) for r in rows if r.get("finished_at")]
        self.draw()

    def on_resize(self) -> None:
        self.draw()

    def draw(self) -> None:
        width, height = self.content_size
        if width > self.LABELS and height > 2:
            self.update(
                spectrogram(self.points, time.time(), columns=width - self.LABELS, rows=height - 2)
            )


class AgentScreen(RequestsScreen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "back"),
        Binding("r", "restart", "restart"),
        Binding("d", "drain", "drain"),
    ]
    limit = 2000

    def agent_for_command(self) -> str | None:
        return self.agent_name

    def __init__(self, name: str) -> None:
        super().__init__()
        self.agent_name = name
        self.agents = [name]

    def compose(self) -> ComposeResult:
        yield AgentHeader(id="agent-header")
        with Horizontal(id="agent-body"):
            yield Breakdown(id="breakdown")
            yield InFlightTable(id="inflight")
        yield Spectro(id="spectro")
        with Horizontal(id="agent-bottom"):
            with Vertical(id="agent-requests"):
                yield FilterInput(placeholder="status>=400 origin:adapter_timeout path:responses id", id="filter")
                yield RequestsTable(only=self.agent_name, id="agent-req")
            yield RichLog(id="agent-log", markup=False, highlight=False, wrap=True, min_width=1, max_lines=500)
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        self.query_one("#inflight").border_title = "in flight"
        self.query_one("#agent-log").border_title = "logs"
        self.query_one(FilterInput).display = False
        log = self.query_one(RichLog)
        for entry in self.app.logs:
            if entry.get("agent") == self.agent_name:
                log.write(log_text(entry, show_agent=False))
        self.requests_table().focus()

    def add_log(self, entry: dict[str, Any]) -> None:
        if entry.get("agent") == self.agent_name:
            self.query_one(RichLog).write(log_text(entry, show_agent=False))

    def show_data(self, snapshot: dict[str, Any] | None, rows: list[dict[str, Any]]) -> None:
        agent = next(
            (a for a in (snapshot or {}).get("agents", []) if a["name"] == self.agent_name), None
        )
        self.query_one(AgentHeader).show(agent, self.agent_name, self.app.mode)
        mine = [dict(r, agent=self.agent_name) for r in rows if r.get("agent", self.agent_name) == self.agent_name]
        self.query_one(Breakdown).show(mine, float(agent["window_s"]) if agent else 300.0)
        self.query_one(InFlightTable).show(mine, deadline_s(agent))
        self.query_one(Spectro).show(mine)
        super().show_data(snapshot, mine)


# ── trace and help ────────────────────────────────────────────────────────────


class TraceScreen(Screen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "back"),
        Binding("b", "bodies", "all of the bodies"),
        Binding("r", "reload", "reload"),
        Binding("q", "app.quit", "quit"),
    ]

    def __init__(self, request_id: str, full_bodies: bool = False) -> None:
        super().__init__()
        self.request_id = request_id
        self.full_bodies = full_bodies
        self.answer: dict[str, Any] | None = None

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="trace-box"):
            yield Static(Text("asking the supervisor…", style=DIM), id="trace")
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        box = self.query_one("#trace-box")
        box.border_title = f"trace {self.request_id[:8]}"
        self.load()

    @work(thread=True, exclusive=True, group="trace")
    def load(self) -> None:
        try:
            answer: dict[str, Any] | str = self.app.source.trace(self.request_id)
        except SourceError as exc:
            answer = str(exc)
        self.app.call_from_thread(self._show, answer)

    def _show(self, answer: dict[str, Any] | str) -> None:
        if isinstance(answer, str):
            self.query_one("#trace", Static).update(Text(answer, style=RED))
            return
        self.answer = answer
        self.render_answer()

    def render_answer(self) -> None:
        if self.answer is None:
            return
        self.query_one("#trace", Static).update(
            render_trace(self.answer, full_bodies=self.full_bodies, more_hint="b for all")
        )

    def action_bodies(self) -> None:
        self.full_bodies = not self.full_bodies
        self.render_answer()

    def action_reload(self) -> None:
        self.load()


class ReplayScreen(ModalScreen):
    """Replays one request to its adapter and shows how the answer compares."""

    BINDINGS = [Binding("escape", "app.pop_screen", "close"), Binding("enter", "app.pop_screen", "close")]

    def __init__(self, request_id: str) -> None:
        super().__init__()
        self.request_id = request_id

    def compose(self) -> ComposeResult:
        yield Static(Text(f"replaying {self.request_id[:12]} to its adapter…", style=MUTED), id="modal")

    def on_mount(self) -> None:
        self.run_replay()

    @work(thread=True, exclusive=True, group="replay")
    def run_replay(self) -> None:
        try:
            result: dict[str, Any] | str = self.app.source.replay(self.request_id)
        except SourceError as exc:
            result = str(exc)
        self.app.call_from_thread(self._show, result)

    def _show(self, run: dict[str, Any] | str) -> None:
        from spectral_bridge.cli.replay import outcome

        text = Text("replay", style=f"bold {BRIGHT}")
        if isinstance(run, str):
            text.append(f"\n\n{run}", style=RED)
            self.query_one("#modal", Static).update(text)
            return
        text.append(f"  {run['id']} → {run['target']['agent'] or run['target']['url']}", style=MUTED)
        text.append("  (X-Spectral-Replay: 1, never through the relay)\n", style=DIM)
        marks = {"fixed": ("✓", ACCENT, "fixed"), "ok": ("✓", ACCENT, "still ok"),
                 "still": ("✗", RED, "still failing"), "different": ("≠", AMBER, "a different error"),
                 "broke": ("✗", RED, "was ok, now fails"), "skipped": ("·", DIM, "skipped")}
        for item in run["items"]:
            mark, color, label = marks[outcome(item)]
            record, result = item["original"], item["replay"]
            text.append(f"\n{mark} ", style=f"bold {color}")
            text.append(f"{record['request_id'][:12]:<12} ", style=ICE)
            if item["prefix"]:
                text.append("earlier turn ", style=DIM)
            if result is None:
                text.append(item["skipped"], style=DIM)
                continue
            text.append(f"{label}: {result['status']} {result.get('origin') or ''}".rstrip(), style=color)
            text.append(f"  {_ms(result['ms'])}", style=MUTED)
            text.append(f"   was {record.get('status')} {record.get('error_origin') or ''}".rstrip(), style=DIM)
            if result.get("message") and not result["ok"]:
                text.append(f"\n    {result['message']}", style=RED)
        for note in run["notes"]:
            text.append(f"\n! {note}", style=AMBER)
        text.append(f"\n\ncompare: spectral-bridge diff {run['id']}", style=ICE)
        text.append("   enter or esc closes", style=DIM)
        self.query_one("#modal", Static).update(text)


class ConfirmAgentCommand(ModalScreen):
    """Asks before draining or restarting an agent: both cut its connection."""

    BINDINGS = [
        Binding("y", "confirm", "yes"),
        Binding("n", "app.pop_screen", "no"),
        Binding("escape", "app.pop_screen", "no"),
    ]

    def __init__(self, cmd: str, name: str, agent: dict[str, Any] | None) -> None:
        super().__init__()
        self.cmd, self.agent_name, self.agent = cmd, name, agent

    def compose(self) -> ComposeResult:
        in_flight = (self.agent or {}).get("in_flight", 0)
        text = Text(f"{self.cmd} {self.agent_name}?\n\n", style=f"bold {BRIGHT}")
        if self.cmd == "drain":
            text.append("It finishes what is in flight, then disconnects; the relay sees it offline\n"
                        "until you restart it. The other agents keep running.\n", style=INK)
        else:
            text.append("It finishes what is in flight, its adapter restarts if spawned, then it\n"
                        "reconnects. Also starts an agent that was drained or stopped.\n", style=INK)
        text.append(f"\n{in_flight} request(s) in flight now.\n", style=AMBER if in_flight else MUTED)
        text.append("\ny yes · n no", style=DIM)
        yield Static(text, id="modal")

    def action_confirm(self) -> None:
        self.app.pop_screen()
        self.app.run_agent_command(self.cmd, self.agent_name)


HELP = [
    ("everywhere", [("q", "quit"), ("?", "these keys"), ("esc", "back")]),
    ("requests", [
        ("enter", "trace the request under the cursor"),
        ("b", "trace it with whole bodies (capture = \"full\")"),
        ("e", "only failed requests"),
        ("/", "filter: agent:NAME status>=400 origin:ORIGIN path:responses ID"),
        ("space", "pause the table to read it"),
        ("R", "replay it to the adapter (needs capture = \"full\")"),
    ]),
    ("agents", [
        ("tab", "move between agents and requests"),
        ("enter on an agent", "its own screen"),
        ("r", "restart the agent (asks first)"),
        ("d", "drain the agent: finish, then disconnect (asks first)"),
    ]),
    ("trace", [("b", "all of the bodies"), ("r", "ask again")]),
]


class HelpScreen(ModalScreen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "close"),
        Binding("question_mark", "app.pop_screen", "close"),
    ]

    def compose(self) -> ComposeResult:
        text = Text("keys\n", style=f"bold {BRIGHT}")
        for section, keys in HELP:
            text.append(f"\n{section}\n", style=f"bold {ACCENT}")
            for key, what in keys:
                text.append(f"  {key:<20}", style=f"bold {INK}")
                text.append(f"{what}\n", style=MUTED)
        text.append("\nred means failed, amber means waiting: nothing else is coloured to alarm you", style=DIM)
        yield Static(text, id="modal")


# ── the app ───────────────────────────────────────────────────────────────────

CSS = """
Screen { background: $background; }
#banner { height: 10; padding: 1 2 0 2; }
#tiles { height: 4; padding: 1 4 0 4; }
#agents, #requests-box, #breakdown, #inflight, #spectro, #agent-requests, #agent-log {
    border: round $panel-lighten-1; background: $surface; border-title-color: $text;
}
#agents { height: auto; max-height: 12; margin: 1 2 0 2; }
#requests-box { margin: 1 2 0 2; }
FilterInput { height: 1; border: none; margin: 0 1; background: $panel; padding: 0 1; }
DataTable { background: $surface; scrollbar-size: 0 1; }
DataTable > .datatable--cursor { background: $panel; }
DataTable > .datatable--header { background: $surface; }
#agent-header { height: 10; padding: 1 2 0 2; }
/* the agent screen: three rows with the same left and right edges */
#agent-body { height: 11; margin: 0 2; }
#breakdown { width: 1fr; height: 100%; padding: 0 1; margin-right: 1; }
#inflight { width: 1fr; height: 100%; }
#spectro { height: 10; margin: 0 2; padding: 0 1; }
#agent-bottom { height: 1fr; margin: 0 2; }
#agent-requests { width: 5fr; height: 100%; margin-right: 1; }
#agent-log { width: 2fr; height: 100%; padding: 0 1; scrollbar-size: 1 1; }
#trace-box { margin: 1 2; padding: 1 2; border: round $panel-lighten-1; background: $surface; border-title-color: $text; }
HelpScreen, ReplayScreen, ConfirmAgentCommand { align: center middle; background: $background 60%; }
#modal { width: auto; max-width: 100; height: auto; padding: 1 3; border: round $accent; background: $surface; }
"""


class MonitorApp(App):
    CSS = CSS
    TITLE = "spectral-bridge monitor"

    def __init__(self, source: Source, interval: float = 1.0, follow_logs: bool = True) -> None:
        super().__init__()
        self.source = source
        self.interval = interval
        self.follow = follow_logs
        self.mode = "color"
        self.snapshot: dict[str, Any] | None = None
        self.rows: list[dict[str, Any]] = []
        self.logs: deque[dict[str, Any]] = deque(maxlen=2000)
        self._stop = threading.Event()

    def on_mount(self) -> None:
        self.register_theme(THEME)
        self.theme = "spectral"
        self.mode = render_mode(self.console)
        self.push_screen(Overview())
        self.set_interval(self.interval, self.refresh_now)
        if self.follow:
            threading.Thread(target=self._follow_logs, name="monitor-logs", daemon=True).start()

    def on_unmount(self) -> None:
        self._stop.set()

    def refresh_now(self) -> None:
        """Fetch in a thread; the answer is shown on the active screen."""
        screen = self.screen
        if isinstance(screen, RequestsScreen):
            self._fetch(list(screen.agents), screen.limit)

    @work(thread=True, exclusive=True, group="poll")
    def _fetch(self, agents: list[str], limit: int) -> None:
        try:
            snapshot: dict[str, Any] | None = self.source.snapshot()
            rows = self.source.requests(agents, limit=limit)
        except SourceError:
            snapshot, rows = None, []
        self.call_from_thread(self._apply, snapshot, rows)

    def _apply(self, snapshot: dict[str, Any] | None, rows: list[dict[str, Any]]) -> None:
        self.snapshot, self.rows = snapshot, rows
        screen = self.screen
        if isinstance(screen, RequestsScreen) and screen.is_mounted:
            screen.show_data(snapshot, rows)

    @work(thread=True, group="agent-command")
    def run_agent_command(self, cmd: str, name: str) -> None:
        try:
            answer = self.source.agent_command(cmd, name)
            message, severity = f"{name}: {cmd} asked, {answer.get('in_flight', 0)} in flight", "information"
        except SourceError as exc:
            message, severity = str(exc), "error"
        self.call_from_thread(self.notify, message, title=cmd, severity=severity)
        self.call_from_thread(self.refresh_now)

    def _follow_logs(self) -> None:
        while not self._stop.is_set():
            self.source.follow_logs(self._log_from_thread, self._stop)
            self._stop.wait(2)  # the supervisor went away: try again

    def _log_from_thread(self, entry: dict[str, Any]) -> None:
        try:
            self.call_from_thread(self._add_log, entry)
        except RuntimeError:
            self._stop.set()  # the app has exited

    def _add_log(self, entry: dict[str, Any]) -> None:
        self.logs.append(entry)
        screen = self.screen
        if isinstance(screen, AgentScreen) and screen.is_mounted:
            screen.add_log(entry)
