import io
import sys
import threading
import time

import pytest
from click.testing import CliRunner
from rich.console import Console

from spectral_bridge.cli.main import cli
from spectral_bridge.cli.monitor.app import (
    AgentScreen,
    ConfirmAgentCommand,
    ReplayScreen,
    AgentsTable,
    Banner,
    Breakdown,
    InFlightTable,
    Spectro,
    HelpScreen,
    MonitorApp,
    Overview,
    RequestsTable,
    Tiles,
    TraceScreen,
    agent_mood,
    deadline_s,
    fleet_mood,
    matches,
    where_bar,
)
from spectral_bridge.cli.monitor.source import SourceError
from spectral_bridge.cli.visuals import MOODS, ghost, spectrogram, title

NOW = time.time()


def _agent(name, state="connected", in_flight=0, **extra):
    agent = {
        "name": name,
        "state": state,
        "close_reason": "authentication" if state == "stopped" else None,
        "detail": None,
        "adapter": {"kind": "pass-through", "url": "http://127.0.0.1:9001", "target": "http://t", "restarts": 0},
        "key_env": f"KEY_{name.upper()}",
        "capture": "metadata",
        "request_timeout": 30.0,
        "uptime_s": 90.0 if state == "connected" else None,
        "in_flight": in_flight,
        "requests_total": 3,
        "errors_total": 1,
        "window_s": 300.0,
        "requests_window": 3,
        "errors_window": 1,
        "req_per_min": 3,
        "per_min": [0] * 23 + [3],
        "tok_per_min": 1500,
        "p50_ms": 400.0,
        "p95_ms": 900.0,
        "last_error": None,
    }
    agent.update(extra)
    return agent


def _row(rid, agent="alpha", status=200, origin=None, age=10.0, ms=400.0, **extra):
    done = status is not None
    row = {
        "request_id": rid,
        "agent": agent,
        "path": "/v1/chat/completions",
        "started_at": NOW - age,
        "finished_at": NOW - age + ms / 1000 if done else None,
        "status": status,
        "ok": done and status < 400,
        "error_origin": origin,
        "message": None,
        "adapter_ms": ms - 5 if done else None,
        "server_timing": {"model": ms / 2} if done else None,
        "input_tokens": 10 if status == 200 else None,
        "output_tokens": 5 if status == 200 else None,
        "request_bytes": 120,
        "previous_response_id": None,
        "response_id": None,
    }
    row.update(extra)
    return row


ROWS = [
    _row("inflight01", status=None, age=20.0),
    _row("ok000001"),
    _row("fail0001", status=504, origin="target_timeout", age=30.0, ms=27000.0),
    _row("beta0001", agent="beta"),
]


class FakeSource:
    def __init__(self):
        self.gone = False
        self.traced: list[str] = []
        self.asked: list[tuple] = []
        self.commands: list[tuple] = []
        self.logs = [
            {"ts": NOW, "agent": "alpha", "source": "bridge", "level": "WARNING", "message": "adapter returned 504"},
            {"ts": NOW, "agent": "beta", "source": "bridge", "level": "INFO", "message": "beta line"},
        ]

    def snapshot(self):
        if self.gone:
            raise SourceError("gone")
        return {
            "ok": True,
            "fleet": {"name": "demo", "manifest": "/x/bridge.toml", "relay_url": "wss://relay", "pid": 42, "started_at": NOW - 60},
            "agents": [_agent("alpha", in_flight=1), _agent("beta"), _agent("gamma", state="stopped")],
        }

    def requests(self, agents, errors=False, limit=300):
        self.asked.append((tuple(agents), limit))
        if self.gone:
            raise SourceError("gone")
        return [r for r in ROWS if not agents or r["agent"] in agents]

    def trace(self, request_id):
        self.traced.append(request_id)
        row = next(r for r in ROWS if r["request_id"] == request_id)
        body = {"messages": [{"role": "user", "content": f"line {i}"} for i in range(20)]}
        return {"ok": True, "record": dict(row, request_body=body, capture="full"), "deadline": None, "logs": []}

    def agent_command(self, cmd, agent):
        self.commands.append((cmd, agent))
        if agent == "gamma" and cmd == "drain":
            raise SourceError("gamma is not running")
        return {"ok": True, "in_flight": 1}

    def replay(self, request_id):
        row = next(r for r in ROWS if r["request_id"] == request_id)
        return {
            "id": "rpl_test",
            "target": {"agent": row["agent"], "url": "http://x"},
            "notes": [],
            "items": [{
                "original": row,
                "prefix": False,
                "skipped": None,
                "replay": {"status": 200, "ok": True, "origin": None, "ms": 12.0, "message": None},
            }],
        }

    def follow_logs(self, on_entry, stop):
        for entry in self.logs:
            on_entry(entry)
        stop.wait()


def _plain(widget) -> str:
    console = Console(width=240, record=True, file=io.StringIO())
    console.print(widget.content)
    return console.export_text()


async def _settle(pilot, seconds=0.3):
    await pilot.pause(seconds)
    await pilot.app.workers.wait_for_complete()
    await pilot.pause(0.1)


async def test_overview_shows_fleet_agents_and_requests():
    app = MonitorApp(FakeSource(), interval=60)
    async with app.run_test(size=(190, 50)) as pilot:
        await _settle(pilot)
        assert isinstance(app.screen, Overview)
        agents = app.screen.query_one(AgentsTable)
        assert agents.names == ["alpha", "beta", "gamma"]
        table = app.screen.query_one(RequestsTable)
        assert [r["request_id"] for r in table.shown] == [r["request_id"] for r in ROWS]
        tiles = _plain(app.screen.query_one(Tiles))
        assert "2/3 connected" in tiles and "1 stopped" in tiles


async def test_errors_only_and_filter_narrow_the_requests():
    app = MonitorApp(FakeSource(), interval=60)
    async with app.run_test(size=(190, 50)) as pilot:
        await _settle(pilot)
        table = app.screen.query_one(RequestsTable)
        await pilot.press("e")
        await _settle(pilot)
        assert [r["request_id"] for r in table.shown] == ["fail0001"]
        await pilot.press("e", "slash", *"agent:beta", "enter")
        await _settle(pilot)
        assert [r["request_id"] for r in table.shown] == ["beta0001"]
        assert table.has_focus


async def test_pause_keeps_the_table_still():
    source = FakeSource()
    app = MonitorApp(source, interval=60)
    async with app.run_test(size=(190, 50)) as pilot:
        await _settle(pilot)
        table = app.screen.query_one(RequestsTable)
        await pilot.press("space")
        before = list(table.shown)
        ROWS.append(_row("late0001"))
        try:
            app.refresh_now()
            await _settle(pilot)
            assert table.shown == before
        finally:
            ROWS.pop()


async def test_enter_traces_the_request_and_b_shows_whole_bodies():
    source = FakeSource()
    app = MonitorApp(source, interval=60)
    async with app.run_test(size=(190, 50)) as pilot:
        await _settle(pilot)
        app.screen.query_one(RequestsTable).move_cursor(row=2)
        await pilot.press("enter")
        await _settle(pilot)
        assert isinstance(app.screen, TraceScreen)
        assert source.traced == ["fail0001"]
        text = _plain(app.screen.query_one("#trace"))
        assert "target_timeout" in text and "b for all" in text
        await pilot.press("b")
        await pilot.pause(0.1)
        assert "line 19" in _plain(app.screen.query_one("#trace"))
        await pilot.press("escape")
        assert isinstance(app.screen, Overview)


async def test_agent_screen_asks_for_its_agent_and_shows_its_logs():
    source = FakeSource()
    app = MonitorApp(source, interval=60)
    async with app.run_test(size=(190, 50)) as pilot:
        await _settle(pilot)
        await pilot.press("tab")  # to the agents table
        assert isinstance(app.screen.focused, AgentsTable)
        await pilot.press("enter")
        await _settle(pilot, 0.5)
        screen = app.screen
        assert isinstance(screen, AgentScreen) and screen.agent_name == "alpha"
        assert source.asked[-1] == (("alpha",), 2000)
        assert {r["agent"] for r in screen.query_one(RequestsTable).shown} == {"alpha"}
        log = "\n".join(str(line.text) for line in screen.query_one("#agent-log").lines)
        assert "adapter returned 504" in log and "beta line" not in log
        await pilot.press("escape")
        assert isinstance(app.screen, Overview)


async def test_a_gone_supervisor_is_shown_not_fatal():
    source = FakeSource()
    app = MonitorApp(source, interval=60, follow_logs=False)
    async with app.run_test(size=(190, 50)) as pilot:
        await _settle(pilot)
        source.gone = True
        app.refresh_now()
        await _settle(pilot)
        assert "supervisor is gone" in _plain(app.screen.query_one(Banner))
        assert app.screen.query_one(RequestsTable).shown == []


async def test_help_opens_and_closes():
    app = MonitorApp(FakeSource(), interval=60, follow_logs=False)
    async with app.run_test(size=(190, 50)) as pilot:
        await _settle(pilot)
        await pilot.press("question_mark")
        assert isinstance(app.screen, HelpScreen)
        await pilot.press("escape")
        assert isinstance(app.screen, Overview)


async def test_capital_r_replays_the_request_and_shows_it_fixed():
    app = MonitorApp(FakeSource(), interval=60, follow_logs=False)
    async with app.run_test(size=(190, 50)) as pilot:
        await _settle(pilot)
        app.screen.query_one(RequestsTable).move_cursor(row=2)  # the 504
        await pilot.press("R")
        await _settle(pilot)
        assert isinstance(app.screen, ReplayScreen)
        text = _plain(app.screen.query_one("#modal"))
        assert "fixed: 200" in text and "was 504 target_timeout" in text and "diff rpl_test" in text
        await pilot.press("escape")
        app.screen.query_one(RequestsTable).move_cursor(row=0)  # in flight
        await pilot.press("R")
        assert isinstance(app.screen, Overview)  # refused, with a notice


async def test_restart_and_drain_ask_first():
    source = FakeSource()
    app = MonitorApp(source, interval=60, follow_logs=False)
    async with app.run_test(size=(190, 50)) as pilot:
        await _settle(pilot)
        await pilot.press("r")
        assert isinstance(app.screen, ConfirmAgentCommand)
        await pilot.press("n")
        assert source.commands == []
        await pilot.press("r", "y")
        await _settle(pilot)
        assert source.commands == [("restart", "alpha")]
        app.screen.query_one(AgentsTable).move_cursor(row=2)
        await pilot.press("d", "y")
        await _settle(pilot)
        assert source.commands[-1] == ("drain", "gamma")  # refused: shown as a notice
        app.push_screen(AgentScreen("beta"))
        await _settle(pilot)
        await pilot.press("d", "y")
        await _settle(pilot)
        assert source.commands[-1] == ("drain", "beta")


@pytest.mark.parametrize("size", [(120, 40), (160, 48), (210, 60)])
async def test_the_agent_screen_is_aligned_and_fills_the_width(size):
    app = MonitorApp(FakeSource(), interval=60)
    async with app.run_test(size=size) as pilot:
        await _settle(pilot)
        app.push_screen(AgentScreen("alpha"))
        await _settle(pilot, 0.5)
        screen = app.screen
        spectro = screen.query_one(Spectro)
        requests, log = screen.query_one("#agent-requests").region, screen.query_one("#agent-log").region
        errors, flying = screen.query_one(Breakdown).region, screen.query_one(InFlightTable).region
        assert (spectro.region.x, spectro.region.right) == (2, size[0] - 2)
        for left, right in ((errors, flying), (requests, log)):
            assert (left.y, left.bottom) == (right.y, right.bottom)
            assert (left.x, right.right) == (2, size[0] - 2)
        axis = _plain(spectro).rstrip().splitlines()[-1]
        assert len(axis) == spectro.content_size.width  # "now" is at the right edge


@pytest.mark.parametrize("width", [120, 160, 210])
async def test_tables_fit_their_box(width):
    app = MonitorApp(FakeSource(), interval=60, follow_logs=False)
    async with app.run_test(size=(width, 48)) as pilot:
        await _settle(pilot)
        for table in (app.screen.query_one(AgentsTable), app.screen.query_one(RequestsTable)):
            assert table.row_count and table.virtual_size.width <= table.size.width
        assert "errors" in app.screen.query_one(AgentsTable).widths
        await pilot.resize_terminal(190, 48)
        await _settle(pilot)
        assert "tokens" in app.screen.query_one(AgentsTable).widths
        assert app.screen.query_one(AgentsTable).row_count == 3


async def test_the_commands_are_only_in_the_footer_and_the_name_only_in_the_header():
    app = MonitorApp(FakeSource(), interval=60, follow_logs=False)
    async with app.run_test(size=(190, 50)) as pilot:
        await _settle(pilot)
        assert not any(w.border_subtitle for w in app.screen.query("*"))
        app.push_screen(AgentScreen("alpha"))
        await _settle(pilot)
        assert not any(w.border_subtitle for w in app.screen.query("*"))
        assert "alpha" not in _plain(app.screen.query_one(Spectro))
        assert "alpha" not in app.screen.query_one("#agent-requests").border_title


# ── helpers ───────────────────────────────────────────────────────────────────


def test_moods_follow_the_fleet():
    assert fleet_mood(None) == "gone"
    assert fleet_mood({"agents": [_agent("a"), _agent("b", state="stopped")]}) == "down"
    assert fleet_mood({"agents": [_agent("a", state="reconnecting")]}) == "worried"
    assert fleet_mood({"agents": [_agent("a")]}) == "idle"
    assert fleet_mood({"agents": [_agent("a", in_flight=2)]}) == "happy"
    assert agent_mood(None) == "down" and agent_mood(_agent("a", in_flight=1)) == "happy"


def test_deadline_is_the_pass_through_target_timeout():
    assert deadline_s(_agent("a")) == 27.0  # 30 s minus its 10 % margin
    external = _agent("a", adapter={"kind": "external", "url": "", "target": None, "restarts": 0})
    assert deadline_s(external) == 30.0


@pytest.mark.parametrize(
    "query, expected",
    [
        ("", True),
        ("agent:al", True),
        ("agent:be", False),
        ("status>=500", True),
        ("status>=x", False),
        ("origin:target_timeout", True),
        ("origin:ok", False),
        ("path:chat", True),
        ("fail", True),
        ("fail agent:beta", False),
    ],
)
def test_filter_words(query, expected):
    assert matches(ROWS[2], query) is expected


def test_where_bar_fills_its_width():
    for row in ROWS:
        assert len(where_bar(row, 20, 30.0).plain) == 20


@pytest.mark.parametrize("mood", MOODS)
@pytest.mark.parametrize("mode", ["color", "mono"])
def test_boo_is_16_by_8_cells(mood, mode):
    lines = ghost(mood, step=1, mode=mode).plain.split("\n")
    assert len(lines) == 8 and {len(line) for line in lines} == {16}


@pytest.mark.parametrize("step", range(4))
def test_boo_has_no_light_line_outside_its_outline(step):
    # a half block shows its background at the edge of the cell in many fonts: where a
    # cell is dark above and light below, the light colour must be the glyph
    text = ghost("idle", step)
    assert "▀" not in text.plain
    top_row = {str(span.style) for span in text.spans if span.start < 16}
    assert not any(style.endswith("on #f4fbff") for style in top_row)


def test_ascii_fallbacks_use_no_unicode():
    for text in (ghost("worried", mode="ascii"), title("monitor", mode="ascii")):
        assert text.plain.isascii()
    assert "monitor" in title("monitor").plain


def test_spectrogram_places_points_by_time_and_latency():
    text = spectrogram([(NOW, 1000.0)] * 3, NOW, columns=12, rows=4)
    lines = text.plain.split("\n")
    assert len(lines) == 4 + 2  # rows, axis, time labels
    assert lines[-1].endswith("now")
    Console(file=open("/dev/null", "w"), force_terminal=True).print(text)


def test_monitor_without_textual_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "textual", None)
    result = CliRunner().invoke(cli, ["monitor"])
    assert result.exit_code == 2
    assert 'pip install "spectral-bridge[cli]"' in result.output


def test_follow_logs_thread_stops_with_the_app():
    stop = threading.Event()
    stop.set()
    FakeSource().follow_logs(lambda e: None, stop)  # returns at once when stopped
