import io
import json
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
    LogScreen,
    LogsTable,
    Spectro,
    HelpScreen,
    MonitorApp,
    Overview,
    RequestsTable,
    Tiles,
    TraceScreen,
    Turn,
    conversations_of,
    log_matches,
    readable,
    turns_bar,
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
            {"ts": NOW, "agent": "alpha", "source": "bridge", "level": "WARNING", "message": 'adapter returned 504 for fail0001: {"error": {"message": "late"}}'},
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

    def conversation(self, request_id):
        """Two turns: the one asked for is the second."""
        asked = self.trace(request_id)
        asked["record"].update(conversation="first001", turn=2)
        talk = {"messages": [{"role": "user", "content": "good morning"}]}
        answer = {"choices": [{"message": {"role": "assistant", "content": "hello, how can I help"}}]}
        first = _row("first001", age=60.0, conversation="first001", turn=1, request_body=talk, response_body=answer)
        return {"ok": True, "asked": request_id, "turns": [{"record": first, "deadline": None, "logs": []}, asked]}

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
        assert "target_timeout" in text and "b shows it" in text and "line 19" not in text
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
        logs = screen.query_one(LogsTable)
        assert [e["agent"] for e in logs.shown] == ["alpha"]
        assert "adapter returned 504" in logs.get_row_at(0)[-1].plain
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
        requests, logs = screen.query_one("#agent-requests").region, screen.query_one("#agent-logs").region
        for box in (spectro.region, requests, logs):
            assert (box.x, box.right) == (2, size[0] - 2)
        assert spectro.region.bottom == requests.y and requests.bottom == logs.y
        assert min(requests.height, logs.height) >= 6 and logs.bottom == size[1] - 1
        assert screen.query_one(Breakdown).region.right == size[0] - 2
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


async def test_a_log_line_opens_in_full_and_leads_to_its_request():
    source = FakeSource()
    app = MonitorApp(source, interval=60)
    async with app.run_test(size=(160, 48)) as pilot:
        await _settle(pilot)
        app.push_screen(AgentScreen("alpha"))
        await _settle(pilot, 0.5)
        await pilot.press("tab")
        logs = app.screen.focused
        assert isinstance(logs, LogsTable)
        await pilot.press("slash", *"nothing", "enter")
        await _settle(pilot)
        assert logs.shown == [] and logs.has_focus
        assert len(app.screen.query_one(RequestsTable).shown) == 3  # its own filter, untouched
        await pilot.press("slash", *["backspace"] * 7, "enter")
        await _settle(pilot)
        await pilot.press("enter")
        await _settle(pilot)
        assert isinstance(app.screen, LogScreen)
        text = _plain(app.screen.query_one("#log-entry"))
        assert "fail0001" in text and '"message": "late"' in text
        await pilot.press("enter")
        await _settle(pilot)
        assert isinstance(app.screen, TraceScreen) and source.traced == ["fail0001"]
        await pilot.press("escape")
        assert isinstance(app.screen, AgentScreen)


async def test_zoom_gives_the_focused_table_the_screen():
    app = MonitorApp(FakeSource(), interval=60)
    async with app.run_test(size=(160, 48)) as pilot:
        await _settle(pilot)
        app.push_screen(AgentScreen("alpha"))
        await _settle(pilot, 0.5)
        await pilot.press("tab", "z")
        await pilot.pause(0.1)
        assert app.screen.query_one("#agent-logs").region.height == 47
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert isinstance(app.screen, AgentScreen) and app.screen.query_one("#agent-requests").region.height > 5


async def test_a_trace_shows_the_whole_conversation_and_moves_between_turns():
    app = MonitorApp(FakeSource(), interval=60, follow_logs=False)
    async with app.run_test(size=(160, 48)) as pilot:
        await _settle(pilot)
        app.push_screen(TraceScreen("fail0001"))
        await _settle(pilot)
        screen = app.screen
        turns = list(screen.query(Turn))
        assert [t.has_class("-selected") for t in turns] == [False, True]
        assert "good morning" in _plain(turns[0]) and "hello, how can I help" in _plain(turns[0])
        assert "2 turns" in str(screen.query_one("#talk-box").border_title)
        assert "1 failed" in str(screen.query_one("#talk-box").border_title)
        await pilot.press("left")
        assert screen.request_id == "first001" and turns[0].has_class("-selected")
        assert "first001" in _plain(screen.query_one("#trace"))
        await pilot.press("left")  # already the first
        assert screen.request_id == "first001"


async def test_c_lists_conversations_and_enter_opens_the_failed_turn(monkeypatch):
    rows = [
        _row("aa000003", age=10.0, conversation="aa000001", turn=3),
        _row("aa000002", status=500, origin="adapter_http", age=20.0, conversation="aa000001", turn=2),
        _row("aa000001", age=30.0, conversation="aa000001", turn=1),
        _row("bb000001", age=25.0, conversation="bb000001", turn=1),
    ]
    monkeypatch.setitem(globals(), "ROWS", rows)
    source = FakeSource()
    app = MonitorApp(source, interval=60, follow_logs=False)
    async with app.run_test(size=(160, 48)) as pilot:
        await _settle(pilot)
        await pilot.press("c")
        await _settle(pilot)
        table = app.screen.query_one(RequestsTable)
        assert [(g["conversation"], len(g["turns"])) for g in table.shown] == [("aa000001", 3), ("bb000001", 1)]
        assert table.virtual_size.width <= table.size.width
        await pilot.press("enter")
        await _settle(pilot)
        assert source.traced == ["aa000002"]
        await pilot.press("escape", "c")
        await _settle(pilot)
        assert len(table.shown) == 4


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


def test_rows_without_a_conversation_are_their_own():
    assert len(conversations_of(ROWS)) == len(ROWS)  # an older `up`


@pytest.mark.parametrize("turns", [1, 3, 30])
def test_turns_bar_fits_its_width(turns):
    rows = [_row(f"r{i}", ms=100.0 * (i + 1)) for i in range(turns)]
    assert len(turns_bar(rows, 22).plain) <= 22


def test_log_filter_and_readable_messages():
    entry = {"source": "adapter", "level": "WARNING", "message": "[4b6b] target returned 500: {'error': None}"}
    assert log_matches(entry, "source:adapter level:warn TARGET")
    assert not log_matches(entry, "source:bridge") and not log_matches(entry, "timeout")
    assert readable(entry["message"]).endswith('{\n  "error": null\n}')
    assert readable("cut {'a': 1") == "cut {'a': 1" and readable("plain") == "plain"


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


def test_text_from_outside_cannot_control_the_terminal():
    from spectral_bridge.cli.monitor.transcript import speech

    out = io.StringIO()
    Console(file=out, width=100, color_system=None).print(speech([("user", "a\x1b]52;c;eA==\x07b\x9bc\nd"), ("x\x1b[2J", "y")]))
    assert "\x1b" not in out.getvalue() and "\x9b" not in out.getvalue()
    assert "\\x1b]52" in out.getvalue()


def test_every_field_from_outside_is_cleaned_for_display_only(monkeypatch, tmp_path):
    from spectral_bridge.cli import replay as replay_module
    from spectral_bridge.cli.debug import _requests_table, render_trace
    from spectral_bridge.cli.fleet import _log_line
    from spectral_bridge.cli.monitor.source import SocketSource

    evil = "\x1b]52;c;eA==\x07\x9b2J"
    record = {
        "request_id": evil, "agent": "rag", "path": f"/v1/{evil}", "started_at": 1.0, "finished_at": 2.0,
        "status": 500, "ok": False, "message": evil, "error_origin": "adapter_http", "server_timing": {evil: 5.0},
        "input_tokens": None, "output_tokens": None, "capture": "full",
        "request_body": {"input": evil}, "response_body": {evil: evil},
    }
    trace = {"ok": True, "record": record, "logs": [], "deadline": None, "chain": []}
    entry = {"ts": 1.0, "agent": "rag", "source": "bridge", "level": "ERROR", "message": evil}
    result = {"request_id": "rpl-1", "ok": False, "status": 500, "ms": 1.0, "origin": evil, "message": evil,
              "body": {"error": evil}, "response_id": None}
    run = {"id": "rpl_1", "notes": [evil],
           "items": [{"original": record, "prefix": False, "replay": result, "skipped": None}]}

    out = io.StringIO()
    console = Console(file=out, width=200, color_system=None)
    console.print(_requests_table([record]), render_trace(trace, full_bodies=True), _log_line(entry))
    replay_module._print_summary(console, run, tmp_path)
    assert "\\x1b]52" in out.getvalue()
    assert not {"\x1b", "\x07", "\x9b"} & set(out.getvalue())

    # the monitor: clean on screen, while replay sends and saves the original
    answers = {"snapshot": {"fleet": {"name": "t"}, "agents": []}, "trace": trace, "requests": {"requests": [record]}}
    monkeypatch.setattr("spectral_bridge.cli.control.call", lambda path, request, timeout: answers[request["cmd"]])
    sent, saved = [], []
    monkeypatch.setattr(replay_module, "_replay", lambda fleet, traces, *_: sent.extend(traces) or run)
    monkeypatch.setattr(replay_module, "save_run", lambda fleet, run: saved.append(run))
    source = SocketSource(tmp_path / "s")
    for shown in (source.trace(evil), source.requests([]), source.replay(evil)):
        assert "\\x1b" in repr(shown).replace("\\\\", "\\") and evil not in str(shown)
    assert sent == [trace] and saved == [run]


def test_names_from_outside_are_never_read_as_markup(capsys):
    from spectral_bridge.cli.debug import _requests_table
    from spectral_bridge.cli.replay import _print_diff, _stats
    from spectral_bridge.cli.send import _print_turn

    link = "[link=http://x.test]click[/nope]"
    row = {"request_id": "r1", "agent": "rag", "path": link, "started_at": 1.0, "finished_at": 2.0, "status": 200,
           "ok": True, "error_origin": None, "input_tokens": None, "output_tokens": None}
    out = io.StringIO()
    Console(file=out, width=200).print(_requests_table([row]))
    assert link in out.getvalue()

    side = {"status": 200, "ok": True, "ms": 1.0, "output_tokens": None, "server_timing": {link: 1.0}}
    pairs = [(row, side, side)]
    _print_diff("live", "rpl_1", _stats(pairs), pairs, ["same"])
    assert "[link=" in capsys.readouterr().out

    body = {"id": "\x1b[2J", "text": f"{link}\x9b2J"}
    result = {"status": 200, "ok": True, "ms": 1.0, "response_id": body["id"], "input_tokens": None,
              "output_tokens": None, "bytes": 1, "body": body, "server_timing": {}}
    _print_turn(Console(width=200), 1, {}, result, True)
    printed = capsys.readouterr().out
    assert "\x1b" not in printed and "\x9b" not in printed
    assert json.loads(printed[printed.index("\n{"):]) == body
