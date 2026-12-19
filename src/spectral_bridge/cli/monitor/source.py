"""Where the monitor gets its data: a running supervisor's control socket.

The app only sees the ``Source`` interface, so tests can hand it canned
answers instead of a live fleet.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Protocol

from spectral_bridge.cli import control
from spectral_bridge.cli.visuals import clean, visible


class SourceError(Exception):
    """The supervisor did not answer, or refused the question."""


class Source(Protocol):
    def snapshot(self) -> dict[str, Any]: ...

    def requests(
        self, agents: list[str], errors: bool = False, limit: int = 300
    ) -> list[dict[str, Any]]: ...

    def trace(self, request_id: str) -> dict[str, Any]: ...

    def conversation(self, request_id: str) -> dict[str, Any]: ...

    def agent_command(self, cmd: str, agent: str) -> dict[str, Any]: ...

    def replay(self, request_id: str) -> dict[str, Any]: ...

    def follow_logs(
        self, on_entry: Callable[[dict[str, Any]], None], stop: threading.Event
    ) -> None: ...


class SocketSource:
    """Asks the supervisor listening on ``path``. Every call is short and
    blocking: the app makes them from worker threads."""

    def __init__(self, path: Path, timeout: float = 3.0) -> None:
        self.path = path
        self.timeout = timeout

    def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        try:
            answer = control.call(self.path, request, timeout=self.timeout)
        except (control.Unreachable, OSError, ValueError) as exc:
            raise SourceError("the supervisor is not answering") from exc
        if answer.get("ok") is False:
            raise SourceError(visible(answer.get("error") or "refused"))
        return answer

    def snapshot(self) -> dict[str, Any]:
        return clean(self._call({"cmd": "snapshot"}))

    def requests(
        self, agents: list[str], errors: bool = False, limit: int = 300
    ) -> list[dict[str, Any]]:
        answer = self._call(
            {"cmd": "requests", "agents": agents, "errors": errors, "limit": limit}
        )
        return clean(answer["requests"])

    def trace(self, request_id: str) -> dict[str, Any]:
        return clean(self._call({"cmd": "trace", "id": request_id}))

    def conversation(self, request_id: str) -> dict[str, Any]:
        """The traces of every turn of the conversation this request is in."""
        try:
            return clean(self._call({"cmd": "conversation", "id": request_id}))
        except SourceError as exc:
            if "unknown command" not in str(exc):
                raise
            # an `up` started before this command existed
            return {"asked": request_id, "turns": [self.trace(request_id)]}

    def agent_command(self, cmd: str, agent: str) -> dict[str, Any]:
        """``drain`` or ``restart`` one agent."""
        return self._call({"cmd": cmd, "agent": agent})

    def replay(self, request_id: str) -> dict[str, Any]:
        """Replay one request (after its conversation prefix) to its agent's
        adapter; the run is saved, as ``spectral-bridge replay`` does."""
        import io

        import click
        from rich.console import Console

        from spectral_bridge.cli.replay import _replay, save_run

        # what is sent and saved is the original; only what is shown is cleaned
        snapshot = self._call({"cmd": "snapshot"})
        trace = self._call({"cmd": "trace", "id": request_id})
        fleet = snapshot["fleet"]["name"]
        by_name = {a["name"]: a for a in snapshot["agents"]}
        try:
            run = _replay(fleet, [trace], by_name, None, None, None,
                          Console(file=io.StringIO()))
        except click.ClickException as exc:
            raise SourceError(visible(exc.message)) from exc
        save_run(fleet, run)
        return clean(run)

    def follow_logs(
        self, on_entry: Callable[[dict[str, Any]], None], stop: threading.Event
    ) -> None:
        """Hand each log line to ``on_entry`` until ``stop`` is set or the
        supervisor goes away; starts with the last 200 lines. Blocks: run it
        in a daemon thread."""
        request = {"cmd": "logs", "agents": [], "lines": 200, "follow": True}
        try:
            for entry in control.stream(self.path, request, timeout=None):
                if stop.is_set():
                    return
                if "message" in entry:
                    on_entry(clean(entry))
        except (control.Unreachable, OSError, ValueError):
            return
