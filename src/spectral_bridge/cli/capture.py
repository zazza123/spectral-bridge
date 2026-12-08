"""The local capture store: what ``trace`` and ``replay`` read after the fact.

Three modes, set per agent in ``bridge.toml`` with ``capture``:

- ``off``: nothing is written to disk;
- ``metadata`` (the default): one line per request, with status, origin,
  timings, sizes and tokens, but no body;
- ``full``: the same, plus the request and response bodies, after
  redaction.

Bodies are the customer's data, and in red-teaming often deliberately harmful
prompts, so ``full`` is opt-in, redacts the JSON keys named in ``redact``
wherever they appear, and keeps files only for ``capture_ttl_hours``.

Files are JSON lines, one per agent and hour, under
``$XDG_STATE_HOME/spectral-bridge/<fleet>/captures/<agent>/``, created 0600 in
directories created 0700. Writes happen on a background thread so a large
body never holds up the event loop.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Iterator

from spectral_bridge.events import RequestRecord

logger = logging.getLogger("spectral_bridge.capture")

MODES = ("off", "metadata", "full")
DEFAULT_MODE = "metadata"
DEFAULT_TTL_HOURS = 24.0
REDACTED = "[redacted]"


def state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "spectral-bridge"


def redact(value: Any, keys: frozenset[str]) -> tuple[Any, int]:
    """``value`` with every object key in ``keys`` (case-insensitive) replaced
    by ``[redacted]``, at any depth, and how many were replaced."""
    if not keys:
        return value, 0
    count = 0

    def walk(node: Any) -> Any:
        nonlocal count
        if isinstance(node, dict):
            out = {}
            for key, item in node.items():
                if isinstance(key, str) and key.lower() in keys:
                    out[key] = REDACTED
                    count += 1
                else:
                    out[key] = walk(item)
            return out
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return walk(value), count


def record_to_dict(record: RequestRecord) -> dict[str, Any]:
    data = asdict(record)
    origin = record.error_origin
    data["error_origin"] = origin.value if origin is not None else None
    data["ok"] = record.ok
    return data


class CaptureStore:
    """Appends request records to per-agent hourly files, and finds them again."""

    def __init__(
        self, root: Path, ttl_hours: dict[str, float] | float = DEFAULT_TTL_HOURS
    ) -> None:
        self.root = root
        # per agent, or one value for all
        self.ttl_hours = ttl_hours
        self._queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._last_prune = 0.0

    # ── writing ──────────────────────────────────────────────────────────────

    def start(self) -> None:
        _private_dir(self.root)
        self._thread = threading.Thread(
            target=self._writer, name="spectral-bridge-capture", daemon=True
        )
        self._thread.start()

    def put(self, agent: str, entry: dict[str, Any]) -> None:
        """Queue one record for writing; never blocks."""
        self._queue.put((agent, entry))

    def close(self, timeout: float = 5.0) -> None:
        """Write what is queued, then stop the writer."""
        if self._thread is None:
            return
        self._queue.put(None)
        self._thread.join(timeout)
        self._thread = None

    def _writer(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            agent, entry = item
            try:
                self._append(agent, entry)
                self._prune_now_and_then()
            except OSError as exc:
                logger.warning("capture write failed: %s", exc)

    def _append(self, agent: str, entry: dict[str, Any]) -> None:
        directory = _private_dir(self.root / agent)
        hour = time.strftime("%Y%m%d-%H", time.localtime(entry.get("started_at") or time.time()))
        path = directory / f"{hour}.jsonl"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as out:
            out.write(json.dumps(entry, default=str) + "\n")

    def _prune_now_and_then(self) -> None:
        now = time.time()
        if now - self._last_prune < 60:
            return
        self._last_prune = now
        self.prune(now)

    def prune(self, now: float | None = None) -> int:
        """Delete capture files older than the TTL. Returns how many."""
        now = time.time() if now is None else now
        removed = 0
        for path in self.root.glob("*/*.jsonl"):
            ttl = self.ttl_hours
            if isinstance(ttl, dict):
                ttl = ttl.get(path.parent.name, DEFAULT_TTL_HOURS)
            with contextlib.suppress(OSError):
                if now - path.stat().st_mtime > ttl * 3600:
                    path.unlink()
                    removed += 1
        return removed

    # ── reading ──────────────────────────────────────────────────────────────

    def find(self, request_id: str, agents: Iterable[str] | None = None) -> list[dict[str, Any]]:
        """Records whose request id starts with ``request_id``, newest first."""
        found = []
        for entry in self.entries(agents):
            if entry.get("request_id", "").startswith(request_id):
                found.append(entry)
        return found

    def entries(self, agents: Iterable[str] | None = None) -> Iterator[dict[str, Any]]:
        """Every stored record, newest file first, newest line first."""
        wanted = set(agents) if agents else None
        files = [
            p
            for p in self.root.glob("*/*.jsonl")
            if wanted is None or p.parent.name in wanted
        ]
        files.sort(key=lambda p: p.name, reverse=True)
        for path in files:
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in reversed(lines):
                with contextlib.suppress(ValueError):
                    entry = json.loads(line)
                    entry.setdefault("agent", path.parent.name)
                    yield entry


def _private_dir(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)
    return path
