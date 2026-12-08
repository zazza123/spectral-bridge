"""The client side of a supervisor's control socket (see ``supervisor``)."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any, Iterator


class Unreachable(Exception):
    """No supervisor answers on the socket."""


def _connect(path: Path, timeout: float | None) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(str(path))
    except (FileNotFoundError, ConnectionRefusedError) as exc:
        sock.close()
        raise Unreachable(str(path)) from exc
    except OSError:
        sock.close()
        raise
    return sock


def stream(
    path: Path, request: dict[str, Any], timeout: float | None = 5.0
) -> Iterator[dict[str, Any]]:
    """Send one request, then yield each answer line until the socket closes."""
    sock = _connect(path, timeout)
    with sock, sock.makefile("rwb") as conn:
        conn.write(json.dumps(request).encode() + b"\n")
        conn.flush()
        for line in conn:
            if line.strip():
                yield json.loads(line)


def call(path: Path, request: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    """Send one request and return its single answer."""
    for answer in stream(path, request, timeout):
        return answer
    raise Unreachable(f"{path} closed without answering")
