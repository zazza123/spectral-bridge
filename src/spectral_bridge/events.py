"""What a ``RelayClient`` reports while it runs.

Two kinds of things are reported, both through the ``on_event`` callback given
to ``RelayClient``:

- the connection: ``StateChanged`` each time ``RelayClient.state`` changes, and
  once ``run()`` returns, with the ``CloseReason`` that ended it;
- each request: ``RequestStarted`` when the adapter is called,
  ``RequestFinished`` once the response is sent (or held for a reconnect), then
  ``ResponseAcked`` or ``ResponseDropped`` once the relay has it or gave up.

Requests share one ``RequestRecord`` object across their events: it is filled
in as the request goes on, and is final from ``RequestFinished`` onwards.

Nothing here touches the wire: the request and response frames are the same
with or without a callback.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Union


class State(str, enum.Enum):
    """The connection to the relay, as ``RelayClient.state`` reports it."""

    #: before the first connection, or between ``run()`` and the first ``connected`` frame
    IDLE = "idle"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    #: dropped, waiting out the backoff before connecting again
    RECONNECTING = "reconnecting"
    #: ``shutdown()`` called: finishing the requests in flight, refusing new ones
    DRAINING = "draining"
    #: ``run()`` returned: ``RelayClient.close_reason`` says why
    CLOSED = "closed"


class CloseReason(str, enum.Enum):
    """Why ``run()`` returned. Only ``SHUTDOWN`` is asked for by the caller."""

    #: the relay refused the key (close code 4001, or HTTP 401/403 at the handshake)
    AUTHENTICATION = "authentication"
    #: the relay speaks another protocol version (close code 4002, or its ``connected`` frame)
    PROTOCOL_VERSION = "protocol_version"
    #: a frame went over ``max_ws_message_bytes`` (close code 1009)
    FRAME_TOO_LARGE = "frame_too_large"
    #: ``shutdown()`` was called, and the drain is over
    SHUTDOWN = "shutdown"
    #: the task running ``run()`` was cancelled
    CANCELLED = "cancelled"
    #: ``run()`` raised an unexpected exception
    ERROR = "error"


class ErrorOrigin(str, enum.Enum):
    """Where a failed request failed. ``None`` on a ``RequestRecord`` means it did not."""

    #: the adapter answered with a 4xx or 5xx of its own
    ADAPTER_HTTP = "adapter_http"
    #: the adapter could not be reached, or dropped the connection mid-answer
    ADAPTER_CONNECT = "adapter_connect"
    #: the adapter did not answer within ``request_timeout``
    ADAPTER_TIMEOUT = "adapter_timeout"
    #: the adapter answered with a body that is not JSON
    ADAPTER_INVALID = "adapter_invalid"
    #: the adapter says its own target timed out (``error.type`` in its body)
    TARGET_TIMEOUT = "target_timeout"
    #: the adapter says its own target could not be reached (``error.type`` in its body)
    TARGET_CONNECT = "target_connect"
    #: refused by this client without calling the adapter: unknown path, or shutting down
    BRIDGE_REFUSED = "bridge_refused"
    #: the adapter's answer was too large for a frame, and was replaced with a 502
    FRAME_TOO_LARGE = "frame_too_large"
    #: a bug in this client: see its log
    CLIENT_ERROR = "client_error"


# an adapter may name the origin of its own error in ``error.type``: only
# these values are taken from it, anything else stays ``ADAPTER_HTTP``
_ADAPTER_REPORTED_ORIGINS = {
    ErrorOrigin.TARGET_TIMEOUT.value: ErrorOrigin.TARGET_TIMEOUT,
    ErrorOrigin.TARGET_CONNECT.value: ErrorOrigin.TARGET_CONNECT,
}


@dataclass
class RequestRecord:
    """One request, from the relay's frame to the relay's ack.

    Times are ``time.time()`` seconds; durations are milliseconds.
    """

    request_id: str
    path: str
    started_at: float
    #: size of the request frame as received from the relay
    request_bytes: int = 0
    #: the caller's W3C trace context, when the request frame carried one
    traceparent: str | None = None
    #: Responses API chaining (PROTOCOL.md, Responses): the id the request
    #: continues from, and the id the adapter answered with
    previous_response_id: str | None = None
    response_id: str | None = None
    #: the conversation this request is a turn of (see ``conversations``): the
    #: Spectrograph ``conversation_id``, else the request id of its first known
    #: turn. ``turn`` is 1-based, and None when the earlier turns are unknown
    conversation: str | None = None
    turn: int | None = None

    status: int | None = None
    error_origin: ErrorOrigin | None = None
    #: the error message sent back, or the adapter's own ``error.message``
    message: str | None = None
    finished_at: float | None = None
    #: time spent waiting for the adapter
    adapter_ms: float | None = None
    response_bytes: int | None = None
    #: from ``usage`` in the adapter's answer (chat: prompt/completion tokens,
    #: Responses: input/output tokens), when it has one
    input_tokens: int | None = None
    output_tokens: int | None = None
    #: the adapter's ``Server-Timing`` header, name to milliseconds
    server_timing: dict[str, float] = field(default_factory=dict)
    acked: bool = False
    #: the request and response bodies, only with ``capture_bodies=True``
    request_body: Any = None
    response_body: Any = None

    @property
    def ok(self) -> bool:
        return self.status is not None and self.status < 400

    @property
    def done(self) -> bool:
        return self.status is not None


@dataclass(frozen=True)
class StateChanged:
    state: State
    previous: State
    #: set once ``state`` is ``CLOSED``
    close_reason: CloseReason | None = None
    #: a short reason, as logged: ``4001 authentication failed``, ``reconnecting in 4s``...
    detail: str | None = None


@dataclass(frozen=True)
class RequestStarted:
    record: RequestRecord


@dataclass(frozen=True)
class RequestFinished:
    record: RequestRecord


@dataclass(frozen=True)
class ResponseAcked:
    record: RequestRecord


@dataclass(frozen=True)
class ResponseDropped:
    """The relay gave up on a response before acking it: the caller never got it."""

    record: RequestRecord


Event = Union[
    StateChanged, RequestStarted, RequestFinished, ResponseAcked, ResponseDropped
]
EventHandler = Callable[[Event], None]


def origin_from_adapter_error(body: Any) -> ErrorOrigin:
    """The origin of an adapter's own 4xx/5xx, from ``error.type`` if it names one."""
    error = body.get("error") if isinstance(body, dict) else None
    kind = error.get("type") if isinstance(error, dict) else None
    if not isinstance(kind, str):
        return ErrorOrigin.ADAPTER_HTTP
    return _ADAPTER_REPORTED_ORIGINS.get(kind, ErrorOrigin.ADAPTER_HTTP)


def error_message(body: Any) -> str | None:
    """``error.message`` of an error body, if it has one."""
    error = body.get("error") if isinstance(body, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return message if isinstance(message, str) else None


def usage_tokens(body: Any) -> tuple[int | None, int | None]:
    """Input and output tokens from an answer's ``usage``, chat or Responses naming."""
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return None, None

    def first_int(*names: str) -> int | None:
        for name in names:
            value = usage.get(name)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        return None

    return (
        first_int("input_tokens", "prompt_tokens"),
        first_int("output_tokens", "completion_tokens"),
    )


_TIMING_DUR = re.compile(r";\s*dur\s*=\s*\"?([0-9]*\.?[0-9]+)\"?", re.IGNORECASE)


def parse_server_timing(header: str | None) -> dict[str, float]:
    """``Server-Timing: db;dur=53, model;dur=1200.5`` to ``{"db": 53.0, "model": 1200.5}``.

    Metrics without a ``dur`` are left out; a repeated name keeps its sum.
    """
    timings: dict[str, float] = {}
    if not header:
        return timings
    for metric in header.split(","):
        name, _, params = metric.strip().partition(";")
        name = name.strip()
        match = _TIMING_DUR.search(";" + params)
        if not name or match is None:
            continue
        timings[name] = timings.get(name, 0.0) + float(match.group(1))
    return timings


def string_field(body: Any, name: str) -> str | None:
    value = body.get(name) if isinstance(body, dict) else None
    return value if isinstance(value, str) else None


def header_value(headers: Any, name: str) -> str | None:
    """A header from a request frame's ``headers``, matched without case."""
    if not isinstance(headers, dict):
        return None
    for key, value in headers.items():
        if isinstance(key, str) and key.lower() == name and isinstance(value, str):
            return value
    return None


__all__ = [
    "CloseReason",
    "ErrorOrigin",
    "Event",
    "EventHandler",
    "RequestFinished",
    "RequestRecord",
    "RequestStarted",
    "ResponseAcked",
    "ResponseDropped",
    "State",
    "StateChanged",
]
