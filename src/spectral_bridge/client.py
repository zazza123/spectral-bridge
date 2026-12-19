"""WebSocket relay client.

Maintains a persistent outbound WebSocket connection to the relay server,
forwarding incoming request frames to a local adapter and returning
the adapter's responses.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import time
from typing import Any
from urllib.parse import urlparse

import httpx
import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import (
    ConnectionClosed,
    ConnectionClosedError,
    InvalidStatus,
    ProtocolError,
    WebSocketException,
)

from spectral_bridge.conversations import ConversationTracker
from spectral_bridge.events import (
    CloseReason,
    ErrorOrigin,
    Event,
    EventHandler,
    RequestFinished,
    RequestRecord,
    RequestStarted,
    ResponseAcked,
    ResponseDropped,
    State,
    StateChanged,
    error_message,
    header_value,
    origin_from_adapter_error,
    parse_server_timing,
    string_field,
    usage_tokens,
)

logger = logging.getLogger("spectral_bridge.client")

# the protocol version spoken with the relay (PROTOCOL.md §2.1): not negotiated,
# a relay speaking another one closes the connection with 4002
PROTOCOL_VERSION = 2

KEEPALIVE_INTERVAL = 30
KEEPALIVE_TIMEOUT = 10

BACKOFF_SCHEDULE = [0, 1, 2, 4, 8, 30]
STABLE_CONNECTION_THRESHOLD = 60


ADAPTER_CHAT_PATH = "/v1/chat/completions"
ADAPTER_RESPONSES_PATH = "/v1/responses"
ADAPTER_SPECTROGRAPH_PATH = "/v1/spectrograph"
ADAPTER_ALLOWED_PATHS = frozenset(
    {ADAPTER_CHAT_PATH, ADAPTER_RESPONSES_PATH, ADAPTER_SPECTROGRAPH_PATH}
)

DEFAULT_MAX_WS_MESSAGE_BYTES = 16 * 1024 * 1024

# sent to the adapter with every request, so its own logs and traces can be
# matched to the relay's request (PROTOCOL.md, "Request headers")
REQUEST_ID_HEADER = "X-Spectral-Request-Id"

MAX_LOG_BODY_CHARS = 1024

# Max time to wait for the adapter to return a completion
DEFAULT_REQUEST_TIMEOUT = 600.0

# Max time a shutdown waits for in-flight requests to finish, and their
# responses to be acked, before closing: those not done by then are failed by
# the relay
DEFAULT_SHUTDOWN_GRACE = 8.0
_CONNECT_TIMEOUT = 10.0

# Strip hop-by-hop / connection-specific fields when rebuilding a POST to localhost.
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


def _headers_for_adapter(payload_headers: object) -> dict[str, str]:
    """Map request-frame headers to an httpx headers dict for the adapter POST."""
    if not isinstance(payload_headers, dict):
        return {}

    return {
        name: value
        for name, value in payload_headers.items()
        if isinstance(name, str)
        and name.lower() not in _HOP_BY_HOP_HEADERS
        # set by the client itself, never taken from the relay
        and name.lower() != REQUEST_ID_HEADER.lower()
    }


class RelayClient:
    def __init__(
        self,
        relay_url: str,
        api_key: str,
        adapter_url: str,
        *,
        insecure_relay: bool = False,
        insecure_adapter: bool = False,
        max_ws_message_bytes: int = DEFAULT_MAX_WS_MESSAGE_BYTES,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        shutdown_grace: float = DEFAULT_SHUTDOWN_GRACE,
        on_event: EventHandler | None = None,
        name: str | None = None,
        capture_bodies: bool = False,
    ) -> None:
        """``on_event``, if given, is called with each ``spectral_bridge.events``
        event, from the event loop running ``run()``: it must not block. An
        exception it raises is logged and does not affect the client.

        ``name``, if given, tells several clients in one process apart: each
        logs under ``spectral_bridge.client.<name>``.

        ``capture_bodies`` keeps the request and response bodies on each
        ``RequestRecord`` (``request_body``, ``response_body``): off by
        default, as they are the caller's data."""
        self.name = name
        self._capture_bodies = capture_bodies
        self._conversations = ConversationTracker()
        self._log = logger.getChild(name) if name else logger
        if max_ws_message_bytes < 1:
            raise ValueError("max_ws_message_bytes must be at least 1")
        if request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        if shutdown_grace < 0:
            raise ValueError("shutdown_grace must not be negative")
        self.relay_url = relay_url
        self.api_key = api_key
        self.adapter_url = adapter_url.rstrip("/")
        self._max_ws_message_bytes = max_ws_message_bytes
        self._request_timeout = request_timeout
        self._shutdown_grace = shutdown_grace
        self._http: httpx.AsyncClient | None = None
        self._tasks: dict[str, asyncio.Task] = {}
        self._ws: ClientConnection | None = None
        # request_id -> (deadline, response frame), until the relay acks it: a
        # response sent just before a disconnect may never arrive, so those not
        # acked are sent again on every reconnect, until the deadline past which
        # the relay has given up on them
        self._unacked: dict[str, tuple[float, dict[str, Any]]] = {}
        # set while draining once _unacked is empty, or to stop waiting for it
        self._all_acked = asyncio.Event()
        # the shutdown, once requested: new requests are refused while draining
        self._drain_task: asyncio.Task | None = None
        # set by a second shutdown(): stop without waiting any longer
        self._stop_now = False
        # set once drained: run() then returns rather than reconnecting
        self._stopped = asyncio.Event()
        # cuts a reconnect backoff short, when shutting down
        self._wakeup = asyncio.Event()
        self._on_event = on_event
        self._state = State.IDLE
        self._close_reason: CloseReason | None = None
        # request_id -> record, from the request frame until the relay acks the
        # response or gives up on it
        self._records: dict[str, RequestRecord] = {}
        self._validate_relay_url(insecure_relay)
        self._validate_adapter_url(insecure_adapter)

    def _validate_relay_url(self, insecure_relay: bool) -> None:
        parsed = urlparse(self.relay_url)
        scheme = (parsed.scheme or "").lower()
        if scheme == "wss":
            return
        if scheme == "ws":
            if insecure_relay:
                self._log.warning("plain ws relay url, use wss in production")
                return
            raise ValueError(
                "relay url must use wss:// (plain ws:// requires --insecure-relay)"
            )
        raise ValueError("relay url must use wss:// or ws:// websocket scheme")

    def _validate_adapter_url(self, insecure_adapter: bool) -> None:
        parsed = urlparse(self.adapter_url)
        scheme = (parsed.scheme or "").lower()
        if scheme not in ("http", "https"):
            raise ValueError("adapter url must use http:// or https://")
        host = parsed.hostname or ""
        if self._is_loopback_host(host):
            return
        if insecure_adapter:
            self._log.warning("non-loopback adapter url, forwarding beyond localhost")
            return
        raise ValueError(
            "adapter url must be loopback (localhost/127.0.0.1/::1) "
            "unless --insecure-adapter is set"
        )

    @staticmethod
    def _is_loopback_host(host: str) -> bool:
        if host.lower() == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    @property
    def state(self) -> State:
        """The connection to the relay: see ``spectral_bridge.events.State``."""
        return self._state

    @property
    def close_reason(self) -> CloseReason | None:
        """Why ``run()`` returned, once it has: ``None`` until then."""
        return self._close_reason

    @property
    def in_flight(self) -> list[RequestRecord]:
        """The requests waiting for the adapter, oldest first."""
        return [record for record in self._records.values() if not record.done]

    def _emit(self, event: Event) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(event)
        except Exception:
            self._log.exception("event handler failed")

    def _set_state(
        self,
        state: State,
        detail: str | None = None,
    ) -> None:
        if state == self._state and state != State.RECONNECTING:
            return
        previous, self._state = self._state, state
        close_reason = self._close_reason if state == State.CLOSED else None
        self._emit(StateChanged(state, previous, close_reason, detail))

    def _closing(self, reason: CloseReason) -> None:
        """Record why ``run()`` is about to return."""
        if self._close_reason is None:
            self._close_reason = reason

    async def _cancel_inflight_handlers(self) -> None:
        if not self._tasks:
            return
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def run(self) -> None:
        attempt = 0
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(self._request_timeout, connect=_CONNECT_TIMEOUT),
            follow_redirects=False,
        )
        detail: str | None = None
        try:
            while True:
                t0 = time.monotonic()
                rotated = False
                if self._drain_task is None:
                    self._set_state(State.CONNECTING)
                try:
                    await self._connect()
                    # clean close (server sent a close frame)
                    reason = "connection closed"
                except ConnectionClosedError as exc:
                    if exc.rcvd is not None and exc.rcvd.code == 4001:
                        self._log.error("authentication failed")
                        self._closing(CloseReason.AUTHENTICATION)
                        detail = "4001 authentication failed"
                        return
                    if exc.rcvd is not None and exc.rcvd.code == 4002:
                        self._log.error(
                            "relay refused protocol version %d (%s), "
                            "upgrade spectral-bridge",
                            PROTOCOL_VERSION,
                            exc.rcvd.reason,
                        )
                        self._closing(CloseReason.PROTOCOL_VERSION)
                        detail = f"4002 {exc.rcvd.reason}".strip()
                        return
                    rotated = exc.rcvd is not None and exc.rcvd.code == 4003
                    sent_1009 = exc.sent is not None and exc.sent.code == 1009
                    rcvd_1009 = exc.rcvd is not None and exc.rcvd.code == 1009
                    if sent_1009 or rcvd_1009:
                        self._log.error(
                            "relay frame exceeded max size (%d bytes)",
                            self._max_ws_message_bytes,
                        )
                        self._closing(CloseReason.FRAME_TOO_LARGE)
                        detail = "1009 frame too large"
                        return
                    reason = str(exc)
                except _UnsupportedRelay as exc:
                    self._log.error(
                        "relay speaks protocol version %s, expected %d",
                        exc.version,
                        PROTOCOL_VERSION,
                    )
                    self._closing(CloseReason.PROTOCOL_VERSION)
                    detail = f"relay speaks protocol version {exc.version}"
                    return
                except InvalidStatus as exc:
                    if exc.response.status_code in (401, 403):
                        self._log.error("authentication failed")
                        self._closing(CloseReason.AUTHENTICATION)
                        detail = f"http {exc.response.status_code} at handshake"
                        return
                    reason = f"handshake rejected with http {exc.response.status_code}"
                except (OSError, WebSocketException) as exc:
                    reason = str(exc)

                # A connection that stayed up long enough is considered healthy,
                # so the next disconnect starts backoff from scratch. This reset
                # must happen on every disconnect path (abnormal closures raise
                # rather than return), otherwise transient drops accumulate and
                # the delay keeps escalating even between healthy sessions.
                if self._stopped.is_set():
                    self._closing(CloseReason.SHUTDOWN)
                    return
                if time.monotonic() - t0 >= STABLE_CONNECTION_THRESHOLD:
                    attempt = 0
                delay = BACKOFF_SCHEDULE[min(attempt, len(BACKOFF_SCHEDULE) - 1)]
                if rotated:
                    self._log.info(
                        "relay rotated the connection, reconnecting in %ds", delay
                    )
                else:
                    self._log.warning(
                        "disconnected (%s), reconnecting in %ds", reason, delay
                    )
                if self._drain_task is None:
                    what = "relay rotated the connection" if rotated else reason
                    self._set_state(
                        State.RECONNECTING, f"{what}, reconnecting in {delay}s"
                    )
                if await self._sleep_unless_stopped(delay):
                    self._closing(CloseReason.SHUTDOWN)
                    return
                attempt += 1
        except asyncio.CancelledError:
            self._closing(CloseReason.CANCELLED)
            raise
        except BaseException as exc:
            self._closing(CloseReason.ERROR)
            detail = repr(exc)
            raise
        finally:
            await self._cancel_inflight_handlers()
            if self._http is not None:
                await self._http.aclose()
                self._http = None
            self._closing(CloseReason.SHUTDOWN)
            self._set_state(State.CLOSED, detail)

    def shutdown(self) -> None:
        """Shut down gracefully: finish the requests in flight, then close.

        New requests are refused meanwhile. Called again, it stops now,
        cancelling the requests in flight. Safe to call from a signal handler.
        """
        if self._state == State.CLOSED:
            # run() has returned already: there is nothing left to drain
            return
        if self._drain_task is None:
            self._drain_task = asyncio.get_running_loop().create_task(self._drain())
            self._set_state(State.DRAINING)
            # if disconnected, reconnect now to deliver what's held
            self._wakeup.set()
            return
        self._log.warning("shutting down now")
        self._stop_now = True
        for task in self._tasks.values():
            task.cancel()
        self._all_acked.set()

    async def _drain(self) -> None:
        deadline = time.monotonic() + self._shutdown_grace
        tasks = list(self._tasks.values())
        self._log.info(
            "shutting down, finishing %d in-flight requests (up to %gs)",
            len(tasks),
            self._shutdown_grace,
        )
        if tasks:
            await asyncio.wait(tasks, timeout=self._shutdown_grace)

        # the relay acks each response: until then it may be lost, so keep the
        # connection (reconnecting if needed) for the time left
        if self._unacked and not self._stop_now:
            self._all_acked.clear()
            try:
                await asyncio.wait_for(
                    self._all_acked.wait(), max(0.0, deadline - time.monotonic())
                )
            except asyncio.TimeoutError:
                pass

        unfinished = sum(not task.done() for task in tasks)
        if unfinished or self._unacked:
            self._log.warning(
                "shutdown grace over: %d requests unfinished, %d responses unacked",
                unfinished,
                len(self._unacked),
            )
        self._stopped.set()
        self._wakeup.set()
        # 1001: the relay fails what's left at once, rather than waiting for a
        # reconnect that won't come
        if self._ws is not None:
            await self._ws.close(code=1001, reason="client shutting down")

    async def _sleep_unless_stopped(self, delay: float) -> bool:
        if self._drain_task is not None:
            delay = min(delay, 1.0)
        try:
            await asyncio.wait_for(self._wakeup.wait(), timeout=delay)
        except asyncio.TimeoutError:
            pass
        self._wakeup.clear()
        return self._stopped.is_set()

    async def _connect(self) -> None:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Spectral-Bridge-Protocol": str(PROTOCOL_VERSION),
        }
        async with websockets.connect(
            self.relay_url,
            additional_headers=headers,
            ping_interval=KEEPALIVE_INTERVAL,
            ping_timeout=KEEPALIVE_TIMEOUT,
            max_size=self._max_ws_message_bytes,
        ) as ws:
            # wait for the connected confirmation frame
            msg = _parse_frame(await ws.recv())
            if msg is None or msg.get("type") != "connected":
                raise ProtocolError(f"unexpected first frame: {msg}")
            if msg.get("protocol") != PROTOCOL_VERSION:
                raise _UnsupportedRelay(msg.get("protocol"))
            self._log.info("connected to relay")
            if self._stopped.is_set():
                # the shutdown ended while this connection was being made
                await ws.close(code=1001, reason="client shutting down")
                return

            self._ws = ws
            if self._drain_task is None:
                self._set_state(State.CONNECTED)
            try:
                await self._resend_unacked(ws)
                await self._listen(ws)
            finally:
                self._ws = None

    async def _listen(self, ws: ClientConnection) -> None:
        async for raw in ws:
            # a malformed frame is logged and dropped: it must not stop the
            # client, and every other request it's handling
            data = _parse_frame(raw)
            if data is None:
                self._log.warning("malformed frame: %s", _for_log(raw))
                continue

            msg_type = data.get("type")
            if msg_type not in ("request", "ack"):
                self._log.warning("unknown frame type=%s", msg_type)
                continue

            request_id = data.get("request_id")
            payload = data.get("payload")
            if not isinstance(request_id, str) or (
                msg_type == "request" and not isinstance(payload, dict)
            ):
                self._log.warning("malformed frame: %s", _for_log(raw))
                continue

            if msg_type == "request":
                await self._on_request(ws, request_id, payload, len(raw))
            else:
                if self._unacked.pop(request_id, None) is not None:
                    record = self._records.pop(request_id, None)
                    if record is not None:
                        record.acked = True
                        self._emit(ResponseAcked(record))
                if not self._unacked:
                    self._all_acked.set()

    async def _on_request(
        self,
        ws: ClientConnection,
        request_id: str,
        payload: dict[str, Any],
        size: int = 0,
    ) -> None:
        await _send(ws, {"type": "ack", "request_id": request_id})

        if request_id in self._tasks:
            # a request received again must never reach the adapter twice
            return

        if request_id in self._unacked:
            # answered already, but the response may have been lost too
            await _send(ws, self._unacked[request_id][1])
            return

        record = _new_record(request_id, payload, size)
        self._conversations.start(record, payload.get("body"))
        if self._capture_bodies:
            record.request_body = payload.get("body")
        self._records[request_id] = record
        if self._drain_task is not None:
            # refused at once, so the caller can retry it elsewhere, or later
            self._log.info("shutting down, refusing request %s", request_id)
            record.error_origin = ErrorOrigin.BRIDGE_REFUSED
            await self._respond(
                record, _error_payload(503, "client shutting down")
            )
            return

        task = asyncio.create_task(self._handle_request(record, payload))
        self._tasks[request_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(request_id, None))

    async def _handle_request(
        self, record: RequestRecord, payload: dict[str, Any]
    ) -> None:
        # past this, the relay stops waiting for the response
        deadline = time.monotonic() + self._request_timeout
        self._emit(RequestStarted(record))
        try:
            response = await self._call_adapter(record, payload)
        except asyncio.CancelledError:
            # cancelled by a shutdown that stopped waiting: never answered
            self._records.pop(record.request_id, None)
            self._conversations.forget(record)
            raise
        await self._respond(record, response, deadline, payload.get("body"))

    async def _respond(
        self,
        record: RequestRecord,
        payload: dict[str, Any],
        deadline: float | None = None,
        request_body: Any = None,
    ) -> None:
        """Send a response, keeping it until the relay acks it."""
        request_id = record.request_id
        if deadline is None:
            deadline = time.monotonic() + self._request_timeout
        frame = {"type": "response", "request_id": request_id, "payload": payload}
        size = len(json.dumps(frame))
        if size > self._max_ws_message_bytes:
            self._log.warning(
                "response for %s too large to relay (%d bytes)", request_id, size
            )
            payload = _error_payload(502, "response too large to relay")
            frame["payload"] = payload
            record.error_origin = ErrorOrigin.FRAME_TOO_LARGE
        status = payload.get("status")
        record.status = status if isinstance(status, int) else None
        if self._capture_bodies:
            record.response_body = payload.get("body")
        if record.message is None and record.error_origin is not None:
            record.message = error_message(payload.get("body"))
        record.finished_at = time.time()
        self._conversations.finish(record, request_body, payload.get("body"))
        self._emit(RequestFinished(record))
        self._drop_expired_unacked()
        self._unacked[request_id] = (deadline, frame)
        ws = self._ws
        if ws is None or not await _send(ws, frame):
            self._log.info("relay disconnected, holding response for %s", request_id)

    def _drop_expired_unacked(self) -> None:
        """Drop the responses the relay has given up on, never acked."""
        now = time.monotonic()
        for request_id, (deadline, _) in list(self._unacked.items()):
            if now > deadline:
                del self._unacked[request_id]
                self._log.warning("dropped response for %s, never acked", request_id)
                record = self._records.pop(request_id, None)
                if record is not None:
                    self._emit(ResponseDropped(record))

    async def _resend_unacked(self, ws: ClientConnection) -> None:
        self._drop_expired_unacked()
        resent = 0
        for _, frame in list(self._unacked.values()):
            if not await _send(ws, frame):
                break
            resent += 1
        if resent:
            self._log.info("resent %d unacked responses", resent)

    async def _call_adapter(
        self, record: RequestRecord, payload: dict[str, Any]
    ) -> dict[str, Any]:
        request_id = record.request_id
        body = payload.get("body", {})
        adapter_headers = _headers_for_adapter(payload.get("headers"))
        adapter_headers[REQUEST_ID_HEADER] = request_id
        path = payload.get("path", ADAPTER_CHAT_PATH)
        if not isinstance(path, str) or path not in ADAPTER_ALLOWED_PATHS:
            self._log.warning("rejected unknown adapter path %r", path)
            record.error_origin = ErrorOrigin.BRIDGE_REFUSED
            return _error_payload(404, "unknown adapter path")
        url = f"{self.adapter_url}{path}"

        t0 = time.monotonic()
        try:
            try:
                resp = await self._http.post(url, json=body, headers=adapter_headers)
            finally:
                record.adapter_ms = (time.monotonic() - t0) * 1000
            response_body = resp.json()
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            self._log.warning("adapter unavailable (%r)", exc)
            record.error_origin = ErrorOrigin.ADAPTER_CONNECT
            return _error_payload(503, "adapter unavailable")
        except httpx.TimeoutException as exc:
            # the adapter is there, but slower than request_timeout: not the
            # same failure as one that is down, and not fixed the same way
            self._log.warning(
                "adapter timed out after %gs (%r)", self._request_timeout, exc
            )
            record.error_origin = ErrorOrigin.ADAPTER_TIMEOUT
            return _error_payload(
                504, f"adapter timed out after {self._request_timeout:g}s"
            )
        except httpx.TransportError as exc:
            self._log.warning("adapter connection failed (%r)", exc)
            record.error_origin = ErrorOrigin.ADAPTER_CONNECT
            return _error_payload(502, "adapter connection failed")
        except ValueError:
            # resp.json() on a body that is not JSON
            self._log.warning(
                "adapter returned %d with a body that is not json for %s",
                resp.status_code,
                request_id,
            )
            record.response_bytes = len(resp.content)
            record.error_origin = ErrorOrigin.ADAPTER_INVALID
            return _error_payload(502, "adapter returned a body that is not json")
        except Exception:
            self._log.exception("error handling request %s", request_id)
            record.error_origin = ErrorOrigin.CLIENT_ERROR
            return _error_payload(500, "internal relay client error")

        record.response_bytes = len(resp.content)
        record.server_timing = parse_server_timing(resp.headers.get("server-timing"))
        record.input_tokens, record.output_tokens = usage_tokens(response_body)
        record.response_id = string_field(response_body, "id")

        # we forward as is, even if we have an error, but we log here
        # as well for visibility
        if resp.status_code >= 400:
            record.error_origin = origin_from_adapter_error(response_body)
            record.message = error_message(response_body)
            self._log.warning(
                "adapter returned %d for %s: %s",
                resp.status_code,
                request_id,
                _for_log(response_body),
            )

        return {
            "status": resp.status_code,
            "headers": {"content-type": "application/json"},
            "body": response_body,
        }


class _UnsupportedRelay(Exception):
    """The relay speaks another protocol version."""

    def __init__(self, version: object) -> None:
        super().__init__(f"relay speaks protocol version {version}")
        self.version = version


def _new_record(request_id: str, payload: dict[str, Any], size: int) -> RequestRecord:
    path = payload.get("path", ADAPTER_CHAT_PATH)
    body = payload.get("body")
    return RequestRecord(
        request_id=request_id,
        path=path if isinstance(path, str) else repr(path),
        started_at=time.time(),
        request_bytes=size,
        traceparent=header_value(payload.get("headers"), "traceparent"),
        previous_response_id=string_field(body, "previous_response_id"),
    )


def _parse_frame(raw: str | bytes) -> dict[str, Any] | None:
    """A frame's JSON object, or None if it isn't one."""
    try:
        data = json.loads(raw)
    except ValueError:  # not JSON, or bytes that aren't UTF-8
        return None
    return data if isinstance(data, dict) else None


async def _send(ws: ClientConnection, frame: dict[str, Any]) -> bool:
    try:
        await ws.send(json.dumps(frame))
    except ConnectionClosed:
        return False
    return True


def _for_log(value: object) -> str:
    """Render a value for a log line, truncated past ``MAX_LOG_BODY_CHARS``."""
    text = json.dumps(value, default=str)
    extra = len(text) - MAX_LOG_BODY_CHARS
    if extra > 0:
        return f"{text[:MAX_LOG_BODY_CHARS]}... ({extra} chars truncated)"
    return text


def _error_payload(status: int, message: str) -> dict[str, Any]:
    return {
        "status": status,
        "headers": {"content-type": "application/json"},
        "body": {"error": {"message": message}},
    }
