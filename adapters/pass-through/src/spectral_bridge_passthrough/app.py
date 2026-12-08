"""Pass-through adapter.

Forwards OpenAI-compatible requests (Chat Completions and/or Responses) to a
local endpoint. Use when the target already exposes /v1/chat/completions
and/or /v1/responses.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

log = logging.getLogger(__name__)

# logged bodies are truncated: they are unbounded and may echo request content
MAX_LOG_BODY_CHARS = 1024


def _for_log(value: object) -> str:
    text = str(value)
    extra = len(text) - MAX_LOG_BODY_CHARS
    if extra > 0:
        return f"{text[:MAX_LOG_BODY_CHARS]}... ({extra} chars truncated)"
    return text

TARGET_URL = os.environ.get("TARGET_URL", "").rstrip("/")

# seconds to wait for the target; kept a little under the relay client's own
# request timeout (600 s by default), so a slow target is reported by this
# adapter as target_timeout rather than by the client as adapter_timeout
DEFAULT_TARGET_TIMEOUT = 595.0
TARGET_TIMEOUT = os.environ.get("TARGET_TIMEOUT", "")

# set by `spectral-bridge start` for each adapter it spawns, and echoed by
# /health: the CLI checks it to be sure it reached its own adapter, not another
# process listening on the same port
ADAPTER_NONCE = os.environ.get("SPECTRAL_BRIDGE_ADAPTER_NONCE", "")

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


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    messages: list[dict[str, Any]]
    model: str | None = None


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    input: str | list = ""
    model: str | None = None


def _forward_headers(request: Request) -> dict[str, str]:
    return {
        name: value
        for name, value in request.headers.items()
        if name.lower() not in _HOP_BY_HOP_HEADERS
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not TARGET_URL:
        raise RuntimeError("TARGET_URL environment variable is required")
    timeout = _target_timeout()
    client = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0))
    app.state.http_client = client
    app.state.target_timeout = timeout
    try:
        yield
    finally:
        await client.aclose()


def _target_timeout() -> float:
    if not TARGET_TIMEOUT:
        return DEFAULT_TARGET_TIMEOUT
    try:
        timeout = float(TARGET_TIMEOUT)
    except ValueError:
        timeout = 0.0
    if timeout <= 0:
        raise RuntimeError("TARGET_TIMEOUT must be a positive number of seconds")
    return timeout


app = FastAPI(title="spectral-bridge pass-through adapter", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    log.warning("request validation failed: %s", _for_log(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.get("/health")
async def health():
    body = {"status": "ok", "target": TARGET_URL}
    if ADAPTER_NONCE:
        body["nonce"] = ADAPTER_NONCE
    return body


async def _forward(path: str, body: BaseModel, request: Request) -> JSONResponse:
    url = f"{TARGET_URL}{path}"
    headers = _forward_headers(request)
    # the relay request id, so these lines can be matched to `spectral-bridge trace`
    rid = request.headers.get("x-spectral-request-id")
    tag = f"[{rid[:8]}] " if rid else ""
    client: httpx.AsyncClient = request.app.state.http_client

    try:
        resp = await client.post(
            url, json=body.model_dump(exclude_unset=True), headers=headers
        )
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        log.warning("%starget unreachable: %s", tag, exc)
        return JSONResponse(
            status_code=502,
            content={
                "error": {"message": "target unreachable", "type": "target_connect"}
            },
        )
    except httpx.TimeoutException as exc:
        timeout = getattr(request.app.state, "target_timeout", DEFAULT_TARGET_TIMEOUT)
        log.warning("%starget timed out after %gs: %r", tag, timeout, exc)
        return JSONResponse(
            status_code=504,
            content={
                "error": {
                    "message": f"target timed out after {timeout:g}s",
                    "type": "target_timeout",
                }
            },
        )

    try:
        content = resp.json()
    except Exception:
        content = {"error": {"message": resp.text}}

    if resp.status_code >= 400:
        log.warning(
            "%starget returned %s: %s", tag, resp.status_code, _for_log(content)
        )

    # the target's own timing breakdown, if it gives one, reaches `trace`
    timing = resp.headers.get("server-timing")
    extra = {"server-timing": timing} if timing else None
    return JSONResponse(status_code=resp.status_code, content=content, headers=extra)


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request):
    return await _forward("/v1/chat/completions", body, request)


@app.post("/v1/responses")
async def responses(body: ResponsesRequest, request: Request):
    return await _forward("/v1/responses", body, request)
