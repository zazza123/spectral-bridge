"""``send``: talk to an agent's adapter directly, without the relay.

The inner loop after a fix: no evaluation to start on the platform, no relay
involved, so nothing here can reach a caller twice. Several turns can be
chained with ``--then``; on the Responses API that checks the adapter keeps
conversations by the ``id`` it returns (``previous_response_id``, issue #9).
"""

from __future__ import annotations

import json
import secrets
import sys
import time
from pathlib import Path
from typing import Any

import click
import httpx
from rich.console import Console
from rich.text import Text

from spectral_bridge.cli import control
from spectral_bridge.cli.debug import _INK, _MUTED, _size
from spectral_bridge.cli.fleet import _DIM, _FAIL, _OK, _WARN, _ms, name_option
from spectral_bridge.cli.manifest import ManifestError, load
from spectral_bridge.cli.supervisor import socket_path
from spectral_bridge.cli.visuals import clean
from spectral_bridge.client import (
    ADAPTER_CHAT_PATH,
    ADAPTER_RESPONSES_PATH,
    REQUEST_ID_HEADER,
)
from spectral_bridge.events import (
    error_message,
    origin_from_adapter_error,
    parse_server_timing,
    usage_tokens,
)


@click.command()
@click.argument("agent")
@click.argument("message", required=False)
@name_option
@click.option(
    "--responses",
    "api",
    flag_value="responses",
    help="Use the Responses API (default: Chat Completions)",
)
@click.option("--chat", "api", flag_value="chat", default=True, hidden=True)
@click.option(
    "--body",
    "body_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Send this JSON file as the first turn's body instead of MESSAGE",
)
@click.option(
    "--then",
    "then",
    multiple=True,
    help="A further user turn in the same conversation (repeatable)",
)
@click.option(
    "--adapter-url",
    help="Send here instead of looking the agent up in the running supervisor",
)
@click.option(
    "-f",
    "--file",
    "manifest",
    help="Look the agent's adapter_url up in this manifest (no supervisor needed)",
)
@click.option(
    "--timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=600.0,
    show_default=True,
    help="Seconds to wait for each answer",
)
@click.option("--json", "as_json", is_flag=True, help="Print each answer as JSON")
def send(
    agent: str,
    message: str | None,
    fleet: str,
    api: str,
    body_file: Path | None,
    then: tuple[str, ...],
    adapter_url: str | None,
    manifest: str | None,
    timeout: float,
    as_json: bool,
) -> None:
    """Send AGENT's adapter a request directly, without the relay."""
    if (message is None) == (body_file is None):
        raise click.UsageError("give a MESSAGE, or --body with a JSON file")
    url = adapter_url or _adapter_url(agent, fleet, manifest)
    path = ADAPTER_RESPONSES_PATH if api == "responses" else ADAPTER_CHAT_PATH
    first = _read_body(body_file) if body_file else _turn(api, message or "", [], None)

    console = Console(highlight=False)
    console.print(
        Text.assemble(
            (f"  {agent} {path}", _INK),
            (f"   {url}, direct to the adapter: the relay is not involved", _DIM),
        )
    )
    history = list(first.get("messages", [])) if api == "chat" else []
    body, failed = first, False
    previous_id: str | None = None
    with httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0)) as http:
        for turn, next_message in enumerate([None, *then], start=1):
            if turn > 1:
                body = _turn(api, next_message or "", history, previous_id)
            result = _post(http, f"{url}{path}", body)
            _print_turn(console, turn, body, result, as_json)
            if not result["ok"]:
                failed = True
                if turn > 1 and api == "responses" and result["status"] in (400, 404):
                    _print_chain_break(console, turn)
                break
            previous_id = result["response_id"]
            if api == "chat":
                reply = _reply_text(result["body"])
                history = [*body["messages"], {"role": "assistant", "content": reply}]
            if api == "responses" and then and not previous_id and turn <= len(then):
                console.print(
                    Text(
                        "  ! the answer has no id: the next turn cannot continue "
                        "this conversation (issue #9)",
                        style=_WARN,
                    )
                )
    if failed:
        console.print(Text("  exit 1", style=_DIM))
        sys.exit(1)


def _adapter_url(agent: str, fleet: str, manifest: str | None) -> str:
    if manifest:
        try:
            spec = {a.name: a for a in load(manifest).agents}.get(agent)
        except ManifestError as exc:
            raise click.UsageError(str(exc)) from exc
        if spec is None:
            raise click.UsageError(f"no agent {agent} in {manifest}")
        if spec.adapter_url:
            return spec.adapter_url.rstrip("/")
        if spec.port:
            return f"http://127.0.0.1:{spec.port}"
        raise click.UsageError(
            f"{agent}'s adapter gets a free port when started: run `spectral-bridge "
            "up` and send through it, or give --adapter-url"
        )
    try:
        snapshot = control.call(socket_path(fleet), {"cmd": "snapshot"})
    except (control.Unreachable, OSError) as exc:
        raise click.UsageError(
            f"no supervisor named {fleet!r} is running to look {agent} up in: "
            "give --adapter-url, or -f bridge.toml"
        ) from exc
    for entry in snapshot["agents"]:
        if entry["name"] == agent:
            return entry["adapter"]["url"].rstrip("/")
    raise click.UsageError(f"no agent {agent} in supervisor {fleet!r}")


def _read_body(path: Path) -> dict[str, Any]:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise click.UsageError(f"{path} is not JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise click.UsageError(f"{path} must hold a JSON object")
    return body


def _turn(
    api: str, text: str, history: list[dict[str, Any]], previous_id: str | None
) -> dict[str, Any]:
    """One user turn: chat sends the whole history, Responses only the new
    message and the id it continues from (PROTOCOL.md, Responses)."""
    user = {"role": "user", "content": text}
    if api == "chat":
        return {"messages": [*history, user]}
    return {"input": [user], "previous_response_id": previous_id}


def _post(
    http: httpx.Client,
    url: str,
    body: dict[str, Any],
    *,
    prefix: str = "send",
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    request_id = f"{prefix}-{secrets.token_hex(6)}"
    t0 = time.monotonic()
    try:
        resp = http.post(url, json=body, headers={REQUEST_ID_HEADER: request_id, **(headers or {})})
    except httpx.TimeoutException:
        return _failure(request_id, t0, 504, "adapter_timeout", "no answer in time")
    except httpx.TransportError as exc:
        return _failure(request_id, t0, 503, "adapter_connect", f"cannot reach the adapter ({exc})")
    ms = (time.monotonic() - t0) * 1000
    try:
        answer = resp.json()
    except ValueError:
        return {**_failure(request_id, t0, 502, "adapter_invalid", "the body is not JSON"), "ms": ms}
    tokens = usage_tokens(answer)
    return {
        "request_id": request_id,
        "ok": resp.status_code < 400,
        "status": resp.status_code,
        "ms": ms,
        "bytes": len(resp.content),
        "body": answer,
        "response_id": answer.get("id") if isinstance(answer, dict) and isinstance(answer.get("id"), str) else None,
        "input_tokens": tokens[0],
        "output_tokens": tokens[1],
        "server_timing": parse_server_timing(resp.headers.get("server-timing")),
        "message": error_message(answer),
        "origin": None if resp.status_code < 400 else origin_from_adapter_error(answer).value,
    }


def _failure(request_id: str, t0: float, status: int, origin: str, message: str) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "ok": False,
        "status": status,
        "origin": origin,
        "ms": (time.monotonic() - t0) * 1000,
        "bytes": 0,
        "body": None,
        "response_id": None,
        "input_tokens": None,
        "output_tokens": None,
        "server_timing": {},
        "message": message,
    }


def _print_turn(
    console: Console, turn: int, body: dict[str, Any], result: dict[str, Any], as_json: bool
) -> None:
    sent = len(json.dumps(body).encode())
    if not as_json:
        body, result = clean(body), clean(result)
    out = Text(f"  → turn {turn}  {_size(sent)}", style=_INK)
    if body.get("previous_response_id"):
        out.append(f"  previous_response_id={body['previous_response_id']}", style=_MUTED)
    console.print(out)
    line = Text("  ← ", style=_INK)
    line.append(str(result["status"]), style=f"bold {_OK if result['ok'] else _FAIL}")
    line.append(f"  {_ms(result['ms'])}", style=_INK)
    if result["response_id"]:
        line.append(f"   {result['response_id']}", style=_INK)
    if result["input_tokens"] is not None:
        line.append(
            f"   usage in {result['input_tokens']} / out {result['output_tokens']}",
            style=_MUTED,
        )
    if result["server_timing"]:
        parts = " · ".join(f"{k} {_ms(v)}" for k, v in result["server_timing"].items())
        line.append(f"   {parts}", style=_MUTED)
    console.print(line)
    if as_json:
        console.print(json.dumps(result["body"], indent=2, ensure_ascii=False), style=_INK)
    elif result["ok"]:
        reply = _reply_text(result["body"])
        if reply:
            short = reply if len(reply) <= 300 else reply[:300] + "…"
            console.print(Text(f"    {short}", style=_MUTED))
    else:
        origin = result.get("origin")
        console.print(
            Text(
                f"    {origin + ': ' if origin else ''}{result['message'] or json.dumps(result['body'])}",
                style=_FAIL,
            )
        )


def _print_chain_break(console: Console, turn: int) -> None:
    console.print(
        Text.assemble(
            (f"\n  ✗ conversation broken at turn {turn}: ", f"bold {_FAIL}"),
            ("the adapter did not accept the id it returned (issue #9)", _INK),
        )
    )
    console.print(
        Text(
            "    fix: keep each response by its id until the conversation ends, "
            "or answer without previous_response_id and say so in /health",
            style=_MUTED,
        )
    )


def _reply_text(body: Any) -> str:
    """The assistant's text from a chat or Responses answer, if it has one."""
    if not isinstance(body, dict):
        return ""
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message") or {}
        content = message.get("content") if isinstance(message, dict) else None
        return content if isinstance(content, str) else ""
    texts = []
    for item in body.get("output") or []:
        if not isinstance(item, dict):
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
    return " ".join(texts)
