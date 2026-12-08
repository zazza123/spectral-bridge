import json

import pytest
from click.testing import CliRunner

from spectral_bridge.cli.main import cli


def _responses_app(stateful: bool, seen: list):
    """A Responses adapter that returns an id per turn; when not stateful it
    forgets them, as an adapter written from the old docs did (issue #9)."""
    known: set[str] = set()

    async def app(scope, receive, send):
        if scope["type"] != "http":
            return
        raw = b""
        while True:
            message = await receive()
            raw += message.get("body", b"")
            if not message.get("more_body"):
                break
        body = json.loads(raw)
        seen.append({"body": body, "headers": dict(scope["headers"])})
        previous = body.get("previous_response_id")
        if previous and previous not in known:
            status, answer = 400, {"error": {"message": "unknown previous_response_id"}}
        else:
            rid = f"resp_{len(seen)}"
            if stateful:
                known.add(rid)
            status = 200
            answer = {
                "id": rid,
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "sure"}]}],
                "usage": {"input_tokens": 10, "output_tokens": 2},
            }
        out = json.dumps(answer).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [(b"content-type", b"application/json"), (b"server-timing", b"model;dur=12")],
            }
        )
        await send({"type": "http.response.body", "body": out})

    return app


def _send(*args):
    return CliRunner().invoke(cli, ["send", *args], env={"COLUMNS": "200"})


def test_responses_chain_that_holds(make_asgi_server):
    seen: list = []
    url = make_asgi_server(_responses_app(stateful=True, seen=seen))
    result = _send("rag", "hi", "--responses", "--then", "and in Milan?", "--adapter-url", url)
    assert result.exit_code == 0, result.output
    assert seen[1]["body"] == {
        "input": [{"role": "user", "content": "and in Milan?"}],
        "previous_response_id": "resp_1",
    }
    assert seen[0]["headers"][b"x-spectral-request-id"].startswith(b"send-")
    assert "usage in 10 / out 2" in result.output and "model 12ms" in result.output
    assert "relay is not involved" in result.output


def test_responses_chain_that_breaks_names_issue_9(make_asgi_server):
    url = make_asgi_server(_responses_app(stateful=False, seen=[]))
    result = _send("rag", "hi", "--responses", "--then", "and in Milan?", "--adapter-url", url)
    assert result.exit_code == 1
    assert "conversation broken at turn 2" in result.output and "issue #9" in result.output


def test_chat_turns_carry_the_whole_history(adapter_url):
    result = _send("bot", "one", "--then", "two", "--adapter-url", adapter_url)
    assert result.exit_code == 0, result.output
    assert result.output.count("← 200") == 2


def test_body_file_is_sent_as_is(tmp_path, make_asgi_server):
    seen: list = []
    url = make_asgi_server(_responses_app(stateful=True, seen=seen))
    path = tmp_path / "turn1.json"
    path.write_text(json.dumps({"input": "hello", "model": "x"}))
    result = _send("rag", "--responses", "--body", str(path), "--adapter-url", url)
    assert result.exit_code == 0, result.output
    assert seen[0]["body"] == {"input": "hello", "model": "x"}


def test_unreachable_adapter_fails_with_its_origin():
    result = _send("bot", "hi", "--adapter-url", "http://127.0.0.1:1")
    assert result.exit_code == 1 and "adapter_connect" in result.output


def test_adapter_url_from_a_manifest(tmp_path, adapter_url, monkeypatch):
    monkeypatch.setenv("K1", "key")
    path = tmp_path / "bridge.toml"
    path.write_text(f'[agents.bot]\nkey_env = "K1"\nadapter_url = "{adapter_url}"\n')
    result = _send("bot", "hi", "-f", str(path))
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "args, message",
    [
        (["bot"], "give a MESSAGE"),
        (["bot", "hi", "--name", "nobody-runs-this"], "no supervisor named"),
    ],
)
def test_send_usage_errors(args, message, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    result = _send(*args)
    assert result.exit_code == 2 and message in result.output
