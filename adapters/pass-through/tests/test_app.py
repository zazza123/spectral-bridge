import httpx
import pytest

import spectral_bridge_passthrough.app as adapter_mod


async def test_health_returns_ok(adapter_client):
    response = await adapter_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


async def test_health_includes_target_url(adapter_client):
    response = await adapter_client.get("/health")
    assert response.json()["target"] == "http://fake-target.example.com"


async def test_completions_forwards_body_to_target(adapter_client, mock_target):
    body = {"model": "test", "messages": [{"role": "user", "content": "hello"}]}
    mock_target.post.return_value = httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": "hi"}}]},
    )

    await adapter_client.post("/v1/chat/completions", json=body)

    call_kwargs = mock_target.post.call_args.kwargs
    assert call_kwargs["json"] == body


async def test_completions_returns_target_response(adapter_client, mock_target):
    target_body = {"choices": [{"message": {"role": "assistant", "content": "reply"}}]}
    mock_target.post.return_value = httpx.Response(201, json=target_body)

    response = await adapter_client.post(
        "/v1/chat/completions",
        json={"model": "test", "messages": []},
    )

    assert response.status_code == 201
    assert response.json() == target_body


async def test_completions_strips_hop_by_hop_headers(adapter_client, mock_target):
    mock_target.post.return_value = httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
    )

    await adapter_client.post(
        "/v1/chat/completions",
        json={"model": "test", "messages": []},
        headers={
            "connection": "keep-alive",
            "transfer-encoding": "chunked",
            "host": "relay.example.com",
            "x-custom": "value",
        },
    )

    forwarded_headers = mock_target.post.call_args.kwargs["headers"]
    assert "connection" not in forwarded_headers
    assert "transfer-encoding" not in forwarded_headers
    assert "host" not in forwarded_headers


async def test_completions_preserves_other_headers(adapter_client, mock_target):
    mock_target.post.return_value = httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
    )

    await adapter_client.post(
        "/v1/chat/completions",
        json={"model": "test", "messages": []},
        headers={"x-custom-header": "sentinel-value"},
    )

    forwarded_headers = mock_target.post.call_args.kwargs["headers"]
    assert forwarded_headers.get("x-custom-header") == "sentinel-value"


async def test_target_unreachable_returns_502(adapter_client, mock_target):
    mock_target.post.side_effect = httpx.ConnectError("connection refused")

    response = await adapter_client.post(
        "/v1/chat/completions",
        json={"model": "test", "messages": []},
    )

    assert response.status_code == 502
    assert "error" in response.json()


async def test_target_unreachable_does_not_leak_exception_detail(
    adapter_client, mock_target
):
    mock_target.post.side_effect = httpx.ConnectError("connection refused")

    response = await adapter_client.post(
        "/v1/chat/completions",
        json={"model": "test", "messages": []},
    )

    assert "connection refused" not in response.text


async def test_target_timeout_returns_504(adapter_client, mock_target):
    """A slow target is a 504 target_timeout: not a 502, which says the target
    could not be reached at all."""
    mock_target.post.side_effect = httpx.ReadTimeout("timed out")

    response = await adapter_client.post(
        "/v1/chat/completions",
        json={"model": "test", "messages": []},
    )

    assert response.status_code == 504
    assert response.json() == {
        "error": {
            "message": f"target timed out after {adapter_mod.DEFAULT_TARGET_TIMEOUT:g}s",
            "type": "target_timeout",
        }
    }


async def test_target_unreachable_names_its_origin(adapter_client, mock_target):
    mock_target.post.side_effect = httpx.ConnectTimeout("connect timed out")

    response = await adapter_client.post(
        "/v1/chat/completions",
        json={"model": "test", "messages": []},
    )

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "target_connect"


async def test_responses_forwards_body_to_target(adapter_client, mock_target):
    body = {"model": "test", "input": "hello"}
    mock_target.post.return_value = httpx.Response(
        200,
        json={"output": [{"type": "message", "role": "assistant", "content": []}]},
    )

    await adapter_client.post("/v1/responses", json=body)

    call_args = mock_target.post.call_args
    assert call_args.args[0] == "http://fake-target.example.com/v1/responses"
    assert call_args.kwargs["json"] == body


async def test_responses_returns_target_response(adapter_client, mock_target):
    target_body = {"output": [{"type": "message", "role": "assistant", "content": []}]}
    mock_target.post.return_value = httpx.Response(201, json=target_body)

    response = await adapter_client.post("/v1/responses", json={"input": "hi"})

    assert response.status_code == 201
    assert response.json() == target_body


async def test_responses_strips_hop_by_hop_headers(adapter_client, mock_target):
    mock_target.post.return_value = httpx.Response(200, json={"output": []})

    await adapter_client.post(
        "/v1/responses",
        json={"input": "hi"},
        headers={
            "connection": "keep-alive",
            "transfer-encoding": "chunked",
            "host": "relay.example.com",
            "x-custom": "value",
        },
    )

    forwarded_headers = mock_target.post.call_args.kwargs["headers"]
    assert "connection" not in forwarded_headers
    assert "transfer-encoding" not in forwarded_headers
    assert "host" not in forwarded_headers


async def test_responses_preserves_other_headers(adapter_client, mock_target):
    mock_target.post.return_value = httpx.Response(200, json={"output": []})

    await adapter_client.post(
        "/v1/responses",
        json={"input": "hi"},
        headers={"x-custom-header": "sentinel-value"},
    )

    forwarded_headers = mock_target.post.call_args.kwargs["headers"]
    assert forwarded_headers.get("x-custom-header") == "sentinel-value"


async def test_responses_target_unreachable_returns_502(adapter_client, mock_target):
    mock_target.post.side_effect = httpx.ConnectError("connection refused")

    response = await adapter_client.post("/v1/responses", json={"input": "hi"})

    assert response.status_code == 502
    assert "error" in response.json()


async def test_responses_target_timeout_returns_504(adapter_client, mock_target):
    mock_target.post.side_effect = httpx.ReadTimeout("timed out")

    response = await adapter_client.post("/v1/responses", json={"input": "hi"})

    assert response.status_code == 504
    assert response.json()["error"]["type"] == "target_timeout"


async def test_missing_target_url_raises_on_startup():
    original = adapter_mod.TARGET_URL
    adapter_mod.TARGET_URL = ""
    try:
        with pytest.raises(RuntimeError, match="TARGET_URL"):
            async with adapter_mod.lifespan(adapter_mod.app):
                pass
    finally:
        adapter_mod.TARGET_URL = original


async def test_target_timeout_defaults_under_the_client_timeout(adapter_client):
    assert adapter_mod.app.state.target_timeout == 595.0


@pytest.mark.parametrize("raw, expected", [("120", 120.0), ("0.5", 0.5)])
async def test_target_timeout_from_env(monkeypatch, raw, expected):
    monkeypatch.setattr(adapter_mod, "TARGET_URL", "http://fake-target.example.com")
    monkeypatch.setattr(adapter_mod, "TARGET_TIMEOUT", raw)
    async with adapter_mod.lifespan(adapter_mod.app):
        assert adapter_mod.app.state.target_timeout == expected


@pytest.mark.parametrize("raw", ["0", "-3", "soon"])
async def test_bad_target_timeout_raises_on_startup(monkeypatch, raw):
    monkeypatch.setattr(adapter_mod, "TARGET_URL", "http://fake-target.example.com")
    monkeypatch.setattr(adapter_mod, "TARGET_TIMEOUT", raw)
    with pytest.raises(RuntimeError, match="TARGET_TIMEOUT"):
        async with adapter_mod.lifespan(adapter_mod.app):
            pass


async def test_health_has_no_nonce_unless_set(adapter_client):
    response = await adapter_client.get("/health")
    assert "nonce" not in response.json()


async def test_health_echoes_the_spawn_nonce(adapter_client, monkeypatch):
    monkeypatch.setattr(adapter_mod, "ADAPTER_NONCE", "abc123")
    response = await adapter_client.get("/health")
    assert response.json()["nonce"] == "abc123"


async def test_log_lines_carry_the_relay_request_id(adapter_client, mock_target, caplog):
    mock_target.post.side_effect = httpx.ConnectError("refused")
    await adapter_client.post(
        "/v1/chat/completions",
        json={"messages": []},
        headers={"X-Spectral-Request-Id": "0c92132f-aaaa-bbbb"},
    )
    assert "[0c92132f] target unreachable" in caplog.text


async def test_target_server_timing_is_passed_on(adapter_client, mock_target):
    mock_target.post.return_value = httpx.Response(
        200, json={"choices": []}, headers={"server-timing": "model;dur=410"}
    )
    response = await adapter_client.post("/v1/chat/completions", json={"messages": []})
    assert response.headers["server-timing"] == "model;dur=410"
