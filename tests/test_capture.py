import json
import os
import time

import pytest

from spectral_bridge.cli.capture import REDACTED, CaptureStore, record_to_dict, redact
from spectral_bridge.events import ErrorOrigin, RequestRecord


def test_redact_replaces_keys_at_any_depth_ignoring_case():
    body = {
        "messages": [{"role": "user", "content": "hi", "User_Email": "a@b.c"}],
        "meta": {"api_key": "sk-1", "nested": [{"api_key": "sk-2"}]},
        "keep": "me",
    }
    out, count = redact(body, frozenset({"user_email", "api_key"}))
    assert count == 3
    assert out["messages"][0]["User_Email"] == REDACTED
    assert out["meta"]["api_key"] == REDACTED
    assert out["meta"]["nested"][0]["api_key"] == REDACTED
    assert out["keep"] == "me"
    assert body["meta"]["api_key"] == "sk-1"  # the original is untouched


def test_redact_without_keys_returns_the_value():
    body = {"a": 1}
    assert redact(body, frozenset()) == (body, 0)


def test_record_to_dict_is_json_ready():
    record = RequestRecord("r1", "/v1/chat/completions", 1.0, status=504)
    record.error_origin = ErrorOrigin.ADAPTER_TIMEOUT
    data = record_to_dict(record)
    assert data["error_origin"] == "adapter_timeout" and data["ok"] is False
    json.dumps(data)


@pytest.fixture
def store(tmp_path):
    store = CaptureStore(tmp_path / "captures", ttl_hours=1)
    store.start()
    yield store
    store.close()


def test_store_writes_private_files_and_finds_by_prefix(store):
    now = time.time()
    store.put("one", {"request_id": "abc-1", "started_at": now - 1})
    store.put("one", {"request_id": "abc-2", "started_at": now})
    store.put("two", {"request_id": "xyz-1", "started_at": now})
    store.close()

    files = list(store.root.glob("*/*.jsonl"))
    assert files and all(oct(p.stat().st_mode & 0o777) == "0o600" for p in files)
    assert oct(store.root.stat().st_mode & 0o777) == "0o700"
    assert [e["request_id"] for e in store.find("abc")] == ["abc-2", "abc-1"]
    assert [e["agent"] for e in store.find("xyz")] == ["two"]
    assert store.find("abc", agents=["two"]) == []


def test_store_prunes_files_past_their_ttl(store):
    store.put("one", {"request_id": "old", "started_at": time.time()})
    store.close()
    (path,) = store.root.glob("one/*.jsonl")
    two_hours_ago = time.time() - 7200
    os.utime(path, (two_hours_ago, two_hours_ago))
    assert store.prune() == 1
    assert store.find("old") == []


def test_store_ttl_can_differ_per_agent(tmp_path):
    store = CaptureStore(tmp_path, ttl_hours={"short": 1, "long": 48})
    store.start()
    for agent in ("short", "long"):
        store.put(agent, {"request_id": agent, "started_at": time.time()})
    store.close()
    for path in tmp_path.glob("*/*.jsonl"):
        os.utime(path, (time.time() - 7200, time.time() - 7200))
    assert store.prune() == 1
    assert [e["request_id"] for e in store.find("")] == ["long"]


def test_store_skips_corrupt_lines(store):
    store.put("one", {"request_id": "good", "started_at": time.time()})
    store.close()
    (path,) = store.root.glob("one/*.jsonl")
    with open(path, "a") as out:
        out.write("{not json\n")
    assert [e["request_id"] for e in store.find("")] == ["good"]
