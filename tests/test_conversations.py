import pytest

from spectral_bridge.conversations import (
    ConversationTracker,
    reply_messages,
    request_messages,
    split_history,
)
from spectral_bridge.events import RequestRecord


def user(text):
    return {"role": "user", "content": text}


def bot(text):
    return {"role": "assistant", "content": text}


class Client:
    """Runs requests through a tracker, one after the other."""

    def __init__(self):
        self.tracker = ConversationTracker()
        self.n = 0

    def start(self, body):
        self.n += 1
        record = RequestRecord(f"r{self.n}", "/v1/x", 0.0, previous_response_id=body.get("previous_response_id"))
        self.tracker.start(record, body)
        return record

    def finish(self, record, body, answer, status=200):
        record.status = status
        record.response_id = answer.get("id")
        self.tracker.finish(record, body, answer)

    def chat(self, messages, reply, status=200):
        body = {"messages": messages}
        record = self.start(body)
        self.finish(record, body, {"choices": [{"message": bot(reply)}]}, status)
        return record.conversation, record.turn

    def respond(self, text, previous=None, new_id=None):
        body = {"input": text, "previous_response_id": previous}
        record = self.start(body)
        self.finish(record, body, {"id": new_id, "output": []})
        return record.conversation, record.turn


def test_chat_turns_are_linked_by_their_history():
    c = Client()
    assert c.chat([user("hi")], "hello") == ("r1", 1)
    assert c.chat([user("other")], "yes?") == ("r2", 1)
    two = [user("hi"), bot("hello"), user("bye")]
    assert c.chat(two, "ciao") == ("r1", 2)
    assert c.chat([*two, bot("ciao"), user("wait")], "what") == ("r1", 3)


def test_identical_openings_stay_separate_conversations():
    c = Client()
    for _ in range(2):
        c.chat([user("hi")], "hello")
    follow = [user("hi"), bot("hello")]
    found = {c.chat([*follow, user(text)], "ok")[0] for text in ("a", "b")}
    assert found == {"r1", "r2"}


def test_a_failed_turn_can_be_tried_again():
    c = Client()
    c.chat([user("hi")], "hello")
    body = [user("hi"), bot("hello"), user("statement")]
    assert c.chat(body, "", status=500) == ("r1", 2)
    assert c.chat(body, "here") == ("r1", 2)


def test_responses_turns_are_linked_by_id():
    c = Client()
    assert c.respond("a", new_id="x1") == ("r1", 1)
    assert c.respond("a", new_id="y1") == ("r2", 1)
    assert c.respond("b", previous="x1", new_id="x2") == ("r1", 2)
    assert c.respond("c", previous="gone") == ("r4", None)


def test_history_of_an_unseen_conversation_still_gives_the_turn():
    assert Client().chat([user("hi"), bot("hello"), user("x")], "y") == ("r1", 2)


def test_spectrograph_says_it_itself():
    record = Client().start({"conversation_id": "conv", "turn": 4, "end": True})
    assert (record.conversation, record.turn) == ("conv", 4)


@pytest.mark.parametrize("body", [None, [], "x", {}, {"messages": 3}, {"messages": [1, {"role": 2}]}, {"input": [{}]}])
def test_odd_bodies_are_single_turns(body):
    tracker, record = ConversationTracker(), RequestRecord("r", "/v1/x", 0.0)
    tracker.start(record, body)
    record.status = 200
    tracker.finish(record, body, body)
    assert (record.conversation, record.turn) == ("r", 1)


def test_messages_are_read_from_every_shape():
    parts = {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}
    assert request_messages(parts) == [("user", "ab")]
    call = {"type": "function_call", "name": "f", "arguments": "{}"}
    result = {"type": "function_call_output", "output": "42"}
    assert request_messages({"input": [user("q"), call, result]}) == [("user", "q"), ("call", "f({})"), ("tool", "42")]
    assert split_history([("user", "q"), ("call", "f({})"), ("tool", "42")])[1] == [("tool", "42")]
    tools = {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}
    assert reply_messages({"choices": [{"message": tools}]}) == [("call", "f({})")]


def test_hostile_bodies_never_raise_and_never_pile_up(monkeypatch):
    deep = []
    for _ in range(100_000):
        deep = [deep]
    c = Client()
    for item in (
        {"type": "function_call", "name": deep, "arguments": deep},
        {"type": "function_call_output", "output": deep},
        {"role": "assistant", "tool_calls": [{"function": {"name": deep}}]},
    ):
        body = {"input": [item]}
        c.finish(c.start(body), body, {"output": [item]})

    def broken(*_):
        raise RecursionError

    with monkeypatch.context() as patch:
        patch.setattr("spectral_bridge.conversations.request_messages", broken)
        record = c.start({"messages": []})
        c.finish(record, {}, {})
    assert (record.conversation, record.turn) == (record.request_id, None)

    long = c.start({"conversation_id": "x" * 100_000, "turn": 1})
    assert len(long.conversation) < 100

    monkeypatch.setattr("spectral_bridge.conversations.MAX_LINKS", 50)
    for i in range(300):
        c.respond("same" if i % 2 else str(i), new_id=f"{i}" * 1000)
        c.chat([user("same")], "reply")
    links = c.tracker._links
    assert sum(map(len, links.values())) == c.tracker._count <= 50 and max(map(len, links)) < 100
