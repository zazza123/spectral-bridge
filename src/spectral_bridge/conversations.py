"""Which requests are turns of the same conversation.

The relay sends one request per turn and does not say which conversation it
belongs to, except on ``/v1/spectrograph``. The bodies do, each in its own way:

- Spectrograph: ``conversation_id`` and ``turn``;
- Responses: ``previous_response_id`` is the ``id`` of the turn before;
- Chat Completions (and Responses without that id): the request repeats the
  whole history, so it starts with the messages and the reply of the turn
  before.

The last one is a match on content: when several conversations are identical so
far, a turn goes to the one answered last. Only keyed hashes of the messages
are kept, with a key that never leaves the process.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from spectral_bridge.events import RequestRecord

logger = logging.getLogger("spectral_bridge.conversations")

#: how many answered turns a tracker remembers
MAX_LINKS = 10_000
#: a longer conversation id is replaced by its hash
MAX_ID_CHARS = 256


def _text(content: Any) -> str:
    """The text of a message: a string, or the text parts of a list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = (p if isinstance(p, str) else p.get("text") if isinstance(p, dict) else None for p in content)
        return "".join(p for p in parts if isinstance(p, str))
    return ""


def _call(function: dict[str, Any]) -> str:
    # strings only: the values come from outside, and may be nested without end
    name, arguments = function.get("name"), function.get("arguments")
    return f"{name if isinstance(name, str) else '?'}({arguments if isinstance(arguments, str) else ''})"


def _calls(message: dict[str, Any]) -> list[tuple[str, str]]:
    """The tool calls of a Chat Completions message, one line each."""
    calls = message.get("tool_calls")
    found = []
    for call in calls if isinstance(calls, list) else []:
        function = call.get("function") if isinstance(call, dict) else None
        if isinstance(function, dict):
            found.append(("call", _call(function)))
    return found


def request_messages(body: Any) -> list[tuple[str, str]]:
    """Every message of a request, as (role, text). Tool calls have the role
    ``call``, their results ``tool``."""
    if not isinstance(body, dict):
        return []
    items = body.get("messages", body.get("input"))
    if isinstance(items, str):
        return [("user", items)]
    return _items(items)


def _items(items: Any) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("role"), str):
            calls = _calls(item)
            text = _text(item.get("content"))
            if text or not calls:
                found.append((item["role"], text))
            found.extend(calls)
        elif item.get("type") == "function_call":
            found.append(("call", _call(item)))
        elif item.get("type") == "function_call_output":
            output = item.get("output")
            found.append(("tool", _text(output)))
    return found


def reply_messages(body: Any) -> list[tuple[str, str]]:
    """What an answer says, as (role, text): text, and tool calls."""
    if not isinstance(body, dict):
        return []
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        return _items([{"role": "assistant", **message}]) if isinstance(message, dict) else []
    return _items(body.get("output"))


def split_history(messages: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """The messages up to the bot's last one, and the new ones after it."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i][0] in ("assistant", "call"):
            return messages[: i + 1], messages[i + 1 :]
    return [], messages


@dataclass
class _Link:
    """An answered turn, that a later request may continue."""

    conversation: str
    turn: int | None
    taken: bool = False


class ConversationTracker:
    """Sets ``conversation`` and ``turn`` on the records of one client.

    Best effort: bodies come from outside, and one it cannot read leaves the
    request a conversation of its own, never unanswered.
    """

    def __init__(self) -> None:
        self._key = os.urandom(16)
        self._links: OrderedDict[str, list[_Link]] = OrderedDict()
        self._count = 0  # links in all of the lists
        #: the turn each request in flight continues
        self._parents: dict[str, _Link] = {}

    def start(self, record: RequestRecord, body: Any) -> None:
        try:
            self._start(record, body)
        except Exception as exc:  # RecursionError included
            logger.warning("cannot tell the conversation of %s (%s)", record.request_id, type(exc).__name__)
            record.conversation, record.turn = record.request_id, None

    def finish(self, record: RequestRecord, body: Any, answer: Any) -> None:
        try:
            self._finish(record, body, answer)
        except Exception as exc:
            logger.warning("cannot follow the conversation of %s (%s)", record.request_id, type(exc).__name__)

    def _start(self, record: RequestRecord, body: Any) -> None:
        if isinstance(body, dict) and isinstance(body.get("conversation_id"), str):
            name = body["conversation_id"]
            record.conversation = name if len(name) <= MAX_ID_CHARS else self._digest(name)
            turn = body.get("turn")
            record.turn = turn if isinstance(turn, int) and not isinstance(turn, bool) else None
            return
        record.conversation, record.turn = record.request_id, 1
        history, _ = split_history(request_messages(body))
        if record.previous_response_id:
            key, unseen = self._digest(f"id:{record.previous_response_id}"), None
        elif history:
            # its turn number is still known when the earlier turns are not
            key, unseen = self._hash(history), 1 + sum(role == "user" for role, _ in history)
        else:
            return
        links = self._links.get(key)
        if not links:
            record.turn = unseen
            return
        link = next((x for x in reversed(links) if not x.taken), links[-1])
        link.taken = True
        self._parents[record.request_id] = link
        record.conversation = link.conversation
        record.turn = link.turn + 1 if link.turn is not None else None

    def _finish(self, record: RequestRecord, body: Any, answer: Any) -> None:
        parent = self._parents.pop(record.request_id, None)
        if not record.ok:
            if parent is not None:
                parent.taken = False  # the same turn may be tried again
            return
        if record.conversation is None:
            return
        link = _Link(record.conversation, record.turn)
        if record.response_id:
            self._remember(self._digest(f"id:{record.response_id}"), link)
        messages = request_messages(body)
        reply = reply_messages(answer)
        if messages and reply:
            self._remember(self._hash(messages + reply), link)

    def forget(self, record: RequestRecord) -> None:
        """The request was cancelled: it will never finish."""
        self._parents.pop(record.request_id, None)

    def _remember(self, key: str, link: _Link) -> None:
        links = self._links.setdefault(key, [])
        links.append(link)
        self._count += 1
        if len(links) > 100:  # identical openings, repeated forever
            del links[0]
            self._count -= 1
        self._links.move_to_end(key)
        while self._count > MAX_LINKS:
            self._count -= len(self._links.popitem(last=False)[1])

    def _hash(self, messages: list[tuple[str, str]]) -> str:
        return self._digest(json.dumps([(role, text.strip()) for role, text in messages]))

    def _digest(self, text: str) -> str:
        return hashlib.blake2b(text.encode("utf-8", "surrogatepass"), key=self._key, digest_size=16).hexdigest()
