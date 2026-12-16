"""Fakes for tests: a pretend model that replies with whatever the test scripted.

No network, no API key, no cost, and the same answer every time. The test decides exactly
what the "model" does, so it can check exactly what OUR code does in response.
"""

import copy
from types import SimpleNamespace


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool_use(id, name, input):
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input)


def reply(stop_reason, *blocks, input_tokens=10, output_tokens=5):
    """One model response, shaped like the anthropic SDK's Message."""
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=list(blocks),
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


class FakeClient:
    """Pretends to be AsyncAnthropic. Returns the replies you give it, in order.

    Every request is saved (with a copy of the messages, because the loop changes the
    list afterwards), so tests can check what the model was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.messages = self  # so that client.messages.create(...) works

    @property
    def calls(self):
        return len(self.requests)

    async def create(self, **kwargs):
        kwargs["messages"] = copy.deepcopy(kwargs["messages"])
        self.requests.append(kwargs)
        if not self.replies:
            raise AssertionError("the fake model ran out of scripted replies")
        return self.replies.pop(0)


class Recorder:
    """An on_event sink that remembers every event."""

    def __init__(self):
        self.events = []

    async def __call__(self, event, data):
        self.events.append((event, data))

    def types(self):
        return [event for event, _ in self.events]


def approver(answer):
    """A fake user who always says `answer` (True = yes) and remembers what was asked."""
    asked = []

    async def ask(name, tool_input, reason):
        asked.append((name, tool_input, reason))
        return answer

    ask.asked = asked
    return ask
