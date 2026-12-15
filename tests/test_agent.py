from types import SimpleNamespace

import pytest

from agentorch.agent.agent import run_agent
from agentorch.core.context import Ctx
from agentorch.core.logs import get_logger


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool_use(id, name, input):
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input)


def reply(stop_reason, *blocks):
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks))


class FakeClient:
    """Pretends to be AsyncAnthropic. Returns the replies you give it, in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.messages = self  # so that client.messages.create(...) works

    async def create(self, **kwargs):
        self.calls += 1
        return self.replies.pop(0)


@pytest.fixture
def ctx():
    return Ctx(request_id="test", log=get_logger(request_id="test"))

async def test_answer_without_tools(ctx, tmp_path):
    client = FakeClient([reply("end_turn", text("Hi Uday!"))])
    messages = [{"role": "user", "content": "I'm Uday"}]

    answer = await run_agent(ctx, client, "fake-model", messages, tmp_path)

    assert answer == "Hi Uday!"
    assert client.calls == 1


async def test_reads_file_then_answers(ctx, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("buy milk")
    client = FakeClient([
        reply("tool_use", tool_use("call_1", "read_file", {"path": str(notes)})),
        reply("end_turn", text("It says buy milk")),
    ])
    messages = [{"role": "user", "content": "What is in notes.txt?"}]

    answer = await run_agent(ctx, client, "fake-model", messages, tmp_path)

    assert answer == "It says buy milk"
    tool_result = messages[2]["content"][0]
    assert tool_result["tool_use_id"] == "call_1"
    assert tool_result["content"] == "buy milk"
    assert tool_result["is_error"] is False


async def test_missing_file_goes_back_as_error(ctx, tmp_path):
    client = FakeClient([
        reply("tool_use", tool_use("call_1", "read_file", {"path": "no_such_file.txt"})),
        reply("end_turn", text("That file does not exist")),
    ])
    messages = [{"role": "user", "content": "Read no_such_file.txt"}]

    answer = await run_agent(ctx, client, "fake-model", messages, tmp_path)

    assert answer == "That file does not exist"
    assert messages[2]["content"][0]["is_error"] is True


async def test_stops_at_max_loop(ctx, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("x")
    stuck = reply("tool_use", tool_use("call_1", "read_file", {"path": str(notes)}))
    client = FakeClient([stuck] * 10)
    messages = [{"role": "user", "content": "loop forever"}]

    answer = await run_agent(ctx, client, "fake-model", messages, tmp_path, max_loop=3)

    assert answer == "(stopped: too many tool rounds)"
    assert client.calls == 3