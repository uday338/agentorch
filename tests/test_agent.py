import asyncio

from fakes import FakeClient, Recorder, approver, reply, text, tool_use

from agentorch.agent.agent import STOP_MESSAGES, AgentConfig, block_to_dict, run_agent
from agentorch.agent.toolbox import build_registry


def setup(tmp_path, **config):
    return build_registry(tmp_path), AgentConfig(model="fake-model", **config)


def results_sent(messages, index=2):
    """The tool_result blocks in messages[index]."""
    return messages[index]["content"]


# ---------- the basic loop ----------


async def test_answer_without_tools(ctx, tmp_path):
    registry, config = setup(tmp_path)
    client = FakeClient([reply("end_turn", text("Hi Uday!"))])
    messages = [{"role": "user", "content": "I'm Uday"}]

    result = await run_agent(ctx, client, messages, registry, config)

    assert (result.text, result.stop, result.rounds) == ("Hi Uday!", "done", 1)
    assert client.calls == 1
    assert result.usage.input_tokens == 10 and result.usage.output_tokens == 5


async def test_a_reply_with_no_content_ends_the_run_instead_of_crashing(ctx, tmp_path):
    registry, config = setup(tmp_path)
    empty = reply("end_turn")
    empty.content = None  # what Ollama sometimes sends
    messages = [{"role": "user", "content": "hi"}]

    result = await run_agent(ctx, FakeClient([empty]), messages, registry, config)

    assert result.stop == "done"
    assert messages == [{"role": "user", "content": "hi"}]  # no empty assistant message


async def test_sends_model_system_prompt_and_tools(ctx, tmp_path):
    registry, config = setup(tmp_path, system="be brief", max_tokens=123)
    client = FakeClient([reply("end_turn", text("ok"))])

    await run_agent(ctx, client, [{"role": "user", "content": "hi"}], registry, config)

    request = client.requests[0]
    assert request["model"] == "fake-model"
    assert request["system"] == "be brief"
    assert request["max_tokens"] == 123
    assert {t["name"] for t in request["tools"]} >= {"read_file", "run_command"}


async def test_reads_file_then_answers(ctx, tmp_path):
    (tmp_path / "notes.txt").write_text("buy milk")
    registry, config = setup(tmp_path)
    client = FakeClient([
        reply("tool_use", tool_use("call_1", "read_file", {"path": "notes.txt"})),
        reply("end_turn", text("It says buy milk")),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "What is in notes.txt?"}]

    result = await run_agent(ctx, client, messages, registry, config)

    assert result.text == "It says buy milk"
    assert result.rounds == 2
    [tool_result] = results_sent(messages)
    assert tool_result == {
        "type": "tool_result", "tool_use_id": "call_1", "content": "buy milk", "is_error": False,
    }  # fmt: skip
    # the second request carried the tool result back to the model
    assert client.requests[1]["messages"][-1]["content"][0]["tool_use_id"] == "call_1"


async def test_two_tool_calls_answered_in_one_message(ctx, tmp_path):
    (tmp_path / "a.txt").write_text("A")
    (tmp_path / "b.txt").write_text("B")
    registry, config = setup(tmp_path)
    client = FakeClient([
        reply("tool_use", tool_use("c1", "read_file", {"path": "a.txt"}),
              tool_use("c2", "read_file", {"path": "b.txt"})),
        reply("end_turn", text("done")),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "read both"}]

    await run_agent(ctx, client, messages, registry, config)

    assert [r["tool_use_id"] for r in results_sent(messages)] == ["c1", "c2"]
    assert [r["content"] for r in results_sent(messages)] == ["A", "B"]


async def test_missing_file_goes_back_as_error(ctx, tmp_path):
    registry, config = setup(tmp_path)
    client = FakeClient([
        reply("tool_use", tool_use("call_1", "read_file", {"path": "no_such_file.txt"})),
        reply("end_turn", text("That file does not exist")),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "Read no_such_file.txt"}]

    result = await run_agent(ctx, client, messages, registry, config)

    assert result.text == "That file does not exist"
    assert results_sent(messages)[0]["is_error"] is True


async def test_unknown_tool_goes_back_as_error(ctx, tmp_path):
    registry, config = setup(tmp_path)
    client = FakeClient([
        reply("tool_use", tool_use("c1", "launch_rocket", {})),
        reply("end_turn", text("sorry")),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "go"}]

    await run_agent(ctx, client, messages, registry, config)

    [result] = results_sent(messages)
    assert result["is_error"] is True
    assert "unknown tool launch_rocket" in result["content"]


async def test_bad_tool_input_goes_back_as_error(ctx, tmp_path):
    registry, config = setup(tmp_path)
    client = FakeClient([
        reply("tool_use", tool_use("c1", "read_file", {"wrong": 1})),
        reply("end_turn", text("oops")),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "go"}]

    await run_agent(ctx, client, messages, registry, config)

    [result] = results_sent(messages)
    assert result["is_error"] is True
    assert "invalid input" in result["content"] and "path" in result["content"]


# ---------- limits ----------


async def test_stops_at_max_loop(ctx, tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    registry, config = setup(tmp_path, max_loop=3)
    stuck = reply("tool_use", tool_use("call_1", "read_file", {"path": "notes.txt"}))
    client = FakeClient([stuck] * 10)
    messages = [{"role": "user", "content": "loop forever"}]

    result = await run_agent(ctx, client, messages, registry, config)

    assert result.stop == "max_loop"
    assert result.text == STOP_MESSAGES["max_loop"]
    assert client.calls == 3
    # every tool_use still got its tool_result, so the conversation can be continued
    assert messages[-1]["role"] == "user"


async def test_stops_when_token_budget_is_used_up(ctx, tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    registry, config = setup(tmp_path, token_budget=500)
    expensive = reply(
        "tool_use", tool_use("c1", "read_file", {"path": "notes.txt"}), input_tokens=1000
    )
    client = FakeClient([expensive] * 5)

    result = await run_agent(ctx, client, [{"role": "user", "content": "go"}], registry, config)

    assert result.stop == "budget"
    assert client.calls == 1


async def test_max_tokens_cutoff_still_answers_every_tool_use(ctx, tmp_path):
    registry, config = setup(tmp_path)
    client = FakeClient([reply("max_tokens", tool_use("c1", "read_file", {"path": "a"}))])
    messages = [{"role": "user", "content": "go"}]

    result = await run_agent(ctx, client, messages, registry, config)

    assert result.stop == "max_tokens"
    assert results_sent(messages)[0]["tool_use_id"] == "c1"
    assert results_sent(messages)[0]["is_error"] is True


async def test_refusal_stops_the_run(ctx, tmp_path):
    registry, config = setup(tmp_path)
    client = FakeClient([reply("refusal")])

    result = await run_agent(ctx, client, [{"role": "user", "content": "x"}], registry, config)

    assert result.stop == "refusal"


# ---------- guardrails and approvals ----------


async def test_dangerous_command_is_blocked_and_never_runs(ctx, tmp_path):
    victim = tmp_path / "keep_me"
    victim.mkdir()
    registry, config = setup(tmp_path, approval_mode="auto")  # even auto-approve can't allow it
    client = FakeClient([
        reply("tool_use", tool_use("c1", "run_command", {"command": "rm -rf keep_me"})),
        reply("end_turn", text("ok")),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "clean up"}]
    ask = approver(True)

    await run_agent(ctx, client, messages, registry, config, approver=ask)

    [result] = results_sent(messages)
    assert result["is_error"] is True
    assert result["content"].startswith("Blocked by a guardrail: recursive delete")
    assert victim.exists()
    assert ask.asked == []  # blocked means blocked: the user is not even asked


async def test_edit_needs_approval_and_a_no_leaves_the_file_alone(ctx, tmp_path):
    file = tmp_path / "app.py"
    file.write_text("x = 1\n")
    registry, config = setup(tmp_path)  # approval_mode="ask" is the default
    edit = {"path": "app.py", "old_text": "x = 1", "new_text": "x = 2"}
    client = FakeClient([
        reply("tool_use", tool_use("c1", "edit_file", edit)),
        reply("end_turn", text("ok")),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "change x"}]
    ask = approver(False)

    await run_agent(ctx, client, messages, registry, config, approver=ask)

    assert ask.asked == [("edit_file", edit, "changes files")]
    assert file.read_text() == "x = 1\n"
    [result] = results_sent(messages)
    assert result["is_error"] is True
    assert "did not approve" in result["content"]


async def test_edit_runs_when_the_user_says_yes(ctx, tmp_path):
    file = tmp_path / "app.py"
    file.write_text("x = 1\n")
    registry, config = setup(tmp_path)
    client = FakeClient([
        reply("tool_use", tool_use("c1", "edit_file",
                                   {"path": "app.py", "old_text": "x = 1", "new_text": "x = 2"})),
        reply("end_turn", text("done")),
    ])  # fmt: skip
    events = Recorder()

    await run_agent(
        ctx, client, [{"role": "user", "content": "change x"}], registry, config,
        approver=approver(True), on_event=events,
    )  # fmt: skip

    assert file.read_text() == "x = 2\n"
    assert events.types() == [
        "tool_call", "approval_needed", "approval_result", "tool_result", "assistant_text", "done",
    ]  # fmt: skip


async def test_without_an_approver_asking_means_no(ctx, tmp_path):
    file = tmp_path / "app.py"
    file.write_text("x = 1\n")
    registry, config = setup(tmp_path)
    client = FakeClient([
        reply("tool_use", tool_use("c1", "create_file", {"path": "new.py", "content": "y"})),
        reply("end_turn", text("ok")),
    ])  # fmt: skip

    await run_agent(ctx, client, [{"role": "user", "content": "go"}], registry, config)

    assert not (tmp_path / "new.py").exists()


async def test_auto_mode_runs_writes_without_asking(ctx, tmp_path):
    registry, config = setup(tmp_path, approval_mode="auto")
    client = FakeClient([
        reply("tool_use", tool_use("c1", "create_file", {"path": "new.py", "content": "y = 1"})),
        reply("end_turn", text("ok")),
    ])  # fmt: skip

    await run_agent(ctx, client, [{"role": "user", "content": "go"}], registry, config)

    assert (tmp_path / "new.py").read_text() == "y = 1"


async def test_deny_mode_blocks_writes(ctx, tmp_path):
    registry, config = setup(tmp_path, approval_mode="deny")
    client = FakeClient([
        reply("tool_use", tool_use("c1", "create_file", {"path": "new.py", "content": "y"})),
        reply("end_turn", text("ok")),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "go"}]
    ask = approver(True)

    await run_agent(ctx, client, messages, registry, config, approver=ask)

    assert not (tmp_path / "new.py").exists()
    assert ask.asked == []
    assert "approvals are off" in results_sent(messages)[0]["content"]


async def test_secrets_in_tool_output_are_redacted(ctx, tmp_path):
    (tmp_path / "config.txt").write_text("key = sk-" + "ant-api03-abcdefghijklmnop\n")
    registry, config = setup(tmp_path)
    client = FakeClient([
        reply("tool_use", tool_use("c1", "read_file", {"path": "config.txt"})),
        reply("end_turn", text("done")),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "read it"}]

    await run_agent(ctx, client, messages, registry, config)

    content = results_sent(messages)[0]["content"]
    assert "sk-ant-api03" not in content
    assert "[REDACTED]" in content


# ---------- steering: cancel and mailbox ----------


async def test_cancelled_before_start_never_calls_the_model(ctx, tmp_path):
    registry, config = setup(tmp_path)
    client = FakeClient([])
    cancel = asyncio.Event()
    cancel.set()

    result = await run_agent(
        ctx, client, [{"role": "user", "content": "x"}], registry, config, cancel=cancel
    )

    assert result.stop == "cancelled"
    assert client.calls == 0


async def test_cancel_during_tools_skips_the_rest(ctx, tmp_path):
    (tmp_path / "a.txt").write_text("A")
    registry, config = setup(tmp_path)
    cancel = asyncio.Event()

    async def cancel_after_first_tool(event, data):
        if event == "tool_result":
            cancel.set()

    client = FakeClient([
        reply("tool_use", tool_use("c1", "read_file", {"path": "a.txt"}),
              tool_use("c2", "read_file", {"path": "a.txt"})),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "x"}]

    result = await run_agent(
        ctx, client, messages, registry, config, cancel=cancel, on_event=cancel_after_first_tool
    )

    assert result.stop == "cancelled"
    first, second = results_sent(messages)
    assert first["content"] == "A"
    assert second["content"] == "Not run: the run was cancelled."


async def test_mailbox_message_reaches_the_model(ctx, tmp_path):
    registry, config = setup(tmp_path)
    client = FakeClient([reply("end_turn", text("ok"))])
    mailbox: asyncio.Queue[str] = asyncio.Queue()
    mailbox.put_nowait("also use type hints")

    await run_agent(
        ctx, client, [{"role": "user", "content": "write code"}], registry, config,
        mailbox=mailbox,
    )  # fmt: skip

    sent = client.requests[0]["messages"]
    assert len(sent) == 1  # joined to the user's turn, not a separate message
    assert sent[0]["content"][-1]["text"] == "[New message from the user] also use type hints"


# ---------- context management ----------


async def test_huge_output_is_offloaded_to_a_file(ctx, tmp_path):
    (tmp_path / "big.txt").write_bytes(b"line\n" * 5000)
    registry, config = setup(tmp_path, workspace=tmp_path)
    client = FakeClient([
        reply("tool_use", tool_use("call_9", "read_file", {"path": "big.txt"})),
        reply("end_turn", text("ok")),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "read big.txt"}]

    await run_agent(ctx, client, messages, registry, config)

    content = results_sent(messages)[0]["content"]
    assert len(content) < 8_000
    assert ".agentorch/outputs/call_9.txt" in content
    saved = (tmp_path / ".agentorch" / "outputs" / "call_9.txt").read_bytes()
    assert saved == b"line\n" * 5000  # saved exactly, line endings included


def test_block_to_dict_handles_sdk_objects():
    from anthropic.types import TextBlock, ToolUseBlock

    assert block_to_dict(TextBlock(type="text", text="hi")) == {"type": "text", "text": "hi"}
    block = block_to_dict(ToolUseBlock(type="tool_use", id="t1", name="x", input={"a": 1}))
    assert block == {"type": "tool_use", "id": "t1", "name": "x", "input": {"a": 1}}
