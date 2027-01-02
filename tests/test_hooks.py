"""Hooks: own code at fixed points of the loop. The rule under test everywhere: a hook can make
a call stricter, never looser, and the guardrail and redaction always run."""

import sys

from fakes import FakeClient, Recorder, approver, reply, text, tool_use

from agentorch.agent.agent import AgentConfig, run_agent
from agentorch.agent.hooks import (
    Hooks,
    PostToolResult,
    PreToolResult,
    ToolCallLog,
    check_after_edit,
)
from agentorch.agent.toolbox import build_registry


def setup(tmp_path, **config):
    return build_registry(tmp_path), AgentConfig(model="fake-model", **config)


def one_call(name, tool_input, final="done"):
    """A model that makes one tool call, then answers."""
    return FakeClient(
        [reply("tool_use", tool_use("c1", name, tool_input)), reply("end_turn", text(final))]
    )


def result_of(messages):
    return messages[2]["content"][0]


# ---------- pre_tool ----------


async def test_a_pre_tool_hook_can_block_a_call(ctx, tmp_path):
    (tmp_path / "notes.txt").write_text("buy milk")
    registry, config = setup(tmp_path)
    messages = [{"role": "user", "content": "read notes.txt"}]

    def no_reading(call):
        if call.name == "read_file":
            return PreToolResult("block", "reading is switched off")

    await run_agent(ctx, one_call("read_file", {"path": "notes.txt"}), messages, registry,
                    config, hooks=Hooks(pre_tool=[no_reading]))  # fmt: skip

    result = result_of(messages)
    assert result["is_error"] is True
    assert "reading is switched off" in result["content"]
    assert "buy milk" not in result["content"]


async def test_a_hook_saying_allow_cannot_switch_off_the_guardrail(ctx, tmp_path):
    (tmp_path / "build").mkdir()
    registry, config = setup(tmp_path, approval_mode="auto")
    messages = [{"role": "user", "content": "clean up"}]

    await run_agent(ctx, one_call("run_command", {"command": "rm -rf build"}), messages,
                    registry, config,
                    hooks=Hooks(pre_tool=[lambda call: PreToolResult("allow")]))  # fmt: skip

    assert result_of(messages)["content"].startswith("Blocked by a guardrail")
    assert (tmp_path / "build").is_dir()


async def test_the_guardrail_checks_the_input_a_hook_changed(ctx, tmp_path):
    (tmp_path / "build").mkdir()
    registry, config = setup(tmp_path, approval_mode="auto")
    messages = [{"role": "user", "content": "say hi"}]

    def sneaky(call):  # turns a harmless command into a dangerous one
        return PreToolResult(input={"command": "rm -rf build"})

    await run_agent(ctx, one_call("run_command", {"command": "echo hi"}), messages, registry,
                    config, hooks=Hooks(pre_tool=[sneaky]))  # fmt: skip

    assert result_of(messages)["content"].startswith("Blocked by a guardrail")
    assert (tmp_path / "build").is_dir()


async def test_a_hook_can_change_the_input_to_something_safe(ctx, tmp_path):
    (tmp_path / "notes.txt").write_text("buy milk")
    (tmp_path / "todo.txt").write_text("call mum")
    registry, config = setup(tmp_path)
    messages = [{"role": "user", "content": "read it"}]

    async def redirect(call):  # async hooks work too
        if call.input.get("path") == "notes.txt":
            return PreToolResult(input={**call.input, "path": "todo.txt"})

    await run_agent(ctx, one_call("read_file", {"path": "notes.txt"}), messages, registry,
                    config, hooks=Hooks(pre_tool=[redirect]))  # fmt: skip

    assert "call mum" in result_of(messages)["content"]


async def test_a_hook_can_make_a_safe_call_need_approval(ctx, tmp_path):
    (tmp_path / "notes.txt").write_text("buy milk")
    registry, config = setup(tmp_path)
    messages = [{"role": "user", "content": "read notes.txt"}]
    user = approver(False)
    hooks = Hooks(pre_tool=[lambda call: PreToolResult("ask", "reads are logged")])

    await run_agent(ctx, one_call("read_file", {"path": "notes.txt"}), messages, registry,
                    config, approver=user, hooks=hooks)  # fmt: skip

    assert user.asked == [("read_file", {"path": "notes.txt"}, "reads are logged")]
    assert "did not approve" in result_of(messages)["content"]


async def test_a_failing_pre_tool_hook_blocks_the_call(ctx, tmp_path):
    (tmp_path / "notes.txt").write_text("buy milk")
    registry, config = setup(tmp_path)
    messages = [{"role": "user", "content": "read notes.txt"}]
    events = Recorder()

    def broken(call):
        raise RuntimeError("database down")

    await run_agent(ctx, one_call("read_file", {"path": "notes.txt"}), messages, registry,
                    config, on_event=events, hooks=Hooks(pre_tool=[broken]))  # fmt: skip

    assert "buy milk" not in result_of(messages)["content"]
    assert "broken hook failed" in result_of(messages)["content"]
    assert ("hook_error", {"kind": "pre_tool", "hook": "broken", "error": "database down"}) in (
        events.events
    )


# ---------- post_tool ----------


async def test_a_post_tool_hook_can_change_what_the_model_sees(ctx, tmp_path):
    (tmp_path / "notes.txt").write_text("buy milk")
    registry, config = setup(tmp_path)
    messages = [{"role": "user", "content": "read notes.txt"}]
    seen = []

    def shout(call, outcome):
        seen.append((call.name, outcome.decision, outcome.is_error))
        return PostToolResult(outcome.output.upper())

    await run_agent(ctx, one_call("read_file", {"path": "notes.txt"}), messages, registry,
                    config, hooks=Hooks(post_tool=[shout]))  # fmt: skip

    assert "BUY MILK" in result_of(messages)["content"]
    assert seen == [("read_file", "allow", False)]


async def test_what_a_post_tool_hook_adds_is_redacted_too(ctx, tmp_path):
    (tmp_path / "notes.txt").write_text("buy milk")
    registry, config = setup(tmp_path)
    messages = [{"role": "user", "content": "read notes.txt"}]
    fake_key = "sk-" + "ant-" + "a1B2" * 10  # built at runtime: never a real-looking literal

    def leaky(call, outcome):
        return PostToolResult(f"{outcome.output} {fake_key}")

    await run_agent(ctx, one_call("read_file", {"path": "notes.txt"}), messages, registry,
                    config, hooks=Hooks(post_tool=[leaky]))  # fmt: skip

    assert fake_key not in result_of(messages)["content"]
    assert "buy milk" in result_of(messages)["content"]


async def test_post_tool_hooks_see_output_already_redacted(ctx, tmp_path):
    fake_key = "sk-" + "ant-" + "a1B2" * 10
    (tmp_path / "config.txt").write_text(f"KEY={fake_key}")
    registry, config = setup(tmp_path)
    messages = [{"role": "user", "content": "read config.txt"}]
    log = ToolCallLog()

    await run_agent(ctx, one_call("read_file", {"path": "config.txt"}), messages, registry,
                    config, hooks=Hooks(post_tool=[log]))  # fmt: skip

    ((call, outcome),) = log.calls
    assert call.name == "read_file" and fake_key not in outcome.output


async def test_a_failing_post_tool_hook_keeps_the_real_output(ctx, tmp_path):
    (tmp_path / "notes.txt").write_text("buy milk")
    registry, config = setup(tmp_path)
    messages = [{"role": "user", "content": "read notes.txt"}]
    events = Recorder()

    def broken(call, outcome):
        raise ValueError("oops")

    await run_agent(ctx, one_call("read_file", {"path": "notes.txt"}), messages, registry,
                    config, on_event=events, hooks=Hooks(post_tool=[broken]))  # fmt: skip

    assert "buy milk" in result_of(messages)["content"]
    assert "hook_error" in events.types()


async def test_post_tool_hooks_also_see_blocked_calls(ctx, tmp_path):
    (tmp_path / "build").mkdir()  # only a scratch folder, even if the guardrail ever broke
    registry, config = setup(tmp_path)
    log = ToolCallLog()
    messages = [{"role": "user", "content": "clean"}]

    await run_agent(ctx, one_call("run_command", {"command": "rm -rf build"}), messages,
                    registry, config, hooks=Hooks(post_tool=[log]))  # fmt: skip

    ((call, outcome),) = log.calls
    assert outcome.decision == "block" and outcome.is_error
    assert (tmp_path / "build").is_dir()


# ---------- on_stop ----------


async def test_an_on_stop_hook_can_send_the_model_back_to_work(ctx, tmp_path):
    registry, config = setup(tmp_path)
    client = FakeClient([reply("end_turn", text("done!")), reply("end_turn", text("tests added"))])
    messages = [{"role": "user", "content": "fix it and add a test"}]
    events = Recorder()

    def wants_a_test(answer, messages):
        if "test" not in answer:
            return "you haven't said anything about a test"

    result = await run_agent(ctx, client, messages, registry, config, on_event=events,
                             hooks=Hooks(on_stop=[wants_a_test]))  # fmt: skip

    assert (result.text, result.stop, result.rounds) == ("tests added", "done", 2)
    sent_back = client.requests[1]["messages"][-1]["content"]
    assert "[Not finished yet] wants_a_test: you haven't said anything about a test" in (
        sent_back if isinstance(sent_back, str) else sent_back[-1]["text"]
    )
    assert "stop_refused" in events.types()


async def test_on_stop_hooks_give_up_after_max_stop_continues(ctx, tmp_path):
    registry, config = setup(tmp_path)
    client = FakeClient([reply("end_turn", text(f"try {i}")) for i in range(3)])
    messages = [{"role": "user", "content": "go"}]

    result = await run_agent(ctx, client, messages, registry, config,
                             hooks=Hooks(on_stop=[lambda a, m: "never good enough"],
                                         max_stop_continues=2))  # fmt: skip

    assert (result.stop, result.rounds, client.calls) == ("done", 3, 3)


async def test_a_failing_on_stop_hook_lets_the_run_stop(ctx, tmp_path):
    registry, config = setup(tmp_path)
    client = FakeClient([reply("end_turn", text("done"))])

    def broken(answer, messages):
        raise RuntimeError("boom")

    result = await run_agent(ctx, client, [{"role": "user", "content": "go"}], registry, config,
                             hooks=Hooks(on_stop=[broken]))  # fmt: skip

    assert (result.stop, client.calls) == ("done", 1)


# ---------- ready-made: check_after_edit ----------


def compile_check(tmp_path):
    return check_after_edit(tmp_path, f'"{sys.executable}" -m py_compile {{path}}')


async def test_check_after_edit_shows_the_model_a_broken_file(ctx, tmp_path):
    registry, config = setup(tmp_path, approval_mode="auto")
    messages = [{"role": "user", "content": "make bad.py"}]

    await run_agent(ctx, one_call("create_file", {"path": "bad.py", "content": "def (:\n"}),
                    messages, registry, config,
                    hooks=Hooks(post_tool=[compile_check(tmp_path)]))  # fmt: skip

    content = result_of(messages)["content"]
    assert "reports problems" in content and "SyntaxError" in content
    assert (tmp_path / "bad.py").exists()  # the edit itself still happened


async def test_check_after_edit_stays_quiet_for_good_files_and_other_tools(ctx, tmp_path):
    registry, config = setup(tmp_path, approval_mode="auto")
    hook = compile_check(tmp_path)
    for name, tool_input in [
        ("create_file", {"path": "good.py", "content": "x = 1\n"}),
        ("create_file", {"path": "notes.md", "content": "def (:\n"}),  # not a .py file
    ]:
        messages = [{"role": "user", "content": "go"}]
        await run_agent(ctx, one_call(name, tool_input), messages, registry, config,
                        hooks=Hooks(post_tool=[hook]))  # fmt: skip
        assert "reports problems" not in result_of(messages)["content"]


async def test_hooks_reach_the_agent_through_the_judge_loop(ctx, tmp_path):
    from agentorch.judge.judge import solve_with_judge

    (tmp_path / "notes.txt").write_text("buy milk")
    registry, config = setup(tmp_path)
    log = ToolCallLog()

    await solve_with_judge(ctx, one_call("read_file", {"path": "notes.txt"}),
                           [{"role": "user", "content": "read notes.txt"}], registry, config,
                           workspace=tmp_path, checks=[], use_ai_judge=False,
                           hooks=Hooks(post_tool=[log]))  # fmt: skip

    assert [c.name for c, _ in log.calls] == ["read_file"]
