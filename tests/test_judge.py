import sys

import pytest
from fakes import FakeClient, Recorder, reply, text, tool_use

from agentorch.agent.agent import AgentConfig
from agentorch.agent.toolbox import build_registry
from agentorch.judge.judge import (
    NOTHING_CHANGED,
    CheckResult,
    describe_changes,
    describe_failures,
    judge_request,
    parse_verdict,
    run_checks,
    solve_with_judge,
    summarize_tool_calls,
)

PYTHON = f'"{sys.executable}"'
# passes only once the agent has created fixed.txt
FIXED_SCRIPT = "import pathlib, sys; sys.exit(0 if pathlib.Path('fixed.txt').exists() else 1)"
CHECK_FIXED = f'{PYTHON} -c "{FIXED_SCRIPT}"'


def judge_says(passed, reason="because"):
    verdict = "true" if passed else "false"
    return reply("end_turn", text(f'{{"pass": {verdict}, "reason": "{reason}"}}'))


# ---------- reading the verdict ----------


@pytest.mark.parametrize(
    "reply_text, passed",
    [
        ('{"pass": true, "reason": "ok"}', True),
        ('{"pass": false, "reason": "no tests"}', False),
        ('```json\n{"pass": true, "reason": "ok"}\n```', True),
        ('Here is my verdict: {"pass": false, "reason": "x"} Thanks!', False),
    ],
)
def test_parse_verdict(reply_text, passed):
    verdict = parse_verdict(reply_text)

    assert verdict is not None
    assert verdict.passed is passed
    assert verdict.source == "ai"


@pytest.mark.parametrize(
    "reply_text",
    ["looks good to me", '{"pass": "yes"}', "{not json}", '["pass", true]', ""],
)
def test_unreadable_verdicts_are_none(reply_text):
    assert parse_verdict(reply_text) is None


@pytest.mark.parametrize(
    "reply_text, passed, reason",
    [
        # the exact slip the judge eval found: a stray quote after false
        ('{"pass": false", "reason": "only notes.md changed"}', False, "only notes.md changed"),
        ('{"pass": "true", "reason": "ok",}', True, "ok"),  # quoted bool, trailing comma
        ('{"pass": False, "reason": "no test"}', False, "no test"),  # Python spelling
        ('{"pass": true, reason: missing quotes}', True, "(no reason given)"),
    ],
)
def test_almost_json_verdicts_are_still_read(reply_text, passed, reason):
    verdict = parse_verdict(reply_text)

    assert verdict is not None
    assert verdict.passed is passed
    assert verdict.reason == reason


def test_a_reply_with_both_answers_stays_unreadable():
    assert parse_verdict('{"pass": true", "pass": false}') is None


# ---------- checks ----------


async def test_run_checks_reports_exit_codes(tmp_path):
    results = await run_checks(
        tmp_path, [f'{PYTHON} -c "print(1)"', f'{PYTHON} -c "import sys; sys.exit(2)"']
    )

    assert [r.exit_code for r in results] == [0, 2]
    assert [r.passed for r in results] == [True, False]


async def test_check_that_times_out_fails(tmp_path):
    [result] = await run_checks(
        tmp_path, [f'{PYTHON} -c "import time; time.sleep(30)"'], time_limit=1
    )

    assert result.exit_code is None
    assert result.passed is False
    assert "timed out" in describe_failures([result])


def test_failure_report_keeps_the_end_of_the_output():
    output = "noise\n" * 5_000 + "FAILED test_x.py::test_add - assert 3 == 4"

    report = describe_failures([CheckResult("pytest", 1, output)])

    assert "FAILED test_x.py::test_add" in report
    assert "$ pytest" in report and "exit code 1" in report
    assert len(report) < 3_200


# ---------- what the judge is shown ----------


def test_an_empty_diff_is_said_in_words():
    empty = "git status --short:\n\ngit diff:\n"

    assert NOTHING_CHANGED in judge_request("fix it", "fixed", "(no tool calls)", [], empty)
    assert NOTHING_CHANGED not in judge_request("t", "a", "-", [], "git diff:\n+x = 1")
    assert describe_changes("(not a git repository, so no diff)") != NOTHING_CHANGED


def test_judge_request_has_task_evidence_and_no_secrets():
    request = judge_request(
        task="Fix the add function",
        answer="Fixed it",
        tool_calls="- edit_file {...}",
        checks=[CheckResult("pytest -q", 0, "")],
        diff="+ API_KEY=abcdefghijklmnop1234",
    )

    assert "<task>\nFix the add function\n</task>" in request
    assert "- pytest -q: passed" in request
    assert "abcdefghijklmnop1234" not in request


def test_summarize_tool_calls():
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "reading"},
            {"type": "tool_use", "id": "1", "name": "read_file", "input": {"path": "a.py"}},
        ]},
    ]  # fmt: skip

    assert summarize_tool_calls(messages) == '- read_file {"path": "a.py"}'


# ---------- the whole judged run ----------


async def test_failed_check_sends_the_agent_back_to_fix_it(ctx, tmp_path):
    registry = build_registry(tmp_path)
    config = AgentConfig(model="fake-model", approval_mode="auto")
    client = FakeClient([
        reply("end_turn", text("All done!")),  # claims done, but did nothing
        reply("tool_use", tool_use("c1", "create_file", {"path": "fixed.txt", "content": "y"})),
        reply("end_turn", text("Now really done")),
        judge_says(True, "the file exists"),  # the AI judge, after the checks pass
    ])  # fmt: skip
    messages = [{"role": "user", "content": "create fixed.txt"}]
    events = Recorder()

    judged = await solve_with_judge(
        ctx, client, messages, registry, config,
        workspace=tmp_path, checks=[CHECK_FIXED], on_event=events,
    )  # fmt: skip

    assert judged.accepted is True
    assert judged.attempts == 2
    assert [v.source for v in judged.verdicts] == ["checks", "ai"]
    # the agent was told exactly which check failed
    revision = messages[2]
    assert revision["role"] == "user"
    assert "Automatic checks" in revision["content"] and CHECK_FIXED in revision["content"]
    assert events.types().count("judge_verdict") == 2
    assert judged.usage.calls == 4  # 3 agent calls + 1 judge call


async def test_ai_judge_is_not_asked_while_checks_fail(ctx, tmp_path):
    registry = build_registry(tmp_path)
    config = AgentConfig(model="fake-model")
    client = FakeClient([reply("end_turn", text("done"))] * 3)  # never fixes anything

    judged = await solve_with_judge(
        ctx, client, [{"role": "user", "content": "x"}], registry, config,
        workspace=tmp_path, checks=[CHECK_FIXED], max_revisions=2,
    )  # fmt: skip

    assert judged.accepted is False
    assert judged.attempts == 3  # the first try + 2 revisions
    assert client.calls == 3  # only agent calls: the judge was never needed
    assert {v.source for v in judged.verdicts} == {"checks"}


async def test_ai_judge_rejection_is_sent_back(ctx, tmp_path):
    registry = build_registry(tmp_path)
    config = AgentConfig(model="fake-model")
    client = FakeClient([
        reply("end_turn", text("done")),
        judge_says(False, "you were asked to add a test and did not"),
        reply("end_turn", text("added the test")),
        judge_says(True),
    ])  # fmt: skip
    messages = [{"role": "user", "content": "fix bug and add a test"}]

    judged = await solve_with_judge(
        ctx, client, messages, registry, config, workspace=tmp_path, judge_model="judge-model"
    )

    assert judged.accepted is True
    assert "you were asked to add a test" in messages[2]["content"]
    assert client.requests[1]["model"] == "judge-model"
    assert "tools" not in client.requests[1]  # the judge only reads


async def test_unreadable_judge_reply_falls_back_to_the_checks(ctx, tmp_path):
    registry = build_registry(tmp_path)
    config = AgentConfig(model="fake-model")
    client = FakeClient([reply("end_turn", text("done")), reply("end_turn", text("LGTM!"))])

    judged = await solve_with_judge(
        ctx, client, [{"role": "user", "content": "x"}], registry, config, workspace=tmp_path
    )

    assert judged.accepted is True
    assert judged.verdicts[0].source == "none"


async def test_checks_only_mode_skips_the_ai_judge(ctx, tmp_path):
    (tmp_path / "fixed.txt").write_text("y")
    registry = build_registry(tmp_path)
    config = AgentConfig(model="fake-model")
    client = FakeClient([reply("end_turn", text("done"))])

    judged = await solve_with_judge(
        ctx, client, [{"role": "user", "content": "x"}], registry, config,
        workspace=tmp_path, checks=[CHECK_FIXED], use_ai_judge=False,
    )  # fmt: skip

    assert judged.accepted is True
    assert client.calls == 1


async def test_a_run_stopped_by_a_limit_is_not_judged(ctx, tmp_path):
    (tmp_path / "a.txt").write_text("x")
    registry = build_registry(tmp_path)
    config = AgentConfig(model="fake-model", max_loop=2)
    stuck = reply("tool_use", tool_use("c1", "read_file", {"path": "a.txt"}))
    client = FakeClient([stuck] * 5)

    judged = await solve_with_judge(
        ctx, client, [{"role": "user", "content": "x"}], registry, config, workspace=tmp_path
    )

    assert judged.accepted is False
    assert judged.result.stop == "max_loop"
    assert judged.verdicts == []
