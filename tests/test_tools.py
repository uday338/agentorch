import sys

import pytest

from agentorch.agent.registry import ToolError, ToolRegistry, cut_output
from agentorch.agent.tools import execute_command, run_command, run_tool

PYTHON = f'"{sys.executable}"'


# ---------- reading and the workspace fence ----------


async def test_read_file_inside_workspace(tmp_path):
    (tmp_path / "a.txt").write_text("hello")

    output, is_error = await run_tool("read_file", {"path": "a.txt"}, tmp_path)

    assert (output, is_error) == ("hello", False)


async def test_read_a_range_of_lines(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"1\n2\n3\n4\n")

    output, _ = await run_tool(
        "read_file", {"path": "a.txt", "start_line": 2, "end_line": 3}, tmp_path
    )

    assert output == "2\n3\n"


async def test_path_outside_workspace_is_blocked(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    (tmp_path / "secret.txt").write_text("password123")

    output, is_error = await run_tool("read_file", {"path": "../secret.txt"}, workspace)

    assert is_error is True
    assert "outside the workspace" in output
    assert "password123" not in output


async def test_absolute_path_outside_workspace_is_blocked(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("password123")

    output, is_error = await run_tool("read_file", {"path": str(secret)}, workspace)

    assert is_error is True
    assert "outside the workspace" in output


async def test_env_file_is_blocked(tmp_path):
    (tmp_path / ".env").write_text("API_KEY=sk-123")

    output, is_error = await run_tool("read_file", {"path": ".env"}, tmp_path)

    assert is_error is True
    assert "sk-123" not in output


async def test_git_folder_is_blocked(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]")

    output, is_error = await run_tool("read_file", {"path": ".git/config"}, tmp_path)

    assert is_error is True
    assert "blocked" in output


async def test_list_files(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "src").mkdir()
    (tmp_path / ".env").write_text("hidden")

    output, is_error = await run_tool("list_files", {}, tmp_path)

    assert (output, is_error) == ("a.txt\nsrc/", False)


# ---------- changing files ----------


async def test_edit_replaces_text_once(tmp_path):
    file = tmp_path / "app.py"
    file.write_text("x = 1\ny = 2\n")

    output, is_error = await run_tool(
        "edit_file", {"path": "app.py", "old_text": "y = 2", "new_text": "y = 3"}, tmp_path
    )

    assert is_error is False
    assert file.read_text() == "x = 1\ny = 3\n"


async def test_edit_refuses_text_that_appears_twice(tmp_path):
    file = tmp_path / "app.py"
    file.write_text("x = 1\nx = 1\n")

    output, is_error = await run_tool(
        "edit_file", {"path": "app.py", "old_text": "x = 1", "new_text": "x = 2"}, tmp_path
    )

    assert is_error is True
    assert "2 times" in output
    assert file.read_text() == "x = 1\nx = 1\n"


async def test_edit_refuses_text_that_is_missing(tmp_path):
    (tmp_path / "app.py").write_text("x = 1\n")

    output, is_error = await run_tool(
        "edit_file", {"path": "app.py", "old_text": "z = 9", "new_text": "z = 0"}, tmp_path
    )

    assert is_error is True
    assert "0 times" in output


async def test_create_file_makes_folders(tmp_path):
    output, is_error = await run_tool(
        "create_file", {"path": "pkg/new.py", "content": "x = 1\n"}, tmp_path
    )

    assert is_error is False
    assert (tmp_path / "pkg" / "new.py").read_text() == "x = 1\n"


async def test_create_file_refuses_to_overwrite(tmp_path):
    (tmp_path / "a.py").write_text("keep")

    output, is_error = await run_tool("create_file", {"path": "a.py", "content": "x"}, tmp_path)

    assert is_error is True
    assert (tmp_path / "a.py").read_text() == "keep"


# ---------- the terminal ----------


async def test_command_output_and_exit_code(tmp_path):
    output, is_error = await run_tool("run_command", {"command": "echo hello"}, tmp_path)

    assert is_error is False
    assert output.startswith("exit code: 0")
    assert "hello" in output


async def test_failing_command_is_not_a_tool_error(tmp_path):
    command = f'{PYTHON} -c "import sys; sys.exit(3)"'

    output, is_error = await run_tool("run_command", {"command": command}, tmp_path)

    assert is_error is False  # the TOOL worked; the command failed, and the model should know
    assert output.startswith("exit code: 3")


async def test_command_runs_in_workspace(tmp_path):
    (tmp_path / "marker.txt").write_text("x")
    command = f'{PYTHON} -c "import os; print(os.listdir())"'

    output, _ = await run_tool("run_command", {"command": command}, tmp_path)

    assert "marker.txt" in output


async def test_slow_command_times_out(tmp_path):
    command = f'{PYTHON} -c "import time; time.sleep(30)"'

    with pytest.raises(ToolError, match="timed out"):
        await run_command(tmp_path, command, time_limit=1)


async def test_huge_output_is_cut(tmp_path):
    command = f"{PYTHON} -c \"print('x' * 50000)\""

    output, is_error = await run_tool("run_command", {"command": command}, tmp_path)

    assert is_error is False
    assert len(output) < 11_000
    assert "characters cut" in output


# ---------- the registry ----------


def test_cut_output_keeps_start_and_end():
    text = "START" + "x" * 50_000 + "END"

    cut = cut_output(text, 1_000)

    assert cut.startswith("START") and cut.endswith("END")
    assert len(cut) < 1_100


def test_registry_refuses_two_tools_with_one_name(tmp_path):
    from agentorch.agent.tools import builtin_tools

    tools = builtin_tools(tmp_path)
    with pytest.raises(ValueError, match="two tools"):
        ToolRegistry([*tools, tools[0]])


async def test_registry_turns_crashes_into_errors():
    from agentorch.agent.registry import Tool

    async def crash(_):
        raise RuntimeError("boom")

    registry = ToolRegistry([Tool("crash", "crashes", {"type": "object"}, crash)])

    assert await registry.run("crash", {}) == ("Error: RuntimeError: boom", True)


async def test_commands_cannot_see_secret_environment_variables(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTORCH_TEST_API_KEY", "should-not-leak-123")
    monkeypatch.setenv("AGENTORCH_TEST_PLAIN", "visible-456")
    get = "os.environ.get"
    script = f"import os; print({get}('AGENTORCH_TEST_API_KEY'), {get}('AGENTORCH_TEST_PLAIN'))"

    exit_code, output = await execute_command(tmp_path, f'{PYTHON} -c "{script}"')

    assert exit_code == 0
    assert "should-not-leak-123" not in output
    assert "None visible-456" in output
