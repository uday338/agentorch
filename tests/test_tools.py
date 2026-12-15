from agentorch.agent.tools import run_tool


def test_read_file_inside_workspace(tmp_path):
    (tmp_path / "a.txt").write_text("hello")

    output, is_error = run_tool("read_file", {"path": "a.txt"}, tmp_path)

    assert (output, is_error) == ("hello", False)


def test_path_outside_workspace_is_blocked(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    (tmp_path / "secret.txt").write_text("password123")

    output, is_error = run_tool("read_file", {"path": "../secret.txt"}, workspace)

    assert is_error is True
    assert "outside the workspace" in output
    assert "password123" not in output


def test_absolute_path_outside_workspace_is_blocked(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("password123")

    output, is_error = run_tool("read_file", {"path": str(secret)}, workspace)

    assert is_error is True
    assert "outside the workspace" in output


def test_list_files(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "src").mkdir()

    output, is_error = run_tool("list_files", {}, tmp_path)

    assert (output, is_error) == ("a.txt\nsrc/", False)


def test_edit_replaces_text_once(tmp_path):
    file = tmp_path / "app.py"
    file.write_text("x = 1\ny = 2\n")

    output, is_error = run_tool(
        "edit_file", {"path": "app.py", "old_text": "y = 2", "new_text": "y = 3"}, tmp_path
    )

    assert is_error is False
    assert file.read_text() == "x = 1\ny = 3\n"


def test_edit_refuses_text_that_appears_twice(tmp_path):
    file = tmp_path / "app.py"
    file.write_text("x = 1\nx = 1\n")

    output, is_error = run_tool(
        "edit_file", {"path": "app.py", "old_text": "x = 1", "new_text": "x = 2"}, tmp_path
    )

    assert is_error is True
    assert "2 times" in output
    assert file.read_text() == "x = 1\nx = 1\n"


def test_edit_refuses_text_that_is_missing(tmp_path):
    (tmp_path / "app.py").write_text("x = 1\n")

    output, is_error = run_tool(
        "edit_file", {"path": "app.py", "old_text": "z = 9", "new_text": "z = 0"}, tmp_path
    )

    assert is_error is True
    assert "0 times" in output


def test_env_file_is_blocked(tmp_path):
    (tmp_path / ".env").write_text("API_KEY=sk-123")

    output, is_error = run_tool("read_file", {"path": ".env"}, tmp_path)

    assert is_error is True
    assert "sk-123" not in output