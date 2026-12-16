import pytest
from fakes import FakeClient, reply, text, tool_use

from agentorch import cli

PRICES = '''\
def price_of(name):
    """Look up the price of one item."""
    return {"apple": 3}[name]


def total(items):
    return sum(price_of(i) for i in items)
'''


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A tiny project as the current folder, with no .env (tests never read the real one)."""
    (tmp_path / "prices.py").write_text(PRICES)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_MODEL", "fake-model")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:1")
    monkeypatch.setenv("MCP_CONFIG", str(tmp_path / "no-mcp.json"))
    return tmp_path


def use_fake_model(monkeypatch, replies):
    fake = FakeClient(replies)
    monkeypatch.setattr(cli, "make_client", lambda settings: fake)
    return fake


def test_index_search_and_symbol(project, capsys):
    assert cli.main(["index", "--hash"]) == 0
    assert (project / ".agentorch" / "index" / "index.json").is_file()

    assert cli.main(["search", "price of an item"]) == 0
    assert "prices.price_of" in capsys.readouterr().out

    assert cli.main(["symbol", "price_of"]) == 0
    out = capsys.readouterr().out
    assert "function prices.price_of  (prices.py:1-3)" in out
    assert "Called by:\n- prices.total" in out


def test_run_prints_progress_and_succeeds(project, monkeypatch, capsys):
    use_fake_model(monkeypatch, [
        reply("tool_use", tool_use("c1", "read_file", {"path": "prices.py"})),
        reply("end_turn", text("apple costs 3")),
    ])  # fmt: skip

    code = cli.main(["run", "how much is an apple?"])

    out = capsys.readouterr().out
    assert code == 0
    assert "-> read_file" in out
    assert "agent> apple costs 3" in out


def test_run_with_a_failing_check_is_not_accepted(project, monkeypatch, capsys):
    use_fake_model(monkeypatch, [reply("end_turn", text("done"))] * 3)

    code = cli.main(["run", "x", "--check", "python -c \"raise SystemExit(1)\"", "--no-ai-judge",
                     "--max-revisions", "1"])  # fmt: skip

    assert code == 1
    assert "NOT ACCEPTED after 2 attempt(s)" in capsys.readouterr().out


def test_without_a_keyboard_approval_means_no(project, monkeypatch, capsys):
    use_fake_model(monkeypatch, [
        reply("tool_use", tool_use("c1", "create_file", {"path": "x.py", "content": "y"})),
        reply("end_turn", text("ok")),
    ])  # fmt: skip

    def no_keyboard(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", no_keyboard)

    cli.main(["run", "make x.py"])

    assert not (project / "x.py").exists()
    assert "[needs your OK]" in capsys.readouterr().out


def test_missing_model_setting_is_a_clear_error(project, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_MODEL")

    assert cli.main(["run", "x"]) == 2
    assert "ANTHROPIC_MODEL" in capsys.readouterr().err


def test_search_without_an_index_says_how_to_make_one(project, capsys):
    assert cli.main(["search", "x"]) == 2
    assert "agentorch index" in capsys.readouterr().err


def test_mcp_tools_without_config(project, capsys):
    assert cli.main(["mcp-tools"]) == 0
    assert "no MCP servers configured" in capsys.readouterr().out


def test_serve_refuses_a_public_address_without_an_api_key(project, capsys):
    assert cli.main(["serve", "--host", "0.0.0.0"]) == 2
    assert "API_KEY" in capsys.readouterr().err
