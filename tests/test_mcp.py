"""MCP tests run the server IN-PROCESS: Client(server) talks to it through memory streams.
Same protocol messages as stdio or HTTP, no subprocess, no network."""

import pytest
from fakes import FakeClient, reply, text, tool_use
from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from mcp.types import ToolAnnotations

from agentorch.agent.agent import AgentConfig, run_agent
from agentorch.agent.toolbox import build_registry
from agentorch.mcp.client import (
    MCPConfigError,
    MCPConnections,
    ServerConfig,
    expand_vars,
    parse_config,
    tool_name,
    wrap_tool,
)
from agentorch.mcp.server import create_server
from agentorch.search.embed import HashEmbedder
from agentorch.search.index import CodeIndex


def demo_server() -> MCPServer:
    server = MCPServer(name="demo")

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    async def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    @server.tool()
    async def delete_repo(name: str) -> str:
        """Delete a repository (dangerous)."""
        return f"deleted {name}"

    @server.tool()
    async def broken() -> str:
        """Fails on purpose, with a message for the caller."""
        raise MCPToolError("database is down")

    @server.tool()
    async def crash() -> str:
        """Crashes: a bug, whose details must stay on the server."""
        raise ValueError("password=hunter2 in the stack trace")

    return server


async def connect_demo(config: ServerConfig):
    """Connect our wrapper to the in-process demo server (instead of a URL or command)."""
    client = Client(demo_server())
    await client.__aenter__()
    page = await client.list_tools()
    tools = {t.name: wrap_tool(config, client, t) for t in page.tools}
    return client, tools


# ---------- config ----------


def test_config_expands_variables_and_validates():
    data = {
        "servers": {
            "github": {
                "url": "https://api.githubcopilot.com/mcp/",
                "headers": {"Authorization": "Bearer ${GITHUB_TOKEN}"},
                "tools": ["get_issue"],
            },
            "local": {"command": "uv", "args": ["run", "x"], "trust_annotations": True},
            "off": {"command": "x", "disabled": True},
        }
    }

    github, local = parse_config(data, {"GITHUB_TOKEN": "ghp_test"})

    assert github.headers == {"Authorization": "Bearer ghp_test"}
    assert github.tools == ["get_issue"]
    assert (local.command, local.args, local.trust_annotations) == ("uv", ["run", "x"], True)


def test_missing_variable_is_an_error_not_sent_as_text():
    with pytest.raises(MCPConfigError, match="GITHUB_TOKEN"):
        expand_vars("Bearer ${GITHUB_TOKEN}", {})


@pytest.mark.parametrize(
    "servers",
    [
        {"bad name!": {"command": "x"}},
        {"both": {"command": "x", "url": "http://y"}},
        {"neither": {}},
        {"tools": {"command": "x", "tools": "all"}},
    ],
)
def test_bad_configs_are_refused(servers):
    with pytest.raises(MCPConfigError):
        parse_config({"servers": servers}, {})


def test_tool_names_are_prefixed_and_safe():
    assert tool_name("github", "get_issue") == "mcp__github__get_issue"
    assert tool_name("x", "weird.name/v2") == "mcp__x__weird_name_v2"
    assert len(tool_name("x", "y" * 100)) == 64


# ---------- calling tools through MCP ----------


async def test_mcp_tool_call_round_trip():
    client, tools = await connect_demo(ServerConfig(name="demo"))
    try:
        assert await tools["add"].handler({"a": 2, "b": 3}) == "5"
        assert tools["add"].name == "mcp__demo__add"
        assert tools["add"].input_schema["required"] == ["a", "b"]
    finally:
        await client.__aexit__(None, None, None)


async def test_mcp_tool_error_becomes_a_tool_error():
    from agentorch.agent.registry import ToolRegistry

    client, tools = await connect_demo(ServerConfig(name="demo"))
    try:
        registry = ToolRegistry([tools["broken"], tools["crash"]])

        output, is_error = await registry.run("mcp__demo__broken", {})
        assert is_error is True
        assert "database is down" in output

        output, is_error = await registry.run("mcp__demo__crash", {})
        assert is_error is True
        assert "hunter2" not in output  # the SDK keeps a crash's details on the server
    finally:
        await client.__aexit__(None, None, None)


async def test_read_only_hint_is_only_trusted_when_configured():
    for trust, expected in [(False, "external"), (True, "read")]:
        client, tools = await connect_demo(ServerConfig(name="demo", trust_annotations=trust))
        try:
            assert tools["add"].risk == expected
            assert tools["delete_repo"].risk == "external"  # no read-only hint: always ask
        finally:
            await client.__aexit__(None, None, None)


async def test_allowlist_keeps_only_named_tools(monkeypatch):
    import agentorch.mcp.client as mcp_client

    monkeypatch.setattr(mcp_client, "make_target", lambda config, stack: demo_server())
    async with MCPConnections() as connections:
        await connections.connect_all(
            [ServerConfig(name="demo", command="unused", tools=["add", "nope"])]
        )
        assert [t.name for t in connections.tools] == ["mcp__demo__add"]
        assert "nope" in connections.errors["demo"]


async def test_a_broken_server_does_not_stop_the_others(monkeypatch):
    import agentorch.mcp.client as mcp_client

    def target(config, stack):
        if config.name == "bad":
            raise ConnectionError("refused")
        return demo_server()

    monkeypatch.setattr(mcp_client, "make_target", target)
    async with MCPConnections() as connections:
        await connections.connect_all(
            [ServerConfig(name="bad", command="x"), ServerConfig(name="good", command="x")]
        )
        assert "refused" in connections.errors["bad"]
        assert "mcp__good__add" in [t.name for t in connections.tools]


async def test_agent_needs_approval_for_an_mcp_tool(ctx, tmp_path, monkeypatch):
    import agentorch.mcp.client as mcp_client

    monkeypatch.setattr(mcp_client, "make_target", lambda config, stack: demo_server())
    async with MCPConnections() as connections:
        await connections.connect_all([ServerConfig(name="demo", command="x")])
        registry = build_registry(tmp_path, connections.tools)
        client = FakeClient([
            reply("tool_use", tool_use("c1", "mcp__demo__delete_repo", {"name": "prod"})),
            reply("end_turn", text("ok")),
        ])  # fmt: skip
        messages = [{"role": "user", "content": "delete prod"}]

        await run_agent(ctx, client, messages, registry, AgentConfig(model="m"))

        result = messages[2]["content"][0]
        assert result["is_error"] is True
        assert "did not approve" in result["content"]  # nobody approved, so it never ran


# ---------- our own MCP server ----------


@pytest.fixture
async def codegraph_server(tmp_path):
    (tmp_path / "calc.py").write_text(
        "def add(a, b):\n    return a + b\n\n\ndef total(xs):\n    return add(xs[0], xs[1])\n"
    )
    embedder = HashEmbedder()
    index = await CodeIndex.build(tmp_path, embedder)
    return create_server(index, embedder)


async def test_codegraph_server_lists_read_only_tools(codegraph_server):
    async with Client(codegraph_server) as client:
        tools = (await client.list_tools()).tools

    assert sorted(t.name for t in tools) == [
        "find_symbol", "grep_code", "related_code", "search_code",
    ]  # fmt: skip
    assert all(t.annotations.read_only_hint for t in tools)


async def test_codegraph_server_answers(codegraph_server):
    async with Client(codegraph_server) as client:
        related = await client.call_tool("related_code", {"name": "add"})
        missing = await client.call_tool("find_symbol", {"name": "nope"})

    assert "Called by:\n- calc.total" in related.content[0].text
    assert missing.is_error is True
    assert "try search_code" in missing.content[0].text  # our hint got through
