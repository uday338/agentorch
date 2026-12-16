"""MCP server: offer OUR code search to any MCP app (Claude Code, Claude Desktop, Cursor, ...).

    any MCP client ──stdio or HTTP──► this server ──► CodeIndex (embeddings + code graph)

The same four tools the agent has (search_code, grep_code, find_symbol, related_code), so
other agents can search your indexed code too. All are read-only and say so (read_only_hint).

Run it:
    uv run agentorch mcp-server --root path/to/project              (stdio)
    uv run agentorch mcp-server --root path/to/project --http 8765  (http://127.0.0.1:8765/mcp)

stdio rule: stdout carries the protocol, so NOTHING else may print there. Our logs go to
stderr (core/logs.py) for exactly this reason.
"""

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from mcp.types import ToolAnnotations

from agentorch.agent.registry import ToolError
from agentorch.search.embed import Embedder
from agentorch.search.index import CodeIndex
from agentorch.search.tools import search_tools

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)


def create_server(index: CodeIndex, embedder: Embedder) -> MCPServer:
    server = MCPServer(
        name="agentorch-codegraph",
        instructions=(
            f"Search the code of {index.root.name}: by meaning (search_code), by exact text "
            "(grep_code), by name (find_symbol), and by connections (related_code)."
        ),
    )
    # Reuse the agent's own tools: one implementation, two ways to reach it.
    tools = {tool.name: tool for tool in search_tools(index, embedder)}

    async def run(name: str, arguments: dict) -> str:
        try:
            return await tools[name].handler(arguments)
        except ToolError as e:
            # The SDK hides the text of unexpected exceptions (it could leak internals) and
            # sends only "Error executing tool X". Its own ToolError means "this message is
            # meant for the caller", so a useful hint like "try search_code" gets through.
            raise MCPToolError(str(e)) from None

    @server.tool(description=tools["search_code"].description, annotations=READ_ONLY)
    async def search_code(query: str, k: int = 6) -> str:
        return await run("search_code", {"query": query, "k": k})

    @server.tool(description=tools["grep_code"].description, annotations=READ_ONLY)
    async def grep_code(
        pattern: str, path_glob: str | None = None, ignore_case: bool = False
    ) -> str:
        return await run(
            "grep_code", {"pattern": pattern, "path_glob": path_glob, "ignore_case": ignore_case}
        )  # fmt: skip

    @server.tool(description=tools["find_symbol"].description, annotations=READ_ONLY)
    async def find_symbol(name: str) -> str:
        return await run("find_symbol", {"name": name})

    @server.tool(description=tools["related_code"].description, annotations=READ_ONLY)
    async def related_code(name: str) -> str:
        return await run("related_code", {"name": name})

    return server
