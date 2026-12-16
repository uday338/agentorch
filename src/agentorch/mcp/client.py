"""MCP client: use the tools of other MCP servers as if they were our own.

    mcp.json ─► connect to each server ─► list its tools ─► wrap each one as a Tool
                                                                   │
    model calls "mcp__github__get_issue" ─► registry ─► client.call_tool("get_issue", args)

MCP (Model Context Protocol) is a standard way for an app to offer tools to ANY agent. The
GitHub MCP server, for example, gives an agent issues and pull requests without us writing a
single GitHub API call. Two ways to reach a server:
    stdio:  we start the server as a child process and talk over its stdin/stdout
    HTTP:   the server runs somewhere else; we POST to its URL ("streamable HTTP")

mcp.json (keep it out of git: it can hold tokens through ${VARS}):
    {"servers": {
        "github": {"url": "https://api.githubcopilot.com/mcp/",
                   "headers": {"Authorization": "Bearer ${GITHUB_TOKEN}"},
                   "tools": ["get_issue", "list_issues", "search_code"]},
        "codegraph": {"command": "uv", "args": ["run", "agentorch", "mcp-server"],
                      "trust_annotations": true}
    }}

Trust: an MCP server is someone else's code. Its tool descriptions go into OUR model's prompt
and its results come back as tool output, so both are untrusted. Hence:
  - "tools" allowlist: only the tools you name are offered to the model
  - every MCP tool needs approval, unless the server marks it read-only AND you said
    "trust_annotations": true for that server (a hostile server could lie about read-only)
"""

import json
import os
import re
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx2
from mcp import Client, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client

from agentorch.agent.registry import Tool, ToolError, cut_output

TOOL_NAME = re.compile(r"[^a-zA-Z0-9_-]")
SERVER_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,30}$")
VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
MAX_DESCRIPTION = 1_000  # a server can't stuff the model's prompt with a 50k-character description


class MCPConfigError(Exception):
    pass


@dataclass
class ServerConfig:
    name: str
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    tools: list[str] | None = None  # allowlist; None = every tool the server has
    trust_annotations: bool = False
    timeout: float = 120


def expand_vars(value: str, env: Mapping[str, str]) -> str:
    """ "Bearer ${GITHUB_TOKEN}" -> "Bearer ghp_...". A missing variable is an error, so we
    never send the literal text "${GITHUB_TOKEN}" to a server."""

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in env or not env[name]:
            raise MCPConfigError(f"${{{name}}} is used in the MCP config but is not set")
        return env[name]

    return VAR.sub(replace, value)


def parse_config(data: dict[str, Any], env: Mapping[str, str]) -> list[ServerConfig]:
    servers = data.get("servers")
    if not isinstance(servers, dict):
        raise MCPConfigError('the MCP config needs a "servers" object')
    configs = []
    for name, raw in servers.items():
        if not SERVER_NAME.match(name):
            raise MCPConfigError(f"bad server name {name!r}: use letters, digits, _ and -")
        if not isinstance(raw, dict) or ("url" in raw) == ("command" in raw):
            raise MCPConfigError(f"server {name}: give exactly one of url or command")
        if raw.get("disabled"):
            continue
        tools = raw.get("tools")
        if tools is not None and not (
            isinstance(tools, list) and all(isinstance(t, str) for t in tools)
        ):
            raise MCPConfigError(f"server {name}: tools must be a list of tool names")
        configs.append(
            ServerConfig(
                name=name,
                url=expand_vars(raw["url"], env) if "url" in raw else None,
                headers={k: expand_vars(v, env) for k, v in raw.get("headers", {}).items()},
                command=raw.get("command"),
                args=[expand_vars(a, env) for a in raw.get("args", [])],
                env={k: expand_vars(v, env) for k, v in raw.get("env", {}).items()},
                tools=tools,
                trust_annotations=bool(raw.get("trust_annotations", False)),
                timeout=float(raw.get("timeout", 120)),
            )
        )
    return configs


def load_config(path: Path, env: Mapping[str, str] | None = None) -> list[ServerConfig]:
    """No file = no MCP servers (MCP is optional)."""
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise MCPConfigError(f"{path} is not valid JSON: {e}") from None
    return parse_config(data, os.environ if env is None else env)


def tool_name(server: str, tool: str) -> str:
    """Prefix with the server, so two servers' "search" tools can't collide.
    Model APIs allow only [a-zA-Z0-9_-], at most 64 characters."""
    return TOOL_NAME.sub("_", f"mcp__{server}__{tool}")[:64]


def result_text(result: Any) -> str:
    """An MCP tool result is a list of content blocks; the model gets their text."""
    parts = []
    for block in result.content or []:
        kind = getattr(block, "type", "")
        if kind == "text":
            parts.append(block.text)
        elif kind == "resource" and hasattr(block.resource, "text"):
            parts.append(block.resource.text)
        else:
            parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content, ensure_ascii=False))
    return "\n".join(parts)


def wrap_tool(config: ServerConfig, client: Client, mcp_tool: Any) -> Tool:
    annotations = mcp_tool.annotations
    read_only = bool(annotations and annotations.read_only_hint) and config.trust_annotations
    description = cut_output(mcp_tool.description or mcp_tool.name, MAX_DESCRIPTION)

    async def handler(arguments: dict[str, Any]) -> str:
        result = await client.call_tool(
            mcp_tool.name, arguments, read_timeout_seconds=config.timeout
        )  # fmt: skip
        text = result_text(result)
        if result.is_error:
            raise ToolError(text or f"the MCP tool {mcp_tool.name} failed")
        return text

    return Tool(
        name=tool_name(config.name, mcp_tool.name),
        description=f"(from MCP server {config.name}) {description}",
        input_schema=mcp_tool.input_schema or {"type": "object", "properties": {}},
        handler=handler,
        risk="read" if read_only else "external",
    )


def make_target(config: ServerConfig, stack: AsyncExitStack) -> Any:
    """What `Client(...)` connects to: a URL, a transport with headers, or a command to start."""
    if config.command:
        return StdioServerParameters(
            command=config.command, args=config.args, env=config.env or None
        )  # fmt: skip
    assert config.url is not None
    if not config.headers:
        return config.url
    # Headers (e.g. a token) need our own HTTP client. We created it, so we close it (stack).
    http = httpx2.AsyncClient(headers=config.headers, timeout=httpx2.Timeout(30, read=300))
    stack.push_async_callback(http.aclose)
    return streamable_http_client(config.url, http_client=http)


async def list_all_tools(client: Client) -> list[Any]:
    tools, cursor = [], None
    while True:  # results can come in pages
        page = await client.list_tools(cursor=cursor)
        tools.extend(page.tools)
        cursor = page.next_cursor
        if not cursor:
            return tools


class MCPConnections:
    """Holds the open connections. Use as `async with MCPConnections() as mcp:`.

    Connections stay open for the whole session (opening one per tool call would restart a
    stdio server every time), and are all closed together at the end."""

    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self.tools: list[Tool] = []
        self.errors: dict[str, str] = {}  # server name -> why it failed

    async def __aenter__(self) -> "MCPConnections":
        await self._stack.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._stack.__aexit__(*exc)

    async def connect(self, config: ServerConfig) -> list[Tool]:
        target = make_target(config, self._stack)
        client = await self._stack.enter_async_context(Client(target))
        available = await list_all_tools(client)
        if config.tools is not None:
            wanted = set(config.tools)
            missing = wanted - {t.name for t in available}
            if missing:
                self.errors[config.name] = f"no such tools: {', '.join(sorted(missing))}"
            available = [t for t in available if t.name in wanted]
        tools = [wrap_tool(config, client, t) for t in available]
        self.tools.extend(tools)
        return tools

    async def connect_all(self, configs: list[ServerConfig]) -> list[Tool]:
        """Connect to every server. One broken server must not stop the agent: its error
        is recorded in self.errors and the others still connect."""
        for config in configs:
            try:
                await self.connect(config)
            except Exception as e:  # any failure: report it, keep going
                self.errors[config.name] = f"{type(e).__name__}: {e}"
        return self.tools
