"""Put together the tools for one run: built-in tools + code search + MCP tools."""

from pathlib import Path

from agentorch.agent.registry import Tool, ToolRegistry
from agentorch.agent.tools import builtin_tools


def build_registry(workspace: Path, extra: list[Tool] | tuple[Tool, ...] = ()) -> ToolRegistry:
    """Built-in tools for `workspace`, plus any extra tools (search, MCP, ...)."""
    return ToolRegistry([*builtin_tools(workspace), *extra])
