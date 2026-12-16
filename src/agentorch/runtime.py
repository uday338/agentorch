"""Wiring: turn Settings (.env) into the real objects: model client, tools, agent config.

The CLI and the web API both start here, so they behave the same way.

    Settings ─► make_client()   AsyncAnthropic pointed at Claude or at Ollama
             ─► open_toolbox()  built-in tools + code search (if indexed) + MCP tools
             ─► make_config()   limits, approval mode, model name
"""

import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from anthropic import AsyncAnthropic

from agentorch.agent.agent import AgentConfig
from agentorch.agent.registry import Tool, ToolRegistry
from agentorch.agent.tools import builtin_tools
from agentorch.core.settings import Settings
from agentorch.guardrails.policy import ApprovalMode
from agentorch.mcp.client import MCPConnections, load_config
from agentorch.search.embed import Embedder, HashEmbedder, OllamaEmbedder
from agentorch.search.index import CodeIndex
from agentorch.search.tools import search_tools


class SetupError(Exception):
    """Something in .env is missing or wrong; the message says what to do."""


def make_client(settings: Settings) -> AsyncAnthropic:
    """One client class for both: Ollama speaks the same Messages API at its own URL."""
    if not settings.anthropic_model:
        raise SetupError("set ANTHROPIC_MODEL in .env (e.g. qwen2.5:3b for Ollama)")
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    if key is None and settings.anthropic_base_url is None:
        raise SetupError("set ANTHROPIC_API_KEY in .env, or ANTHROPIC_BASE_URL for Ollama")
    return AsyncAnthropic(api_key=key or "ollama", base_url=settings.anthropic_base_url)


def make_config(
    settings: Settings, workspace: Path, approval_mode: ApprovalMode | None = None
) -> AgentConfig:
    assert settings.anthropic_model is not None
    return AgentConfig(
        model=settings.anthropic_model,
        max_loop=settings.max_loop,
        max_tokens=settings.max_tokens,
        token_budget=settings.token_budget,
        context_chars=settings.context_chars,
        approval_mode=approval_mode or settings.approval_mode,
        workspace=workspace,
    )


def embedder_for(name: str | None, settings: Settings) -> Embedder:
    """The embedder that matches an index ("hash:512", "ollama:nomic-embed-text"), or the
    configured one for a new index."""
    if name and name.startswith("hash:"):
        return HashEmbedder(int(name.split(":", 1)[1]))
    model = name.split(":", 1)[1] if name and name.startswith("ollama:") else settings.embed_model
    return OllamaEmbedder(settings.embed_base_url, model)


def mcp_env(settings: Settings) -> dict[str, str]:
    """Variables mcp.json may use. .env values are not in os.environ, so add the ones we know."""
    env = dict(os.environ)
    if settings.github_token:
        env["GITHUB_TOKEN"] = settings.github_token.get_secret_value()
    return env


@asynccontextmanager
async def open_toolbox(
    settings: Settings,
    workspace: Path,
    *,
    use_index: bool = True,
    use_mcp: bool = True,
    warn: Callable[[str], None] = print,
) -> AsyncIterator[ToolRegistry]:
    """All the tools for this workspace. MCP connections stay open until the block ends."""
    extra: list[Tool] = []
    if use_index and CodeIndex.exists(workspace):
        index = CodeIndex.load(workspace)
        extra += search_tools(index, embedder_for(index.embedder_name, settings))
    elif use_index:
        warn(f"(no code index in {workspace}; run `agentorch index` to add code search)")
    async with MCPConnections() as connections:
        if use_mcp:
            configs = load_config(settings.mcp_config, mcp_env(settings))
            extra += await connections.connect_all(configs)
            for server, error in connections.errors.items():
                warn(f"(MCP server {server}: {error})")
        yield ToolRegistry([*builtin_tools(workspace, settings.command_time_limit), *extra])
