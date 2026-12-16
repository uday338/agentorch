"""The tool registry: every tool the agent may use, in one place.

A tool has two halves:
  - what the MODEL sees: name, description, input_schema (JSON Schema)
  - what YOUR CODE runs: handler, an async function that gets the model's input

Built-in tools, code-search tools and tools from MCP servers all become `Tool` objects,
so the agent loop treats them the same way.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

# How dangerous a tool is. The guardrails decide what each level needs (see guardrails/policy.py).
#   read:     only looks at things             -> allowed
#   write:    changes files                    -> needs approval
#   command:  runs a shell command             -> depends on the command
#   external: acts on an outside service (MCP) -> needs approval
Risk = Literal["read", "write", "command", "external"]

MAX_OUTPUT = 10_000  # characters; more than this floods the model's context


class ToolError(Exception):
    """A tool failed in a way the model should hear about."""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Awaitable[str]]
    risk: Risk = "read"

    def schema(self) -> dict[str, Any]:
        """The part the model sees (Anthropic's tool format)."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


def describe_validation_error(error: ValidationError) -> str:
    """Turn Pydantic's error into one line a model can act on."""
    parts = []
    for err in error.errors():
        where = ".".join(str(x) for x in err["loc"]) or "input"
        parts.append(f"{where}: {err['msg']}")
    return "invalid input: " + "; ".join(parts)


def tool_from_model(
    name: str,
    description: str,
    input_model: type[BaseModel],
    fn: Callable[[Any], Awaitable[str]],
    risk: Risk = "read",
) -> Tool:
    """Make a Tool from a Pydantic input model + an async function.

    The schema is generated from the model, so it can never drift from the code, and the
    model's input is validated before `fn` runs: a bad call becomes a readable error.
    """
    schema = input_model.model_json_schema()

    async def handler(raw: dict[str, Any]) -> str:
        try:
            args = input_model.model_validate(raw)
        except ValidationError as e:
            raise ToolError(describe_validation_error(e)) from None
        return await fn(args)

    return Tool(name, description, schema, handler, risk)


def cut_output(text: str, limit: int = MAX_OUTPUT) -> str:
    """Keep the start and the end of long output; the end usually has the summary."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... ({len(text) - limit} characters cut) ...\n{text[-half:]}"


class ToolRegistry:
    def __init__(self, tools: list[Tool] | tuple[Tool, ...] = ()):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.add(tool)

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"two tools are called {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    async def run(self, name: str, tool_input: dict[str, Any] | None) -> tuple[str, bool]:
        """Run one tool. Returns (output, is_error). Never raises: errors become text."""
        tool = self.get(name)
        if tool is None:
            return f"Error: unknown tool {name}. Available tools: {', '.join(self.names())}", True
        try:
            return await tool.handler(tool_input or {}), False
        except ToolError as e:
            return f"Error: {e}", True
        except Exception as e:  # a bug or an OS error: still the model's business, not a crash
            return f"Error: {type(e).__name__}: {e}", True
