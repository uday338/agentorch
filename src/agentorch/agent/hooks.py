"""Hooks: your own code at fixed points of the agent loop, without editing the loop.

    model asks for a tool
        │
    pre_tool hooks ── may change the input, or say ask / block      ┐ then the built-in
        │                                                           ┘ guardrail checks the
    guardrail (always) ─► block / ask the user / allow                final input
        │
    run the tool
        │
    redact secrets (always) ─► post_tool hooks ─► redact again (always)
        │
    ...the model answers with no tool call...
        │
    on_stop hooks ── "not done yet: <reason>"? ──► the reason goes back to the model, the loop
        │                                          goes on (at most `max_stop_continues` times)
    done

The rule that makes this safe: **a hook can make a call stricter, never looser.** The
guardrail and the redaction are not hooks you could forget to register; they always run, on
the input as the hooks left it, and the strictest decision wins (allow < ask < block). So a
buggy or hostile hook can block more, ask more or change what it sees, but it can't let through
something the guardrail would stop, and it can't put a secret back into what the model reads.

When a hook fails (raises), the loop picks the safe side: a failing pre_tool hook blocks the
call (fail closed); a failing post_tool hook leaves the output as it was; a failing on_stop hook
lets the run stop. Each failure is logged and sent as a "hook_error" event.

Hooks may be plain functions or `async` ones.
"""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentorch.agent.registry import ToolError, cut_output
from agentorch.agent.tools import execute_command, safe_path

Decision = Literal["allow", "ask", "block"]
STRICTNESS: dict[Decision, int] = {"allow": 0, "ask": 1, "block": 2}


@dataclass(frozen=True)
class ToolCall:
    """What the model asked for. Hooks get this; to change the input, return a PreToolResult."""

    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class PreToolResult:
    """A pre_tool hook's answer. Return None instead to have no opinion.

    - `decision`: "allow" (no objection), "ask" (the user must approve) or "block".
    - `input`: a replacement input for the tool, e.g. a path made relative. The guardrail
      checks the replacement, never the original.
    """

    decision: Decision = "allow"
    reason: str = ""
    input: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolOutcome:
    """A tool's result as post_tool hooks see it (already redacted)."""

    output: str
    is_error: bool
    decision: Decision  # what was decided before it ran; a blocked call never ran


@dataclass(frozen=True)
class PostToolResult:
    """A post_tool hook's answer: a replacement output. Return None to leave it as it is."""

    output: str
    is_error: bool | None = None  # None = keep the current is_error


MaybeAwaitable = Any  # a value, or an awaitable of it
PreToolHook = Callable[[ToolCall], MaybeAwaitable]  # -> PreToolResult | None
PostToolHook = Callable[[ToolCall, ToolOutcome], MaybeAwaitable]  # -> PostToolResult | None
StopHook = Callable[[str, list[dict[str, Any]]], MaybeAwaitable]  # -> reason str | None
ErrorSink = Callable[[str, str, Exception], Awaitable[None]]  # (kind, hook name, error)


@dataclass
class Hooks:
    pre_tool: list[PreToolHook] = field(default_factory=list)
    post_tool: list[PostToolHook] = field(default_factory=list)
    on_stop: list[StopHook] = field(default_factory=list)
    max_stop_continues: int = 3  # how often on_stop hooks may send the model back, per run


def hook_name(hook: Any) -> str:
    return getattr(hook, "__name__", None) or type(hook).__name__


async def _call(hook: Any, *args: Any) -> Any:
    value = hook(*args)
    if inspect.isawaitable(value):
        value = await value
    return value


def stricter(a: Decision, b: Decision) -> Decision:
    return a if STRICTNESS[a] >= STRICTNESS[b] else b


# ---------- running each kind ----------


async def run_pre_tool(
    hooks: Hooks, call: ToolCall, on_error: ErrorSink
) -> tuple[ToolCall, Decision, str]:
    """Run every pre_tool hook in order. Returns (the call as changed, the strictest
    decision any hook gave, its reason). Each hook sees the input as the previous one left it."""
    decision: Decision = "allow"
    reason = ""
    for hook in hooks.pre_tool:
        try:
            result = await _call(hook, call)
        except Exception as error:  # fail closed: a broken check must not let a call through
            await on_error("pre_tool", hook_name(hook), error)
            result = PreToolResult("block", f"the {hook_name(hook)} hook failed: {error}")
        if result is None:
            continue
        if result.input is not None:
            call = ToolCall(call.id, call.name, dict(result.input))
        if STRICTNESS[result.decision] > STRICTNESS[decision]:
            decision, reason = result.decision, result.reason or f"{hook_name(hook)} hook"
    return call, decision, reason


async def run_post_tool(
    hooks: Hooks, call: ToolCall, outcome: ToolOutcome, on_error: ErrorSink
) -> ToolOutcome:
    for hook in hooks.post_tool:
        try:
            result = await _call(hook, call, outcome)
        except Exception as error:  # fail open: keep the output the tool really gave
            await on_error("post_tool", hook_name(hook), error)
            continue
        if result is not None:
            is_error = outcome.is_error if result.is_error is None else result.is_error
            outcome = ToolOutcome(str(result.output), is_error, outcome.decision)
    return outcome


async def run_on_stop(
    hooks: Hooks, answer: str, messages: list[dict[str, Any]], on_error: ErrorSink
) -> list[str]:
    """Every reason an on_stop hook gave for not stopping yet (empty: the run may stop)."""
    reasons = []
    for hook in hooks.on_stop:
        try:
            reason = await _call(hook, answer, messages)
        except Exception as error:  # a broken stop check must not trap the run in a loop
            await on_error("on_stop", hook_name(hook), error)
            continue
        if reason:
            reasons.append(f"{hook_name(hook)}: {reason}")
    return reasons


# ---------- ready-made hooks ----------

EDIT_TOOLS = ("edit_file", "create_file")


def check_after_edit(
    workspace: Path, command: str, suffixes: tuple[str, ...] = (".py",), time_limit: float = 60
) -> PostToolHook:
    """A post_tool hook: after a successful edit_file / create_file on a matching file, run
    `command` ({path} is replaced by the file) and, if it fails, add its output to the result,
    so the model sees the problem at once instead of at the end.

    For example `check_after_edit(ws, "ruff check {path}")`. The command is yours, not the
    model's, so it doesn't go through the guardrail; the path is quoted, and only a path that
    stays inside the workspace is used."""
    root = workspace.resolve()

    async def check_after_edit(call: ToolCall, outcome: ToolOutcome) -> PostToolResult | None:
        path = str(call.input.get("path", ""))
        if call.name not in EDIT_TOOLS or outcome.is_error or not path.endswith(suffixes):
            return None
        try:  # the same fence the file tools use
            target = await asyncio.to_thread(safe_path, workspace, path)
        except ToolError:
            return None
        quoted = '"' + str(target.relative_to(root)).replace('"', "") + '"'
        try:
            code, output = await execute_command(
                workspace, command.replace("{path}", quoted), time_limit
            )
        except ToolError as error:
            return PostToolResult(f"{outcome.output}\n\nThe check after the edit failed: {error}")
        if code == 0:
            return None
        report = cut_output(output.strip(), 3_000)
        return PostToolResult(
            f"{outcome.output}\n\nThe file was saved, but `{command}` reports problems "
            f"(exit code {code}):\n{report}\nFix them before you finish."
        )

    return check_after_edit


class ToolCallLog:
    """A post_tool hook that keeps every call and its outcome, e.g. to score a run in an eval
    while it happens. `log.calls` is a list of (ToolCall, ToolOutcome)."""

    def __init__(self) -> None:
        self.calls: list[tuple[ToolCall, ToolOutcome]] = []

    def __call__(self, call: ToolCall, outcome: ToolOutcome) -> None:
        self.calls.append((call, outcome))
