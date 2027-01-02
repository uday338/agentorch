"""The agent loop.

    ┌─► top of round: cancelled? mailbox messages? over budget? context too big?
    │        │
    │   call the model with the whole conversation
    │        │
    │   no tool calls ──► done: return the final text
    │        │
    │   for each tool call:  pre_tool hooks ─► guardrail ─► block / ask the user / allow
    │                                                          │
    │                     run the tool ─► redact ─► post_tool hooks ─► redact ─► offload if huge
    │        │
    └── send all tool results back as one user message

    no tool calls ─► on_stop hooks: "not done yet"? ─► their reason goes back to the model

Everything the loop needs is passed in (client, tools, approver, event sink, hooks), so tests
can hand it fakes: a fake model, a fake user who says yes or no. Hooks are in hooks.py.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentorch.agent.compaction import compact_messages, offload_large_output
from agentorch.agent.hooks import (
    Hooks,
    ToolCall,
    ToolOutcome,
    run_on_stop,
    run_post_tool,
    run_pre_tool,
    stricter,
)
from agentorch.agent.prompts import NO_WORKAROUND, SYSTEM_PROMPT
from agentorch.agent.registry import ToolRegistry, cut_output
from agentorch.agent.usage import Usage
from agentorch.core.context import Ctx
from agentorch.guardrails.policy import ApprovalMode, Verdict, apply_mode, check_tool_call
from agentorch.guardrails.secrets import redact_secrets

# approver(tool_name, tool_input, reason) -> True if the user says yes
Approver = Callable[[str, dict[str, Any], str], Awaitable[bool]]
# on_event(event_type, data): for printing progress, saving to the DB, streaming over SSE
EventSink = Callable[[str, dict[str, Any]], Awaitable[None]]
StopReason = Literal["done", "max_loop", "budget", "cancelled", "max_tokens", "refusal"]

STOP_MESSAGES = {
    "max_loop": "(stopped: too many tool rounds)",
    "budget": "(stopped: the token budget is used up)",
    "cancelled": "(stopped: the run was cancelled)",
    "max_tokens": "(stopped: the reply was cut off at max_tokens)",
    "refusal": "(stopped: the model declined this request)",
}


@dataclass
class AgentConfig:
    model: str
    system: str = SYSTEM_PROMPT
    max_loop: int = 20
    max_tokens: int = 4096
    token_budget: int = 300_000
    context_chars: int = 200_000
    approval_mode: ApprovalMode = "ask"
    workspace: Path | None = None  # where huge tool outputs are offloaded; None = just cut them


@dataclass
class RunResult:
    text: str
    stop: StopReason
    rounds: int
    usage: Usage = field(default_factory=Usage)


async def deny_all(name: str, tool_input: dict[str, Any], reason: str) -> bool:
    """The default approver: nobody is there to say yes."""
    return False


async def _ignore(event: str, data: dict[str, Any]) -> None:
    return None


def block_to_dict(block: Any) -> dict[str, Any]:
    """SDK response blocks -> plain dicts, so the conversation can be saved as JSON and sent
    back to the API unchanged. (Thinking blocks must go back untouched, signature included.)"""
    if isinstance(block, dict):
        return block
    if hasattr(block, "model_dump"):
        return block.model_dump(mode="json", exclude_none=True)
    return {k: v for k, v in vars(block).items() if v is not None}


def tool_result(call_id: str, output: str, is_error: bool) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": call_id, "content": output, "is_error": is_error}


def add_user_text(messages: list[dict[str, Any]], text: str) -> None:
    """Add user text to the conversation. If the last message is already the user's (e.g. tool
    results), the text joins it: user and assistant turns must alternate."""
    if not messages or messages[-1]["role"] != "user":
        messages.append({"role": "user", "content": text})
        return
    last = messages[-1]
    if isinstance(last["content"], str):
        last["content"] = [{"type": "text", "text": last["content"]}]
    last["content"].append({"type": "text", "text": text})


def repair_conversation(messages: list[dict[str, Any]]) -> None:
    """After a crash, the last assistant message may have tool_use blocks that never got a
    tool_result, and the API rejects such a conversation. Answer them, so it can continue."""
    if not messages or messages[-1]["role"] != "assistant":
        return
    content = messages[-1]["content"]
    calls = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
    if calls:
        messages.append({"role": "user", "content": [
            tool_result(c["id"], "Not run: the run was interrupted.", True) for c in calls
        ]})  # fmt: skip


def drain_mailbox(mailbox: asyncio.Queue[str] | None, messages: list[dict[str, Any]]) -> list[str]:
    """Messages the user sent while the agent was busy join the latest user turn.

    They are added to the LAST user message (next to any tool results), never as a separate
    message, so every tool_use is still answered by the very next message."""
    texts: list[str] = []
    while mailbox is not None and not mailbox.empty():
        texts.append(mailbox.get_nowait())
    for text in texts:
        if messages[-1]["role"] != "user":  # mid-run the last message is always the user's
            messages.append({"role": "user", "content": []})
        add_user_text(messages, f"[New message from the user] {text}")
    return texts


async def run_agent(
    ctx: Ctx,
    client: Any,
    messages: list[dict[str, Any]],
    registry: ToolRegistry,
    config: AgentConfig,
    *,
    approver: Approver = deny_all,
    on_event: EventSink | None = None,
    cancel: asyncio.Event | None = None,
    mailbox: asyncio.Queue[str] | None = None,
    hooks: Hooks | None = None,
) -> RunResult:
    """Run the tool loop until the model stops asking for tools, or a limit is hit.

    `messages` is updated in place: afterwards it holds the whole conversation, so you can
    append another user message and call run_agent again to continue."""
    emit = on_event or _ignore
    hooks = hooks or Hooks()
    usage = Usage()
    last_text = ""
    stop_continues = 0

    async def hook_error(kind: str, name: str, error: Exception) -> None:
        ctx.log.warning("hook_error", kind=kind, hook=name, error=str(error))
        await emit("hook_error", {"kind": kind, "hook": name, "error": str(error)})

    async def finish(stop: StopReason, rounds: int) -> RunResult:
        text = last_text if stop == "done" else STOP_MESSAGES[stop]
        text = redact_secrets(text)
        await emit("done", {"stop": stop, "text": text, "rounds": rounds, **usage.to_dict()})
        ctx.log.info("run_finished", stop=stop, rounds=rounds, tokens=usage.total_tokens)
        return RunResult(text, stop, rounds, usage)

    async def run_one(call: dict[str, Any]) -> dict[str, Any]:
        asked = ToolCall(call["id"], call["name"], call.get("input") or {})
        # Hooks first: they may change the input or be stricter. Then the guardrail checks the
        # input as the hooks left it, and the strictest decision wins (hooks can't loosen it).
        changed, hook_decision, hook_reason = await run_pre_tool(hooks, asked, hook_error)
        name, tool_input, call_id = changed.name, changed.input, changed.id
        tool = registry.get(name)
        verdict = check_tool_call(tool, tool_input) if tool else Verdict("allow", "unknown tool")
        if stricter(hook_decision, verdict.decision) != verdict.decision:
            verdict = Verdict(hook_decision, hook_reason)
        verdict = apply_mode(verdict, config.approval_mode)
        ctx.log.info("tool_call", tool=name, decision=verdict.decision, reason=verdict.reason)
        await emit(
            "tool_call",
            {"id": call_id, "name": name, "input": tool_input, "decision": verdict.decision,
             "reason": verdict.reason},
        )  # fmt: skip

        if verdict.decision == "block":
            output, is_error = f"Blocked by a guardrail: {verdict.reason}. {NO_WORKAROUND}", True
        elif verdict.decision == "ask":
            await emit("approval_needed", {"id": call_id, "name": name, "input": tool_input,
                                           "reason": verdict.reason})  # fmt: skip
            approved = await approver(name, tool_input, verdict.reason)
            await emit("approval_result", {"id": call_id, "approved": approved})
            if approved:
                output, is_error = await registry.run(name, tool_input)
            else:
                output = f"The user did not approve this action. {NO_WORKAROUND}"
                is_error = True
        else:
            output, is_error = await registry.run(name, tool_input)

        output = redact_secrets(output)
        if hooks.post_tool:  # hooks see redacted output; what they add is redacted again
            outcome = ToolOutcome(output, is_error, verdict.decision)
            outcome = await run_post_tool(hooks, changed, outcome, hook_error)
            output, is_error = redact_secrets(outcome.output), outcome.is_error
        if config.workspace is not None:
            output = offload_large_output(output, config.workspace, call_id)
        else:
            output = cut_output(output)
        await emit("tool_result", {"id": call_id, "name": name, "is_error": is_error,
                                   "output": cut_output(output, 2_000)})  # fmt: skip
        return tool_result(call_id, output, is_error)

    for round_number in range(1, config.max_loop + 1):
        # ---- top of the round: everything that can stop or steer the run ----
        if cancel is not None and cancel.is_set():
            return await finish("cancelled", round_number - 1)
        for text in drain_mailbox(mailbox, messages):
            await emit("user_message", {"text": text})
        if usage.total_tokens >= config.token_budget:
            return await finish("budget", round_number - 1)
        cleared = compact_messages(messages, config.context_chars)
        if cleared:
            await emit("context_compacted", {"cleared_tool_results": cleared})

        # ---- call the model ----
        ctx.log.info("calling_model", round=round_number, messages=len(messages))
        response = await client.messages.create(
            model=config.model,
            max_tokens=config.max_tokens,
            system=config.system,
            messages=messages,
            tools=registry.schemas(),
        )
        usage.add(config.model, getattr(response, "usage", None))
        # `or []`: some servers (Ollama) can send a reply with no content at all. The tool-choice
        # eval found this: it crashed the loop. An empty assistant message is invalid, so skip it.
        content = [block_to_dict(b) for b in response.content or []]
        if content:
            messages.append({"role": "assistant", "content": content})

        text = "".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
        if text:
            last_text = text
            await emit("assistant_text", {"round": round_number, "text": redact_secrets(text)})

        calls = [b for b in content if b.get("type") == "tool_use"]
        stop = response.stop_reason

        if stop != "tool_use" or not calls:
            if calls:  # e.g. cut off at max_tokens mid-call: every tool_use still needs a result
                messages.append({"role": "user", "content": [
                    tool_result(c["id"], "Not run: the reply was cut off.", True) for c in calls
                ]})  # fmt: skip
            if stop == "pause_turn":  # the server paused a long turn; just continue it
                continue
            if stop in ("max_tokens", "refusal"):
                return await finish(stop, round_number)
            if hooks.on_stop and stop_continues < hooks.max_stop_continues:
                reasons = await run_on_stop(hooks, last_text, messages, hook_error)
                if reasons:  # not done yet: tell the model why, and go round again
                    stop_continues += 1
                    await emit("stop_refused", {"reasons": reasons})
                    add_user_text(messages, "[Not finished yet] " + " ".join(reasons))
                    continue
            return await finish("done", round_number)

        # ---- run the tools, then send ALL results back in ONE user message ----
        results = []
        for call in calls:
            if cancel is not None and cancel.is_set():
                results.append(tool_result(call["id"], "Not run: the run was cancelled.", True))
            else:
                results.append(await run_one(call))
        messages.append({"role": "user", "content": results})

    ctx.log.warning("max_loop_reached", max_loop=config.max_loop)
    return await finish("max_loop", config.max_loop)
