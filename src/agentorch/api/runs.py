"""Background runs: start an agent, let it work while the HTTP request returns at once.

    POST /runs ─► RunManager.start() ─► asyncio task: run_agent(...)
                       │                    │ every step ─► store.add_event ─► wakes the streams
    POST /messages ─► mailbox ──────────────┤ (read at the top of each round)
    POST /cancel   ─► cancel Event ─────────┤ (checked at the top of each round)
    POST /approve  ─► resolves the Future ──┘ the approver is waiting on

Approval over HTTP: the agent's approver creates a Future and waits on it. The run's status
becomes "waiting_approval". POST /approve sets the Future's result and the run continues.
Nobody answers within the time limit? Then the answer is no.
"""

import asyncio
import uuid
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from agentorch.agent.agent import (
    AgentConfig,
    add_user_text,
    repair_conversation,
    run_agent,
)
from agentorch.agent.registry import ToolRegistry
from agentorch.agent.usage import Usage
from agentorch.api.store import RunStore
from agentorch.core.context import Ctx
from agentorch.guardrails.policy import ApprovalMode
from agentorch.guardrails.secrets import redact_secrets
from agentorch.judge.judge import solve_with_judge

# A request may make approvals stricter than the server's setting, never looser.
STRICTNESS = {"auto": 0, "ask": 1, "deny": 2}


class RunNotFound(Exception):
    pass


class NothingToApprove(Exception):
    pass


@dataclass
class ActiveRun:
    id: str
    messages: list[dict[str, Any]]
    usage: Usage
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    mailbox: asyncio.Queue[str] = field(default_factory=asyncio.Queue)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    pending: dict[str, Any] | None = None  # the approval being waited for (call id, tool, ...)
    answer: asyncio.Future[bool] | None = None
    task: asyncio.Task[None] | None = None


def usage_from(data: dict[str, Any]) -> Usage:
    names = {f.name for f in fields(Usage)}
    return Usage(**{k: v for k, v in data.items() if k in names})


class RunManager:
    def __init__(
        self,
        ctx: Ctx,
        store: RunStore,
        client: Any,
        registry: ToolRegistry,
        config: AgentConfig,
        *,
        workspace: Path,
        judge_checks: list[str] | None = None,
        judge_model: str | None = None,
        max_revisions: int = 2,
        approval_timeout: float = 3600,
    ):
        self.ctx = ctx
        self.store = store
        self.client = client
        self.registry = registry
        self.config = config
        self.workspace = workspace
        self.judge_checks = judge_checks or []
        self.judge_model = judge_model
        self.max_revisions = max_revisions
        self.approval_timeout = approval_timeout
        self.active: dict[str, ActiveRun] = {}  # also keeps the tasks alive (no garbage collection)

    # ---------- signals for the event streams ----------

    def change_signal(self, run_id: str) -> asyncio.Event | None:
        """The Event that is set at the run's next change. Grab it BEFORE reading the store:
        then a change between the read and the wait can't be missed."""
        active = self.active.get(run_id)
        return active.changed if active else None

    def _notify(self, active: ActiveRun) -> None:
        active.changed.set()  # wakes everyone waiting on the old Event
        active.changed = asyncio.Event()  # the next change sets a fresh one

    def is_active(self, run_id: str) -> bool:
        return run_id in self.active

    def pending_approval(self, run_id: str) -> dict[str, Any] | None:
        active = self.active.get(run_id)
        return active.pending if active else None

    # ---------- starting and continuing ----------

    def resolve_mode(self, requested: ApprovalMode | None) -> ApprovalMode:
        server = self.config.approval_mode
        if requested is None or STRICTNESS[requested] < STRICTNESS[server]:
            return server
        return requested

    async def start(
        self, task: str, *, approval_mode: ApprovalMode | None = None, judge: bool = False
    ) -> str:
        run_id = uuid.uuid4().hex
        await self.store.create_run(run_id, task)
        messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
        self._launch(run_id, messages, Usage(), self.resolve_mode(approval_mode), judge)
        return run_id

    async def send_message(self, run_id: str, text: str) -> str:
        """While running: into the mailbox. Finished: continue the same conversation."""
        if run_id in self.active:
            active = self.active[run_id]
            active.mailbox.put_nowait(text)
            return "queued"
        run = await self.store.get_run(run_id)
        if run is None:
            raise RunNotFound(run_id)
        messages = run["messages"]
        repair_conversation(messages)  # a crashed run may have unanswered tool calls
        add_user_text(messages, text)
        await self.store.update_run(run_id, status="running", stop=None, error=None)
        await self.store.add_event(run_id, "user_message", {"text": text})
        self._launch(run_id, messages, usage_from(run["usage"]), self.config.approval_mode, False)
        return "reopened"

    def _launch(
        self,
        run_id: str,
        messages: list[dict[str, Any]],
        usage: Usage,
        mode: ApprovalMode,
        judge: bool,
    ) -> None:
        active = ActiveRun(run_id, messages, usage)
        self.active[run_id] = active
        active.task = asyncio.create_task(self._execute(active, mode, judge))

    # ---------- steering ----------

    async def approve(self, run_id: str, approved: bool, call_id: str | None = None) -> None:
        active = self.active.get(run_id)
        if active is None or active.answer is None or active.pending is None:
            raise NothingToApprove(run_id)
        if call_id is not None and call_id != active.pending["id"]:
            raise NothingToApprove(f"the pending tool call is {active.pending['id']}")
        if not active.answer.done():
            active.answer.set_result(approved)

    async def cancel(self, run_id: str) -> bool:
        active = self.active.get(run_id)
        if active is None:
            return False
        active.cancel.set()
        if active.answer is not None and not active.answer.done():
            active.answer.set_result(False)  # don't leave it waiting for an approval
        return True

    async def shutdown(self) -> None:
        for run_id in list(self.active):
            await self.cancel(run_id)
        tasks = [a.task for a in self.active.values() if a.task is not None]
        if tasks:
            await asyncio.wait(tasks, timeout=10)

    # ---------- the background task ----------

    async def _execute(self, active: ActiveRun, mode: ApprovalMode, judge: bool) -> None:
        run_id = active.id
        ctx = self.ctx.bind_run(run_id)
        config = AgentConfig(**{**vars(self.config), "approval_mode": mode})

        async def on_event(event: str, data: dict[str, Any]) -> None:
            await self.store.add_event(run_id, event, data)
            if event == "approval_needed":
                active.pending = data
                await self.store.update_run(run_id, status="waiting_approval")
            elif event == "approval_result":
                active.pending = None
                await self.store.update_run(run_id, status="running")
            elif event == "tool_result":  # save progress, so a restart loses little
                await self.store.update_run(run_id, messages=active.messages)
            self._notify(active)

        async def approver(name: str, tool_input: dict[str, Any], reason: str) -> bool:
            active.answer = asyncio.get_running_loop().create_future()
            try:
                return await asyncio.wait_for(active.answer, self.approval_timeout)
            except TimeoutError:
                return False
            finally:
                active.answer = None

        steering = {"approver": approver, "on_event": on_event, "cancel": active.cancel,
                    "mailbox": active.mailbox}  # fmt: skip
        try:
            if judge:
                judged = await solve_with_judge(
                    ctx, self.client, active.messages, self.registry, config,
                    workspace=self.workspace, checks=self.judge_checks,
                    judge_model=self.judge_model, max_revisions=self.max_revisions, **steering,
                )  # fmt: skip
                result, used = judged.result, judged.usage
                await on_event("judged", {"accepted": judged.accepted, "attempts": judged.attempts})
            else:
                result = await run_agent(
                    ctx, self.client, active.messages, self.registry, config, **steering
                )  # fmt: skip
                used = result.usage
            active.usage.merge(used)
            await self.store.update_run(
                run_id,
                status="cancelled" if result.stop == "cancelled" else "finished",
                stop=result.stop,
                result=result.text,
                usage=active.usage.to_dict(),
                messages=active.messages,
            )
        except Exception as e:  # a crash must end up in the run, not vanish in a task
            ctx.log.exception("run_failed")
            error = redact_secrets(f"{type(e).__name__}: {e}")
            await self.store.add_event(run_id, "error", {"message": error})
            await self.store.update_run(run_id, status="failed", error=error,
                                        messages=active.messages)  # fmt: skip
        finally:
            self.active.pop(run_id, None)
            self._notify(active)
