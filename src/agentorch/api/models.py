"""The shapes of API requests and responses. FastAPI validates requests against these."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class CreateRun(BaseModel):
    task: str = Field(min_length=1, max_length=20_000)
    # may only be stricter than the server's APPROVAL_MODE (e.g. "deny" when it is "ask")
    approval_mode: Literal["ask", "auto", "deny"] | None = None
    judge: bool = False  # judge with the server's JUDGE_CHECKS (never checks from the request)


class SendMessage(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


class Approve(BaseModel):
    approved: bool
    call_id: str | None = None  # optional: make sure you approve the call you think you do


class RunOut(BaseModel):
    id: str
    status: str  # running | waiting_approval | finished | failed | cancelled | interrupted
    task: str
    stop: str | None = None
    result: str | None = None
    error: str | None = None
    usage: dict[str, Any] = {}
    created_at: str
    updated_at: str
    pending_approval: dict[str, Any] | None = None
    messages: list[dict[str, Any]] | None = None  # only with ?messages=true
