"""Action guardrails: before ANY tool runs, decide allow / ask / block.

These are rules in code, not requests in the prompt: the model cannot talk its way past them.

    read tools            -> allow
    write tools           -> ask the user
    run_command           -> block known-dangerous, allow known-safe, ask about the rest
    external (MCP) tools  -> ask the user (unless the server marks them read-only)

Why "ask about the rest" instead of "block a list of bad commands"? Because a block list can
never be complete: `rm -rf` can also be written `rm -r -f`, `del /s`, `Remove-Item -Recurse`,
`python -c "import shutil; ..."` and endless other ways. So only a short list of known-safe
commands runs on its own. The block list just stops obvious attacks without bothering you.
"""

import re
from dataclasses import dataclass
from typing import Any, Literal

from agentorch.agent.registry import Tool

Decision = Literal["allow", "ask", "block"]
ApprovalMode = Literal["ask", "auto", "deny"]


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    reason: str


# (pattern, why it's blocked). Checked against the lowercased command.
BLOCK_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\b.*(\s-\w*r|\s--recursive)"), "recursive delete"),
    (re.compile(r"\b(del|erase|rmdir|rd)\b.*\s/s\b"), "recursive delete"),
    (re.compile(r"\bremove-item\b.*-recurse"), "recursive delete"),
    (re.compile(r"\bformat(\.com)?\s+[a-z]:"), "formatting a disk"),
    (re.compile(r"\bmkfs\b|\bdd\s+if="), "writing to a raw disk"),
    (re.compile(r"\b(shutdown|reboot)\b"), "shutting down the computer"),
    (
        re.compile(
            r"\b(curl|wget|iwr|irm|invoke-webrequest|invoke-restmethod)\b.*\|\s*"
            r"(sh|bash|zsh|iex|invoke-expression|python)\b"
        ),
        "running a script straight from the internet",
    ),
    (re.compile(r"\bgit\s+push\b.*(--force|\s-f\b)"), "force-pushing over other people's work"),
    (re.compile(r"\bgit\s+reset\s+--hard\b"), "throwing away all uncommitted changes"),
    (re.compile(r"\bgit\s+clean\b.*\s-\w*f"), "deleting untracked files"),
    (re.compile(r"(^|[\s'\"/\\=])\.env(?!\.example\b)(?!\w)"), "touching the .env secrets file"),
    (re.compile(r"\.ssh\b|\bid_rsa\b|\bid_ed25519\b"), "touching SSH keys"),
    (re.compile(r":\(\)\s*\{"), "a fork bomb"),
]

# Any of these can chain or redirect commands, so the safe list can't vouch for them.
SHELL_OPERATORS = re.compile(r"[;&|<>`]|\$\(")

# A path that may point outside the workspace: /etc, C:\..., C:/..., ~, .. (read_file has a
# fence for this; a command does not, so `cat C:/other/secret.txt` must not run unasked).
OUTSIDE_PATH = re.compile(r"(^|\s|[\"'=])(/|~|[a-z]:[\\/]|\\\\)|(^|[\s\"'=/\\])\.\.([\\/]|\s|$)")

# Commands that only look at things (or run the project's own tests/linters).
SAFE_COMMANDS = (
    "ls", "dir", "pwd", "echo", "cat", "type", "head", "tail", "wc", "tree", "grep", "rg",
    "findstr", "git status", "git diff", "git log", "git show", "git branch", "git blame",
    "pytest", "python -m pytest", "uv run pytest", "uv run python -m pytest",
    "ruff check", "uv run ruff check", "ruff format --check", "uv run ruff format --check",
    "python --version", "uv --version", "node --version", "npm test",
)  # fmt: skip


def check_command(command: str) -> Verdict:
    normalized = " ".join(command.lower().split())
    if not normalized:
        return Verdict("block", "empty command")
    for pattern, why in BLOCK_RULES:
        if pattern.search(normalized):
            return Verdict("block", why)
    if SHELL_OPERATORS.search(normalized):
        return Verdict("ask", "uses shell operators (; & | < > or backticks)")
    if OUTSIDE_PATH.search(normalized):
        return Verdict("ask", "mentions a path that may be outside the workspace")
    for safe in SAFE_COMMANDS:
        if normalized == safe or normalized.startswith(safe + " "):
            return Verdict("allow", f"'{safe}' is on the safe list")
    return Verdict("ask", "not on the safe list")


def check_tool_call(tool: Tool, tool_input: dict[str, Any]) -> Verdict:
    if tool.risk == "read":
        return Verdict("allow", "read-only tool")
    if tool.risk == "write":
        return Verdict("ask", "changes files")
    if tool.risk == "command":
        return check_command(str(tool_input.get("command", "")))
    return Verdict("ask", "acts on an outside service")


def apply_mode(verdict: Verdict, mode: ApprovalMode) -> Verdict:
    """Turn "ask" into allow or block when nobody is there to ask. "block" always stays."""
    if verdict.decision != "ask" or mode == "ask":
        return verdict
    if mode == "auto":
        return Verdict("allow", f"auto-approved ({verdict.reason})")
    return Verdict("block", f"needs approval, and approvals are off ({verdict.reason})")
