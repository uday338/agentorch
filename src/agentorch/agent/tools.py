"""Built-in tools: read, list, edit and create files, and run shell commands.

Each tool is a plain function + a Pydantic model that describes its input. The functions do the
work; the guardrails that decide WHETHER a call may run live in guardrails/policy.py and are
applied by the agent loop. (Mechanism here, policy there.)
"""

import asyncio
import os
import re
import sys
from pathlib import Path

from pydantic import BaseModel, Field

from agentorch.agent.registry import Tool, ToolError, ToolRegistry, cut_output, tool_from_model

__all__ = ["ToolError", "builtin_tools", "run_tool", "safe_path"]

BLOCKED_NAMES = {".env", ".git"}  # secrets and git's internals: never readable, never editable
MAX_LIST = 500  # most entries list_files returns


def safe_path(workspace: Path, path: str) -> Path:
    """Turn the model's path into a real path, but only if it stays inside the workspace."""
    root = workspace.resolve()
    full = (root / path).resolve()
    if not full.is_relative_to(root):
        raise ToolError(f"path is outside the workspace: {path}")
    # check only the parts inside the workspace, e.g. ".git/config" -> (".git", "config")
    if any(part in BLOCKED_NAMES for part in full.relative_to(root).parts):
        raise ToolError(f"access to {path} is blocked")
    return full


# ---------- file tools ----------


def read_file(
    workspace: Path, path: str, start_line: int | None = None, end_line: int | None = None
) -> str:
    text = safe_path(workspace, path).read_text(encoding="utf-8", newline="")
    if start_line is None and end_line is None:
        return text
    lines = text.splitlines(keepends=True)
    start = (start_line or 1) - 1
    end = end_line or len(lines)
    return "".join(lines[start:end]) or f"(no lines {start + 1}-{end}; the file has {len(lines)})"


def list_files(workspace: Path, path: str = ".") -> str:
    folder = safe_path(workspace, path)
    names = sorted(
        p.name + ("/" if p.is_dir() else "")
        for p in folder.iterdir()
        if p.name not in BLOCKED_NAMES
    )
    if len(names) > MAX_LIST:
        names = names[:MAX_LIST] + [f"... and {len(names) - MAX_LIST} more"]
    return "\n".join(names) or "(empty folder)"


def edit_file(workspace: Path, path: str, old_text: str, new_text: str) -> str:
    file = safe_path(workspace, path)
    content = file.read_text(encoding="utf-8", newline="")
    count = content.count(old_text) if old_text else 0
    if count != 1:
        raise ToolError(
            f"old_text must appear exactly once in {path}, but it appears {count} times"
        )
    file.write_text(content.replace(old_text, new_text), encoding="utf-8", newline="")
    return f"Edited {path}"


def create_file(workspace: Path, path: str, content: str) -> str:
    file = safe_path(workspace, path)
    if file.exists():
        raise ToolError(f"{path} already exists; use edit_file to change it")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content, encoding="utf-8", newline="")
    return f"Created {path} ({len(content)} characters)"


# ---------- the terminal ----------


async def kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Stop the command and everything it started."""
    if sys.platform == "win32":
        # cmd.exe starts the real program as a child; killing only cmd.exe leaves it running
        killer = await asyncio.create_subprocess_exec(
            "taskkill",
            "/F",
            "/T",
            "/PID",
            str(proc.pid),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await killer.wait()
    else:
        proc.kill()
    await proc.wait()


async def run_command(workspace: Path, command: str, time_limit: float = 60) -> str:
    """Run a shell command in the workspace. A failing command is NOT a tool error:
    "exit code: 1" is information the model needs (e.g. which tests failed)."""
    exit_code, text = await execute_command(workspace, command, time_limit)
    return f"exit code: {exit_code}\n{text}"


# Environment variables whose NAME says secret. Commands run without them: otherwise any
# script the agent runs (a test, a build step) could read ANTHROPIC_API_KEY and print it.
SECRET_ENV_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.IGNORECASE)


def command_env() -> dict[str, str]:
    """This process's environment, minus anything that looks like a secret."""
    return {name: value for name, value in os.environ.items() if not SECRET_ENV_NAME.search(name)}


async def execute_command(workspace: Path, command: str, time_limit: float = 60) -> tuple[int, str]:
    """Run a shell command; return (exit code, output). Raises ToolError on a timeout."""
    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=workspace,
        env=command_env(),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,  # errors and normal output in one stream
    )
    try:
        output, _ = await asyncio.wait_for(proc.communicate(), time_limit)
    except TimeoutError:
        await kill_process_tree(proc)
        raise ToolError(f"command timed out after {time_limit} seconds: {command}") from None
    exit_code = proc.returncode if proc.returncode is not None else -1  # always set by now
    return exit_code, output.decode("utf-8", errors="replace")


# ---------- what the model sees ----------


class ReadFileInput(BaseModel):
    path: str = Field(description="Path relative to the project, e.g. src/app.py")
    start_line: int | None = Field(None, ge=1, description="First line to read (1 = top)")
    end_line: int | None = Field(None, ge=1, description="Last line to read")


class ListFilesInput(BaseModel):
    path: str = Field(".", description="Folder relative to the project; '.' is the top")


class EditFileInput(BaseModel):
    path: str
    old_text: str = Field(description="Exact text to replace; must appear exactly once")
    new_text: str = Field(description="Text to put in its place")


class CreateFileInput(BaseModel):
    path: str
    content: str


class RunCommandInput(BaseModel):
    command: str = Field(description="Shell command, e.g. 'uv run pytest -q'")


def builtin_tools(workspace: Path, command_time_limit: float = 60) -> list[Tool]:
    """The built-in tools, all bound to one workspace folder."""

    async def _read(a: ReadFileInput) -> str:
        return read_file(workspace, a.path, a.start_line, a.end_line)

    async def _list(a: ListFilesInput) -> str:
        return list_files(workspace, a.path)

    async def _edit(a: EditFileInput) -> str:
        return edit_file(workspace, a.path, a.old_text, a.new_text)

    async def _create(a: CreateFileInput) -> str:
        return create_file(workspace, a.path, a.content)

    async def _run(a: RunCommandInput) -> str:
        return await run_command(workspace, a.command, command_time_limit)

    return [
        tool_from_model(
            "read_file",
            "Read a text file in the project. For long files, read a range with "
            "start_line and end_line.",
            ReadFileInput,
            _read,
            "read",
        ),
        tool_from_model(
            "list_files",
            "List the files and folders inside one folder of the project.",
            ListFilesInput,
            _list,
            "read",
        ),
        tool_from_model(
            "edit_file",
            "Replace old_text with new_text in a file. old_text must appear exactly once, "
            "so include enough surrounding lines to make it unique.",
            EditFileInput,
            _edit,
            "write",
        ),
        tool_from_model(
            "create_file",
            "Create a NEW file with the given content. Fails if the file already exists.",
            CreateFileInput,
            _create,
            "write",
        ),
        tool_from_model(
            "run_command",
            "Run a shell command in the project folder, e.g. 'uv run pytest -q'. Returns the "
            f"exit code and output. Commands time out after {command_time_limit:g} seconds.",
            RunCommandInput,
            _run,
            "command",
        ),
    ]


async def run_tool(name: str, tool_input: dict, workspace: Path) -> tuple[str, bool]:
    """Run one built-in tool WITHOUT the guardrail checks (they live in the agent loop).
    Handy for tests and scripts. Returns (output, is_error)."""
    output, is_error = await ToolRegistry(builtin_tools(workspace)).run(name, tool_input)
    return cut_output(output), is_error
