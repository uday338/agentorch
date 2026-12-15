from pathlib import Path


class ToolError(Exception):
    """A tool failed in a way the model should hear about."""


BLOCKED_NAMES = {".env", ".git"}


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


def read_file(workspace: Path, path: str) -> str:
    return safe_path(workspace, path).read_text(encoding="utf-8", newline="")


def list_files(workspace: Path, path: str = ".") -> str:
    folder = safe_path(workspace, path)
    names = sorted(p.name + ("/" if p.is_dir() else "") for p in folder.iterdir())
    return "\n".join(names) or "(empty folder)"


def edit_file(workspace: Path, path: str, old_text: str, new_text: str) -> str:
    file = safe_path(workspace, path)
    content = file.read_text(encoding="utf-8", newline="")
    count = content.count(old_text)
    if count != 1:
        raise ToolError(
            f"old_text must appear exactly once in {path}, but it appears {count} times"
        )
    file.write_text(content.replace(old_text, new_text), encoding="utf-8", newline="")
    return f"Edited {path}"


TOOLS = [
    {
        "name": "read_file",
        "description": "Read a text file in the project and return its contents.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the project"}
            },
            "required": ["path"],
        },
    },
    {
        "name": "list_files",
        "description": "List the files and folders inside a folder of the project.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Folder path, default '.'"}},
        },
    },
    {
        "name": "edit_file",
        "description": (
            "Replace old_text with new_text in a file. old_text must appear exactly once, "
            "so include enough surrounding lines to make it unique."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
]


def run_tool(name: str, tool_input: dict, workspace: Path) -> tuple[str, bool]:
    """Run one tool. Returns (output, is_error). Never raises."""
    try:
        if name == "read_file":
            return read_file(workspace, tool_input["path"]), False
        if name == "list_files":
            return list_files(workspace, tool_input.get("path", ".")), False
        if name == "edit_file":
            output = edit_file(
                workspace, tool_input["path"], tool_input["old_text"], tool_input["new_text"]
            )
            return output, False
        return f"Error: unknown tool {name}", True
    except Exception as e:
        return f"Error: {e}", True