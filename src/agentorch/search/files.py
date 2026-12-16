"""Which files in a project count as source code worth searching."""

import os
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

# Folders that are never the project's own code: dependencies, caches, build output, secrets.
SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "__pycache__",
    ".agentorch", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".tox", ".idea", ".vscode",
    "dist", "build", "site-packages", "target", ".next", "coverage",
}  # fmt: skip

TEXT_SUFFIXES = {
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".go", ".rs", ".java", ".kt",
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cs", ".rb", ".php", ".swift", ".scala", ".sh", ".ps1",
    ".sql", ".html", ".css", ".scss", ".vue", ".svelte", ".md", ".rst", ".txt", ".toml",
    ".yaml", ".yml", ".json", ".ini", ".cfg",
}  # fmt: skip
TEXT_NAMES = {"Makefile", "Dockerfile", "README", "LICENSE", "Justfile"}

MAX_FILE_BYTES = 1_000_000  # bigger files are usually generated or data, not code


def is_secret_file(name: str) -> bool:
    """.env, .env.local, ... (but .env.example is documentation, so it stays)."""
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


def is_source_file(path: Path) -> bool:
    name = path.name
    if is_secret_file(name):
        return False
    if path.suffix.lower() not in TEXT_SUFFIXES and name not in TEXT_NAMES:
        return False
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return False
        with path.open("rb") as f:
            return b"\0" not in f.read(8192)  # a NUL byte means binary
    except OSError:
        return False


def iter_source_files(root: Path) -> Iterator[Path]:
    """Every source file under root, in a stable (sorted) order."""
    for dirpath, dirnames, filenames in os.walk(root):
        # editing dirnames in place tells os.walk not to go into the skipped folders
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and (not d.startswith(".") or d == ".github")
        )
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if is_source_file(path):
                yield path


def read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def module_name(rel_path: str) -> str:
    """src/agentorch/agent/agent.py -> agentorch.agent.agent;  pkg/__init__.py -> pkg"""
    parts = list(PurePosixPath(rel_path).with_suffix("").parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or PurePosixPath(rel_path).stem
