"""Exact search: find lines that match a regular expression.

Embeddings find code by MEANING ("where do we retry failed requests?"). Grep finds code by
exact TEXT ("every use of max_retries"). A good coding agent needs both.
"""

import re
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

from agentorch.agent.registry import ToolError
from agentorch.search.files import iter_source_files, read_source

MAX_LINE_CHARS = 300  # minified files have 50k-character lines; don't send those whole


@dataclass(frozen=True)
class GrepMatch:
    path: str
    line: int
    text: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.text}"


def grep(
    root: Path,
    pattern: str,
    path_glob: str | None = None,
    ignore_case: bool = False,
    max_results: int = 100,
) -> list[GrepMatch]:
    try:
        regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as e:
        raise ToolError(f"bad regular expression {pattern!r}: {e}") from None
    matches: list[GrepMatch] = []
    for path in iter_source_files(root):
        rel = path.relative_to(root).as_posix()
        if path_glob and not fnmatch(rel, path_glob):
            continue
        for number, line in enumerate(read_source(path).splitlines(), start=1):
            if regex.search(line):
                matches.append(GrepMatch(rel, number, line.strip()[:MAX_LINE_CHARS]))
                if len(matches) >= max_results:
                    return matches
    return matches
