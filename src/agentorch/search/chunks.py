"""Chunking: cut files into pieces small enough to embed and to show the model.

The chunk boundary matters more than the embedding model. Cut a function in half and neither
half means much. So Python is cut along its real structure (with the `ast` module):
one chunk per function, per class (or per method, if the class is big), plus the module-level
code (imports, constants). Other files are cut into overlapping windows of lines.

    def a(): ...        ─► chunk "pkg.mod.a"         (kind function)
    class B:            ─► chunk "pkg.mod.B"         (kind class)  if small, else:
        def c(): ...    ─► chunk "pkg.mod.B.c"       (kind method)
    import x; X = 1     ─► chunk "pkg.mod"           (kind module)
"""

import ast
from dataclasses import asdict, dataclass

from agentorch.search.files import module_name

MAX_CHUNK_LINES = 120  # a class longer than this is split into its methods
WINDOW_LINES = 60  # non-Python files: lines per chunk
WINDOW_OVERLAP = 10  # ...sharing this many lines with the next one


@dataclass(frozen=True)
class Chunk:
    path: str  # relative to the project root, with forward slashes
    start_line: int  # 1-based, inclusive
    end_line: int
    kind: str  # function | class | method | module | text
    name: str  # the symbol, e.g. agentorch.agent.agent.run_agent (or the path, for text)
    text: str

    @property
    def id(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def embedding_text(self) -> str:
        """What gets embedded: the location and name help the meaning ("tools.py, run_command")."""
        return f"{self.path} {self.kind} {self.name}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def _start(node: ast.AST) -> int:
    """First line of a def or class, including its decorators."""
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno, *(d.lineno for d in decorators)])  # type: ignore[attr-defined]


def _windows(path: str, lines: list[str], first: int, last: int, kind: str, name: str):
    """Lines first..last (1-based) as overlapping windows."""
    chunks = []
    start = first
    while start <= last:
        end = min(start + WINDOW_LINES - 1, last)
        text = "\n".join(lines[start - 1 : end])
        if text.strip():
            chunks.append(Chunk(path, start, end, kind, name, text))
        if end == last:
            break
        start = end - WINDOW_OVERLAP + 1
    return chunks


def chunk_text(path: str, source: str) -> list[Chunk]:
    lines = source.splitlines()
    return _windows(path, lines, 1, len(lines), "text", path)


def chunk_python(path: str, source: str) -> list[Chunk]:
    try:
        tree = ast.parse(source)
    except SyntaxError:  # broken or Python-2 code: still searchable as plain text
        return chunk_text(path, source)
    lines = source.splitlines()
    module = module_name(path)
    chunks: list[Chunk] = []
    covered: set[int] = set()

    def add(first: int, last: int, kind: str, name: str) -> None:
        if last - first + 1 > MAX_CHUNK_LINES * 2:  # a huge function: windows, same name
            chunks.extend(_windows(path, lines, first, last, kind, name))
        else:
            chunks.append(Chunk(path, first, last, kind, name, "\n".join(lines[first - 1 : last])))
        covered.update(range(first, last + 1))

    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            add(_start(node), node.end_lineno or node.lineno, "function", f"{module}.{node.name}")
        elif isinstance(node, ast.ClassDef):
            first, last = _start(node), node.end_lineno or node.lineno
            class_name = f"{module}.{node.name}"
            methods = [
                n for n in node.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
            ]
            if last - first + 1 <= MAX_CHUNK_LINES or not methods:
                add(first, last, "class", class_name)
                continue
            # big class: the header (docstring, fields) up to the first method, then each method
            add(first, _start(methods[0]) - 1, "class", class_name)
            for method in methods:
                add(_start(method), method.end_lineno or method.lineno, "method",
                    f"{class_name}.{method.name}")  # fmt: skip
            covered.update(range(first, last + 1))

    # whatever is left (imports, constants, `if __name__ == "__main__":`) belongs to the module
    start = None
    for number in range(1, len(lines) + 2):
        free = number <= len(lines) and number not in covered
        if free and start is None:
            start = number
        elif not free and start is not None:
            chunks.extend(_windows(path, lines, start, number - 1, "module", module))
            start = None
    return sorted(chunks, key=lambda c: c.start_line)


def chunk_file(path: str, source: str) -> list[Chunk]:
    if path.endswith((".py", ".pyi")):
        return chunk_python(path, source)
    return chunk_text(path, source)
