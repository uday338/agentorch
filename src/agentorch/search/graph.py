"""The code graph: WHO defines, imports and calls WHOM.

Embedding search finds code that LOOKS like your question. But "what breaks if I change
run_command?" is a question about connections: its callers. Those live in a graph.

    nodes (symbols)                       edges
    ───────────────                       ─────
    module    agentorch.agent.tools       module ──defines──► function / class
    class     agentorch.agent.tools.X     class  ──defines──► method
    function  agentorch.agent.tools.f     module ──imports──► module
    method    agentorch.agent.tools.X.m   function ──calls──► function / class / method

Built from Python's own parser (ast), so it is exact about definitions. Calls are resolved
the way a careful reader would, and only when sure:
    f()           a function in the same module, or a name imported from another module
    mod.f()       `import pkg.mod as mod`, then f in that module
    self.m()      method m of the same class
    Class.m()     method m of a class we know
Calls on other objects (`client.messages.create()`) are skipped: knowing what `client` is
needs type inference. That is the main limit of this graph (see docs/GUIDE.md).
"""

import ast
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Literal

from agentorch.search.files import module_name

EdgeKind = Literal["defines", "imports", "calls"]


@dataclass(frozen=True)
class Symbol:
    id: str  # fully qualified: agentorch.agent.tools.run_command
    kind: str  # module | class | function | method
    path: str
    line: int
    end_line: int

    @property
    def name(self) -> str:
        return self.id.rsplit(".", 1)[-1]

    def location(self) -> str:
        return f"{self.path}:{self.line}-{self.end_line}"


class CodeGraph:
    def __init__(self) -> None:
        self.symbols: dict[str, Symbol] = {}
        self.edges: set[tuple[str, str, str]] = set()  # (source id, target id, kind)
        self._out: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self._in: dict[str, set[tuple[str, str]]] = defaultdict(set)

    def add_symbol(self, symbol: Symbol) -> None:
        self.symbols[symbol.id] = symbol

    def add_edge(self, source: str, target: str, kind: EdgeKind) -> None:
        if source == target:
            return
        self.edges.add((source, target, kind))
        self._out[source].add((target, kind))
        self._in[target].add((source, kind))

    # ---------- queries ----------

    def find(self, name: str) -> list[Symbol]:
        """'run_command', 'tools.run_command' or the full id all work."""
        if name in self.symbols:
            return [self.symbols[name]]
        suffix = [s for s in self.symbols.values() if s.id.endswith("." + name)]
        if suffix:
            return sorted(suffix, key=lambda s: s.id)
        lower = name.lower()
        return sorted((s for s in self.symbols.values() if s.name.lower() == lower),
                      key=lambda s: s.id)  # fmt: skip

    def _ids(self, pairs: set[tuple[str, str]], kind: str) -> list[Symbol]:
        return sorted((self.symbols[i] for i, k in pairs if k == kind and i in self.symbols),
                      key=lambda s: s.id)  # fmt: skip

    def callers(self, symbol_id: str) -> list[Symbol]:
        return self._ids(self._in.get(symbol_id, set()), "calls")

    def callees(self, symbol_id: str) -> list[Symbol]:
        return self._ids(self._out.get(symbol_id, set()), "calls")

    def members(self, symbol_id: str) -> list[Symbol]:
        return self._ids(self._out.get(symbol_id, set()), "defines")

    def imports(self, module_id: str) -> list[Symbol]:
        return self._ids(self._out.get(module_id, set()), "imports")

    def imported_by(self, module_id: str) -> list[Symbol]:
        return self._ids(self._in.get(module_id, set()), "imports")

    def neighbors(self, symbol_id: str) -> list[tuple[str, Symbol]]:
        """Everything one call away: (relation, symbol)."""
        return [("called by", s) for s in self.callers(symbol_id)] + [
            ("calls", s) for s in self.callees(symbol_id)
        ]

    # ---------- saving ----------

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbols": [asdict(s) for s in self.symbols.values()],
            "edges": sorted(self.edges),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CodeGraph":
        graph = cls()
        for s in data["symbols"]:
            graph.add_symbol(Symbol(**s))
        for source, target, kind in data["edges"]:
            graph.add_edge(source, target, kind)
        return graph


# ---------- building ----------


def _resolve_relative(module: str, is_package: bool, level: int, target: str | None) -> str:
    """`from ..x import y` inside a.b.c -> a.x"""
    package = module.split(".") if is_package else module.split(".")[:-1]
    if level > 1:
        package = package[: len(package) - (level - 1)]
    return ".".join([*package, target] if target else package)


class _ModuleInfo:
    def __init__(self, module: str, path: str, tree: ast.Module):
        self.module = module
        self.path = path
        self.tree = tree
        self.aliases: dict[str, str] = {}  # local name -> what it refers to (a dotted id)


def _collect(graph: CodeGraph, info: _ModuleInfo) -> None:
    """Pass 1: definitions and imports."""
    tree, module, path = info.tree, info.module, info.path
    is_package = path.endswith("__init__.py")
    end = max((getattr(n, "end_lineno", 1) or 1 for n in tree.body), default=1)
    graph.add_symbol(Symbol(module, "module", path, 1, end))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    info.aliases[alias.asname] = alias.name
                else:  # `import a.b` makes the name `a` available
                    top = alias.name.split(".")[0]
                    info.aliases.setdefault(top, top)
                info.aliases.setdefault(alias.name, alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = (
                _resolve_relative(module, is_package, node.level, node.module)
                if node.level
                else node.module or ""
            )
            for alias in node.names:
                if alias.name != "*":
                    info.aliases[alias.asname or alias.name] = f"{base}.{alias.name}"

    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            sid = f"{module}.{node.name}"
            graph.add_symbol(Symbol(sid, "function", path, node.lineno, node.end_lineno or 0))
            graph.add_edge(module, sid, "defines")
        elif isinstance(node, ast.ClassDef):
            cid = f"{module}.{node.name}"
            graph.add_symbol(Symbol(cid, "class", path, node.lineno, node.end_lineno or 0))
            graph.add_edge(module, cid, "defines")
            for item in node.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    mid = f"{cid}.{item.name}"
                    graph.add_symbol(Symbol(mid, "method", path, item.lineno, item.end_lineno or 0))
                    graph.add_edge(cid, mid, "defines")


def _link_imports(graph: CodeGraph, info: _ModuleInfo, modules: set[str]) -> None:
    for target in set(info.aliases.values()):
        # `from pkg.mod import f` -> the module is pkg.mod; `import pkg.mod` -> pkg.mod
        candidate = target if target in modules else target.rsplit(".", 1)[0]
        if candidate in modules and candidate != info.module:
            graph.add_edge(info.module, candidate, "imports")


def _resolve_call(
    graph: CodeGraph, info: _ModuleInfo, func: ast.expr, class_id: str | None
) -> str | None:
    known = graph.symbols
    if isinstance(func, ast.Name):
        local = f"{info.module}.{func.id}"
        if local in known:
            return local
        target = info.aliases.get(func.id)
        return target if target in known else None
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        owner, attr = func.value.id, func.attr
        if owner in ("self", "cls") and class_id:
            method = f"{class_id}.{attr}"
            return method if method in known else None
        base = info.aliases.get(owner) or (
            f"{info.module}.{owner}" if f"{info.module}.{owner}" in known else None
        )
        if base:
            target = f"{base}.{attr}"
            return target if target in known else None
    return None


def _link_calls(graph: CodeGraph, info: _ModuleInfo) -> None:
    """Pass 2: inside each function/method, which known symbols does it call?"""

    def scan(body_owner: ast.AST, caller: str, class_id: str | None) -> None:
        for node in ast.walk(body_owner):
            if isinstance(node, ast.Call):
                target = _resolve_call(graph, info, node.func, class_id)
                if target:
                    graph.add_edge(caller, target, "calls")

    for node in info.tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            scan(node, f"{info.module}.{node.name}", None)
        elif isinstance(node, ast.ClassDef):
            cid = f"{info.module}.{node.name}"
            for item in node.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    scan(item, f"{cid}.{item.name}", cid)
        else:  # module-level code, e.g. `app = create_app()` or `if __name__ == "__main__"`
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    target = _resolve_call(graph, info, sub.func, None)
                    if target:
                        graph.add_edge(info.module, target, "calls")


def build_graph(sources: dict[str, str]) -> CodeGraph:
    """sources: {relative path: file text}. Only .py files are used."""
    graph = CodeGraph()
    infos = []
    for path, text in sorted(sources.items()):
        if not path.endswith(".py"):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        info = _ModuleInfo(module_name(path), path, tree)
        _collect(graph, info)
        infos.append(info)
    modules = {info.module for info in infos}
    for info in infos:
        _link_imports(graph, info, modules)
        _link_calls(graph, info)
    return graph
