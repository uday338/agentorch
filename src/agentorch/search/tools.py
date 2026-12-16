"""Code-search tools for the agent: the "retrieval" in RAG.

The agent decides WHEN to search and WHAT for (agentic RAG), instead of us stuffing search
results into the prompt up front. All of these only read, so the guardrails allow them.

    search_code    by meaning (embeddings), plus what the hits call / are called by (graph)
    grep_code      by exact text (regex)
    find_symbol    a function/class by name: where it is and its code
    related_code   a symbol's callers, callees, members and imports (graph only)
"""

import asyncio

from pydantic import BaseModel, Field

from agentorch.agent.registry import Tool, ToolError, cut_output, tool_from_model
from agentorch.search.embed import Embedder
from agentorch.search.grep import grep
from agentorch.search.index import CodeIndex

CODE_CHARS = 1_500  # per search hit; the model can read_file / find_symbol for more


class SearchCodeInput(BaseModel):
    query: str = Field(description="What you are looking for, in plain words")
    k: int = Field(6, ge=1, le=20, description="How many results")


class GrepCodeInput(BaseModel):
    pattern: str = Field(description="A regular expression, e.g. 'def run_\\w+'")
    path_glob: str | None = Field(None, description="Only files matching this, e.g. '*.py'")
    ignore_case: bool = False


class SymbolInput(BaseModel):
    name: str = Field(description="A function, class or method name, e.g. run_agent or Tool")


def format_search(result, root_label: str) -> str:
    if not result.hits:
        return "No results (is the index empty?)."
    parts = []
    for hit in result.hits:
        c = hit.chunk
        parts.append(
            f"## {c.path}:{c.start_line}-{c.end_line}  {c.kind} {c.name}  "
            f"(score {hit.score:.2f})\n{cut_output(c.text, CODE_CHARS)}"
        )
    if result.related:
        lines = [f"- {a.id} {rel} {b.id}  ({b.location()})" for rel, a, b in result.related]
        parts.append("## Connected code (from the code graph)\n" + "\n".join(lines))
    return f"Results from {root_label}:\n\n" + "\n\n".join(parts)


def search_tools(index: CodeIndex, embedder: Embedder, label: str | None = None) -> list[Tool]:
    root_label = label or index.root.name

    async def _search(a: SearchCodeInput) -> str:
        result = await index.graph_search(a.query, embedder, k=a.k)
        return format_search(result, root_label)

    async def _grep(a: GrepCodeInput) -> str:
        matches = await asyncio.to_thread(
            grep, index.root, a.pattern, a.path_glob, a.ignore_case
        )  # fmt: skip
        if not matches:
            return f"No lines match {a.pattern!r}."
        more = "\n(stopped at 100 matches; narrow the pattern)" if len(matches) >= 100 else ""
        return "\n".join(str(m) for m in matches) + more

    async def _find(a: SymbolInput) -> str:
        symbols = index.graph.find(a.name)
        if not symbols:
            raise ToolError(f"no symbol called {a.name}; try search_code or grep_code")
        first, rest = symbols[0], symbols[1:10]
        text = f"{first.kind} {first.id}  ({first.location()})\n\n{index.code_of(first)}"
        if rest:
            text += "\n\nOther matches:\n" + "\n".join(f"- {s.kind} {s.id}" for s in rest)
        return cut_output(text, 6_000)

    async def _related(a: SymbolInput) -> str:
        symbols = index.graph.find(a.name)
        if not symbols:
            raise ToolError(f"no symbol called {a.name}; try search_code or grep_code")
        s = symbols[0]
        g = index.graph

        def section(title, items):
            body = "\n".join(f"- {x.id}  ({x.location()})" for x in items[:30]) or "- (none)"
            return f"{title}:\n{body}"

        sections = [f"{s.kind} {s.id}  ({s.location()})"]
        if s.kind == "module":
            sections += [section("Imports", g.imports(s.id)),
                         section("Imported by", g.imported_by(s.id))]  # fmt: skip
        sections += [section("Called by", g.callers(s.id)), section("Calls", g.callees(s.id))]
        if s.kind in ("module", "class"):
            sections.append(section("Defines", g.members(s.id)))
        return "\n\n".join(sections)

    return [
        tool_from_model(
            "search_code",
            "Search the code by meaning, e.g. 'where are failed requests retried'. Returns the "
            "best matching functions/classes and the code connected to them.",
            SearchCodeInput, _search, "read",
        ),
        tool_from_model(
            "grep_code",
            "Find lines matching a regular expression, e.g. every use of a variable.",
            GrepCodeInput, _grep, "read",
        ),
        tool_from_model(
            "find_symbol",
            "Show where a function, class or method is defined, and its code.",
            SymbolInput, _find, "read",
        ),
        tool_from_model(
            "related_code",
            "Show what calls a function, what it calls, and (for classes and modules) what "
            "they define. Use before changing a function, to see what could break.",
            SymbolInput, _related, "read",
        ),
    ]  # fmt: skip
