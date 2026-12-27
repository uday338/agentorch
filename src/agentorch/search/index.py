"""The code index: chunks + their vectors + the code graph, saved next to the code.

    build:   files ─► chunks ─► embed each chunk ─► vectors   (and files ─► graph)
    search:  question ─► embed ─► compare with every chunk vector ─► top k chunks
    graph search: top chunks ─► their symbols ─► callers and callees in the graph

Stored in <project>/.agentorch/index/:
    index.json    chunks, graph, which embedding model made the vectors
    vectors.f32   all vectors, as raw 32-bit floats (much smaller and faster than JSON)

Search compares the question with EVERY chunk (brute force). For a few thousand chunks that
takes milliseconds; a vector database only pays off at millions.
"""

import array
import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from agentorch.search.chunks import Chunk, chunk_file
from agentorch.search.embed import Embedder, dot
from agentorch.search.files import iter_source_files, read_source
from agentorch.search.graph import CodeGraph, Symbol, build_graph

INDEX_DIR = Path(".agentorch") / "index"
FORMAT_VERSION = 1


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float  # cosine similarity: 1 = same direction, 0 = unrelated


@dataclass
class GraphSearchResult:
    hits: list[SearchHit]
    related: list[tuple[str, Symbol, Symbol]] = field(default_factory=list)  # (rel, from, to)


class CodeIndex:
    def __init__(
        self,
        root: Path,
        chunks: list[Chunk],
        vectors: list[list[float]],
        graph: CodeGraph,
        embedder_name: str,
    ):
        if len(chunks) != len(vectors):
            raise ValueError("every chunk needs exactly one vector")
        self.root = root
        self.chunks = chunks
        self.vectors = vectors
        self.graph = graph
        self.embedder_name = embedder_name

    # ---------- build, save, load ----------

    @classmethod
    async def build(
        cls,
        root: Path,
        embedder: Embedder,
        progress: Callable[[str], None] | None = None,
        include: Callable[[str], bool] | None = None,  # which relative paths; None = all
    ) -> "CodeIndex":
        say = progress or (lambda message: None)

        def read_all() -> dict[str, str]:
            files = {p.relative_to(root).as_posix(): p for p in iter_source_files(root)}
            return {rel: read_source(p) for rel, p in files.items() if not include or include(rel)}

        sources = await asyncio.to_thread(read_all)  # file reading is blocking: off the loop
        chunks = [chunk for path, text in sources.items() for chunk in chunk_file(path, text)]
        say(f"{len(sources)} files, {len(chunks)} chunks")
        graph = build_graph(sources)
        say(f"graph: {len(graph.symbols)} symbols, {len(graph.edges)} edges")
        vectors = await embedder.embed([c.embedding_text() for c in chunks], kind="document")
        say(f"embedded {len(vectors)} chunks with {embedder.name}")
        return cls(root, chunks, vectors, graph, embedder.name)

    def save(self) -> Path:
        folder = self.root / INDEX_DIR
        folder.mkdir(parents=True, exist_ok=True)
        meta = {
            "version": FORMAT_VERSION,
            "embedder": self.embedder_name,
            "dim": len(self.vectors[0]) if self.vectors else 0,
            "chunks": [c.to_dict() for c in self.chunks],
            "graph": self.graph.to_dict(),
        }
        (folder / "index.json").write_text(json.dumps(meta), encoding="utf-8")
        flat = array.array("f", (x for v in self.vectors for x in v))
        (folder / "vectors.f32").write_bytes(flat.tobytes())
        return folder

    @classmethod
    def exists(cls, root: Path) -> bool:
        return (root / INDEX_DIR / "index.json").is_file()

    @classmethod
    def load(cls, root: Path) -> "CodeIndex":
        folder = root / INDEX_DIR
        if not (folder / "index.json").is_file():
            raise FileNotFoundError(f"no index in {root}; run: agentorch index {root}")
        meta = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        if meta.get("version") != FORMAT_VERSION:
            raise ValueError("the index was made by another version; build it again")
        flat = array.array("f")
        flat.frombytes((folder / "vectors.f32").read_bytes())
        dim = meta["dim"]
        vectors = [list(flat[i : i + dim]) for i in range(0, len(flat), dim)] if dim else []
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(root, chunks, vectors, CodeGraph.from_dict(meta["graph"]), meta["embedder"])

    # ---------- search ----------

    def _check_embedder(self, embedder: Embedder) -> None:
        if embedder.name != self.embedder_name:
            raise ValueError(
                f"this index was built with {self.embedder_name}, but the search uses "
                f"{embedder.name}. Vectors from different models can't be compared: "
                "rebuild the index or switch the model."
            )

    async def search(self, query: str, embedder: Embedder, k: int = 6) -> list[SearchHit]:
        self._check_embedder(embedder)
        if not self.chunks:
            return []
        [q] = await embedder.embed([query], kind="query")
        pairs = zip(self.chunks, self.vectors, strict=True)
        scored = [SearchHit(chunk, dot(q, vector)) for chunk, vector in pairs]
        return sorted(scored, key=lambda hit: hit.score, reverse=True)[:k]

    def symbol_for(self, chunk: Chunk) -> Symbol | None:
        return self.graph.symbols.get(chunk.name)

    async def graph_search(
        self, query: str, embedder: Embedder, k: int = 5, max_related: int = 12
    ) -> GraphSearchResult:
        """Semantic search for the entry points, then the graph for what they connect to.

        Embeddings alone find the function that MENTIONS "timeout"; the graph adds the
        functions that call it and that it calls, which you need before changing it."""
        hits = await self.search(query, embedder, k)
        related: list[tuple[str, Symbol, Symbol]] = []
        seen = {hit.chunk.name for hit in hits}
        for hit in hits:
            symbol = self.symbol_for(hit.chunk)
            if symbol is None or symbol.kind == "module":
                continue
            for relation, other in self.graph.neighbors(symbol.id):
                if other.id not in seen:
                    seen.add(other.id)
                    related.append((relation, symbol, other))
        return GraphSearchResult(hits, related[:max_related])

    def code_of(self, symbol: Symbol) -> str:
        """The source of one symbol (from its chunks)."""
        parts = [c.text for c in self.chunks if c.name == symbol.id]
        if parts:
            return "\n".join(parts)
        path = self.root / symbol.path
        lines = read_source(path).splitlines() if path.is_file() else []
        return "\n".join(lines[symbol.line - 1 : symbol.end_line])
