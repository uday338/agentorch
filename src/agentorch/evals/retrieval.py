"""RAG evals: does code search find the right code?

runner.py asks whether the AGENT works. This file tests only the step before it: given a
question in plain words, does search return the function that answers it? No chat model runs.

    questions.json: question + the symbol that answers it
         │
    index the project in memory ─► rank every chunk for each question ─► where is the answer?
                                                                            │
         recall@k   how often a right chunk is in the top k
         MRR        average of 1/rank: 1.0 = always first, 0.5 = typically second

Two rankings run on the same chunks:
    keyword     no model: shared words, where rare words count more (the bar to beat)
    embeddings  what search_code uses

The graph needs its own test. It ADDS code after the top k and never reorders it, so it can't
change recall@k. But returning more results always finds more, so the fair question is: do k
hits + n graph neighbours beat simply taking the top k + n hits?

The question file holds the answers, so it is never indexed (that would be cheating).
"""

import asyncio
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from agentorch.search.chunks import Chunk
from agentorch.search.embed import Embedder, words
from agentorch.search.index import CodeIndex

QUESTIONS = Path(__file__).parent / "rag" / "questions.json"
CUTOFFS = (1, 3, 5, 10)
GRAPH_K = 5  # hits the graph starts from (the default of `agentorch search`)

# Words that say nothing about code. Without this list "the" and "what" would count as matches.
STOPWORDS = set(
    "a an and any are as at be before by do does for from how if in into is it its like of on "
    "one or our so that the them then they this to until we what when where which while who "
    "with".split()
)


class QuestionError(Exception):
    """The question file doesn't fit the code (e.g. a function was renamed)."""


@dataclass(frozen=True)
class Question:
    question: str
    answers: list[str]  # symbol ids; finding any one of them counts
    kind: Literal["meaning", "connection"] = "meaning"


@dataclass
class QuestionResult:
    question: str
    kind: str
    answers: list[str]
    keyword_rank: int | None  # 1 = first; None = not found at all
    embedding_rank: int | None
    graph_found: bool  # in the top GRAPH_K hits or their graph neighbours
    graph_size: int  # how many results that was
    same_size_found: bool  # in the same number of plain embedding hits


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    return [Question(**row) for row in json.loads(path.read_text(encoding="utf-8"))]


def check_questions(questions: list[Question], chunks: list[Chunk]) -> None:
    """Every answer must exist. A renamed function would otherwise look like bad search."""
    if not questions:
        raise QuestionError("there are no questions")
    names = {c.name for c in chunks}
    missing = sorted({a for q in questions for a in q.answers if a not in names})
    if missing:
        raise QuestionError(f"these answers are not in the index: {', '.join(missing)}")


# ---------- ranking and scoring ----------


def keyword_ranking(query: str, chunks: list[Chunk], chunk_words: list[set[str]]) -> list[str]:
    """Chunk names, best first: the sum of log(chunks / chunks with the word) per shared word."""
    wanted = set(words(query)) - STOPWORDS
    seen_in = Counter(w for found in chunk_words for w in found & wanted)

    def score(found: set[str]) -> float:
        return math.fsum(math.log(len(chunks) / seen_in[w]) for w in found & wanted)

    pairs = zip(chunks, chunk_words, strict=True)
    scored = [(score(found), chunk) for chunk, found in pairs]
    # no shared word = not a result, just as grep would print nothing
    ranked = sorted((s for s in scored if s[0] > 0), key=lambda s: s[0], reverse=True)
    return [chunk.name for _, chunk in ranked]


def rank_of(answers: list[str], names: list[str]) -> int | None:
    return next((i for i, name in enumerate(names, start=1) if name in answers), None)


def recall_at(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


# ---------- the report ----------


@dataclass
class RetrievalReport:
    embedder: str
    files: int
    chunks: int
    code_only: bool
    results: list[QuestionResult]

    def scores(self, kind: str | None = None) -> dict[str, dict[str, float]]:
        rows = [r for r in self.results if kind is None or r.kind == kind]
        rankings = {
            "keyword": [r.keyword_rank for r in rows],
            "embeddings": [r.embedding_rank for r in rows],
        }
        return {
            name: {**{f"recall@{k}": recall_at(ranks, k) for k in CUTOFFS},
                   "mrr": mean_reciprocal_rank(ranks)}
            for name, ranks in rankings.items()
        }  # fmt: skip

    def graph_scores(self, kind: str | None = None) -> dict[str, float]:
        rows = [r for r in self.results if kind is None or r.kind == kind]
        return {
            f"top {GRAPH_K}": recall_at([r.embedding_rank for r in rows], GRAPH_K),
            f"top {GRAPH_K} + graph": sum(r.graph_found for r in rows) / len(rows),
            "same number of plain hits": sum(r.same_size_found for r in rows) / len(rows),
            "average results": sum(r.graph_size for r in rows) / len(rows),
        }

    def kinds(self) -> list[str | None]:
        return [None, *dict.fromkeys(r.kind for r in self.results)]

    def table(self) -> str:
        scope = "Python code without tests" if self.code_only else "all files"
        out = [f"{len(self.results)} questions, {self.chunks} chunks from {self.files} files "
               f"({scope}), {self.embedder}"]  # fmt: skip
        if self.embedder.startswith("hash:"):
            out.append(
                "NOTE: hash vectors only match words. This is not a score for real embeddings."
            )
        for kind in self.kinds():
            count = sum(kind is None or r.kind == kind for r in self.results)
            out.append(f"\n{kind or 'all'} ({count})")
            out.append(f"  {'':<12}" + "".join(f"{f'recall@{k}':>11}" for k in CUTOFFS)
                       + f"{'MRR':>8}")  # fmt: skip
            for name, s in self.scores(kind).items():
                recalls = "".join(f"{s[f'recall@{k}']:>11.0%}" for k in CUTOFFS)
                out.append(f"  {name:<12}{recalls}{s['mrr']:>8.2f}")
            g = self.graph_scores(kind)
            size = g.pop("average results")
            out.append("  found in:  " + "   ".join(f"{k} {v:.0%}" for k, v in g.items())
                       + f"   ({size:.1f} results on average)")  # fmt: skip
        missed = [r for r in self.results
                  if r.embedding_rank is None or r.embedding_rank > GRAPH_K]  # fmt: skip
        if missed:
            out.append(f"\nembeddings missed the top {GRAPH_K}:")
            out += [f"  rank {r.embedding_rank or '-':>4}  {r.question}  -> {r.answers[0]}"
                    for r in missed]  # fmt: skip
        return "\n".join(out)

    def to_dict(self) -> dict[str, Any]:
        summary = {k or "all": {**self.scores(k), "graph": self.graph_scores(k)}
                   for k in self.kinds()}  # fmt: skip
        return {**asdict(self), "summary": summary}


def is_plain_code(path: str) -> bool:
    return path.endswith(".py") and "tests" not in path.split("/")


async def evaluate(
    index: CodeIndex, embedder: Embedder, questions: list[Question], code_only: bool = False
) -> RetrievalReport:
    check_questions(questions, index.chunks)
    chunk_words = [set(words(c.embedding_text())) for c in index.chunks]
    results = []
    for q in questions:
        by_keyword = keyword_ranking(q.question, index.chunks, chunk_words)
        hits = await index.search(q.question, embedder, k=len(index.chunks))
        by_embedding = [hit.chunk.name for hit in hits]
        graph = await index.graph_search(q.question, embedder, k=GRAPH_K)
        with_graph = [h.chunk.name for h in graph.hits] + [s.id for _, _, s in graph.related]
        size = len(with_graph)
        results.append(
            QuestionResult(
                question=q.question,
                kind=q.kind,
                answers=q.answers,
                keyword_rank=rank_of(q.answers, by_keyword),
                embedding_rank=rank_of(q.answers, by_embedding),
                graph_found=rank_of(q.answers, with_graph) is not None,
                graph_size=size,
                same_size_found=rank_of(q.answers, by_embedding[:size]) is not None,
            )
        )
    files = len({c.path for c in index.chunks})
    return RetrievalReport(embedder.name, files, len(index.chunks), code_only, results)


async def run_retrieval_eval(
    root: Path,
    embedder: Embedder,
    *,
    questions_path: Path = QUESTIONS,
    code_only: bool = False,
    report_dir: Path | None = Path("data/evals"),
    say: Any = print,
) -> RetrievalReport:
    """Index `root` in memory (the saved index may be stale, and stays untouched) and score it."""
    questions = await asyncio.to_thread(load_questions, questions_path)
    root = await asyncio.to_thread(root.resolve)
    answer_key = await asyncio.to_thread(questions_path.resolve)

    def include(path: str) -> bool:
        return root / path != answer_key and (not code_only or is_plain_code(path))

    index = await CodeIndex.build(root, embedder, progress=say, include=include)
    report = await evaluate(index, embedder, questions, code_only)
    say("\n" + report.table())
    if report_dir is not None:
        path = await asyncio.to_thread(save_report, report, report_dir)
        say(f"\nreport saved to {path}")
    return report


def save_report(report: RetrievalReport, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"rag-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return path
