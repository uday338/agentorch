"""The RAG eval, tested on a tiny project. A grader with a bug gives confident, wrong numbers."""

import json
from pathlib import Path

import pytest

from agentorch.cli import main
from agentorch.evals.retrieval import (
    QUESTIONS,
    Question,
    QuestionError,
    evaluate,
    is_plain_code,
    keyword_ranking,
    load_questions,
    mean_reciprocal_rank,
    rank_of,
    recall_at,
    run_retrieval_eval,
)
from agentorch.search.embed import HashEmbedder, words
from agentorch.search.index import CodeIndex

SHOP = '''def tax(amount):
    """Add sales tax."""
    return amount * 1.2


def checkout(basket):
    return tax(sum(basket))


def greet(name):
    """Say hello."""
    return f"hello {name}"
'''


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / "tests").mkdir(parents=True)
    (root / "shop.py").write_text(SHOP, encoding="utf-8")
    (root / "notes.md").write_text("sales tax notes", encoding="utf-8")
    (root / "tests" / "test_shop.py").write_text("def test_tax(): ...\n", encoding="utf-8")
    rows = [{"question": "add sales tax", "answers": ["shop.tax"]}]
    (root / "questions.json").write_text(json.dumps(rows), encoding="utf-8")
    return root


# ---------- the numbers ----------


def test_rank_of_takes_the_first_right_answer():
    assert rank_of(["b", "c"], ["a", "c", "b"]) == 2
    assert rank_of(["z"], ["a", "b"]) is None


def test_recall_and_mrr():
    ranks = [1, 2, 4, None]

    assert recall_at(ranks, 1) == 0.25
    assert recall_at(ranks, 3) == 0.5
    assert recall_at(ranks, 5) == 0.75
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 1 / 2 + 1 / 4) / 4)


async def test_keyword_ranking_ignores_stopwords_and_unrelated_code(project):
    index = await CodeIndex.build(project, HashEmbedder())
    chunk_words = [set(words(c.embedding_text())) for c in index.chunks]

    assert keyword_ranking("say hello to the", index.chunks, chunk_words)[0] == "shop.greet"
    assert keyword_ranking("what is the", index.chunks, chunk_words) == []


# ---------- fairness ----------


async def test_the_answer_key_is_never_indexed(project):
    questions = project / "questions.json"

    everything = await CodeIndex.build(project, HashEmbedder())
    report = await run_retrieval_eval(
        project, HashEmbedder(), questions_path=questions, report_dir=None, say=lambda m: None
    )

    assert "questions.json" in {c.path for c in everything.chunks}
    assert report.files == len({c.path for c in everything.chunks}) - 1


async def test_code_only_leaves_out_docs_and_tests(project):
    report = await run_retrieval_eval(
        project, HashEmbedder(), questions_path=project / "questions.json", code_only=True,
        report_dir=None, say=lambda m: None,
    )  # fmt: skip

    assert report.files == 1
    assert is_plain_code("src/a.py") and not is_plain_code("tests/test_a.py")


async def test_graph_is_compared_with_the_same_number_of_hits(project, monkeypatch):
    monkeypatch.setattr("agentorch.evals.retrieval.GRAPH_K", 1)
    index = await CodeIndex.build(project, HashEmbedder(), include=is_plain_code)
    # "add sales tax" finds tax(); its caller checkout() is only reachable through the graph
    question = Question("add sales tax amount", ["shop.checkout"], "connection")

    [result] = (await evaluate(index, HashEmbedder(), [question])).results

    assert result.graph_found is True
    assert result.graph_size == 2
    assert result.same_size_found == (result.embedding_rank <= 2)


async def test_a_renamed_answer_is_an_error_not_a_low_score(project):
    index = await CodeIndex.build(project, HashEmbedder())

    with pytest.raises(QuestionError, match="shop.gone"):
        await evaluate(index, HashEmbedder(), [Question("x", ["shop.gone"])])


# ---------- the real questions ----------


async def test_real_questions_match_the_real_code():
    """Fails when a function in questions.json is renamed: update the question file too."""
    root = Path(__file__).parent.parent
    index = await CodeIndex.build(root, HashEmbedder(), include=is_plain_code)
    questions = load_questions(QUESTIONS)

    await evaluate(index, HashEmbedder(), questions)

    assert len(questions) == len({q.question for q in questions}) >= 30
    assert {q.kind for q in questions} == {"meaning", "connection"}


# ---------- the command ----------


def test_command_prints_scores_and_saves_a_report(project, monkeypatch, capsys):
    monkeypatch.chdir(project)

    code = main(["eval-rag", "--root", ".", "--questions", "questions.json", "--hash"])

    assert code == 0
    assert "recall@5" in capsys.readouterr().out
    [saved] = (project / "data" / "evals").glob("rag-*.json")
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert data["embedder"] == "hash:512"
    assert data["summary"]["all"]["keyword"]["recall@5"] == 1.0


def test_command_explains_a_wrong_question_file(project, monkeypatch, capsys):
    monkeypatch.chdir(project)
    rows = [{"question": "x", "answers": ["shop.gone"]}]
    (project / "bad.json").write_text(json.dumps(rows), encoding="utf-8")

    assert main(["eval-rag", "--root", ".", "--questions", "bad.json", "--hash"]) == 2
    assert "shop.gone" in capsys.readouterr().err
