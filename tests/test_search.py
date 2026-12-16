import json
import math
import textwrap

import httpx
import pytest

from agentorch.agent.registry import ToolError, ToolRegistry
from agentorch.search import chunks as chunks_module
from agentorch.search.chunks import chunk_python, chunk_text
from agentorch.search.embed import EmbedError, HashEmbedder, OllamaEmbedder, words
from agentorch.search.files import iter_source_files, module_name
from agentorch.search.github import CloneError, parse_github_url, repo_folder
from agentorch.search.graph import CodeGraph, build_graph
from agentorch.search.grep import grep
from agentorch.search.index import CodeIndex
from agentorch.search.tools import search_tools

CART = '''\
"""A shopping cart."""
from shop.prices import price_of
from . import prices


class Cart:
    def __init__(self):
        self.items = []

    def add(self, name):
        self.items.append(name)

    def total(self):
        subtotal = sum(price_of(item) for item in self.items)
        return self.discounted(subtotal)

    def discounted(self, amount):
        return prices.apply_discount(amount, 10)
'''

PRICES = '''\
PRICES = {"apple": 3, "pear": 4}


def price_of(name):
    """Look up the price of one item."""
    return PRICES[name]


def apply_discount(amount, percent):
    """Take a percent discount off an amount of money."""
    return amount * (100 - percent) / 100


def retry_request(send, attempts=3):
    """Retry a failed network request a few times before giving up."""
    for _ in range(attempts):
        try:
            return send()
        except ConnectionError:
            pass
'''


@pytest.fixture
def project(tmp_path):
    shop = tmp_path / "src" / "shop"
    shop.mkdir(parents=True)
    (shop / "__init__.py").write_text("")
    (shop / "cart.py").write_text(CART)
    (shop / "prices.py").write_text(PRICES)
    (tmp_path / "README.md").write_text("# Shop\nA tiny shop for tests.\n")
    (tmp_path / ".env").write_text("API_KEY=sk-secret-value-1234567890")
    (tmp_path / ".env.example").write_text("API_KEY=")
    (tmp_path / "node_modules" / "lib").mkdir(parents=True)
    (tmp_path / "node_modules" / "lib" / "x.js").write_text("var x = 1")
    (tmp_path / "logo.txt").write_bytes(b"\x89PNG\0\0binary")
    return tmp_path


def sources_of(root):
    return {p.relative_to(root).as_posix(): p.read_text() for p in iter_source_files(root)}


# ---------- files ----------


def test_only_real_source_files_are_indexed(project):
    names = [p.relative_to(project).as_posix() for p in iter_source_files(project)]

    # no .env, nothing from node_modules, no binary file
    assert names == ["README.md", "src/shop/__init__.py", "src/shop/cart.py", "src/shop/prices.py"]


@pytest.mark.parametrize(
    "path, module",
    [
        ("src/agentorch/agent/agent.py", "agentorch.agent.agent"),
        ("pkg/__init__.py", "pkg"),
        ("setup.py", "setup"),
    ],
)
def test_module_name(path, module):
    assert module_name(path) == module


# ---------- chunking ----------


def test_python_is_chunked_by_function_and_class():
    chunks = chunk_python("src/shop/prices.py", PRICES)

    assert [(c.kind, c.name) for c in chunks] == [
        ("module", "shop.prices"),
        ("function", "shop.prices.price_of"),
        ("function", "shop.prices.apply_discount"),
        ("function", "shop.prices.retry_request"),
    ]
    apply = chunks[2]
    assert apply.text.startswith("def apply_discount(amount, percent):")
    assert (apply.start_line, apply.end_line) == (9, 11)


def test_big_class_is_split_into_methods(monkeypatch):
    monkeypatch.setattr(chunks_module, "MAX_CHUNK_LINES", 5)

    chunks = chunk_python("src/shop/cart.py", CART)

    names = [c.name for c in chunks if c.kind == "method"]
    assert names == [
        "shop.cart.Cart.__init__", "shop.cart.Cart.add", "shop.cart.Cart.total",
        "shop.cart.Cart.discounted",
    ]  # fmt: skip


def test_broken_python_falls_back_to_text():
    chunks = chunk_python("bad.py", "def broken(:\n    pass\n")

    assert [c.kind for c in chunks] == ["text"]


def test_text_windows_overlap():
    source = "\n".join(f"line {i}" for i in range(1, 131))

    chunks = chunk_text("notes.txt", source)

    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 60), (51, 110), (101, 130)]


# ---------- the graph ----------


def test_graph_resolves_imports_self_calls_and_module_aliases(project):
    graph = build_graph(sources_of(project))

    total = "shop.cart.Cart.total"
    assert {s.id for s in graph.callees(total)} == {
        "shop.prices.price_of",  # from shop.prices import price_of
        "shop.cart.Cart.discounted",  # self.discounted(...)
    }
    # from . import prices  ->  prices.apply_discount(...)
    assert [s.id for s in graph.callees("shop.cart.Cart.discounted")] == [
        "shop.prices.apply_discount"
    ]
    assert [s.id for s in graph.callers("shop.prices.price_of")] == [total]
    assert [s.id for s in graph.imports("shop.cart")] == ["shop.prices"]
    assert "shop.cart.Cart.add" in {s.id for s in graph.members("shop.cart.Cart")}
    # calls on unknown objects (self.items.append) are not guessed
    assert graph.callees("shop.cart.Cart.add") == []


def test_find_symbol_by_short_or_long_name(project):
    graph = build_graph(sources_of(project))

    assert [s.id for s in graph.find("total")] == ["shop.cart.Cart.total"]
    assert [s.id for s in graph.find("Cart.total")] == ["shop.cart.Cart.total"]
    assert [s.id for s in graph.find("shop.prices")] == ["shop.prices"]
    assert graph.find("nothing_like_this") == []


def test_graph_survives_saving(project):
    graph = build_graph(sources_of(project))

    again = CodeGraph.from_dict(json.loads(json.dumps(graph.to_dict())))

    assert again.symbols == graph.symbols
    assert again.edges == graph.edges


# ---------- embeddings ----------


def test_words_split_code_names():
    assert words("getUserName get_user HTTPServer v2") == [
        "get", "user", "name", "get", "user", "http", "server", "v", "2",
    ]  # fmt: skip


async def test_hash_embedder_is_stable_and_normalized():
    embedder = HashEmbedder(dim=64)

    [a] = await embedder.embed(["apply discount"])
    [b] = await embedder.embed(["apply discount"])

    assert a == b
    assert math.isclose(sum(x * x for x in a), 1.0)


async def test_ollama_embedder_sends_batches_with_prefixes():
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0]] * len(body["input"])})

    embedder = OllamaEmbedder(batch_size=2, transport=httpx.MockTransport(handler))

    vectors = await embedder.embed(["a", "b", "c"], kind="query")

    assert [len(r["input"]) for r in requests] == [2, 1]
    assert requests[0]["model"] == "nomic-embed-text"
    assert requests[0]["input"][0] == "search_query: a"
    assert vectors == [[0.6, 0.8]] * 3  # normalized to length 1


async def test_ollama_embedder_explains_a_missing_model():
    transport = httpx.MockTransport(lambda r: httpx.Response(404, text="model not found"))
    embedder = OllamaEmbedder(model="nope", transport=transport)

    with pytest.raises(EmbedError, match="ollama pull nope"):
        await embedder.embed(["x"])


# ---------- the index ----------


async def test_index_build_save_load_and_search(project):
    embedder = HashEmbedder()
    index = await CodeIndex.build(project, embedder)
    index.save()

    loaded = CodeIndex.load(project)
    hits = await loaded.search("retry a failed network request", embedder, k=3)

    assert hits[0].chunk.name == "shop.prices.retry_request"
    assert len(loaded.chunks) == len(index.chunks)
    assert loaded.vectors[0] == pytest.approx(index.vectors[0], abs=1e-6)


async def test_graph_search_adds_connected_code(project):
    embedder = HashEmbedder()
    index = await CodeIndex.build(project, embedder)

    result = await index.graph_search("apply a percent discount to an amount", embedder, k=1)

    assert result.hits[0].chunk.name == "shop.prices.apply_discount"
    assert ("called by", "shop.cart.Cart.discounted") in {
        (rel, other.id) for rel, _, other in result.related
    }


async def test_index_refuses_a_different_embedder(project):
    index = await CodeIndex.build(project, HashEmbedder(dim=512))

    with pytest.raises(ValueError, match="rebuild the index"):
        await index.search("x", HashEmbedder(dim=64))


def test_loading_a_missing_index_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="agentorch index"):
        CodeIndex.load(tmp_path)


# ---------- the tools ----------


@pytest.fixture
async def registry(project):
    embedder = HashEmbedder()
    index = await CodeIndex.build(project, embedder)
    return ToolRegistry(search_tools(index, embedder))


async def test_search_code_tool(registry):
    output, is_error = await registry.run("search_code", {"query": "retry failed request"})

    assert is_error is False
    assert "src/shop/prices.py" in output and "def retry_request" in output


async def test_grep_code_tool(registry):
    output, _ = await registry.run("grep_code", {"pattern": r"def \w+_of", "path_glob": "*.py"})

    assert output == "src/shop/prices.py:4: def price_of(name):"


async def test_grep_never_shows_the_env_file(registry):
    output, _ = await registry.run("grep_code", {"pattern": "API_KEY"})

    assert output.startswith("No lines match")


async def test_find_symbol_tool(registry):
    output, _ = await registry.run("find_symbol", {"name": "apply_discount"})

    assert output.startswith("function shop.prices.apply_discount  (src/shop/prices.py:9-11)")
    assert "return amount * (100 - percent) / 100" in output


async def test_related_code_tool(registry):
    output, _ = await registry.run("related_code", {"name": "price_of"})

    assert "Called by:\n- shop.cart.Cart.total" in output


async def test_unknown_symbol_is_a_tool_error(registry):
    output, is_error = await registry.run("find_symbol", {"name": "nope"})

    assert is_error is True
    assert "search_code" in output


def test_bad_regex_is_a_tool_error(tmp_path):
    with pytest.raises(ToolError, match="bad regular expression"):
        grep(tmp_path, "(unclosed")


# ---------- GitHub URLs ----------


def test_parse_github_url(tmp_path):
    assert parse_github_url("https://github.com/psf/requests") == ("psf", "requests")
    assert parse_github_url("https://github.com/psf/requests.git") == ("psf", "requests")
    assert repo_folder(tmp_path, "https://github.com/a-b/c.d/") == tmp_path / "a-b__c.d"


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/a/b",  # not https
        "https://github.com.evil.example/a/b",
        "https://gitlab.com/a/b",
        "https://github.com/a/b;rm -rf ~",  # command injection attempt
        "https://github.com/a/b/../../etc",
        "https://github.com/a/--upload-pack=evil",
        "https://github.com/a/..",
        "https://github.com/a",
        "file:///etc/passwd",
    ],
)
def test_bad_github_urls_are_refused(url):
    with pytest.raises(CloneError):
        parse_github_url(url)


def test_cart_source_is_valid_python():
    compile(textwrap.dedent(CART), "cart.py", "exec")
