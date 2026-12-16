"""Embeddings: text -> a list of numbers (a vector) where similar MEANING = nearby vectors.

    "retry a failed request"  ─► [0.12, -0.40, 0.88, ...]  ┐ close together:
    "def call_with_backoff()" ─► [0.10, -0.37, 0.91, ...]  ┘ found by search
    "parse a date string"     ─► [-0.70, 0.22, 0.05, ...]    far away

Two embedders with the same interface:
  OllamaEmbedder  real meaning, free and local (default model: nomic-embed-text)
  HashEmbedder    no model at all: words -> hashed buckets. Only matches shared WORDS, not
                  meaning. Used by tests (fast, offline, same result every time).
"""

import hashlib
import math
import re
from typing import Literal, Protocol

import httpx

Kind = Literal["document", "query"]


class EmbedError(Exception):
    pass


class Embedder(Protocol):
    name: str  # saved in the index: vectors from different models can't be compared

    async def embed(self, texts: list[str], kind: Kind = "document") -> list[list[float]]: ...


def normalize(vector: list[float]) -> list[float]:
    """Scale to length 1, so cosine similarity is just a dot product."""
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class OllamaEmbedder:
    # Some embedding models are trained with a task prefix, and work worse without it.
    PREFIXES = {"nomic-embed-text": {"document": "search_document: ", "query": "search_query: "}}

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        batch_size: int = 32,
        timeout: float = 120,
        transport: httpx.AsyncBaseTransport | None = None,  # tests pass a fake transport
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = f"ollama:{model}"
        self.batch_size = batch_size
        self.timeout = timeout
        self.transport = transport

    async def embed(self, texts: list[str], kind: Kind = "document") -> list[list[float]]:
        prefix = self.PREFIXES.get(self.model.split(":")[0], {}).get(kind, "")
        vectors: list[list[float]] = []
        async with httpx.AsyncClient(
            base_url=self.base_url, timeout=self.timeout, transport=self.transport
        ) as client:
            for i in range(0, len(texts), self.batch_size):
                batch = [prefix + t for t in texts[i : i + self.batch_size]]
                try:
                    response = await client.post(
                        "/api/embed", json={"model": self.model, "input": batch, "truncate": True}
                    )
                except httpx.ConnectError:
                    raise EmbedError(
                        f"can't reach Ollama at {self.base_url}. Is it running? (ollama serve)"
                    ) from None
                if response.status_code != 200:
                    raise EmbedError(
                        f"Ollama said {response.status_code}: {response.text[:300]} "
                        f"(did you run: ollama pull {self.model}?)"
                    )
                vectors.extend(normalize(v) for v in response.json()["embeddings"])
        return vectors


def words(text: str) -> list[str]:
    """getUserName / get_user_name -> get, user, name;   HTTPServer -> http, server"""
    return [t.lower() for t in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", text)]


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash:{dim}"

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in words(text):
            # hashlib, NOT hash(): Python's hash() of a string changes every run
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        return normalize(vector)

    async def embed(self, texts: list[str], kind: Kind = "document") -> list[list[float]]:
        return [self._one(t) for t in texts]
