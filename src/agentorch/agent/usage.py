"""Token usage and cost, added up over every model call in a run.

Anthropic's response.usage has four counters:
    input_tokens                 fresh input (full price)
    cache_read_input_tokens      input served from the prompt cache (~10% of the price)
    cache_creation_input_tokens  input written to the cache (~125% of the price)
    output_tokens                what the model wrote
Ollama fills in the same fields, and costs nothing.
"""

from dataclasses import asdict, dataclass
from typing import Any

# USD per million tokens: (input, output). Claude API list prices, December 2026.
# A model not in this table (e.g. a local Ollama model) costs 0.
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
CACHE_READ_FACTOR = 0.1
CACHE_WRITE_FACTOR = 1.25


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        fresh_and_cached = self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
        return fresh_and_cached + self.output_tokens

    def add(self, model: str, usage: Any) -> None:
        """Add one response's usage (missing fields count as 0)."""

        def count(name: str) -> int:
            return int(getattr(usage, name, 0) or 0)

        fresh, out = count("input_tokens"), count("output_tokens")
        read, write = count("cache_read_input_tokens"), count("cache_creation_input_tokens")
        self.calls += 1
        self.input_tokens += fresh
        self.output_tokens += out
        self.cache_read_tokens += read
        self.cache_write_tokens += write
        price_in, price_out = PRICES_PER_MILLION.get(model, (0.0, 0.0))
        self.cost_usd += (
            fresh * price_in
            + read * price_in * CACHE_READ_FACTOR
            + write * price_in * CACHE_WRITE_FACTOR
            + out * price_out
        ) / 1_000_000

    def merge(self, other: "Usage") -> None:
        for name, value in asdict(other).items():
            setattr(self, name, getattr(self, name) + value)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "total_tokens": self.total_tokens}
