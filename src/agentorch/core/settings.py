from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",  # also read the .env file
        extra="ignore",  # unknown keys in .env don't crash the app
        env_ignore_empty=True,  # KEY= (empty) counts as "not set" -> default is used
    )

    # Literal: anything other than dev/prod -> app refuses to start (fail fast)
    env: Literal["dev", "prod"] = "dev"
    log_level: str = "INFO"

    # --- The model. Ollama (free, local) or Claude: only these values change. ---
    # None = "not configured"; the app still boots without these
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str | None = None
    anthropic_base_url: str | None = None  # e.g. http://localhost:11434 for Ollama
    judge_model: str | None = None  # model for the judge; defaults to anthropic_model
    openai_api_key: SecretStr | None = None
    openai_model: str | None = None

    # --- The agent loop and its budgets ---
    workspace: Path = Path(".")  # the only folder the agent may read, edit and run commands in
    max_loop: int = 20  # most model calls in one run
    max_tokens: int = 4096  # longest single reply
    token_budget: int = 300_000  # most tokens (in + out) in one run
    context_chars: int = 200_000  # above this, old tool output is cleared (~50k tokens)
    # ask: you approve risky actions; auto: allow them (sandboxes only); deny: refuse them
    approval_mode: Literal["ask", "auto", "deny"] = "ask"
    command_time_limit: float = 120  # seconds before run_command is stopped

    # --- The judge ---
    # Commands that must pass before work is accepted, as JSON: ["uv run pytest -q"].
    # They come from YOU (here), never from an API request: they run without guardrails.
    judge_checks: list[str] = []
    max_revisions: int = 2

    # --- Code search (RAG) ---
    embed_base_url: str = "http://localhost:11434"  # Ollama
    embed_model: str = "nomic-embed-text"
    repos_dir: Path = Path("data/repos")  # where GitHub repos are cloned for indexing

    # --- MCP ---
    mcp_config: Path = Path("mcp.json")  # which MCP servers to connect to (optional)
    github_token: SecretStr | None = None  # used as ${GITHUB_TOKEN} in mcp.json

    # --- The web API ---
    db_path: Path = Path("data/agentorch.db")
    api_key: SecretStr | None = None  # if set, every request needs header X-API-Key
    # Host names the server answers to. Anything else is refused: this stops "DNS rebinding",
    # where a web page tricks your browser into sending requests to 127.0.0.1. Add your
    # server's name here only if you serve it on a network (with API_KEY set).
    allowed_hosts: list[str] = ["127.0.0.1", "localhost"]
