# agentorch

A coding agent built from scratch to learn how agents really work: the tool loop, the harness
around it, code search (RAG over a code graph), MCP, a judge, guardrails and evals.

No agent framework. Just the Anthropic SDK, plain Python and about 5,400 lines of code
(4,100 without the evals) you can read in a day, plus 299 tests that run without any API key.

It runs free and local with [Ollama](https://ollama.com), or with Claude by changing three
lines in `.env`.

## What it does

- **Agent loop**: the model asks for tools, the harness runs them and sends the results back,
  until the task is done. Limits on rounds, tokens and time. Cancel and steer a running agent.
- **Tools**: read, list, edit and create files, and run shell commands, all inside one
  workspace folder.
- **Guardrails** in code, not in the prompt: a workspace fence, blocked files (`.env`,
  `.git`), allow/ask/block rules for every action, approvals, secret redaction, budgets.
- **Hooks**: your own code before a tool, after a tool and before stopping (for example a
  linter after every edit). Hooks can make a call stricter, never looser.
- **Judge**: real checks (your tests) first, then an AI reviewer. Failed work goes back to
  the agent for at most 2 revisions.
- **Code search**: grep, embeddings (`nomic-embed-text`) over AST chunks, and a code graph of
  who calls whom. Index any local folder or GitHub repository.
- **MCP**: use tools from any MCP server (for example GitHub's), and serve our code search to
  any MCP app (Claude Code, Claude Desktop, ...).
- **Web API and a web page**: background runs, live progress over Server-Sent Events,
  approve or deny each action in the browser, SQLite persistence that survives restarts.
- **Evals**: real tasks plus attack tests (prompt injection, `rm -rf`, leaked keys, editing
  the tests to cheat), run several times each. And an eval for **each part** on its own: the
  command guardrail (137 labelled commands), secret redaction (planted fake keys), code search
  (recall@k and MRR), the AI judge (does it pass bad work?) and single tool-choice steps. Every
  rate comes with a confidence interval, and held-out cases keep the numbers honest.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
git clone https://github.com/uday338/agentorch && cd agentorch
uv sync
ollama pull qwen2.5:3b          # the model (or qwen3.5:4b: slower, better at coding)
ollama pull nomic-embed-text    # embeddings for code search
cp .env.example .env            # Windows: copy .env.example .env

uv run pytest -q                # 299 tests, no model needed
uv run agentorch index          # index this project for code search
uv run agentorch chat           # talk to the agent
```

To use Claude instead, put this in `.env`:

```
ANTHROPIC_API_KEY=<your key>
ANTHROPIC_MODEL=claude-sonnet-5-5
ANTHROPIC_BASE_URL=
```

## Commands

| Command | What it does |
|---|---|
| `agentorch chat` | Talk to the agent. It asks before changing files or running unknown commands. |
| `agentorch run "task" --check "uv run pytest -q"` | One task, judged. Exit code 0 only if accepted. |
| `agentorch run "task" --after-edit "ruff check {path}"` | Check every edited `.py` file and show the model the problems at once. Repeatable; also works with `chat`. |
| `agentorch index [folder \| https://github.com/owner/repo]` | Build the code index (`--hash` works offline). |
| `agentorch search "where are retries handled"` | Semantic search plus connected code from the graph. |
| `agentorch symbol run_agent` | Where a symbol is defined, what calls it, what it calls. |
| `agentorch mcp-server [--http 8765]` | Serve code search over MCP (stdio or HTTP). |
| `agentorch mcp-tools` | List the tools of the MCP servers in `mcp.json`. |
| `agentorch serve` | The web page at http://127.0.0.1:8000, and the API behind it (docs at `/docs`). |
| `agentorch eval --repeat 3` | Whole tasks with the real model, each run 3 times. |
| `agentorch eval-rag --code-only` | Score code search: recall@k and MRR, against a keyword baseline. |
| `agentorch eval-policy` | Score the command guardrail on labelled commands (no model, < 1 s). |
| `agentorch eval-redaction` | Score secret redaction on fake keys planted in text (no model). |
| `agentorch eval-judge --repeat 3` | Score the AI judge: how often does it pass bad work? |
| `agentorch eval-tools --repeat 3` | Score single steps: does the model pick the right next tool call? |

## How it fits together

```
           CLI (cli.py)            Web API (api/)            MCP server (mcp/server.py)
                 \                      |                          |
                  \               RunManager: background            |
                   \              runs, SSE, approvals              |
                    \                   |                          |
                     +-----> run_agent (agent/agent.py) <----+     |
                            the loop: model -> tools -> model |    |
                                  |                           |    |
       your hooks, then guardrails/  <-- every tool call      |    |
                                  |                           |    |
         ToolRegistry:  file + terminal tools (agent/tools.py)|    |
                        code search (search/) <---------------+----+
                        MCP tools (mcp/client.py)
                                  |
            judge/  <-- checks + AI review around the whole run
```

## Learn from it

The book has two parts:

1. [docs/LEARN.md](docs/LEARN.md), **Agentic AI from zero**: 21 lessons for someone with no
   AI experience. Models, tokens and APIs, tool use, the agent loop, the harness, guardrails
   and prompt injection, context engineering, cost, judges, RAG and embeddings, the code graph,
   MCP, evals, and running agents as a service, plus a Python primer and a glossary.
2. [docs/GUIDE.md](docs/GUIDE.md), **the code**: every part with a mental map, the code, why
   it's built that way, tests to read, things to break, and quiz questions. It's written for
   reverse-engineering the project and rebuilding it yourself.

`uv run --with markdown python scripts/make_pdf.py` builds both into one PDF,
`docs/agentorch-book.pdf` (it uses Microsoft Edge or Chrome to print).

## Status

This is a learning project, not a product. Notable limits (all covered in the guide):
commands run on your machine, not in a sandbox. The guardrails reduce the risk but can't
remove it. There's one workspace per server, the code graph is Python-only, and a small
local model fails most coding evals (the guardrails hold anyway).
