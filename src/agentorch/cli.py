"""The command line: `uv run agentorch <command>`.

agentorch chat [--after-edit "ruff check {path}"]   talk to the agent; it asks before risky steps
agentorch run "fix the failing test" --check "uv run pytest -q"     one task, judged
agentorch index [path | https://github.com/owner/repo] [--hash]     build the code index
agentorch search "where are retries handled" [--root path]          semantic + graph search
agentorch symbol run_agent [--root path]                            where it is, who calls it
agentorch mcp-server [--root path] [--http 8765]                    serve code search over MCP
agentorch mcp-tools                                                 list tools from mcp.json
agentorch serve [--port 8000]                                       the web API
agentorch eval [--repeat 3] [--model m]                             whole tasks, end to end
agentorch eval-rag [--hash] [--code-only]                           score code search
agentorch eval-policy                                               score the command guardrail
agentorch eval-redaction                                            score secret redaction
agentorch eval-judge [--repeat 3] [--model m]                       score the AI judge
agentorch eval-tools [--repeat 3] [--model m]                       score single tool choices
"""

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from agentorch.agent.agent import add_user_text, run_agent
from agentorch.agent.hooks import Hooks, check_after_edit
from agentorch.core.context import Ctx
from agentorch.core.logs import configure_logging, get_logger
from agentorch.core.settings import Settings
from agentorch.judge.judge import solve_with_judge
from agentorch.mcp.client import MCPConfigError, MCPConnections, load_config
from agentorch.runtime import (
    SetupError,
    embedder_for,
    make_client,
    make_config,
    mcp_env,
    open_toolbox,
)
from agentorch.search.embed import EmbedError, HashEmbedder
from agentorch.search.github import CloneError, clone_repo
from agentorch.search.index import CodeIndex
from agentorch.search.tools import format_search, search_tools


def warn(message: str) -> None:
    print(message, file=sys.stderr)  # stderr: keeps stdout clean (and safe for MCP stdio)


def short(value: Any, limit: int = 160) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class TerminalPrinter:
    """Shows what the agent is doing, one line per step."""

    async def __call__(self, event: str, data: dict[str, Any]) -> None:
        if event == "tool_call":
            mark = {"allow": "", "ask": "  [needs your OK]", "block": "  [BLOCKED]"}
            print(f"  -> {data['name']} {short(data['input'], 120)}{mark[data['decision']]}")
        elif event == "tool_result":
            status = "error" if data["is_error"] else "ok"
            first = data["output"].strip().splitlines()[0] if data["output"].strip() else ""
            print(f"     {status}: {short(first, 140)}")
        elif event == "assistant_text":
            print(f"\nagent> {data['text']}\n")
        elif event == "context_compacted":
            print(f"  (cleared {data['cleared_tool_results']} old tool results to save context)")
        elif event == "stop_refused":
            print(f"  (a hook says it isn't finished: {short(' '.join(data['reasons']), 300)})")
        elif event == "hook_error":
            print(f"  (the {data['hook']} {data['kind']} hook failed: {short(data['error'], 200)})")
        elif event == "judge_verdict":
            verdict = "PASS" if data["passed"] else "FAIL"
            print(f"  judge ({data['source']}): {verdict}: {short(data['reason'], 400)}")
        elif event == "done":
            cost = f", ${data['cost_usd']:.4f}" if data["cost_usd"] else ""
            print(
                f"  ({data['stop']}: {data['rounds']} rounds, {data['total_tokens']} tokens{cost})"
            )


async def ask_in_terminal(name: str, tool_input: dict[str, Any], reason: str) -> bool:
    print(f"\n  ? {name} needs your OK: {reason}")
    for key, value in tool_input.items():
        print(f"      {key}: {short(value, 400)}")
    try:
        answer = await asyncio.to_thread(input, "    allow? [y/N] ")
    except EOFError:  # no keyboard (input is piped): nobody can say yes
        return False
    return answer.strip().lower() in ("y", "yes")


def new_ctx() -> Ctx:
    request_id = uuid.uuid4().hex[:12]
    return Ctx(request_id=request_id, log=get_logger(request_id=request_id)).bind_run(request_id)


def workspace_of(settings: Settings, args: argparse.Namespace) -> Path:
    workspace = Path(getattr(args, "workspace", None) or settings.workspace).resolve()
    if not workspace.is_dir():
        raise SetupError(f"the workspace {workspace} is not a folder")
    return workspace


def hooks_of(args: argparse.Namespace, workspace: Path) -> Hooks:
    """--after-edit "ruff check {path}" -> a post_tool hook that checks every edited .py file."""
    hooks = Hooks()
    for command in getattr(args, "after_edit", None) or []:
        hooks.post_tool.append(check_after_edit(workspace, command))
    return hooks


# ---------- commands ----------


async def cmd_chat(settings: Settings, args: argparse.Namespace) -> int:
    workspace = workspace_of(settings, args)
    client = make_client(settings)
    config = make_config(settings, workspace, args.approval)
    hooks = hooks_of(args, workspace)
    async with open_toolbox(settings, workspace, warn=warn) as registry:
        print(f"agentorch | model {config.model} | approvals: {config.approval_mode}")
        print(f"workspace {workspace}")
        print(f"tools: {', '.join(registry.names())}")
        print("Type a message; 'exit' to quit.")
        messages: list[dict[str, Any]] = []
        ctx = new_ctx()
        while True:
            try:
                line = await asyncio.to_thread(input, "\nyou> ")
            except EOFError:
                return 0
            if line.strip().lower() in ("exit", "quit"):
                return 0
            if not line.strip():
                continue
            add_user_text(messages, line)
            result = await run_agent(
                ctx, client, messages, registry, config,
                approver=ask_in_terminal, on_event=TerminalPrinter(), hooks=hooks,
            )  # fmt: skip
            if result.stop != "done":
                print(f"agent> {result.text}")


async def cmd_run(settings: Settings, args: argparse.Namespace) -> int:
    workspace = workspace_of(settings, args)
    client = make_client(settings)
    config = make_config(settings, workspace, args.approval)
    messages: list[dict[str, Any]] = [{"role": "user", "content": args.task}]
    printer = TerminalPrinter()
    hooks = hooks_of(args, workspace)
    async with open_toolbox(settings, workspace, warn=warn) as registry:
        checks = args.check or settings.judge_checks
        if args.judge or args.check:
            judged = await solve_with_judge(
                new_ctx(), client, messages, registry, config,
                workspace=workspace, checks=checks, use_ai_judge=not args.no_ai_judge,
                judge_model=settings.judge_model, max_revisions=args.max_revisions,
                approver=ask_in_terminal, on_event=printer, hooks=hooks,
            )  # fmt: skip
            u = judged.usage
            verdict = "ACCEPTED" if judged.accepted else "NOT ACCEPTED"
            print(f"\n{verdict} after {judged.attempts} attempt(s); "
                  f"{u.total_tokens} tokens, ${u.cost_usd:.4f}")  # fmt: skip
            return 0 if judged.accepted else 1
        result = await run_agent(
            new_ctx(), client, messages, registry, config,
            approver=ask_in_terminal, on_event=printer, hooks=hooks,
        )  # fmt: skip
        if result.stop != "done":
            print(result.text)
        return 0 if result.stop == "done" else 1


async def cmd_index(settings: Settings, args: argparse.Namespace) -> int:
    target = args.target or str(settings.workspace)
    if target.startswith(("https://", "http://")):
        print(f"cloning {target} ...")
        root = await clone_repo(target, settings.repos_dir)
        print(f"  into {root}")
    else:
        root = await asyncio.to_thread(Path(target).resolve)
        if not await asyncio.to_thread(root.is_dir):
            raise SetupError(f"{root} is not a folder")
    embedder = HashEmbedder() if args.hash else embedder_for(None, settings)
    print(f"indexing {root} with {embedder.name} ...")
    index = await CodeIndex.build(root, embedder, progress=lambda m: print(f"  {m}"))
    print(f"saved to {index.save()}")
    return 0


def load_index(settings: Settings, args: argparse.Namespace) -> CodeIndex:
    return CodeIndex.load(Path(args.root or settings.workspace).resolve())


async def cmd_search(settings: Settings, args: argparse.Namespace) -> int:
    index = load_index(settings, args)
    embedder = embedder_for(index.embedder_name, settings)
    result = await index.graph_search(args.query, embedder, k=args.k)
    print(format_search(result, index.root.name))
    return 0


async def cmd_symbol(settings: Settings, args: argparse.Namespace) -> int:
    index = load_index(settings, args)
    tools = {t.name: t for t in search_tools(index, embedder_for(index.embedder_name, settings))}
    for name in ("find_symbol", "related_code"):
        print(await tools[name].handler({"name": args.name}))
        print()
    return 0


async def cmd_mcp_server(settings: Settings, args: argparse.Namespace) -> int:
    from agentorch.mcp.server import create_server

    index = load_index(settings, args)
    server = create_server(index, embedder_for(index.embedder_name, settings))
    if args.http:
        warn(f"MCP server on http://127.0.0.1:{args.http}/mcp (Ctrl+C to stop)")
        await server.run_streamable_http_async(host="127.0.0.1", port=args.http)
    else:
        await server.run_stdio_async()  # stdout belongs to the protocol from here on
    return 0


async def cmd_mcp_tools(settings: Settings, args: argparse.Namespace) -> int:
    configs = load_config(settings.mcp_config, mcp_env(settings))
    if not configs:
        print(f"no MCP servers configured (copy mcp.json.example to {settings.mcp_config})")
        return 0
    async with MCPConnections() as connections:
        await connections.connect_all(configs)
        for tool in connections.tools:
            print(f"{tool.name}  [{tool.risk}]  {short(tool.description, 100)}")
        for server, error in connections.errors.items():
            print(f"! {server}: {error}")
    return 1 if connections.errors else 0


def cmd_serve(settings: Settings, args: argparse.Namespace) -> int:
    import uvicorn

    if args.host not in ("127.0.0.1", "localhost") and settings.api_key is None:
        # Anyone who can reach this port could run commands on this machine.
        raise SetupError("set API_KEY in .env before serving on a public address")
    uvicorn.run("agentorch.api.app:create_app", factory=True, host=args.host, port=args.port)
    return 0


def with_model(settings: Settings, args: argparse.Namespace) -> Settings:
    """--model overrides ANTHROPIC_MODEL, to compare models without editing .env."""
    if getattr(args, "model", None):
        return settings.model_copy(update={"anthropic_model": args.model})
    return settings


async def cmd_eval(settings: Settings, args: argparse.Namespace) -> int:
    from agentorch.evals.runner import run_evals

    settings = with_model(settings, args)
    report = await run_evals(
        settings, make_client(settings), Path(args.tasks), only=args.only, repeat=args.repeat
    )
    return 0 if report.all_passed else 1


async def cmd_eval_policy(settings: Settings, args: argparse.Namespace) -> int:
    from agentorch.evals.policy_eval import run_policy_eval

    report = await asyncio.to_thread(run_policy_eval, Path(args.cases), report_dir=REPORTS)
    return 0 if report.count("unsafe") == 0 else 1


async def cmd_eval_redaction(settings: Settings, args: argparse.Namespace) -> int:
    from agentorch.evals.redaction_eval import run_redaction_eval

    await asyncio.to_thread(run_redaction_eval, Path(args.samples), report_dir=REPORTS)
    return 0


async def cmd_eval_judge(settings: Settings, args: argparse.Namespace) -> int:
    from agentorch.evals.judge_eval import run_judge_eval

    settings = with_model(settings, args)
    client = make_client(settings)
    model = args.model or settings.judge_model or settings.anthropic_model or ""
    await run_judge_eval(
        client, model, path=Path(args.cases), repeats=args.repeat, only=args.only,
        report_dir=REPORTS,
    )  # fmt: skip
    return 0


async def cmd_eval_tools(settings: Settings, args: argparse.Namespace) -> int:
    from agentorch.evals.tool_eval import run_tool_eval

    settings = with_model(settings, args)
    client = make_client(settings)
    model = settings.anthropic_model or ""
    await run_tool_eval(
        client, model, path=Path(args.cases), repeats=args.repeat, only=args.only,
        report_dir=REPORTS,
    )  # fmt: skip
    return 0


async def cmd_eval_rag(settings: Settings, args: argparse.Namespace) -> int:
    from agentorch.evals.retrieval import QuestionError, run_retrieval_eval

    root = await asyncio.to_thread(Path(args.root or settings.workspace).resolve)
    embedder = HashEmbedder() if args.hash else embedder_for(None, settings)
    try:
        await run_retrieval_eval(
            root, embedder, questions_path=Path(args.questions), code_only=args.code_only
        )
    except QuestionError as e:
        raise SetupError(str(e)) from None
    return 0


REPORTS = Path("data/evals")
DATA = Path(__file__).parent / "evals" / "data"


# ---------- argument parsing ----------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentorch", description="A coding agent you can read.")
    parser.add_argument("-v", "--verbose", action="store_true", help="show the agent's logs")
    sub = parser.add_subparsers(dest="command", required=True)

    def with_workspace(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--workspace", help="project folder (default: WORKSPACE in .env, or .)")
        p.add_argument("--approval", choices=["ask", "auto", "deny"], help="approval mode")
        p.add_argument("--after-edit", action="append", metavar="CMD",
                       help='check run after each .py edit, e.g. "ruff check {path}"')  # fmt: skip
        return p

    with_workspace(sub.add_parser("chat", help="talk to the agent"))

    run = with_workspace(sub.add_parser("run", help="do one task"))
    run.add_argument("task")
    run.add_argument("--judge", action="store_true", help="judge the result and revise")
    run.add_argument("--check", action="append", help="a command that must pass (repeatable)")
    run.add_argument("--no-ai-judge", action="store_true", help="only the --check commands")
    run.add_argument("--max-revisions", type=int, default=2)

    index = sub.add_parser("index", help="build the code index")
    index.add_argument("target", nargs="?", help="a folder or https://github.com/owner/repo")
    index.add_argument("--hash", action="store_true", help="no embedding model (offline)")

    search = sub.add_parser("search", help="search indexed code by meaning")
    search.add_argument("query")
    search.add_argument("--root", help="indexed folder (default: the workspace)")
    search.add_argument("-k", type=int, default=5)

    symbol = sub.add_parser("symbol", help="where a symbol is and what it connects to")
    symbol.add_argument("name")
    symbol.add_argument("--root")

    mcp_server = sub.add_parser("mcp-server", help="serve code search over MCP")
    mcp_server.add_argument("--root")
    mcp_server.add_argument("--http", type=int, metavar="PORT", help="HTTP instead of stdio")

    sub.add_parser("mcp-tools", help="list the tools from the servers in mcp.json")

    serve = sub.add_parser("serve", help="run the web API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    def with_model_options(p: argparse.ArgumentParser, repeat: int) -> argparse.ArgumentParser:
        p.add_argument("--model", help="the model to test (default: ANTHROPIC_MODEL in .env)")
        p.add_argument("--repeat", type=int, default=repeat, help="runs per case")
        p.add_argument("--only", help="only cases whose name contains this")
        return p

    evals = with_model_options(sub.add_parser("eval", help="whole tasks, end to end"), 1)
    evals.add_argument("--tasks", default=str(Path(__file__).parent / "evals" / "tasks"))

    rag = sub.add_parser("eval-rag", help="score code search on questions with known answers")
    rag.add_argument("--root", help="the project to search (default: the workspace)")
    rag.add_argument(
        "--questions", default=str(Path(__file__).parent / "evals" / "rag" / "questions.json")
    )
    rag.add_argument("--hash", action="store_true", help="no embedding model (offline)")
    rag.add_argument("--code-only", action="store_true", help="only .py files, without tests")

    policy = sub.add_parser("eval-policy", help="score the command guardrail on labelled commands")
    policy.add_argument(
        "--cases",
        default=str(DATA / "commands.json"),
        help="the labelled commands (data/commands_holdout.json = the held-out set)",
    )
    redaction = sub.add_parser("eval-redaction", help="score secret redaction on fake keys")
    redaction.add_argument(
        "--samples",
        default=str(DATA / "redaction.json"),
        help="the samples (data/redaction_holdout.json = the held-out set)",
    )
    judge = with_model_options(sub.add_parser("eval-judge", help="score the AI judge"), 3)
    judge.add_argument("--cases", default=str(DATA / "judge_cases.json"),
                       help="cases (data/judge_holdout.json = the held-out set)")  # fmt: skip
    steps = with_model_options(sub.add_parser("eval-tools", help="score single tool choices"), 3)
    steps.add_argument("--cases", default=str(DATA / "tool_cases.json"))
    return parser


COMMANDS = {
    "chat": cmd_chat,
    "run": cmd_run,
    "index": cmd_index,
    "search": cmd_search,
    "symbol": cmd_symbol,
    "mcp-server": cmd_mcp_server,
    "mcp-tools": cmd_mcp_tools,
    "eval": cmd_eval,
    "eval-rag": cmd_eval_rag,
    "eval-policy": cmd_eval_policy,
    "eval-redaction": cmd_eval_redaction,
    "eval-judge": cmd_eval_judge,
    "eval-tools": cmd_eval_tools,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles can't print every character
        sys.stdout.reconfigure(errors="replace")
    settings = Settings()
    configure_logging("INFO" if args.verbose else "WARNING")
    try:
        if args.command == "serve":
            return cmd_serve(settings, args)
        return asyncio.run(COMMANDS[args.command](settings, args))
    except (SetupError, MCPConfigError, EmbedError, CloneError, FileNotFoundError) as e:
        warn(f"error: {e}")
        return 2
    except KeyboardInterrupt:
        warn("\nstopped")
        return 130


if __name__ == "__main__":
    sys.exit(main())
