"""The web API: start runs, watch them live, steer them.

    GET  /healthz                      is the server up?
    POST /runs                         start a run            {"task": "...", "judge": false}
    GET  /runs                         recent runs
    GET  /runs/{id}                    one run (?messages=true for the whole conversation)
    GET  /runs/{id}/events             live stream of its steps (Server-Sent Events)
    POST /runs/{id}/messages           tell it something      {"text": "..."}
    POST /runs/{id}/approve            answer an approval     {"approved": true}
    POST /runs/{id}/cancel             stop it
    GET  /                             the web page (static/), which uses the routes above

Every route but /healthz and the page needs the X-API-Key header when API_KEY is set in .env.
Run it: uv run agentorch serve   (binds to 127.0.0.1: only this computer can reach it)
"""

import asyncio
import json
import secrets
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agentorch.api.models import Approve, CreateRun, RunOut, SendMessage
from agentorch.api.runs import NothingToApprove, RunManager, RunNotFound
from agentorch.api.store import RunStore
from agentorch.core.context import Ctx
from agentorch.core.logs import configure_logging, get_logger
from agentorch.core.settings import Settings
from agentorch.runtime import make_client, make_config, open_toolbox

KEEPALIVE_SECONDS = 15  # proxies close connections that stay silent too long
STATIC = Path(__file__).parent / "static"

# Content-Security-Policy: the browser may only run scripts and styles from this server, and
# the page may not be put in a frame on another site. If some text ever did get rendered as
# HTML, an injected <script> still wouldn't run. (Defense in depth: app.js never renders
# untrusted text as HTML in the first place.)
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)


def create_app(settings: Settings | None = None, *, model_client: Any = None) -> FastAPI:
    """model_client: tests pass a fake model here; normally it comes from .env."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level, json=settings.env == "prod")
        log = get_logger(service="api")
        workspace = settings.workspace.resolve()
        client = model_client or make_client(settings)
        store = RunStore(settings.db_path)
        await store.open()
        interrupted = await store.mark_interrupted()
        if interrupted:
            log.warning("runs_interrupted_by_restart", count=interrupted)
        async with open_toolbox(settings, workspace, warn=log.warning) as registry:
            app.state.store = store
            app.state.manager = RunManager(
                Ctx(request_id="api", log=log), store, client, registry,
                make_config(settings, workspace), workspace=workspace,
                judge_checks=settings.judge_checks, judge_model=settings.judge_model,
                max_revisions=settings.max_revisions,
            )  # fmt: skip
            log.info("api_ready", workspace=str(workspace), tools=len(registry.names()))
            yield
            await app.state.manager.shutdown()
        await store.close()

    async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key is None:
            return
        expected = settings.api_key.get_secret_value()
        # compare_digest takes the same time whether the first or the last character is
        # wrong, so the key can't be guessed one character at a time by timing
        if x_api_key is None or not secrets.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")

    app = FastAPI(title="agentorch", lifespan=lifespan)
    router = APIRouter(dependencies=[Depends(require_api_key)])

    def manager(request: Request) -> RunManager:
        return request.app.state.manager

    async def run_out(request: Request, run_id: str, with_messages: bool = False) -> RunOut:
        run = await request.app.state.store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="no such run")
        if not with_messages:
            run.pop("messages")
        return RunOut(**run, pending_approval=manager(request).pending_approval(run_id))

    @app.get("/healthz")
    async def healthz() -> dict[str, bool]:
        return {"ok": True}

    @router.post("/runs", status_code=201)
    async def create_run(body: CreateRun, request: Request) -> RunOut:
        run_id = await manager(request).start(
            body.task, approval_mode=body.approval_mode, judge=body.judge
        )  # fmt: skip
        return await run_out(request, run_id)

    @router.get("/runs")
    async def list_runs(request: Request, limit: int = 50) -> list[RunOut]:
        runs = await request.app.state.store.list_runs(min(max(limit, 1), 200))
        m = manager(request)
        return [
            RunOut(**{k: v for k, v in r.items() if k != "messages"},
                   pending_approval=m.pending_approval(r["id"]))
            for r in runs
        ]  # fmt: skip

    @router.get("/runs/{run_id}")
    async def get_run(run_id: str, request: Request, messages: bool = False) -> RunOut:
        return await run_out(request, run_id, with_messages=messages)

    @router.get("/runs/{run_id}/events")
    async def stream_events(
        run_id: str,
        request: Request,
        after: int = 0,
        last_event_id: str | None = Header(default=None),
    ) -> StreamingResponse:
        await run_out(request, run_id)  # 404 if there is no such run
        store, m = request.app.state.store, manager(request)
        start = int(last_event_id) if last_event_id and last_event_id.isdigit() else after

        async def sse() -> AsyncIterator[str]:
            seq = start
            while True:
                signal = m.change_signal(run_id)  # BEFORE reading: no missed wake-up
                for event in await store.events_after(run_id, seq):
                    seq = event["seq"]
                    data = json.dumps(event["data"])
                    yield f"id: {seq}\nevent: {event['type']}\ndata: {data}\n\n"
                if signal is None:  # the run is not active: everything has been sent
                    yield "event: end\ndata: {}\n\n"
                    return
                if await request.is_disconnected():
                    return
                try:
                    await asyncio.wait_for(signal.wait(), KEEPALIVE_SECONDS)
                except TimeoutError:
                    yield ": keep-alive\n\n"  # a comment line: browsers ignore it

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(sse(), media_type="text/event-stream", headers=headers)

    @router.post("/runs/{run_id}/messages", status_code=202)
    async def send_message(run_id: str, body: SendMessage, request: Request) -> dict[str, str]:
        try:
            status = await manager(request).send_message(run_id, body.text)
        except RunNotFound:
            raise HTTPException(status_code=404, detail="no such run") from None
        return {"status": status}

    @router.post("/runs/{run_id}/approve")
    async def approve(run_id: str, body: Approve, request: Request) -> dict[str, bool]:
        try:
            await manager(request).approve(run_id, body.approved, body.call_id)
        except NothingToApprove as e:
            raise HTTPException(
                status_code=409, detail=f"nothing waiting for approval ({e})"
            ) from None
        return {"approved": body.approved}

    @router.post("/runs/{run_id}/cancel", status_code=202)
    async def cancel(run_id: str, request: Request) -> dict[str, bool]:
        await run_out(request, run_id)
        return {"cancelling": await manager(request).cancel(run_id)}

    app.include_router(router)

    # ---------- the web page ----------

    @app.get("/", include_in_schema=False)
    async def web_page() -> FileResponse:
        headers = {"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff"}
        return FileResponse(STATIC / "index.html", headers=headers)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def request_id(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.headers.get("X-Request-ID", uuid.uuid4().hex)
        return response

    # Added last, so it runs first: a request for an unknown host name never gets further.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)

    return app
