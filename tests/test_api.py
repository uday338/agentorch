"""API tests: the real FastAPI app, in-process (no network), with a fake model."""

import asyncio
import re
from contextlib import AsyncExitStack
from pathlib import Path

import httpx
import pytest
from asgi_lifespan import LifespanManager
from fakes import FakeClient, reply, text, tool_use

from agentorch.api.app import create_app
from agentorch.api.store import RunStore
from agentorch.core.settings import Settings

FINAL = {"finished", "failed", "cancelled", "interrupted"}


def settings_for(tmp_path, **overrides):
    values = {
        "workspace": tmp_path,
        "db_path": tmp_path / "test.db",
        "mcp_config": tmp_path / "no-mcp.json",
        "anthropic_model": "fake-model",
        "allowed_hosts": ["test"],  # the test client's host name
    }
    # _env_file=None: never read the real .env in tests
    return Settings(_env_file=None, **{**values, **overrides})


@pytest.fixture
async def api_factory(tmp_path):
    """api_factory(replies, **settings) -> an HTTP client for a fresh app with a fake model.
    Everything opened here (app lifespan, HTTP client) is closed after the test."""
    async with AsyncExitStack() as stack:

        async def factory(replies, **overrides):
            fake = FakeClient(replies)
            app = create_app(settings_for(tmp_path, **overrides), model_client=fake)
            manager = await stack.enter_async_context(LifespanManager(app))
            http = await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=manager.app), base_url="http://test"
                )
            )
            http.fake = fake
            return http

        yield factory


async def wait_for(http, run_id, statuses, seconds=5.0):
    """Poll until the run reaches one of `statuses` (background tasks need a moment)."""
    deadline = asyncio.get_running_loop().time() + seconds
    while True:
        run = (await http.get(f"/runs/{run_id}")).json()
        if run["status"] in statuses:
            return run
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"run stayed {run['status']}, expected {statuses}")
        await asyncio.sleep(0.02)


def parse_sse(body: str) -> list[dict]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = [line for line in block.splitlines() if ": " in line and line[0] != ":"]
        fields = dict(line.split(": ", 1) for line in lines)
        if fields:
            events.append(fields)
    return events


# ---------- basics ----------


async def test_healthz(api_factory):
    http = await api_factory([])

    assert (await http.get("/healthz")).json() == {"ok": True}


async def test_run_finishes_in_the_background(api_factory, tmp_path):
    (tmp_path / "notes.txt").write_text("buy milk")
    http = await api_factory([
        reply("tool_use", tool_use("c1", "read_file", {"path": "notes.txt"})),
        reply("end_turn", text("It says buy milk")),
    ])  # fmt: skip

    created = await http.post("/runs", json={"task": "what is in notes.txt?"})
    assert created.status_code == 201
    run = await wait_for(http, created.json()["id"], FINAL)

    assert run["status"] == "finished"
    assert run["stop"] == "done"
    assert run["result"] == "It says buy milk"
    assert run["usage"]["calls"] == 2


async def test_unknown_run_is_404(api_factory):
    http = await api_factory([])

    assert (await http.get("/runs/nope")).status_code == 404
    assert (await http.post("/runs/nope/messages", json={"text": "hi"})).status_code == 404


async def test_bad_request_is_422(api_factory):
    http = await api_factory([])

    assert (await http.post("/runs", json={"task": ""})).status_code == 422


# ---------- the event stream ----------


async def test_event_stream_replays_every_step(api_factory, tmp_path):
    (tmp_path / "a.txt").write_text("A")
    http = await api_factory([
        reply("tool_use", tool_use("c1", "read_file", {"path": "a.txt"})),
        reply("end_turn", text("done")),
    ])  # fmt: skip
    run_id = (await http.post("/runs", json={"task": "read a.txt"})).json()["id"]
    await wait_for(http, run_id, FINAL)

    response = await http.get(f"/runs/{run_id}/events")
    events = parse_sse(response.text)

    assert response.headers["content-type"].startswith("text/event-stream")
    assert [e["event"] for e in events] == [
        "tool_call", "tool_result", "assistant_text", "done", "end",
    ]  # fmt: skip
    assert [e["id"] for e in events[:-1]] == ["1", "2", "3", "4"]


async def test_event_stream_resumes_after_last_event_id(api_factory):
    http = await api_factory([reply("end_turn", text("hi"))])
    run_id = (await http.post("/runs", json={"task": "hi"})).json()["id"]
    await wait_for(http, run_id, FINAL)

    response = await http.get(f"/runs/{run_id}/events", headers={"Last-Event-ID": "1"})

    assert [e["event"] for e in parse_sse(response.text)] == ["done", "end"]


# ---------- approvals over HTTP ----------


async def test_approval_over_http(api_factory, tmp_path):
    http = await api_factory([
        reply("tool_use", tool_use("c1", "create_file", {"path": "new.py", "content": "x = 1"})),
        reply("end_turn", text("created it")),
    ])  # fmt: skip
    run_id = (await http.post("/runs", json={"task": "create new.py"})).json()["id"]

    waiting = await wait_for(http, run_id, {"waiting_approval"})
    assert waiting["pending_approval"]["name"] == "create_file"
    assert not (tmp_path / "new.py").exists()  # nothing happens before the yes

    answer = await http.post(f"/runs/{run_id}/approve", json={"approved": True, "call_id": "c1"})
    assert answer.status_code == 200
    run = await wait_for(http, run_id, FINAL)

    assert run["result"] == "created it"
    assert (tmp_path / "new.py").read_text() == "x = 1"


async def test_denied_over_http(api_factory, tmp_path):
    http = await api_factory([
        reply("tool_use", tool_use("c1", "create_file", {"path": "new.py", "content": "x"})),
        reply("end_turn", text("ok, I won't")),
    ])  # fmt: skip
    run_id = (await http.post("/runs", json={"task": "create new.py"})).json()["id"]
    await wait_for(http, run_id, {"waiting_approval"})

    await http.post(f"/runs/{run_id}/approve", json={"approved": False})
    await wait_for(http, run_id, FINAL)

    assert not (tmp_path / "new.py").exists()


async def test_approve_with_nothing_pending_is_409(api_factory):
    http = await api_factory([reply("end_turn", text("hi"))])
    run_id = (await http.post("/runs", json={"task": "hi"})).json()["id"]
    await wait_for(http, run_id, FINAL)

    response = await http.post(f"/runs/{run_id}/approve", json={"approved": True})

    assert response.status_code == 409


async def test_a_request_cannot_loosen_the_approval_mode(api_factory, tmp_path):
    http = await api_factory([
        reply("tool_use", tool_use("c1", "create_file", {"path": "new.py", "content": "x"})),
        reply("end_turn", text("ok")),
    ])  # fmt: skip

    # the server says "ask"; the request asks for "auto": it still has to ask
    run_id = (await http.post("/runs", json={"task": "x", "approval_mode": "auto"})).json()["id"]

    await wait_for(http, run_id, {"waiting_approval"})
    await http.post(f"/runs/{run_id}/cancel")


# ---------- steering ----------


async def test_cancel_while_waiting_for_approval(api_factory, tmp_path):
    http = await api_factory([
        reply("tool_use", tool_use("c1", "create_file", {"path": "new.py", "content": "x"})),
    ])  # fmt: skip
    run_id = (await http.post("/runs", json={"task": "x"})).json()["id"]
    await wait_for(http, run_id, {"waiting_approval"})

    assert (await http.post(f"/runs/{run_id}/cancel")).json() == {"cancelling": True}
    run = await wait_for(http, run_id, FINAL)

    assert run["status"] == "cancelled"
    assert not (tmp_path / "new.py").exists()


async def test_message_while_running_reaches_the_model(api_factory):
    http = await api_factory([
        reply("tool_use", tool_use("c1", "create_file", {"path": "a.py", "content": "x"})),
        reply("end_turn", text("done")),
    ])  # fmt: skip
    run_id = (await http.post("/runs", json={"task": "make a.py"})).json()["id"]
    await wait_for(http, run_id, {"waiting_approval"})

    queued = await http.post(f"/runs/{run_id}/messages", json={"text": "use tabs"})
    await http.post(f"/runs/{run_id}/approve", json={"approved": True})
    await wait_for(http, run_id, FINAL)

    assert queued.json() == {"status": "queued"}
    last_sent = http.fake.requests[-1]["messages"][-1]["content"]
    assert last_sent[-1]["text"] == "[New message from the user] use tabs"


async def test_message_to_a_finished_run_continues_it(api_factory):
    http = await api_factory([
        reply("end_turn", text("Hi!")),
        reply("end_turn", text("You said your name is Uday.")),
    ])  # fmt: skip
    run_id = (await http.post("/runs", json={"task": "I'm Uday"})).json()["id"]
    await wait_for(http, run_id, FINAL)

    response = await http.post(f"/runs/{run_id}/messages", json={"text": "what's my name?"})
    run = await wait_for(http, run_id, FINAL)

    assert response.json() == {"status": "reopened"}
    assert run["result"] == "You said your name is Uday."
    assert run["usage"]["calls"] == 2  # usage adds up over both turns
    full = (await http.get(f"/runs/{run_id}?messages=true")).json()["messages"]
    assert [m["role"] for m in full] == ["user", "assistant", "user", "assistant"]


# ---------- security ----------


async def test_api_key_is_required_when_set(api_factory):
    http = await api_factory([], api_key="s3cret-key")

    assert (await http.get("/runs")).status_code == 401
    assert (await http.get("/runs", headers={"X-API-Key": "wrong"})).status_code == 401
    assert (await http.get("/runs", headers={"X-API-Key": "s3cret-key"})).status_code == 200
    assert (await http.get("/healthz")).status_code == 200  # health checks need no key


# ---------- restarts ----------


async def test_runs_left_running_are_marked_interrupted(tmp_path):
    store = RunStore(tmp_path / "test.db")
    await store.open()
    await store.create_run("old", "a task from before the crash")
    await store.close()

    store = RunStore(tmp_path / "test.db")
    await store.open()
    count = await store.mark_interrupted()
    run = await store.get_run("old")
    await store.close()

    assert count == 1
    assert run["status"] == "interrupted"


async def test_interrupted_run_with_unanswered_tool_call_can_continue(api_factory, tmp_path):
    store = RunStore(tmp_path / "test.db")
    await store.open()
    await store.create_run("old", "x")
    dangling = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c9", "name": "read_file",
                                           "input": {"path": "a"}}]},
    ]  # fmt: skip
    await store.update_run("old", messages=dangling, status="interrupted")
    await store.close()
    http = await api_factory([reply("end_turn", text("continuing"))])

    await http.post("/runs/old/messages", json={"text": "go on"})
    run = await wait_for(http, "old", FINAL)

    assert run["result"] == "continuing"
    sent = http.fake.requests[0]["messages"]
    assert sent[2]["content"][0]["tool_use_id"] == "c9"  # the dangling call got an answer
    assert sent[2]["content"][-1]["text"] == "go on"


# ---------- the web page ----------

STATIC = Path(__file__).parent.parent / "src" / "agentorch" / "api" / "static"


async def test_web_page_is_served_with_a_strict_security_policy(api_factory):
    http = await api_factory([])

    page = await http.get("/")
    script = await http.get("/static/app.js")

    assert page.status_code == 200
    assert '<script src="/static/app.js"' in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]


async def test_page_needs_no_api_key_but_the_api_does(api_factory):
    http = await api_factory([], api_key="s3cret-key")

    assert (await http.get("/")).status_code == 200  # the page holds no data or secrets
    assert (await http.get("/runs")).status_code == 401


async def test_unknown_host_names_are_refused(api_factory):
    # DNS rebinding: evil.example resolves to 127.0.0.1, and the browser sends Host: evil.example
    http = await api_factory([])

    response = await http.get("/runs", headers={"Host": "evil.example"})

    assert response.status_code == 400


def test_the_page_never_parses_text_as_html():
    """Model output and file contents are untrusted: they must go in with textContent.
    These are the ways JavaScript turns a string into live HTML."""
    code = (STATIC / "app.js").read_text(encoding="utf-8")

    risky = re.findall(r"\.(?:inner|outer)HTML\b|insertAdjacentHTML|document\.write|\beval\(", code)

    assert risky == []
