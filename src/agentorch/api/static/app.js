// The agentorch web page: plain JavaScript, no build step, no libraries.
//
//   start a run   POST /runs                    ┐
//   watch it      GET  /runs/{id}/events (SSE)  ├─ every call goes through api() or follow(),
//   steer it      POST /runs/{id}/approve       │  which add the X-API-Key header if you set one
//                 POST /runs/{id}/messages      │
//                 POST /runs/{id}/cancel        ┘
//
// SAFETY: everything shown here (the model's text, file contents, command output) is
// untrusted. It always goes on the page through textContent, which shows text as text.
// So a file that contains <script>...</script> is displayed, never run. Nothing here parses
// strings as HTML (a test in tests/test_api.py checks for that).

"use strict";

const $ = (id) => document.getElementById(id);

const state = {
  runId: null, // the run on screen
  lastSeq: 0, // the last event number we showed: reconnects resume after it
  stream: null, // AbortController of the open event stream
  approvals: new Map(), // tool call id -> its approval card
};

// ---------- talking to the API ----------

function headers(json) {
  const result = {};
  const key = sessionStorage.getItem("apiKey");
  if (key) result["X-API-Key"] = key;
  if (json) result["Content-Type"] = "application/json";
  return result;
}

async function api(method, path, body) {
  const response = await fetch(path, {
    method,
    headers: headers(body !== undefined),
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      detail = (await response.json()).detail ?? detail;
    } catch {
      // not JSON: keep the status text
    }
    if (typeof detail !== "string") detail = JSON.stringify(detail);
    throw new Error(`${response.status}: ${detail}`);
  }
  return response.json();
}

// Server-Sent Events arrive as blocks separated by a blank line:
//     id: 3
//     event: tool_call
//     data: {"name": "read_file", ...}
// A line starting with ":" is a comment (the server's keep-alive). Returns the complete
// events, and the rest of the buffer (a block that hasn't fully arrived yet).
function parseSSE(buffer) {
  const events = [];
  let end;
  while ((end = buffer.indexOf("\n\n")) !== -1) {
    const block = buffer.slice(0, end);
    buffer = buffer.slice(end + 2);
    const event = {};
    for (const line of block.split("\n")) {
      if (!line || line.startsWith(":")) continue;
      const colon = line.indexOf(":");
      const field = colon === -1 ? line : line.slice(0, colon);
      const value = colon === -1 ? "" : line.slice(colon + 1).replace(/^ /, "");
      event[field] = field === "data" && event.data !== undefined ? `${event.data}\n${value}` : value;
    }
    if (event.event) events.push(event);
  }
  return { events, rest: buffer };
}

// Why fetch() and not the browser's built-in EventSource? EventSource can't send headers,
// so it couldn't send the API key. Reading the stream ourselves takes only a few lines.
async function follow(runId) {
  stopFollowing();
  const controller = new AbortController();
  state.stream = controller;
  let failures = 0;
  while (state.runId === runId && !controller.signal.aborted) {
    try {
      const response = await fetch(`/runs/${encodeURIComponent(runId)}/events?after=${state.lastSeq}`, {
        headers: headers(false),
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(`event stream: ${response.status}`);
      const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        const parsed = parseSSE(buffer + value);
        buffer = parsed.rest;
        for (const event of parsed.events) {
          if (event.event === "end") {
            // The run is not active any more, and every event has been sent. Only NOW do we
            // know that an approval card without an answer will never get one (for example,
            // the server restarted while it waited).
            for (const callId of state.approvals.keys()) settleApproval(callId, "No longer waiting");
            await refreshRun();
            loadRuns();
            return;
          }
          state.lastSeq = Number(event.id);
          show(event.event, JSON.parse(event.data));
        }
      }
      failures = 0; // the connection closed without "end": just reconnect
    } catch (err) {
      if (controller.signal.aborted) return;
      failures += 1;
      if (failures > 5) {
        showError(`Lost the event stream (${err.message}). Reload the page to try again.`);
        return;
      }
    }
    // Reconnect and ask only for events after the last one we showed: no gaps, no repeats.
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}

function stopFollowing() {
  if (state.stream) state.stream.abort();
  state.stream = null;
}

// ---------- drawing ----------

// Every element is made here, and its text is set with textContent: never parsed as HTML.
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function add(node) {
  $("timeline").append(node);
  node.scrollIntoView({ block: "end" });
}

function short(value, limit = 160) {
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
}

function firstLine(text) {
  return (text || "").trim().split("\n")[0] || "(no output)";
}

function show(type, data) {
  switch (type) {
    case "user_message":
      add(el("div", "bubble user", data.text));
      break;
    case "assistant_text":
      add(el("div", "bubble agent", data.text));
      break;
    case "tool_call": {
      const line = el("div", "tool");
      line.append(el("span", "tool-name", `→ ${data.name}`), el("span", "tool-input", short(data.input)));
      if (data.decision === "block") line.append(el("span", "badge block", `blocked: ${data.reason}`));
      if (data.decision === "ask") line.append(el("span", "badge ask", "needs approval"));
      add(line);
      break;
    }
    case "tool_result": {
      const details = el("details", data.is_error ? "result error" : "result");
      details.append(
        el("summary", "", `${data.is_error ? "error" : "ok"}: ${short(firstLine(data.output), 120)}`),
        el("pre", "", data.output),
      );
      add(details);
      break;
    }
    case "approval_needed":
      add(approvalCard(data));
      refreshRun();
      break;
    case "approval_result":
      settleApproval(data.id, data.approved ? "Approved" : "Denied");
      refreshRun();
      break;
    case "judge_verdict": {
      const card = el("div", `judge ${data.passed ? "pass" : "fail"}`);
      const verdict = data.passed ? "PASS" : "FAIL";
      card.append(el("strong", "", `Judge (${data.source}), attempt ${data.attempt}: ${verdict}`));
      card.append(el("pre", "", data.reason));
      add(card);
      break;
    }
    case "judged":
      add(el("div", "note", `${data.accepted ? "Accepted" : "Not accepted"} after ${data.attempts} attempt(s)`));
      break;
    case "context_compacted":
      add(el("div", "note", `Cleared ${data.cleared_tool_results} old tool results to save context`));
      break;
    case "done": {
      const cost = data.cost_usd ? ` · $${data.cost_usd.toFixed(4)}` : "";
      if (data.stop !== "done") add(el("div", "note error", data.text));
      add(el("div", "note", `${data.stop} · ${data.rounds} rounds · ${data.total_tokens} tokens${cost}`));
      break;
    }
    case "error":
      add(el("div", "note error", `Error: ${data.message}`));
      break;
    default:
      add(el("div", "note", `${type}: ${short(data)}`));
  }
}

function approvalCard(data) {
  const card = el("div", "approval");
  card.append(el("strong", "", `${data.name} needs your OK`), el("div", "muted", data.reason));
  for (const [key, value] of Object.entries(data.input || {})) {
    const field = el("div", "approval-field");
    const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
    field.append(el("span", "muted", key), el("pre", "", text));
    card.append(field);
  }
  const buttons = el("div", "row");
  const yes = el("button", "primary", "Approve");
  const no = el("button", "danger", "Deny");
  yes.addEventListener("click", () => answer(data.id, true));
  no.addEventListener("click", () => answer(data.id, false));
  buttons.append(yes, no);
  card.append(buttons);
  state.approvals.set(data.id, card);
  return card;
}

async function answer(callId, approved) {
  try {
    // call_id: the server checks that this is the call it is waiting for
    await api("POST", `/runs/${encodeURIComponent(state.runId)}/approve`, { approved, call_id: callId });
  } catch (err) {
    showError(err.message);
  }
}

function settleApproval(callId, outcome) {
  const card = state.approvals.get(callId);
  if (!card || card.dataset.settled) return;
  card.dataset.settled = "yes";
  card.querySelectorAll("button").forEach((button) => button.remove());
  card.classList.add(outcome === "Approved" ? "approved" : "denied");
  card.append(el("div", "outcome", outcome));
}

// ---------- the run on screen ----------

const FINAL = ["finished", "failed", "cancelled", "interrupted"];

async function refreshRun() {
  if (!state.runId) return null;
  try {
    const run = await api("GET", `/runs/${encodeURIComponent(state.runId)}`);
    $("status").textContent = run.status.replace("_", " ");
    $("status").className = `badge status-${run.status}`;
    $("run-id").textContent = `run ${run.id.slice(0, 8)}`;
    $("cancel").hidden = FINAL.includes(run.status);
    return run;
  } catch (err) {
    showError(err.message);
    return null;
  }
}

async function openRun(runId) {
  stopFollowing();
  state.runId = runId;
  state.lastSeq = 0;
  state.approvals.clear();
  history.replaceState(null, "", `#${runId}`);
  $("new-run").hidden = true;
  $("run").hidden = false;
  $("timeline").replaceChildren();
  const run = await refreshRun();
  if (!run) return;
  add(el("div", "bubble user", run.task));
  markSelected();
  follow(runId); // replays every event so far, then continues live
}

function newRun() {
  stopFollowing();
  state.runId = null;
  history.replaceState(null, "", location.pathname);
  $("run").hidden = true;
  $("new-run").hidden = false;
  $("task").focus();
  markSelected();
}

// ---------- the list of runs ----------

async function loadRuns() {
  try {
    const runs = await api("GET", "/runs?limit=30");
    const list = $("runs");
    list.replaceChildren();
    for (const run of runs) {
      const item = el("li");
      item.dataset.id = run.id;
      item.title = run.status;
      item.append(el("span", `dot status-${run.status}`), el("span", "run-task", short(run.task, 70)));
      item.addEventListener("click", () => openRun(run.id));
      list.append(item);
    }
    if (runs.length === 0) list.append(el("li", "muted", "No runs yet"));
    markSelected();
    $("connection").textContent = "connected";
  } catch (err) {
    $("connection").textContent = "not connected";
    showError(err.message.startsWith("401") ? "Wrong or missing API key (top right)." : err.message);
  }
}

function markSelected() {
  for (const item of $("runs").children) {
    item.classList.toggle("selected", item.dataset.id === state.runId);
  }
}

function showError(message) {
  const box = $("error");
  box.textContent = message;
  box.hidden = false;
  clearTimeout(showError.timer);
  showError.timer = setTimeout(() => (box.hidden = true), 8000);
}

// ---------- buttons and forms ----------

function setUp() {
  $("api-key").value = sessionStorage.getItem("apiKey") || "";
  $("api-key").addEventListener("change", (e) => {
    sessionStorage.setItem("apiKey", e.target.value.trim()); // this browser tab only
    loadRuns();
  });

  $("new-run-button").addEventListener("click", newRun);
  $("refresh").addEventListener("click", loadRuns);

  $("new-run-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const task = $("task").value.trim();
    if (!task) return;
    try {
      const run = await api("POST", "/runs", { task, judge: $("judge").checked });
      $("task").value = "";
      await loadRuns();
      openRun(run.id);
    } catch (err) {
      showError(err.message);
    }
  });

  $("message-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = $("message").value.trim();
    if (!text || !state.runId) return;
    try {
      const reply = await api("POST", `/runs/${encodeURIComponent(state.runId)}/messages`, { text });
      $("message").value = "";
      if (reply.status === "reopened") {
        // the run had finished: it starts again, so follow its new events
        await refreshRun();
        follow(state.runId);
      }
    } catch (err) {
      showError(err.message);
    }
  });

  $("cancel").addEventListener("click", async () => {
    try {
      await api("POST", `/runs/${encodeURIComponent(state.runId)}/cancel`);
    } catch (err) {
      showError(err.message);
    }
  });

  loadRuns();
  setInterval(() => document.visibilityState === "visible" && loadRuns(), 5000);
  const fromLink = location.hash.slice(1);
  if (fromLink) openRun(fromLink);
}

setUp();
