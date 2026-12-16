"""Context management: keep the conversation small enough to fit the model.

Two techniques:

1. OFFLOAD big tool outputs when they arrive. The full text goes to a file under
   .agentorch/outputs/, and the model gets the start, the end and the file's path. It can
   read_file the rest if it needs it. This only ever APPENDS to the conversation, so the
   prompt cache keeps working.

2. CLEAR old tool results when the conversation grows past a limit. The oldest results are
   replaced with a short marker; the newest few are kept. This edits history, which breaks
   the prompt cache once, so it happens rarely and in one batch, not a little every round.
"""

import json
import re
from pathlib import Path
from typing import Any

OFFLOAD_CHARS = 8_000  # tool output longer than this is saved to a file
PREVIEW_CHARS = 3_000  # how much of the start and the end the model still sees
CLEARED = "[old tool output cleared to save context; run the tool again if you need it]"


def offload_large_output(output: str, workspace: Path, call_id: str) -> str:
    if len(output) <= OFFLOAD_CHARS:
        return output
    folder = workspace / ".agentorch" / "outputs"
    folder.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9_-]", "_", call_id) or "output"
    path = folder / f"{name}.txt"
    path.write_text(output, encoding="utf-8", newline="")  # keep line endings as they are
    rel = path.relative_to(workspace).as_posix()
    hidden = len(output) - 2 * PREVIEW_CHARS
    return (
        f"{output[:PREVIEW_CHARS]}\n... [{hidden} characters not shown] ...\n"
        f"{output[-PREVIEW_CHARS:]}\n\n"
        f"(The full output is saved in {rel}. Read parts of it with read_file, "
        "using start_line and end_line.)"
    )


def conversation_size(messages: list[dict[str, Any]]) -> int:
    """Rough size in characters (about 4 characters per token)."""
    return len(json.dumps(messages, default=str))


def compact_messages(messages: list[dict[str, Any]], max_chars: int, keep_last: int = 3) -> int:
    """Clear old tool results until the conversation fits. Returns how many were cleared."""
    size = conversation_size(messages)
    if size <= max_chars:
        return 0
    results = [
        block
        for message in messages
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    cleared = 0
    for block in results[: max(len(results) - keep_last, 0)]:
        if block.get("content") == CLEARED:
            continue
        size -= len(json.dumps(block.get("content"), default=str)) - len(json.dumps(CLEARED))
        block["content"] = CLEARED
        cleared += 1
        if size <= max_chars:
            break
    return cleared
