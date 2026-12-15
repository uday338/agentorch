from pathlib import Path

from agentorch.agent.tools import TOOLS, run_tool
from agentorch.core.context import Ctx


async def run_agent(
    ctx: Ctx, client, model: str, messages: list, workspace: Path, max_loop: int = 10
) -> str:
    """Run the tool loop until the model stops asking for tools. Returns its final text."""
    for round_number in range(1, max_loop + 1):
        ctx.log.info("calling_model", round=round_number)
        response = await client.messages.create(
            model=model,
            max_tokens=1000,
            messages=messages,
            tools=TOOLS,
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        results = []
        for block in response.content:
            if block.type == "tool_use":
                ctx.log.info("tool_called", tool=block.name, input=block.input)
                output, is_error = run_tool(block.name, block.input, workspace)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": output,
                        "is_error": is_error,
                    }
                )
        messages.append({"role": "user", "content": results})

    ctx.log.warning("max_loop_reached", max_loop=max_loop)
    return "(stopped: too many tool rounds)"