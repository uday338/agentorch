def read_file(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


TOOLS = [
    {
        "name": "read_file",
        "description": "Read a text file and return its contents.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    }
]


def run_tool(name: str, tool_input: dict) -> tuple[str, bool]:
    """Run one tool. Returns (output, is_error). Never raises."""
    try:
        if name == "read_file":
            return read_file(tool_input["path"]), False
        return f"Error: unknown tool {name}", True
    except Exception as e:
        return f"Error: {e}", True