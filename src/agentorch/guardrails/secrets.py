"""Output guardrail: hide anything that looks like a secret before the model (or a log) sees it.

Even with .env blocked, keys leak in other ways: a config file, a command's output, an error
message. This is a second net behind the first (defense in depth).
"""

import re

REDACTED = "[REDACTED]"

SECRET_PATTERNS = [
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{8,}"),  # Anthropic
    re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),  # OpenAI and similar
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),  # GitHub tokens
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),  # GitHub fine-grained tokens
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access keys
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),  # Slack
    re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
    ),  # private keys
]

# .env-style lines whose NAME says secret and whose VALUE looks like one:
#   API_KEY=abc123def456ghi     DB_PASSWORD: "hunter2hunter2"     +GITHUB_TOKEN=... (a diff)
# Uppercase names and long plain values only, so ordinary code such as
# `token_budget: int = 300_000` or `API_KEY = os.environ["API_KEY"]` is left alone
# (changing code the model reads would break its edits).
SECRET_ASSIGNMENT = re.compile(
    r"(?m)^([ \t]*(?:[+-][ \t]*)?(?:export[ \t]+)?"  # diff lines (+/-) and `export X=`
    r"[A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD)[A-Z0-9_]*[ \t]*[=:][ \t]*)"
    r"([\"']?)([A-Za-z0-9_\-./+=]{12,})\2[ \t]*$"
)


def redact_secrets(text: str) -> str:
    for pattern in SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return SECRET_ASSIGNMENT.sub(lambda m: m.group(1) + REDACTED, text)
