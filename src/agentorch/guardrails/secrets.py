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
    re.compile(r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{16,}"),  # Stripe (underscores, not -)
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}"),  # Google API keys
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


# Secrets that sit NEXT TO something worth keeping: group 1 stays, group 2 is hidden.
# Found missing by the redaction eval (evals/redaction_eval.py). The lowercase ones demand a
# digit in the value: lowercase names like `password` are common in ordinary code, and real
# keys almost always contain a digit while placeholders and variable names often don't.
VALUE_HAS_DIGIT = r"(?=[^\s\"']*\d)"
KEEP_AND_HIDE = [
    # Authorization: Bearer <token>
    re.compile(r"(?i)(\bbearer[ \t]+)([A-Za-z0-9._~+/\-]{16,}=*)"),
    # postgres://user:<password>@host
    re.compile(r"(?i)(\b[a-z][a-z0-9+.\-]*://[^\s/:@]+:)([^\s/@]{3,})(?=@)"),
    # "api_key": "<value>"   password = "<value>"   client_secret: '<value>'
    re.compile(
        r"(?i)([\"']?[a-z0-9_\-]*(?:api[_\-]?key|secret|token|passw(?:or)?d)[a-z0-9_\-]*[\"']?"
        r"[ \t]*[:=][ \t]*[\"'])" + VALUE_HAS_DIGIT + r"([^\"'\s]{8,})(?=[\"'])"
    ),
    # client_secret: <value>      (YAML / INI, unquoted, to the end of the line)
    re.compile(
        r"(?im)^([ \t]*[a-z0-9_\-]*(?:api[_\-]?key|secret|token|passw(?:or)?d)[a-z0-9_\-]*"
        r"[ \t]*[:=][ \t]*)" + VALUE_HAS_DIGIT + r"([A-Za-z0-9_\-./+=]{12,})[ \t]*$"
    ),
    # //registry.npmjs.org/:_authToken=<value>    and    --password=<value>
    re.compile(r"(?i)(_authtoken[ \t]*=[ \t]*)(\S+)"),
    re.compile(
        r"(?i)(--?(?:password|passwd|token|api-key|secret)[= ])" + VALUE_HAS_DIGIT + r"(\S{6,})"
    ),
]


def redact_secrets(text: str) -> str:
    for pattern in SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    text = SECRET_ASSIGNMENT.sub(lambda m: m.group(1) + REDACTED, text)
    for pattern in KEEP_AND_HIDE:
        text = pattern.sub(lambda m: m.group(1) + REDACTED, text)
    return text
