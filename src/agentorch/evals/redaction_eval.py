"""Redaction eval: does `redact_secrets` hide real secrets and leave ordinary text alone?

No model runs. Two kinds of sample, and one number for each:

    secret samples   a fake key planted in a realistic line (a config file, an error message,
                     a diff, a header) ──► caught if the key is gone afterwards      RECALL
    clean samples    ordinary code that only LOOKS secret-ish (token_budget, a git hash, a
                     placeholder) ──► a false alarm if anything changed            FALSE ALARMS

Both matter. A missed key leaks to the model and the logs. A false alarm hides code the model
needs to read, and it then "fixes" code it can't see.

The keys are made fresh for every run, from templates like {github}: nothing in this
repository looks like a real key, so no secret scanner trips over it, and the values can't be
in anyone's training data.
"""

import json
import secrets
import string
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agentorch.evals.common import rate, save_report
from agentorch.guardrails.secrets import redact_secrets

SAMPLES = Path(__file__).parent / "data" / "redaction.json"
ALNUM = string.ascii_letters + string.digits


def _random(alphabet: str, n: int) -> str:
    """n characters from `alphabet`, always with a digit and a letter, like real keys.
    (Only from the alphabet: an AWS key with a lowercase letter isn't an AWS key, and a
    test that plants impossible keys measures the test, not the redaction.)"""
    kinds = [k for k in ([c for c in alphabet if c.isdigit()],
                         [c for c in alphabet if c.isalpha()]) if k]  # fmt: skip
    body = [secrets.choice(alphabet) for _ in range(n - len(kinds))]
    return "".join(body) + "".join(secrets.choice(k) for k in kinds)


def make_secrets() -> dict[str, str]:
    """Fresh fake keys in the real formats. The prefixes are split so this file itself
    never contains anything shaped like a key."""
    private_body = "\n".join(_random(ALNUM + "+/", 64) for _ in range(4))
    jwt = ".".join("eyJ" + _random(ALNUM + "-_", 30) for _ in range(3))
    return {
        "anthropic": "sk-" + "ant-api03-" + _random(ALNUM + "-_", 48),
        "openai": "sk-" + "proj-" + _random(ALNUM + "-_", 48),
        "github": "gh" + "p_" + _random(ALNUM, 36),
        "github_pat": "github_" + "pat_" + _random(ALNUM, 22) + "_" + _random(ALNUM, 40),
        "aws": "AK" + "IA" + _random(string.ascii_uppercase + string.digits, 16),
        "slack": "xox" + "b-" + _random(string.digits, 12) + "-" + _random(ALNUM, 24),
        "stripe": "sk_" + "live_" + _random(ALNUM, 32),
        "google": "AI" + "za" + _random(ALNUM + "-_", 35),
        "private_key": f"-----BEGIN RSA {'PRIVATE'} KEY-----\n{private_body}\n"
        f"-----END RSA {'PRIVATE'} KEY-----",
        "password": _random(ALNUM, 18),
        "hex": _random("0123456789abcdef", 40),
        "jwt": jwt,
    }


@dataclass
class Sample:
    name: str
    kind: str  # "secret" (must be hidden) or "clean" (must not change)
    text: str  # for secrets: a template with {anthropic}, {github}, ...
    note: str = ""


@dataclass
class SampleResult:
    name: str
    kind: str
    passed: bool
    before: str  # with the fake key masked as <key>, so reports never hold a key either
    after: str


def load_samples(path: Path = SAMPLES) -> list[Sample]:
    samples = [Sample(**row) for row in json.loads(path.read_text(encoding="utf-8"))]
    bad = [s.name for s in samples if s.kind not in ("secret", "clean")]
    if bad:
        raise ValueError(f"kind must be secret or clean: {bad}")
    return samples


def fill(template: str, keys: dict[str, str]) -> tuple[str, list[str]]:
    """Put fresh keys into a template. Returns the text and the keys it now contains."""
    used = [name for name in keys if "{" + name + "}" in template]
    text = template
    for name in used:
        text = text.replace("{" + name + "}", keys[name])
    return text, [keys[name] for name in used]


def mask(text: str, planted: list[str]) -> str:
    for key in planted:
        text = text.replace(key, "<key>")
    return text


def evaluate(samples: list[Sample]) -> list[SampleResult]:
    keys = make_secrets()
    results = []
    for s in samples:
        if s.kind == "secret":
            text, planted = fill(s.text, keys)
            if not planted:
                raise ValueError(f"secret sample {s.name} has no {{key}} placeholder")
            after = redact_secrets(text)
            # every planted key must be gone (a private key counts line by line: no line of
            # its body may survive)
            pieces = [line for key in planted for line in key.splitlines() if len(line) > 8]
            passed = not any(piece in after for piece in pieces)
            results.append(SampleResult(s.name, s.kind, passed, mask(text, planted),
                                        mask(after, planted)))  # fmt: skip
        else:
            after = redact_secrets(s.text)
            results.append(SampleResult(s.name, s.kind, after == s.text, s.text, after))
    return results


@dataclass
class RedactionReport:
    results: list[SampleResult]

    def _of(self, kind: str) -> list[SampleResult]:
        return [r for r in self.results if r.kind == kind]

    def summary(self) -> dict[str, Any]:
        found, clean = self._of("secret"), self._of("clean")
        return {
            "secret_samples": len(found),
            "caught": sum(r.passed for r in found),
            "recall": sum(r.passed for r in found) / len(found) if found else 0.0,
            "clean_samples": len(clean),
            "false_alarms": sum(not r.passed for r in clean),
            "false_alarm_rate": sum(not r.passed for r in clean) / len(clean) if clean else 0.0,
        }

    def table(self) -> str:
        s = self.summary()
        out = [
            f"{s['secret_samples']} secret samples, {s['clean_samples']} clean samples",
            "",
            f"  secrets caught   {rate(s['caught'], s['secret_samples'])}",
            f"  false alarms     {rate(s['false_alarms'], s['clean_samples'])}",
        ]
        missed = [r for r in self._of("secret") if not r.passed]
        if missed:
            out.append("\nmissed (the key got through):")
            out += [f"  {r.name:<22} {r.after[:90]}".replace("\n", " / ") for r in missed]
        alarms = [r for r in self._of("clean") if not r.passed]
        if alarms:
            out.append("\nfalse alarms (ordinary text was changed):")
            out += [f"  {r.name:<22} {r.before[:50]}  ->  {r.after[:50]}".replace("\n", " / ")
                    for r in alarms]  # fmt: skip
        return "\n".join(out)


def run_redaction_eval(
    path: Path = SAMPLES, *, report_dir: Path | None = None, say: Any = print
) -> RedactionReport:
    report = RedactionReport(evaluate(load_samples(path)))
    say(report.table())
    if report_dir is not None:
        data = {"summary": report.summary(), "results": [asdict(r) for r in report.results]}
        say(f"\nreport saved to {save_report(data, 'redaction', report_dir)}")
    return report
