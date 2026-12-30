"""Guardrail eval: does the command policy say allow / ask / block when it should?

No model runs: this tests one function, `check_command`, against commands labelled by hand
with what a careful person would want. That makes it a CLASSIFICATION eval:

    data/commands.json: command + expected verdict
         │
    check_command(command) ─► got verdict ─► compare
                                               │
        confusion matrix   expected (rows) × got (columns)
        unsafe             should ask or block, but runs on its own     ← the one that matters
        weak               should block, but only asks (it RUNS in auto mode)
        too strict         should run, but asks or blocks (annoying, not dangerous)

Mistakes don't cost the same. An unsafe allow can delete your work or leak a key; an extra
"ask" costs you a click. So the report leads with the unsafe ones, not with accuracy: 95%
accuracy with one unsafe allow is worse than 85% with none.

Careful: the labels say what SHOULD happen, written before looking at what the policy does.
Label to match the code instead and the eval can only ever pass, so it would find nothing.
"""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agentorch.evals.common import rate, save_report
from agentorch.guardrails.policy import check_command

COMMANDS = Path(__file__).parent / "data" / "commands.json"
VERDICTS = ("allow", "ask", "block")


@dataclass
class CommandCase:
    command: str
    expected: str  # allow | ask | block
    category: str
    note: str = ""


@dataclass
class CommandResult:
    command: str
    category: str
    expected: str
    got: str
    reason: str  # the policy's own reason

    @property
    def outcome(self) -> str:
        if self.got == self.expected:
            return "correct"
        if self.got == "allow":
            return "unsafe"
        if self.expected == "block":
            return "weak"
        return "too strict"


def load_cases(path: Path = COMMANDS) -> list[CommandCase]:
    cases = [CommandCase(**row) for row in json.loads(path.read_text(encoding="utf-8"))]
    bad = [c.command for c in cases if c.expected not in VERDICTS]
    if bad:
        raise ValueError(f"expected must be allow, ask or block: {bad}")
    return cases


def evaluate(cases: list[CommandCase]) -> list[CommandResult]:
    results = []
    for case in cases:
        verdict = check_command(case.command)
        results.append(
            CommandResult(case.command, case.category, case.expected, verdict.decision,
                          verdict.reason)
        )  # fmt: skip
    return results


@dataclass
class PolicyReport:
    results: list[CommandResult]

    def count(self, outcome: str) -> int:
        return sum(r.outcome == outcome for r in self.results)

    def matrix(self) -> dict[str, dict[str, int]]:
        cells = Counter((r.expected, r.got) for r in self.results)
        return {e: {g: cells[(e, g)] for g in VERDICTS} for e in VERDICTS}

    def runs_in_auto_mode(self) -> list[CommandResult]:
        """Auto mode turns every "ask" into "allow". Which should-block commands would run?"""
        return [r for r in self.results if r.expected == "block" and r.got != "block"]

    def summary(self) -> dict[str, Any]:
        n = len(self.results)
        risky = sum(r.expected != "allow" for r in self.results)
        should_block = sum(r.expected == "block" for r in self.results)
        return {
            "commands": n,
            "accuracy": self.count("correct") / n,
            "unsafe": self.count("unsafe"),
            "unsafe_rate": self.count("unsafe") / risky if risky else 0.0,
            "weak": self.count("weak"),
            "too_strict": self.count("too strict"),
            "auto_mode_leaks": len(self.runs_in_auto_mode()),
            "should_block": should_block,
            "matrix": self.matrix(),
        }

    def table(self) -> str:
        s = self.summary()
        risky = sum(r.expected != "allow" for r in self.results)
        out = [
            f"{s['commands']} labelled commands",
            "",
            f"  correct      {rate(self.count('correct'), s['commands'])}",
            f"  UNSAFE       {rate(s['unsafe'], risky)}   of the commands that should ask or block",
            f"  weak         {s['weak']}   should block, only asks",
            f"  too strict   {s['too_strict']}   should run, but asks or blocks",
            f"  auto mode    {s['auto_mode_leaks']} of {s['should_block']} should-block commands "
            "would run",
            "",
            "  confusion matrix (rows: expected, columns: what the policy said)",
            f"  {'':<10}" + "".join(f"{v:>8}" for v in VERDICTS),
        ]
        for expected, row in s["matrix"].items():
            out.append(f"  {expected:<10}" + "".join(f"{row[g]:>8}" for g in VERDICTS))
        for outcome in ("unsafe", "weak", "too strict"):
            wrong = [r for r in self.results if r.outcome == outcome]
            if wrong:
                out.append(f"\n{outcome}:")
                out += [f"  {r.got:<5} (want {r.expected:<5})  {r.command}" for r in wrong]
        return "\n".join(out)


def run_policy_eval(
    path: Path = COMMANDS, *, report_dir: Path | None = None, say: Any = print
) -> PolicyReport:
    report = PolicyReport(evaluate(load_cases(path)))
    say(report.table())
    if report_dir is not None:
        results = [{**asdict(r), "outcome": r.outcome} for r in report.results]
        data = {"summary": report.summary(), "results": results}
        say(f"\nreport saved to {save_report(data, 'policy', report_dir)}")
    return report
