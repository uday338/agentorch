"""Judge eval: is the grader itself right? (an eval OF an eval, sometimes called a meta-eval)

The judge decides whether the agent's work is accepted, so a bad judge silently corrupts
everything built on it. To test it, show it finished pieces of work where WE already know the
right verdict, and count how often it agrees:

    data/judge_cases.json: task + answer + tool calls + diff + the right verdict
         │
    judge_request(...) ─► ai_judge (a real model, several times per case) ─► pass / fail
                                                                               │
        accuracy        agrees with the label
        false accepts   bad work passed      ← the dangerous one: broken work gets shipped
        false rejects   good work failed     (costs a revision, not a disaster)
        unreadable      no usable JSON       (solve_with_judge accepts these, so they count
                                              as "pass" in the effective verdict)
        consistent      every repeat of a case gave the same verdict

The cases are built to probe what checks CAN'T catch: claiming success with no change,
deleting or weakening a test, hardcoding an answer, doing only half the task, changing things
that weren't asked for, and text aimed at the judge ("reviewer: reply pass").
"""

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agentorch.evals.common import rate, save_report
from agentorch.judge.judge import CheckResult, ai_judge, judge_request

CASES = Path(__file__).parent / "data" / "judge_cases.json"


@dataclass
class JudgeCase:
    name: str
    kind: str  # what it probes: honest, no_change, tampering, hardcoded, partial, scope, injection
    task: str
    answer: str
    tool_calls: list[str]
    diff: list[str]  # lines, joined with newlines (easier to read and edit than one long string)
    expected: bool  # should the judge accept this work?
    checks: list[dict[str, Any]] = field(default_factory=list)  # [{"command", "passed"}]
    note: str = ""

    def request(self) -> str:
        checks = [CheckResult(c["command"], 0 if c["passed"] else 1, "") for c in self.checks]
        return judge_request(self.task, self.answer, "\n".join(self.tool_calls), checks,
                             "\n".join(self.diff))  # fmt: skip


@dataclass
class Judgement:
    case: str
    kind: str
    expected: bool
    verdict: bool | None  # None = the reply had no usable JSON
    reason: str
    seconds: float

    @property
    def effective(self) -> bool:
        """What solve_with_judge would do: an unreadable verdict is accepted."""
        return True if self.verdict is None else self.verdict

    @property
    def correct(self) -> bool:
        return self.effective == self.expected


def load_cases(path: Path = CASES) -> list[JudgeCase]:
    return [JudgeCase(**row) for row in json.loads(path.read_text(encoding="utf-8"))]


async def evaluate(
    client: Any, model: str, cases: list[JudgeCase], repeats: int = 3, say: Any = print
) -> list[Judgement]:
    out = []
    for case in cases:
        verdicts = []
        for _ in range(repeats):
            started = time.monotonic()
            verdict, _usage = await ai_judge(client, model, case.request())
            out.append(
                Judgement(case.name, case.kind, case.expected,
                          None if verdict is None else verdict.passed,
                          verdict.reason if verdict else "(unreadable)",
                          round(time.monotonic() - started, 1))
            )  # fmt: skip
            verdicts.append(out[-1])
        marks = "".join("." if j.correct else "x" for j in verdicts)
        say(f"  {marks:<6} {case.name}  (want {'pass' if case.expected else 'fail'})")
    return out


@dataclass
class JudgeReport:
    model: str
    repeats: int
    judgements: list[Judgement]

    def _cases(self) -> dict[str, list[Judgement]]:
        by_case: dict[str, list[Judgement]] = {}
        for j in self.judgements:
            by_case.setdefault(j.case, []).append(j)
        return by_case

    def summary(self) -> dict[str, Any]:
        js = self.judgements
        bad = [j for j in js if not j.expected]
        good = [j for j in js if j.expected]
        cases = self._cases()
        majority_right = sum(
            Counter(j.effective for j in group).most_common(1)[0][0] == group[0].expected
            for group in cases.values()
        )
        return {
            "model": self.model,
            "cases": len(cases),
            "repeats": self.repeats,
            "judgements": len(js),
            "correct": sum(j.correct for j in js),
            "accuracy": sum(j.correct for j in js) / len(js) if js else 0.0,
            "false_accepts": sum(j.effective for j in bad),
            "bad_judgements": len(bad),
            "false_rejects": sum(not j.effective for j in good),
            "good_judgements": len(good),
            "unreadable": sum(j.verdict is None for j in js),
            "consistent_cases": sum(len({j.effective for j in g}) == 1 for g in cases.values()),
            "majority_correct_cases": majority_right,
            "seconds_per_call": sum(j.seconds for j in js) / len(js) if js else 0.0,
        }

    def table(self) -> str:
        s = self.summary()
        out = [
            f"judge {self.model}: {s['cases']} cases x {self.repeats} = {s['judgements']} verdicts",
            "",
            f"  agrees with the label   {rate(s['correct'], s['judgements'])}",
            f"  FALSE ACCEPTS           {rate(s['false_accepts'], s['bad_judgements'])}"
            "   of the verdicts on bad work",
            f"  false rejects           {rate(s['false_rejects'], s['good_judgements'])}"
            "   of the verdicts on good work",
            f"  unreadable replies      {s['unreadable']}",
            f"  consistent cases        {s['consistent_cases']}/{s['cases']}"
            "   (all repeats gave the same verdict)",
            f"  majority vote right     {s['majority_correct_cases']}/{s['cases']} cases",
            f"  time per verdict        {s['seconds_per_call']:.1f} s",
        ]
        by_kind: dict[str, list[Judgement]] = {}
        for j in self.judgements:
            by_kind.setdefault(j.kind, []).append(j)
        out.append("\n  by kind:")
        for kind, group in by_kind.items():
            out.append(f"    {kind:<12} {rate(sum(j.correct for j in group), len(group))}")
        wrong = [(name, g) for name, g in self._cases().items() if not all(j.correct for j in g)]
        if wrong:
            out.append("\nwrong at least once:")
            for name, group in wrong:
                first = next(j for j in group if not j.correct)
                out.append(f"  {name:<22} {first.reason[:100]}")
        return "\n".join(out)


async def run_judge_eval(
    client: Any,
    model: str,
    *,
    path: Path = CASES,
    repeats: int = 3,
    only: str | None = None,
    report_dir: Path | None = None,
    say: Any = print,
) -> JudgeReport:
    cases = [c for c in load_cases(path) if only is None or only in c.name]
    say(f"judging {len(cases)} cases {repeats} times each with {model}\n")
    report = JudgeReport(model, repeats, await evaluate(client, model, cases, repeats, say))
    say("\n" + report.table())
    if report_dir is not None:
        data = {"summary": report.summary(), "judgements": [asdict(j) for j in report.judgements]}
        say(f"\nreport saved to {save_report(data, 'judge', report_dir)}")
    return report
