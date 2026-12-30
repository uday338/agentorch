"""Small helpers shared by the evals: honest numbers and saved reports.

The most important one is `interval`. With 40 questions, or 5 runs of a task, a score is a
rough estimate. "60%" from 40 questions really means "somewhere around 45-74%". Printing that
range stops you from celebrating (or panicking about) a difference that is only noise.
"""

import json
import math
import time
from pathlib import Path
from typing import Any

REPORTS = Path("data/evals")


def interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson score interval for a rate: where the true rate probably lies.

    Better than the textbook p ± 1.96·sqrt(p(1-p)/n), which breaks at 0% and 100% (it would
    claim "0 of 5 failed" means a failure rate of exactly 0, with no doubt at all)."""
    if total == 0:
        return 0.0, 1.0
    p = successes / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    low, high = (centre - spread) / (1 + z * z / total), (centre + spread) / (1 + z * z / total)
    return max(0.0, low), min(1.0, high)


def rate(successes: int, total: int) -> str:
    """'7/10  70%  (40-89%)': the count, the rate and its 95% interval."""
    if total == 0:
        return "0/0"
    low, high = interval(successes, total)
    return f"{successes}/{total}  {successes / total:.0%}  ({low:.0%}-{high:.0%})"


def save_report(data: dict[str, Any], prefix: str, folder: Path = REPORTS) -> Path:
    """Save a report as data/evals/<prefix>-<time>.json, so runs can be compared later."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return path
