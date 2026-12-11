from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class Ctx:
    request_id: str
    log: Any
    run_id: str | None = None

    def bind_run(self, run_id: str) -> "Ctx":
        return replace(self, run_id=run_id, log=self.log.bind(run_id=run_id))
