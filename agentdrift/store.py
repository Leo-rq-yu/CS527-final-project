from __future__ import annotations
from pathlib import Path
from .trace import Trace


class TraceStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, task_id: str, configuration_id: str, run_id: str) -> Path:
        return self.root / task_id / configuration_id / f"{run_id}.json"

    def put(self, trace: Trace) -> Path:
        p = self._path(*trace.key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(trace.to_json(), encoding="utf-8")
        return p

    def get(self, task_id: str, configuration_id: str, run_id: str) -> Trace:
        p = self._path(task_id, configuration_id, run_id)
        return Trace.from_json(p.read_text(encoding="utf-8"))

    def has(self, task_id: str, configuration_id: str, run_id: str) -> bool:
        return self._path(task_id, configuration_id, run_id).exists()

    def list(
        self,
        task_id: str | None = None,
        configuration_id: str | None = None,
    ) -> list[Trace]:
        base = self.root
        if task_id:
            base = base / task_id
            if configuration_id:
                base = base / configuration_id
        if not base.exists():
            return []
        return [Trace.from_json(p.read_text(encoding="utf-8")) for p in base.rglob("*.json")]
