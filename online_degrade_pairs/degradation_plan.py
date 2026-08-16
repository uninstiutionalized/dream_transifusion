from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DegradationPlan:
    """A fully sampled, serializable description of one V2 degradation."""

    pipeline_version: str
    scenario: str
    difficulty: str
    effects: tuple[str, ...]
    parameters: dict[str, Any] = field(default_factory=dict)
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["effects"] = list(self.effects)
        return payload
