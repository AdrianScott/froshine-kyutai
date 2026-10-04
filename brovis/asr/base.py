from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(slots=True)
class AsrEvent:
    text: str
    is_final: bool = True
    confidence: float | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class AsrBackend(Protocol):
    name: str

    def transcribe_file(self, path: str) -> AsrEvent:
        raise NotImplementedError
