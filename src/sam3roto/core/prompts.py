"""Append-only prompt log, `prompts.jsonl` (PRD 8).

Coordinates are plate pixels, origin top-left, y down. Undo appends a `remove` line that
references the undone `seq`; the log is never rewritten.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

PromptKind = Literal["pos_click", "neg_click", "box", "concept", "remove"]
KINDS: tuple[str, ...] = ("pos_click", "neg_click", "box", "concept", "remove")


@dataclass(frozen=True)
class Prompt:
    seq: int
    t: str
    frame: int
    obj: str | None  # None for a concept prompt before instances are assigned
    kind: PromptKind
    data: dict[str, Any] = field(default_factory=dict)
    transform_hash: str = ""


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class PromptLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: list[Prompt] = []
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.entries.append(Prompt(**json.loads(line)))

    def append(
        self,
        frame: int,
        obj: str | None,
        kind: PromptKind,
        data: dict[str, Any] | None = None,
        transform_hash: str = "",
    ) -> Prompt:
        if kind not in KINDS:
            raise ValueError(f"unknown prompt kind {kind!r}")
        seq = self.entries[-1].seq + 1 if self.entries else 1
        p = Prompt(seq, _now(), frame, obj, kind, data or {}, transform_hash)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.entries.append(p)
        return p

    def remove(self, seq: int) -> Prompt:
        target = next((p for p in self.entries if p.seq == seq), None)
        if target is None or target.kind == "remove":
            raise KeyError(f"no prompt with seq {seq}")
        return self.append(target.frame, target.obj, "remove", {"seq": seq})

    def active(self) -> list[Prompt]:
        """Prompts that have not been removed, in log order (replayable)."""
        removed = {p.data["seq"] for p in self.entries if p.kind == "remove"}
        return [p for p in self.entries if p.kind != "remove" and p.seq not in removed]

    def anchors(self, obj: str) -> list[int]:
        """Sorted frames where `obj` has an active user prompt (PRD 7, Anchors)."""
        return sorted({p.frame for p in self.active() if p.obj == obj})

    def concept(self, obj: str) -> str | None:
        """Text of the concept prompt that created `obj`, while it has no active click or
        box prompt; None otherwise. Such objects are tracked by SAM 3.1's detector pass and
        restart a window by re-running that text (decision 0007)."""
        mine = [p for p in self.active() if p.obj == obj]
        if any(p.kind in ("pos_click", "neg_click", "box") for p in mine):
            return None
        texts = [p.data.get("text") for p in mine if p.kind == "concept"]
        return texts[-1] if texts and texts[-1] else None
