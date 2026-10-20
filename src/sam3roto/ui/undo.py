"""Undo and redo (PRD 11 undo model, FR-APP-03, decision 0012).

One `QUndoStack` per open project, in memory only, at most `UNDO_LIMIT` steps. A step is a
click or box (`PromptStep`), a propagation (`PropagateStep`) or a layer edit (`LayerStep`).
Steps are pushed once their work is done, so a step's first `redo` (which `QUndoStack.push`
calls) does nothing. Undoing a prompt logs a `remove` line and asks the engine to hide the
mask version it wrote (`job.undo`); redoing it logs the same prompt again and shows the
version again (`job.redo`). The engine requests are queued behind any earlier request, in
order, so the stack and the engine never disagree for long.
"""

from dataclasses import dataclass, replace
from typing import Any, Protocol

from PySide6.QtGui import QUndoCommand

from sam3roto.core.project import ObjectInfo, Project
from sam3roto.core.prompts import PromptKind, PromptLog

UNDO_LIMIT = 100  # decision 0012 item 4


class Host(Protocol):
    """What the steps need from the main window."""

    project: Project | None

    @property
    def log(self) -> PromptLog: ...

    def transform_hash(self) -> str: ...

    def job_request(self, method: str, job: str) -> None: ...  # job.undo / job.redo

    def remove_object(self, obj: str) -> int: ...  # its layer index

    def restore_object(self, info: ObjectInfo, index: int) -> None: ...

    def apply_layers(self, state: dict[str, Any]) -> None: ...

    def prompts_changed(self) -> None: ...


class Step(QUndoCommand):
    """A step whose work is already done when it is pushed."""

    def __init__(self, host: Host, text: str) -> None:
        super().__init__(text)
        self.host = host
        self._pushed = False

    def jobs(self) -> list[str]:
        """Engine jobs whose hidden versions go when this step can no longer be redone."""
        return []

    def redo(self) -> None:
        if not self._pushed:
            self._pushed = True
            return
        self.do()

    def do(self) -> None: ...


@dataclass
class Prompt:
    """One logged click or box."""

    obj: str
    frame: int
    kind: PromptKind
    data: dict[str, Any]
    seq: int


class PromptStep(Step):
    """A click or a box, and the object it created if none was selected."""

    def __init__(
        self, host: Host, prompt: Prompt, job: str, created: ObjectInfo | None = None
    ) -> None:
        names = {"pos_click": "Add point", "neg_click": "Remove point", "box": "Box"}
        super().__init__(host, names.get(prompt.kind, prompt.kind))
        self.prompt = prompt
        self.job = job
        self.created = replace(created) if created is not None else None
        self.index = 0

    def jobs(self) -> list[str]:
        return [self.job]

    def undo(self) -> None:
        self.host.log.remove(self.prompt.seq)
        if self.created is not None:
            self.index = self.host.remove_object(self.created.id)
        self.host.job_request("job.undo", self.job)
        self.host.prompts_changed()

    def do(self) -> None:
        p = self.prompt
        if self.created is not None:
            self.host.restore_object(replace(self.created), self.index)
        self.prompt = replace(
            p,
            seq=self.host.log.append(
                p.frame, p.obj, p.kind, p.data, self.host.transform_hash()
            ).seq,
        )
        self.host.job_request("job.redo", self.job)
        self.host.prompts_changed()


class PropagateStep(Step):
    def __init__(self, host: Host, job: str, text: str) -> None:
        super().__init__(host, text)
        self.job = job

    def jobs(self) -> list[str]:
        return [self.job]

    def undo(self) -> None:
        self.host.job_request("job.undo", self.job)

    def do(self) -> None:
        self.host.job_request("job.redo", self.job)


def layer_state(project: Project) -> dict[str, Any]:
    """What a layer edit can change: names, visibility, lock, layer order."""
    return {
        "objects": {o.id: (o.name, o.visible, o.locked) for o in project.objects},
        "order": list(project.layer_order),
    }


def set_layer_state(project: Project, state: dict[str, Any]) -> None:
    for o in project.objects:
        if o.id in state["objects"]:
            o.name, o.visible, o.locked = state["objects"][o.id]
    known = {o.id for o in project.objects}
    project.layer_order = [i for i in state["order"] if i in known]


class LayerStep(Step):
    """A rename, Show or Lock toggle, or a layer reorder in the object list."""

    def __init__(self, host: Host, before: dict[str, Any], after: dict[str, Any]) -> None:
        super().__init__(host, "Layer edit")
        self.before, self.after = before, after

    def undo(self) -> None:
        self.host.apply_layers(self.before)

    def do(self) -> None:
        self.host.apply_layers(self.after)
