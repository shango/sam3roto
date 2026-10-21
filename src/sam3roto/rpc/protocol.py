"""JSON-RPC 2.0 messages between UI and engine (PRD 7, RPC transport)."""

from typing import Any, Literal

from pydantic import BaseModel, Field

# PRD 7 error codes, mapped into the JSON-RPC server-error range.
ERROR_CODES = {
    "E_NO_GPU": -32001,
    "E_WEIGHTS": -32002,
    "E_OOM": -32003,
    "E_BUSY": -32004,
    "E_SESSION": -32005,
    "E_INTERNAL": -32006,
    "E_VRAM_BUDGET": -32007,  # PERFORMANCE 9: a job predicted over budget
    "E_PARAMS": -32602,
    "E_METHOD": -32601,
}


class RpcError(Exception):
    def __init__(self, name: str, message: str) -> None:
        super().__init__(f"{name}: {message}")
        self.name = name
        self.message = message

    def to_json(self) -> dict[str, Any]:
        return {
            "code": ERROR_CODES[self.name],
            "message": self.message,
            "data": {"name": self.name},
        }

    @classmethod
    def from_json(cls, err: dict[str, Any]) -> "RpcError":
        return cls(err.get("data", {}).get("name", "E_INTERNAL"), err.get("message", ""))


class SessionOpen(BaseModel):
    project: str
    # Decision 0015 item 2: the frame on screen is cached first, then in to out; with
    # `proxy` the same pass makes the viewer's proxies (PRF-G14), reported as `cached`.
    frame: int | None = None
    in_frame: int | None = None
    out_frame: int | None = None
    proxy: Literal["full", "half", "quarter"] | None = None
    # PRD 12: the engine process's output goes to this file from now on (the project's
    # `logs/engine.log`; one started before any project wrote to the app's logs).
    log: str | None = None
    # Decision 0015 item 6: the reply comes once the frame on screen exists, so prompts
    # work while the pass makes the rest; `wait` (the CLI) waits for every model frame.
    wait: bool = False


class PromptPoints(BaseModel):
    frame: int
    obj: str
    points: list[tuple[float, float]] = Field(min_length=1)  # plate px, all active clicks
    labels: list[int]


class PromptBox(BaseModel):
    frame: int
    obj: str
    box: tuple[float, float, float, float]  # plate px x0, y0, x1, y1


class PromptConcept(BaseModel):
    frame: int
    text: str = Field(min_length=1)
    score_threshold: float = 0.5


class Propagate(BaseModel):
    start: int
    direction: Literal["fwd", "bwd", "both"]
    objs: list[str] | None = None  # None = all unlocked objects
    in_frame: int | None = None  # FR-SEG-07 range; defaults to the shot range
    out_frame: int | None = None


class Cancel(BaseModel):
    job: str


class JobRef(BaseModel):
    """`job.undo`, `job.redo` (decision 0012)."""

    job: str


class JobDiscard(BaseModel):
    """`job.discard` (decision 0012): undone jobs that can no longer be redone."""

    jobs: list[str] = Field(default_factory=list)
    all_undone: bool = False  # every undone job (project opened, or closed)


class ObjectRemove(BaseModel):
    obj: str
    purge: bool = False  # also delete its masks


class Empty(BaseModel):
    pass


class Configure(BaseModel):
    """PERFORMANCE 10: settings by key or PRF ID (schema in `sam3roto.perf`)."""

    settings: dict[str, Any]


PARAMS: dict[str, type[BaseModel]] = {
    "engine.status": Empty,
    "session.open": SessionOpen,
    "prompt.points": PromptPoints,
    "prompt.box": PromptBox,
    "prompt.concept": PromptConcept,
    "propagate": Propagate,
    "cancel": Cancel,
    "job.undo": JobRef,
    "job.redo": JobRef,
    "job.discard": JobDiscard,
    "object.remove": ObjectRemove,
    "session.close": Empty,
    "session.mark_stale": Empty,  # decision 0013: before the UI saves new colour settings
    "engine.shutdown": Empty,  # not in PRD 7; see docs/decisions/0001-engine-shutdown.md
    "engine.capabilities": Empty,  # PERFORMANCE 10
    "engine.configure": Configure,
    "engine.release_gpu": Empty,
}
# Answered on the main thread even while inference runs.
# `engine.configure` only records values; `next_job` ones wait for the next request
# on the worker (FR-PRF-05), so it is safe while a job runs.
IMMEDIATE = {
    "engine.status",
    "cancel",
    "engine.shutdown",
    "engine.capabilities",
    "engine.configure",
}


def request(id_: int, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}}


def notification(method: str, params: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "method": method, "params": params}


def result(id_: int, value: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id_, "result": value}


def error(id_: int | None, err: RpcError) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id_, "error": err.to_json()}
