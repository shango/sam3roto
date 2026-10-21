"""Engine RPC server and request handling (PRD 7).

The main thread reads requests. `engine.status` and `cancel` are answered there at once;
everything else runs on the single inference worker, one request at a time. The worker
is the only writer of `masks.sqlite`; each frame's masks go in one transaction and are
announced with `mask_ready`.
"""

import logging
import queue
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from sam3roto import __version__
from sam3roto.core.project import Project, project_folder
from sam3roto.core.prompts import PromptLog
from sam3roto.engine.adapter import AdapterOOM, Direction, MaskResult, SamAdapter
from sam3roto.engine.chunking import OVERLAP, plan_windows
from sam3roto.engine.logfile import redirect_output
from sam3roto.io import model_frames
from sam3roto.io.model_frames import ModelFrames
from sam3roto.io.model_input import ColorParams, transform_hash
from sam3roto.io.plate_cache import (
    PROXY_DIVISOR,
    PassJob,
    PassProcess,
    PassThread,
    model_frames_of,
    order,
    proxy_folder,
)
from sam3roto.perf.schema import control, for_mode, keys_for, unavailable
from sam3roto.perf.snapshot import snapshot
from sam3roto.rpc import protocol as P
from sam3roto.rpc.protocol import RpcError
from sam3roto.rpc.transport import Channel
from sam3roto.store import logits as lg
from sam3roto.store.masks import MaskStore

log = logging.getLogger("sam3roto.engine")
Send = Callable[[dict[str, Any]], None]

# Roto engine settings (PERFORMANCE 6.1, 5): what `engine.configure` accepts.
ENGINE_KEYS = keys_for("roto", "engine", "gpu")
# Applied by the adapter (SAM 3.1 model attributes) rather than the engine.
ADAPTER_KEYS = frozenset(
    {
        "detector_batch",
        "concept_threshold",
        "new_object_threshold",
        "recondition_every",
        "hotstart_delay",
    }
)
CLICK_PROMPTS = ("pos_click", "neg_click", "box")  # prompt log kinds a pick-up replays
NOT_YET = {
    "long_edge": "set when the project is created (New project dialog, sam3roto-cli new "
    "--long-edge) and fixed after it (decision 0013 item 5)",
}


class Cancelled(Exception):
    pass


@dataclass
class _Leg:
    """One direction of a propagation job: its objects, where each stops (FR-SEG-06), and
    how far it got. `seed` is where its next window starts; `front` the furthest frame
    already counted in progress."""

    step: int
    end: int
    live: list[str]
    stop: dict[str, int]
    anchors: dict[str, list[int]]
    seed: int
    front: int
    retried: bool = False
    done: bool = False


class _Frames:
    """The open session's model frames while the plate cache pass makes them (decision 0015
    item 6): the pass's report thread adds each one; requests wait for those they need."""

    def __init__(self, mf: ModelFrames, have: set[int]) -> None:
        self.mf = mf
        self.have = have
        self.complete = len(have) == mf.count
        self.error: str | None = None
        self.cv = threading.Condition()

    def add(self, frame: int) -> None:
        with self.cv:
            self.have.add(frame)
            self.cv.notify_all()

    def finish(self) -> None:
        with self.cv:
            self.complete = True
            self.cv.notify_all()

    def fail(self, why: str) -> None:
        with self.cv:
            self.error = why
            self.cv.notify_all()

    def ready(self, frame: int | None = None) -> bool:
        """`frame` exists; with None, every frame."""
        return self.complete or (frame is not None and frame in self.have)

    def wait(self, frame: int | None = None, cancelled: Callable[[], bool] = lambda: False) -> None:
        with self.cv:
            while not self.ready(frame):
                if self.error is not None:
                    raise RpcError("E_INTERNAL", f"could not cache the plate: {self.error}")
                if cancelled():
                    raise Cancelled
                self.cv.wait(0.2)

    def around(self, frame: int, lo: int, hi: int) -> tuple[int, int]:
        """The frames that exist next to `frame` without a gap, inside lo..hi."""
        with self.cv:
            a = b = frame
            while a > lo and a - 1 in self.have:
                a -= 1
            while b < hi and b + 1 in self.have:
                b += 1
        return a, b


class Engine:
    def __init__(
        self,
        adapter: SamAdapter,
        send: Send,
        chunk_len: int = 200,
        mask_threshold: float = 0.5,
        store_logits: bool = True,
        settings: Mapping[str, Any] | None = None,
        frame_pass: str = "thread",
        own_output: bool = False,
        frame_delay: float = 0.0,
    ) -> None:
        """`settings` are `sam3roto.perf` values (PERFORMANCE 10); the explicit
        arguments are the older way to set the same three and lose to `settings`.
        `frame_pass`: where the plate cache pass runs, "process" with SAM 3.1 (its load
        must not wait for the Python lock) or "thread". `own_output`: this process is the
        engine (`python -m sam3roto.engine`), so `session.open`'s `log` moves its output;
        an Engine inside the CLI or a test leaves the process's output alone. `frame_delay`
        (tests) slows the pass by that many seconds a frame."""
        self.adapter = adapter
        self.send = send
        self.frame_pass = frame_pass
        self.frame_delay = frame_delay
        self.own_output = own_output
        self._log: Path | None = None  # where `session.open` last sent the output
        self._pass: PassProcess | PassThread | None = None
        base = {c.key: c.default for c in for_mode("roto") if c.key in ENGINE_KEYS}
        base |= {
            "chunk_len": chunk_len,
            "mask_threshold": mask_threshold,
            "store_logits": store_logits,
        }
        self.settings: dict[str, Any] = base  # current values, recorded with every job
        for k, v in (settings or {}).items():
            c = control(k)
            if c.key in ENGINE_KEYS:
                self.settings[c.key] = c.validate(v)
        self.chunk_len = self.settings["chunk_len"]
        self.mask_threshold = self.settings["mask_threshold"]  # PRF-R09, applied to the logits
        self.store_logits = self.settings["store_logits"]  # PRF-R08
        self.overlap = self.settings.get("chunk_overlap", OVERLAP)  # PRF-R03
        self.oom_policy = self.settings["oom_policy"]  # PRF-R14
        self.pending: dict[str, Any] = {}  # next_job values from engine.configure
        self._pending_lock = threading.Lock()
        self.busy = False
        self.job: str | None = None
        self.cancelled: set[str] = set()
        self.folder: Path | None = None
        self.project: Project | None = None
        self.store: MaskStore | None = None
        self.mf: ModelFrames | None = None
        self.frames: _Frames | None = None  # which model frames exist yet
        self.session: tuple[int, int] | None = None  # plate frames lo..hi
        self.partial = False  # the session holds only the frames made so far (0015 item 6)
        self.seeded: set[str] = set()  # objects the open session knows

    # Helpers --------------------------------------------------------------

    def notify(self, method: str, **params: Any) -> None:
        self.send(P.notification(method, params))

    def _need_session(self) -> tuple[Project, MaskStore, ModelFrames]:
        if self.project is None or self.store is None or self.mf is None:
            raise RpcError("E_SESSION", "no open session")
        return self.project, self.store, self.mf

    def _reload_project(self) -> Project:
        """Re-read the project file; the UI owns it and may have changed locks or objects."""
        assert self.folder is not None
        self.project = Project.load(self.folder)
        return self.project

    def _prompts(self) -> PromptLog:
        assert self.folder is not None
        return PromptLog(self.folder / "prompts.jsonl")

    def _ensure_session(self, lo: int, hi: int) -> None:
        if self.session is not None and self.session[0] <= lo and hi <= self.session[1]:
            return
        _, _, mf = self._need_session()
        if self.session is not None:
            self.adapter.close()
        self.session = None
        self.seeded.clear()
        self.partial = False
        self.adapter.open(model_frames.window(mf, lo, hi), hi - lo + 1)
        self.session = (lo, hi)

    def _session_for(self, frame: int) -> tuple[int, int]:
        """Open a session containing `frame` (the whole shot if it fits in one chunk) and
        return its range. While the model frames are still being made, only those around
        `frame` (decision 0015 item 6); `frame` itself goes next if the pass has not made it
        yet."""
        _, _, mf = self._need_session()
        first, last = mf.first, mf.first + mf.count - 1
        if not first <= frame <= last:
            raise RpcError("E_PARAMS", f"frame {frame} outside {first}-{last}")
        if self.session is not None and self.session[0] <= frame <= self.session[1]:
            return self.session
        hi = min(last, max(first, frame - self.chunk_len // 2) + self.chunk_len - 1)
        lo = max(first, hi - self.chunk_len + 1)
        want = (lo, hi)
        assert self.frames is not None
        need = [frame]
        if hi > lo:  # a one-frame session gives no own-memory mask (decision 0017)
            need.append(frame + 1 if frame < hi else frame - 1)
        for f in need:
            if not self.frames.ready(f) and self._pass is not None:
                self._pass.prioritize(f)
        for f in need:
            self.frames.wait(f)
        if not self.frames.ready():
            lo, hi = self.frames.around(frame, lo, hi)
        self._ensure_session(lo, hi)
        self.partial = (lo, hi) != want
        return lo, hi

    def _idx(self, frame: int) -> int:
        assert self.session is not None
        return frame - self.session[0]

    def _outputs(
        self, results: list[MaskResult]
    ) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
        """Masks, scores and logits to store. PRF-R09: away from 0.5 the mask is the logits
        upsampled to model-frame size and cut at the threshold (decision 0006 item 7)."""
        masks: dict[str, Any] = {}
        scores: dict[str, float] = {}
        logits: dict[str, Any] = {}
        for r in results:
            m = r.mask
            if r.logits is not None and self.mask_threshold != 0.5:
                h, w = r.mask.shape
                m = lg.to_mask(r.logits, h, w, self.mask_threshold)
            masks[r.obj] = m
            if r.score is not None:
                scores[r.obj] = r.score
            if r.logits is not None and self.store_logits:
                logits[r.obj] = r.logits
        return masks, scores, logits

    # Performance settings (PERFORMANCE 10) ----------------------------------------

    def capabilities(self) -> dict[str, Any]:
        """engine.capabilities, with the reason each unusable setting is disabled."""
        caps = self.adapter.capabilities()
        have = set(caps.get("kernels", []))
        caps["unavailable"] = {
            c.key: why
            for c in for_mode("roto")
            if c.key in ENGINE_KEYS
            and (why := unavailable(c, True if c.kind == "bool" else c.default, have))
        }
        return caps

    def configure(self, p: P.Configure) -> dict[str, Any]:
        """engine.configure (FR-PRF-05). `live` values apply now, `next_job` ones at the
        start of the next request (never inside a running job), `restart` ones are
        reported back: the app restarts the engine with them."""
        applied: list[str] = []
        restart: list[str] = []
        rejected: dict[str, str] = {}
        have = set(self.adapter.capabilities().get("kernels", []))
        for name, value in p.settings.items():
            try:
                c = control(name)
            except KeyError:
                rejected[name] = "unknown setting"
                continue
            if c.key not in ENGINE_KEYS:
                rejected[name] = f"not a Roto engine setting ({c.mode}, {c.worker})"
                continue
            if c.key in NOT_YET:
                rejected[name] = NOT_YET[c.key]
                continue
            try:
                v = c.validate(value)
            except ValueError as e:
                rejected[name] = str(e)
                continue
            if why := unavailable(c, v, have):
                rejected[name] = why
                continue
            if c.apply == "restart":
                if v != self.settings.get(c.key):
                    restart.append(c.key)
                continue
            if c.apply == "live":
                self.settings[c.key] = v  # vram_reserve_gb: the cap itself is set at start
            else:
                with self._pending_lock:
                    self.pending[c.key] = v
            applied.append(c.key)
        return {"applied": applied, "needs_restart": restart, "rejected": rejected}

    def apply_pending(self) -> None:
        """Start of a worker request: take the `next_job` values engine.configure queued."""
        with self._pending_lock:
            pending, self.pending = self.pending, {}
        if not pending:
            return
        self.settings |= pending
        self.chunk_len = self.settings["chunk_len"]
        self.mask_threshold = self.settings["mask_threshold"]
        self.store_logits = self.settings["store_logits"]
        self.overlap = self.settings["chunk_overlap"]
        self.oom_policy = self.settings["oom_policy"]
        if tracker := {k: v for k, v in pending.items() if k in ADAPTER_KEYS}:
            self.adapter.configure(tracker)

    def release_gpu(self) -> dict[str, Any]:
        """engine.release_gpu (PRF-G02): free weights and CUDA cache between jobs."""
        self.session_close()
        try:
            self.adapter.release()
        except NotImplementedError as e:
            return {"released": False, "reason": str(e)}
        return {"released": True}

    def _start_job(self, kind: str, params: dict[str, Any]) -> str:
        """A job row with the full settings snapshot (FR-PRF-06), written before it runs."""
        _, store, _ = self._need_session()
        info = self.adapter.info()
        versions = {
            "app": __version__,
            "model": str(info.get("model", "")),
            "gpu": str(info.get("gpu", "")),
        }
        return store.start_job(
            kind, {**params, "settings": snapshot("roto", self.settings, versions)}
        )

    def _check_unlocked(self, obj: str) -> None:
        proj = self._reload_project()
        try:
            if proj.object(obj).locked:
                raise RpcError("E_PARAMS", f"{obj} is locked")
        except KeyError:
            raise RpcError("E_PARAMS", f"unknown object {obj}") from None

    # Methods --------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        return {**self.adapter.info(), "busy": self.busy, "job": self.job}

    def _log_to(self, path: Path) -> None:
        """PRD 12: from here on the engine writes to the project's `logs/engine.log`."""
        if path == self._log:
            return
        log.info("engine log continues in %s", path)
        redirect_output(path)
        self._log = path

    def session_open(self, p: P.SessionOpen) -> dict[str, Any]:
        self.session_close()
        folder = project_folder(Path(p.project))  # the folder or its .s3r file
        if p.log and self.own_output:
            self._log_to(Path(p.log))
        log.info("session open: %s", folder)
        proj = Project.load(folder)
        if proj.color.gain is None:
            raise RpcError("E_SESSION", "project has no exposure gain; create it with the app")
        plate = proj.plate
        params = ColorParams(proj.color.w, proj.color.ev, proj.color.knee, proj.color.long_edge)
        th = transform_hash(
            plate.pattern, plate.first, plate.last, plate.rgb_source, params, proj.color.gain
        )
        model_dir = folder / "cache" / "model_frames" / th
        job = PassJob(
            pattern=plate.pattern,
            first=plate.first,
            last=plate.last,
            rgb_source=plate.rgb_source,
            hold_missing=plate.hold_missing,
            gain=proj.color.gain,
            knee=proj.color.knee,
            long_edge=proj.color.long_edge,
            model_dir=str(model_dir),
            proxy_dir=str(proxy_folder(folder, plate, PROXY_DIVISOR[p.proxy])) if p.proxy else None,
            divisor=PROXY_DIVISOR[p.proxy or "full"],
            start=p.frame,
            lo=p.in_frame,
            hi=p.out_frame,
            delay=self.frame_delay,
        )
        self.job = "build_frames"
        self.frames = self._cache_plate(job, p.wait)
        self.job = None
        mf = self.frames.mf
        self.folder, self.project, self.mf = folder, proj, mf
        self.settings["long_edge"] = proj.color.long_edge  # what the frames really use
        self.store = MaskStore(folder / "masks.sqlite")
        return {
            "frame_count": mf.count,
            "first": mf.first,
            "model_size": [mf.width, mf.height],
            "scale": mf.scale,
            "transform_hash": th,
        }

    def _cache_plate(self, job: PassJob, wait: bool) -> _Frames:
        """Decision 0015 item 2: one pass over the plate, in a child process, makes the model
        frames and the viewer's proxies, reported from a thread (`progress` per model frame,
        `cached` per proxy) until the pass ends or the session closes. Returns once the frame
        on screen exists, so clicks work while the rest is made (item 6); with `wait`, once
        every model frame exists."""
        model_dir = Path(job.model_dir)
        mf = ModelFrames.load(model_dir) or model_frames_of(job)
        shot = range(mf.first, mf.first + mf.count)
        complete = (model_dir / "meta.json").exists()
        frames = _Frames(mf, set(shot) if complete else {f for f in shot if mf.path(f).exists()})
        runner = PassProcess(job) if self.frame_pass == "process" else PassThread(job)
        self._pass = runner

        def forward(event: dict[str, Any]) -> None:
            if "error" in event:
                if frames.complete:  # proxies only: the viewer reads the EXRs instead
                    log.warning("viewer proxies: %s", event["error"])
                else:
                    log.error("model frames: %s", event["error"])
                    frames.fail(event["error"])
            if event.get("proxy"):
                self.notify("cached", frame=event["frame"])
            if event.get("model"):  # announced before a request waiting for it goes on
                self.notify(
                    "progress",
                    job="build_frames",
                    frame=event["frame"],
                    done=len(frames.have) + 1,
                    total=mf.count,
                    fps=0.0,
                )
                frames.add(event["frame"])
            if event.get("model_ready"):
                frames.finish()

        def report() -> None:
            for event in runner:
                forward(event)
            if not frames.complete and frames.error is None:
                frames.fail("the plate cache pass stopped before the model frames")

        threading.Thread(target=report, name="plate-cache-reports", daemon=True).start()
        frames.wait(None if wait else order(job.first, job.last, job.start, job.lo, job.hi)[0])
        return frames

    def session_close(self) -> dict[str, Any]:
        if self._pass is not None:
            self._pass.stop()
            self._pass = None
        if self.session is not None:
            self.adapter.close()
        if self.store is not None:
            self.store.close()
        self.session = None
        self.partial = False
        self.seeded.clear()
        self.folder = self.project = self.store = self.mf = self.frames = None
        return {}

    def session_mark_stale(self) -> dict[str, Any]:
        """Flag every stored mask stale (FR-COL-02, decision 0013): the UI asks before it saves
        new colour settings and reopens the session with the new model frames, so no order of
        writes leaves changed settings with masks that look fresh."""
        _, store, _ = self._need_session()
        return {"marked": store.mark_stale()}

    def _write_prompt_mask(self, frame: int, r: MaskResult, kind: str) -> dict[str, Any]:
        _, store, _ = self._need_session()
        job = self._start_job(kind, {"frame": frame, "obj": r.obj})
        masks, scores, logits = self._outputs([r])
        versions = store.put_frame(frame, masks, "prompt", job, scores, logits)
        store.finish_job(job, "ok")
        self.notify("mask_ready", frame=frame, objs=[r.obj], version=versions[r.obj])
        return {
            "frame": frame,
            "obj": r.obj,
            "version": versions[r.obj],
            "job": job,
            "score": r.score,
            "area": int(masks[r.obj].sum()),  # 0: SAM found nothing (FR-APP-07)
            "seeded": r.seeded,  # a correction, started from the mask on screen (0012 item 3)
        }

    def _base(self, obj: str, frame: int) -> tuple[Any, list[Any]]:
        """The mask a correction on (obj, frame) starts from, with every other object's mask
        on that frame as neighbours (decision 0012 item 3); (None, []) if there is none."""
        _, store, _ = self._need_session()
        rec = store.base(obj, frame)
        if rec is None or not rec.mask.any():
            return None, []
        return rec.mask, [m for o, m in self._masks_at(frame).items() if o != obj]

    def _send_points(
        self, frame: int, obj: str, pts: list[tuple[float, float]], labels: list[int]
    ) -> MaskResult:
        _, _, mf = self._need_session()
        base, neighbours = self._base(obj, frame)
        scaled = [(x * mf.scale, y * mf.scale) for x, y in pts]
        return self.adapter.add_points(self._idx(frame), obj, scaled, labels, base, neighbours)

    def _send_box(self, frame: int, obj: str, box: tuple[float, float, float, float]) -> MaskResult:
        _, _, mf = self._need_session()
        x0, y0, x1, y1 = (v * mf.scale for v in box)
        return self.adapter.add_box(self._idx(frame), obj, (x0, y0, x1, y1))

    def _pick_up(self, obj: str, frame: int | None = None, kind: str = "") -> None:
        """Before a prompt on an object the open session does not hold (a new engine, an
        undo or redo, a new session): replay its active clicks and boxes inside the session
        from the prompt log, writing nothing, so SAM holds what it held before (decision
        0012 item 3). On `frame` only the other kind is replayed; the request sets `kind`."""
        if obj in self.seeded or self.session is None:
            return
        lo, hi = self.session
        held: dict[int, dict[str, Any]] = {}  # frame -> its prompt, kinds in log order
        for pr in self._prompts().active():
            if pr.obj != obj or not lo <= pr.frame <= hi or pr.kind not in CLICK_PROMPTS:
                continue
            h = held.setdefault(pr.frame, {"order": [], "points": [], "labels": []})
            k = "box" if pr.kind == "box" else "points"
            if k not in h["order"]:
                h["order"].append(k)  # the frame's first kind decides whether it has a base
            if k == "box":
                h["box"] = tuple(float(v) for v in pr.data["box"])
            else:
                h["points"].append((float(pr.data["x"]), float(pr.data["y"])))
                h["labels"].append(1 if pr.kind == "pos_click" else 0)
        for f in sorted(held):
            h = held[f]
            for k in h["order"]:
                if f == frame and k == kind:
                    continue
                if k == "box":
                    self._send_box(f, obj, h["box"])
                else:
                    self._send_points(f, obj, h["points"], h["labels"])
        self.seeded.add(obj)

    def prompt_points(self, p: P.PromptPoints) -> dict[str, Any]:
        self._need_session()
        self.apply_pending()
        if len(p.points) != len(p.labels):
            raise RpcError("E_PARAMS", "points and labels differ in length")
        self._check_unlocked(p.obj)
        self._session_for(p.frame)
        self._pick_up(p.obj, p.frame, "points")
        r = self._send_points(p.frame, p.obj, list(p.points), p.labels)
        self.seeded.add(p.obj)
        return self._write_prompt_mask(p.frame, r, "prompt.points")

    def prompt_box(self, p: P.PromptBox) -> dict[str, Any]:
        self._need_session()
        self.apply_pending()
        self._check_unlocked(p.obj)
        self._session_for(p.frame)
        self._pick_up(p.obj, p.frame, "box")
        r = self._send_box(p.frame, p.obj, p.box)
        self.seeded.add(p.obj)
        return self._write_prompt_mask(p.frame, r, "prompt.box")

    def prompt_concept(self, p: P.PromptConcept) -> dict[str, Any]:
        _, store, _ = self._need_session()
        self.apply_pending()
        proj = self._reload_project()
        self._session_for(p.frame)
        results = self.adapter.add_concept(self._idx(p.frame), p.text, p.score_threshold)
        used_ids = {o.id for o in proj.objects}
        used_names = {o.name for o in proj.objects}
        nums = [int(i.removeprefix("obj_")) for i in used_ids]
        nxt = max(nums, default=0) + 1
        n = 1
        added = []
        job = self._start_job("prompt.concept", {"frame": p.frame, "text": p.text})
        renamed = []
        for r in results:
            oid = f"obj_{nxt:04d}"
            nxt += 1
            while f"{p.text}_{n}" in used_names:
                n += 1
            name = f"{p.text}_{n}"
            n += 1
            self.adapter.rename_object(r.obj, oid)
            self.seeded.add(oid)
            renamed.append(MaskResult(oid, r.mask, r.logits, r.score))
            added.append({"id": oid, "name": name})
        masks, scores, logits = self._outputs(renamed)
        versions = store.put_frame(p.frame, masks, "prompt", job, scores, logits) if masks else {}
        store.finish_job(job, "ok")
        if added:
            source = {"kind": "concept", "frame": p.frame, "text": p.text}
            self.notify("objects_added", objs=added, source=source)
            self.notify(
                "mask_ready", frame=p.frame, objs=list(masks), version=max(versions.values())
            )
        return {"objs": added, "job": job}

    def object_remove(self, p: P.ObjectRemove) -> dict[str, Any]:
        _, store, _ = self._need_session()
        if self.session is not None:
            self.adapter.remove_object(p.obj)
        self.seeded.discard(p.obj)
        if p.purge:
            store.delete_object(p.obj)
        return {}

    # Undo and redo (FR-APP-03, decision 0012) ----------------------------------------

    def _forget(self, touched: Mapping[str, list[int]]) -> None:
        """SAM drops the objects a job touched (and so its memory of the frames it tracked
        for them); their next prompt picks them up from the record (`_pick_up`), their next
        propagation restarts them from their stored masks."""
        for obj in touched:
            if self.session is not None:
                self.adapter.remove_object(obj)
            self.seeded.discard(obj)

    def _announce(self, touched: Mapping[str, list[int]]) -> None:
        """`mask_ready` for every frame whose current masks changed, with the version now
        current there (0 when nothing is left)."""
        _, store, _ = self._need_session()
        by_frame: dict[int, list[str]] = {}
        for obj, frames in touched.items():
            for f in frames:
                by_frame.setdefault(f, []).append(obj)
        for f in sorted(by_frame):
            objs = by_frame[f]
            versions = [rec.version for o in objs if (rec := store.get(o, f)) is not None]
            self.notify("mask_ready", frame=f, objs=objs, version=max(versions, default=0))

    def _job_change(self, job: str, redo: bool) -> dict[str, Any]:
        _, store, _ = self._need_session()
        try:
            touched = store.redo_job(job) if redo else store.undo_job(job)
        except KeyError:
            raise RpcError("E_PARAMS", f"unknown job {job}") from None
        except ValueError as e:
            raise RpcError("E_PARAMS", str(e)) from None
        self._forget(touched)
        self._announce(touched)
        return {"job": job, "objs": touched}

    def job_undo(self, p: P.JobRef) -> dict[str, Any]:
        """Hide the job's mask versions (the UI has logged the undo of its prompt first)."""
        return self._job_change(p.job, redo=False)

    def job_redo(self, p: P.JobRef) -> dict[str, Any]:
        """Show an undone job's versions again (the UI has logged its prompt again)."""
        return self._job_change(p.job, redo=True)

    def job_discard(self, p: P.JobDiscard) -> dict[str, Any]:
        """Delete undone jobs' versions for good; they can no longer be redone."""
        _, store, _ = self._need_session()
        for job in p.jobs:  # check them all before deleting anything
            status = store.job_status(job)
            if status is None:
                raise RpcError("E_PARAMS", f"unknown job {job}")
            if status not in ("undone", "discarded"):
                raise RpcError("E_PARAMS", f"job {job} is {status}: only undone jobs")
        done = store.discard_undone() if p.all_undone else []
        for job in p.jobs:
            if store.job_status(job) == "undone":
                store.discard_job(job)
                done.append(job)
        return {"discarded": done}

    def propagate(self, p: P.Propagate, reply: Callable[[Any], None]) -> None:
        _, store, mf = self._need_session()
        self.apply_pending()
        proj = self._reload_project()
        first, last = mf.first, mf.first + mf.count - 1
        in_f = max(first, p.in_frame if p.in_frame is not None else first)
        out_f = min(last, p.out_frame if p.out_frame is not None else last)
        if not in_f <= p.start <= out_f:
            raise RpcError("E_PARAMS", f"start {p.start} outside in/out {in_f}-{out_f}")
        locked = {o.id for o in proj.objects if o.locked}
        objs = [o for o in (p.objs or [o.id for o in proj.objects]) if o not in locked]
        objs = [o for o in objs if store.get(o, p.start) is not None]
        job = self._start_job("propagate", p.model_dump())
        self.job = job
        reply({"job": job})
        legs = []
        if p.direction in ("fwd", "both"):
            legs.append((p.start, out_f))
        if p.direction in ("bwd", "both"):
            legs.append((p.start, in_f))
        prompts = self._prompts()
        anchors = {o: prompts.anchors(o) for o in objs}
        concepts = {o: prompts.concept(o) for o in objs}
        status, err = "ok", None
        progress = {"done": 0, "total": sum(abs(e - s) for s, e in legs), "t0": time.monotonic()}
        try:
            assert self.frames is not None  # decision 0015 item 6: every model frame first
            self.frames.wait(cancelled=lambda: job in self.cancelled)
            progress["t0"] = time.monotonic()
            if self.partial:
                self._whole_session(p.start, objs)
            runs = [self._leg(s, e, objs, anchors, progress) for s, e in legs if s != e and objs]
            runs = [r for r in runs if r is not None]
            # Decision 0010 item 2: a leg that starts inside the open session (the one the
            # prompts were made in) runs its first window there before any leg moves the
            # session on, so SAM continues from its own memory in both directions instead
            # of restarting from the stored masks.
            for r in runs:
                self._run_leg(job, r, concepts, progress, first_in_session=True)
            for r in runs:
                self._run_leg(job, r, concepts, progress)
        except Cancelled:
            status = "cancelled"
        except RpcError as ex:
            status, err = "failed", ex.to_json()
        except Exception as ex:
            log.exception("propagate failed")
            status, err = "failed", RpcError("E_INTERNAL", str(ex)).to_json()
        finally:
            store.finish_job(job, status)
            self.cancelled.discard(job)
            self.job = None
        self.notify("job_done", job=job, status=status, error=err)

    def _whole_session(self, start: int, objs: list[str]) -> None:
        """A session opened while the model frames were being made holds only those around
        its last prompt (decision 0015 item 6). A propagation gets the full window at its
        start instead, with the artist's prompts there replayed, so its first window
        continues from them (decision 0010 item 2) rather than from the stored masks."""
        self.adapter.close()
        self.session = None
        self.seeded.clear()
        lo, hi = self._session_for(start)
        prompted = {
            p.obj
            for p in self._prompts().active()
            if p.kind in CLICK_PROMPTS and lo <= p.frame <= hi
        }
        for o in objs:
            if o in prompted:
                self._pick_up(o)

    def _leg(
        self,
        start: int,
        end: int,
        objs: list[str],
        anchors: dict[str, list[int]],
        progress: dict[str, float],
    ) -> "_Leg | None":
        """One direction of a propagation, or None if no object moves in it."""
        step = 1 if end > start else -1
        # FR-SEG-06: each object stops before its next anchor in this direction.
        stop: dict[str, int] = {}
        for o in objs:
            ahead = [a for a in anchors[o] if (a - start) * step > 0 and (end - a) * step >= 0]
            stop[o] = (min(ahead, key=lambda a: abs(a - start)) - step) if ahead else end
        live = [o for o in objs if (stop[o] - start) * step > 0]
        leg_end = max((stop[o] for o in live), key=lambda f: (f - start) * step, default=start)
        # Progress counts each frame once per pass, overlaps once.
        progress["total"] -= abs(end - leg_end)
        if not live:
            return None
        return _Leg(step, leg_end, live, stop, anchors, seed=start, front=start)

    def _session_window(self, leg: "_Leg") -> tuple[int, int] | None:
        """`leg`'s next window if it starts inside the open session, clipped to it; None
        when there is no such window longer than the overlap."""
        s = self.session
        if s is None or not s[0] <= leg.seed <= s[1]:
            return None
        edge = s[1] if leg.step == 1 else s[0]
        if (leg.end - edge) * leg.step <= 0:
            return leg.seed, leg.end
        if abs(edge - leg.seed) + 1 <= self.overlap:
            return None
        return leg.seed, edge

    def _run_leg(
        self,
        job: str,
        leg: "_Leg",
        concepts: dict[str, str | None],
        progress: dict[str, float],
        first_in_session: bool = False,
    ) -> None:
        """Run `leg` from its seed to its end, or with `first_in_session` only its next
        window inside the open session (decision 0010 item 2)."""
        while not leg.done:
            if first_in_session:
                w = self._session_window(leg)
                windows = [] if w is None else [w]
            else:
                windows = plan_windows(leg.seed, leg.end, self.chunk_len, self.overlap)
            try:
                for ws, we in windows:
                    leg.seed = self._run_window(job, ws, we, leg, concepts, progress)
                    if we == leg.end:
                        leg.done = True
                    elif first_in_session:
                        leg.seed = we - leg.step * (self.overlap - 1)  # the next window's seed
                return
            except AdapterOOM:
                self.adapter.close()
                self.session = None
                self.seeded.clear()
                # PRF-R14: halve once ("halve then split" splits objects into more
                # groups with M3; until then it halves too), or fail at once.
                if (
                    leg.retried
                    or self.oom_policy == "fail_fast"
                    or self.chunk_len // 2 <= self.overlap
                ):
                    raise RpcError("E_OOM", "out of GPU memory after retry") from None
                leg.retried = True
                self.chunk_len //= 2
                self.notify("log", level="warning", message=f"OOM, chunk_len -> {self.chunk_len}")
                if first_in_session:
                    return  # the session is gone; the leg goes on in the second round

    def _masks_at(self, frame: int) -> dict[str, Any]:
        """Every project object's current mask on `frame` (decision 0010 item 1)."""
        proj, store, _ = self._need_session()
        out = {}
        for o in proj.objects:
            rec = store.get(o.id, frame)
            if rec is not None:
                out[o.id] = rec.mask
        return out

    def _run_window(
        self,
        job: str,
        ws: int,
        we: int,
        leg: "_Leg",
        concepts: dict[str, str | None],
        progress: dict[str, float],
    ) -> int:
        """Propagate one window, one adapter pass per object group (decision 0007).
        Returns the last frame every pass finished (the retry seed). Objects the open
        session does not know restart from their stored masks, with every other object's
        mask on that frame as neighbours (decision 0010 item 1)."""
        _, store, _ = self._need_session()
        step, stop = leg.step, leg.stop
        self._ensure_session(min(ws, we), max(ws, we))
        objs = []
        at_ws: dict[str, Any] | None = None
        for o in leg.live:
            if (stop[o] - ws) * step <= 0:
                continue  # already finished in an earlier window
            if o not in self.seeded:
                rec = store.get(o, ws)
                if rec is None:
                    continue
                if at_ws is None:
                    at_ws = self._masks_at(ws)
                neighbours = [m for other, m in at_ws.items() if other != o]
                self.adapter.add_mask(self._idx(ws), o, rec.mask, concepts[o], neighbours)
                self.seeded.add(o)
            objs.append(o)
        if not objs:
            return ws
        done, front = we, leg.front
        reached = front
        for k, group in enumerate(self.adapter.passes(objs)):
            # A pass ends at its furthest object stop inside the window; ending the pass
            # by range rather than by breaking out keeps the adapter's generator intact.
            end = max((min(stop[o], we) if step == 1 else max(stop[o], we)) for o in group)
            end = end if (end - ws) * step > 0 else ws
            if k:
                progress["total"] += max(0, (end - front) * step)
            last = self._run_pass(job, ws, end, group, stop, leg.anchors, progress, front)
            done = min(done, last) if step == 1 else max(done, last)
            reached = max(reached, last) if step == 1 else min(reached, last)
        leg.front = reached
        return done

    def _run_pass(
        self,
        job: str,
        ws: int,
        end: int,
        objs: list[str],
        stop: dict[str, int],
        anchors: dict[str, list[int]],
        progress: dict[str, float],
        front: int,
    ) -> int:
        """One adapter pass over ws..end; returns the last frame it finished. Frames up to
        `front` were counted in progress by an earlier window."""
        _, store, _ = self._need_session()
        step = 1 if end >= ws else -1
        last_done = ws
        if end == ws:
            return last_done
        direction: Direction = "fwd" if step == 1 else "bwd"
        for fm in self.adapter.propagate(self._idx(ws), self._idx(end), direction, objs):
            if job in self.cancelled:
                raise Cancelled
            assert self.session is not None
            f = self.session[0] + fm.frame
            if f == ws:
                continue  # the seed frame is never rewritten
            keep = [
                r
                for r in fm.masks
                if r.obj in objs and (stop[r.obj] - f) * step >= 0 and f not in anchors[r.obj]
            ]
            if keep:
                masks, scores, logits = self._outputs(keep)
                v = store.put_frame(f, masks, "propagate", job, scores, logits)
                self.notify("mask_ready", frame=f, objs=list(masks), version=max(v.values()))
            last_done = f
            if (f - front) * step <= 0:
                continue  # overlap frame, counted when an earlier window reached it
            progress["done"] += 1
            elapsed = time.monotonic() - progress["t0"]
            self.notify(
                "progress",
                job=job,
                frame=f,
                done=int(progress["done"]),
                total=int(progress["total"]),
                fps=round(progress["done"] / elapsed, 2) if elapsed > 0 else 0.0,
            )
        return last_done


def serve(channel: Channel, engine: Engine) -> None:
    """Run until the client disconnects."""
    work: queue.Queue[tuple[int, str, BaseModel] | None] = queue.Queue()

    def reply_ok(rid: int, value: Any) -> None:
        channel.send(P.result(rid, value))

    def worker() -> None:
        while (item := work.get()) is not None:
            rid, method, params = item
            replied = False

            def reply(value: Any, rid: int = rid) -> None:
                nonlocal replied
                replied = True
                reply_ok(rid, value)

            try:
                if method == "propagate":
                    engine.propagate(params, reply)  # type: ignore[arg-type]
                else:
                    reply(dispatch(engine, method, params))
            except RpcError as e:
                if not replied:
                    channel.send(P.error(rid, e))
            except Exception as e:
                log.error("%s failed: %s", method, traceback.format_exc())
                if not replied:
                    channel.send(P.error(rid, RpcError("E_INTERNAL", str(e))))
            finally:
                engine.busy = False

    t = threading.Thread(target=worker, name="inference", daemon=True)
    t.start()
    try:
        while True:
            try:
                msg = channel.recv()
            except (EOFError, OSError):
                break
            rid: int = msg.get("id", 0)
            method: str = msg.get("method", "")
            try:
                if method not in P.PARAMS:
                    raise RpcError("E_METHOD", f"unknown method {method!r}")
                try:
                    params = P.PARAMS[method].model_validate(msg.get("params") or {})
                except ValidationError as e:
                    raise RpcError("E_PARAMS", str(e)) from None
                if method == "engine.status":
                    reply_ok(rid, engine.status())
                elif method == "cancel":
                    engine.cancelled.add(params.job)  # type: ignore[attr-defined]
                    reply_ok(rid, {})
                elif method == "engine.capabilities":
                    reply_ok(rid, engine.capabilities())
                elif method == "engine.configure":
                    reply_ok(rid, engine.configure(params))  # type: ignore[arg-type]
                elif method == "engine.shutdown":
                    if engine.job:
                        engine.cancelled.add(engine.job)
                    reply_ok(rid, {})
                    break
                elif engine.busy:
                    raise RpcError("E_BUSY", f"inference running ({engine.job})")
                else:
                    engine.busy = True
                    work.put((rid, method, params))
            except RpcError as e:
                channel.send(P.error(rid, e))
    finally:
        work.put(None)
        t.join(timeout=5)
        engine.session_close()
        channel.close()


def dispatch(engine: Engine, method: str, params: BaseModel) -> Any:
    handlers: dict[str, Callable[[Any], Any]] = {
        "session.open": engine.session_open,
        "prompt.points": engine.prompt_points,
        "prompt.box": engine.prompt_box,
        "prompt.concept": engine.prompt_concept,
        "object.remove": engine.object_remove,
        "job.undo": engine.job_undo,
        "job.redo": engine.job_redo,
        "job.discard": engine.job_discard,
        "session.close": lambda _: engine.session_close(),
        "session.mark_stale": lambda _: engine.session_mark_stale(),
        "engine.release_gpu": lambda _: engine.release_gpu(),
    }
    return handlers[method](params)
