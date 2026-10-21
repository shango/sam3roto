# pyright: reportMissingImports=false
"""SAM 3.1 adapter (Windows + CUDA): BUILD_PLAN B3, decisions 0006 and 0007.

Follows `docs/sam3_api_notes.md`. Only this module and `sam3_compat` import torch and
sam3, and sam3 only through `sam3_compat.load_model_builder` (import shims and fixes).

How SAM 3.1 is driven (decision 0007):

- Objects belong to groups. A text group holds the objects one text prompt found; they
  are tracked by the detector pass. The click group holds clicked, boxed and seeded
  objects; they are tracked by the tracker-only pass. SAM 3.1 cannot mix the two in one
  pass, so `passes` splits a propagation into one pass per group, and the upstream
  session is rebuilt from this adapter's own record of prompts whenever it switches
  group. Nothing is ever removed from a detector session (removal desyncs upstream's
  per-object bookkeeping and crashes the next detector pass); unwanted detections are
  just not reported.
- A box is sent to the tracker as two corner points (labels 2 and 3), so it means "this
  object" and does not reset the session (upstream's box prompt is a detector exemplar).
- Window restarts: a text group re-runs its text on the restart frame and matches
  detections to the carried masks; a click object is seeded by interior clicks, a
  negative click inside each nearby neighbouring object (decision 0010), and correction
  clicks (`engine.seeding`).
- Upstream's predictor enters bf16 autocast in its constructor, which is thread-local.
  Inference runs on the engine's worker thread, so every call here enters autocast and
  inference mode itself.
- Logits are captured where upstream makes masks (click, tracker pass, detector pass) and
  returned at their native 288x288.
- A prompt's mask is the frame tracked from its own memory alone (decision 0017):
  upstream decodes a prompted frame from the bare image features and gets unsure with
  more clicks, while frames tracked from that output's memory come out clean. Corrections
  (prompts seeded from the mask on screen) keep the click output, which the step would
  pull back towards the tracked mask.
"""

import logging
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sam3roto.core.weights import default_weights, verify
from sam3roto.engine.adapter import AdapterOOM, Direction, FrameMasks, MaskResult
from sam3roto.engine.sam3_compat import load_model_builder
from sam3roto.engine.seeding import (
    NEIGHBOUR_MARGIN,
    correction_click,
    interior_radii,
    keep_seed_clicks,
    mask_iou,
    match_detections,
    neighbour_clicks,
    seed_points,
)
from sam3roto.rpc.protocol import RpcError
from sam3roto.store import logits as lg

log = logging.getLogger("sam3roto.engine.sam3")

MODEL_NAME = "sam3.1"
SEED_ROUNDS = 4  # correction clicks after the seed clicks, at most
SEED_IOU = 0.98  # stop correcting once the restart frame matches this well


@dataclass(frozen=True)
class Sam31Settings:
    """Engine-side SAM 3.1 settings. Defaults are the PERFORMANCE 6.1 Balanced values;
    `from_perf` fills them from `sam3roto.perf` settings at engine start, and
    `Sam31Adapter.configure` updates the `next_job` ones."""

    weights: Path | None = None  # default %LOCALAPPDATA%\SAM3Roto\models
    verify_sha: bool = True
    vram_reserve_gb: float = 1.5  # PRF-G04
    det_batch: int = 4  # PRF-R16
    score_threshold_detection: float = 0.4  # PRF-R10
    new_det_thresh: float = 0.65  # PRF-R11
    recondition_every_nth_frame: int = 16  # PRF-R12
    hotstart_delay: int = 15  # PRF-R13
    max_num_objects: int = 16  # PRF-R04
    multiplex_count: int = 16  # PRF-R05
    warm_up: bool = True  # decision 0006 item 8

    @classmethod
    def from_perf(cls, settings: Mapping[str, Any]) -> "Sam31Settings":
        """From `sam3roto.perf` keys; keys it does not use are ignored."""
        known = {k: settings[k] for k in _PERF_KEYS if k in settings}
        return cls(**{_PERF_KEYS[k]: v for k, v in known.items()})


# sam3roto.perf key -> Sam31Settings field. The first five are `next_job` (configure).
_PERF_KEYS = {
    "detector_batch": "det_batch",
    "concept_threshold": "score_threshold_detection",
    "new_object_threshold": "new_det_thresh",
    "recondition_every": "recondition_every_nth_frame",
    "hotstart_delay": "hotstart_delay",
    "max_objects": "max_num_objects",
    "multiplex_count": "multiplex_count",
    "vram_reserve_gb": "vram_reserve_gb",
}
_NEXT_JOB = (
    "detector_batch",
    "concept_threshold",
    "new_object_threshold",
    "recondition_every",
    "hotstart_delay",
)


@dataclass
class _Prompt:
    """One click-group object's prompt on one frame, model-frame pixels: the box, the
    seed clicks that reproduce a stored mask (a window restart, or the mask a correction
    starts from, decision 0012 item 3) and the artist's clicks, sent in that order."""

    box: tuple[float, float, float, float] | None = None
    points: list[tuple[float, float]] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    seed_points: list[tuple[float, float]] = field(default_factory=list)
    seed_labels: list[int] = field(default_factory=list)
    seed_radii: list[float] = field(default_factory=list)  # `keep_seed_clicks`


@dataclass
class _Seed:
    """A pending restart of a click object from its mask on `frame`, with the other
    objects' masks on that frame (decision 0010 item 1)."""

    frame: int
    mask: np.ndarray
    neighbours: list[np.ndarray] = field(default_factory=list)


@dataclass
class _ClickObj:
    prompts: dict[int, _Prompt] = field(default_factory=dict)
    seeds: list[_Seed] = field(default_factory=list)


@dataclass
class _Text:
    """A text group: `text` runs on session frame `frame`; `masks` are the group's objects
    and their masks on that frame (detections, or carried masks for a window restart)."""

    text: str
    frame: int
    masks: dict[str, np.ndarray]
    resolved: bool = True  # carried masks already matched to detections
    # Neighbours of carried objects, kept for an object that falls back to clicks.
    neighbours: dict[str, list[np.ndarray]] = field(default_factory=dict)


class _LogitsTap:
    """Per-object low-resolution logits, collected where SAM 3.1 makes its masks."""

    def __init__(self, model: Any) -> None:
        self.frames: dict[int, dict[int, np.ndarray]] = {}
        tracker = model.tracker
        points = tracker.add_new_points
        one_frame = model._propogate_tracker_one_frame_local_gpu
        build = model.build_outputs

        def add_new_points(*a: Any, **kw: Any) -> Any:
            # The multiplex tracker returns None for the low-res masks; the clicked
            # object's logits are in its per-object outputs for this frame.
            out = points(*a, **kw)
            frame_idx, obj_id, st = out[0], kw["obj_id"], kw["inference_state"]
            per = st["output_dict_per_obj"].get(st["obj_id_to_idx"].get(obj_id), {})
            for key in ("cond_frame_outputs", "non_cond_frame_outputs"):
                o = per.get(key, {}).get(frame_idx)
                if o is not None and o.get("pred_masks") is not None:
                    self._put(frame_idx, [obj_id], o["pred_masks"])
                    break
            return out

        def propagate_one_frame(*a: Any, **kw: Any) -> Any:
            out = one_frame(*a, **kw)
            obj_ids, low_res, _ = out
            self._put(kw["frame_idx"], obj_ids, low_res)
            return out

        def build_outputs(**kw: Any) -> Any:
            # Same id order as upstream build_outputs (single GPU): existing masklets,
            # then this frame's new detections.
            meta = kw["tracker_metadata_prev"]
            plan = kw["sam2_update_plan"]
            self._put(
                kw["frame_idx"], list(meta["obj_ids_all_gpu"]), kw["tracker_low_res_masks_global"]
            )
            new = plan["new_det_fa_inds"]
            if len(new):
                import torch

                masks = kw["det_out"]["mask"][torch.from_numpy(new)]
                self._put(kw["frame_idx"], list(plan["new_det_obj_ids"]), masks)
            return build(**kw)

        # Instance attributes shadow the methods (the tracker wrapper proxies the rest).
        tracker.add_new_points = add_new_points
        model._propogate_tracker_one_frame_local_gpu = propagate_one_frame
        model.build_outputs = build_outputs

    def _put(self, frame_idx: int, obj_ids: Any, low_res: Any) -> None:
        if low_res is None or len(obj_ids) == 0:
            return
        a = low_res.detach().float()
        while a.dim() > 3:
            a = a[:, 0]
        if a.dim() == 2:
            a = a[None]
        a = a.cpu().numpy().astype(np.float16)
        slot = self.frames.setdefault(int(frame_idx), {})
        for i, obj_id in enumerate(obj_ids):
            if i < len(a):
                slot[int(obj_id)] = a[i]

    def take(self, frame_idx: int) -> dict[int, np.ndarray]:
        return self.frames.pop(frame_idx, {})

    def clear(self) -> None:
        self.frames.clear()


class Sam31Adapter:
    """`SamAdapter` on SAM 3.1 (multiplex). The model loads on a background thread; every
    method except `info` waits for it."""

    def __init__(self, settings: Sam31Settings | None = None) -> None:
        self.s = settings or Sam31Settings()
        self.predictor: Any = None
        self.tap: _LogitsTap | None = None
        self.gpu = ""
        self._error: BaseException | None = None
        self._load_t0 = time.monotonic()
        self._load_s: float | None = None  # from the engine's start to ready, warm-up included
        self._loader = threading.Thread(target=self._load, name="sam31-load", daemon=True)
        self._loader.start()
        self.sid: str | None = None
        self.h = self.w = self.n = 0
        self._texts: list[_Text] = []
        self._clicks: dict[str, _ClickObj] = {}
        self._loaded: tuple[str, int] | None = None  # ("text", i) or ("click", 0)
        self._fresh = False  # loaded text group has not propagated yet
        self._up: dict[str, int] = {}  # app object -> upstream id in the loaded group
        self._keys = 0

    # Loading ----------------------------------------------------------------

    def _load(self) -> None:
        try:
            import torch

            if not torch.cuda.is_available():
                raise RpcError("E_NO_GPU", "CUDA is not available")
            self.gpu = torch.cuda.get_device_name(0)
            path = self.s.weights or default_weights()
            if not path.is_file():
                raise RpcError("E_WEIGHTS", f"SAM 3.1 weights not found: {path}")
            if self.s.verify_sha and not verify(path).ok:  # hash cached by size and mtime
                raise RpcError("E_WEIGHTS", f"SAM 3.1 weights hash mismatch: {path}")
            # PRF-G04: cap PyTorch below the free memory so running out is a clean
            # OutOfMemoryError, never a spill into system RAM (Windows driver, B2).
            free, total = torch.cuda.mem_get_info()
            cap = free - int(self.s.vram_reserve_gb * 2**30)
            if cap <= 0:
                raise RpcError("E_OOM", f"only {free / 2**30:.1f} GB free on {self.gpu}")
            torch.cuda.set_per_process_memory_fraction(cap / total)
            builder = load_model_builder()
            t0 = time.perf_counter()
            # Built outside inference mode, as upstream does: weights stay normal tensors.
            self.predictor = builder.build_sam3_multiplex_video_predictor(
                checkpoint_path=str(path),  # never None: None downloads from the hub
                max_num_objects=self.s.max_num_objects,
                multiplex_count=self.s.multiplex_count,
                use_fa3=False,
                compile=False,
                warm_up=False,
            )
            self._configure_detector()
            self.tap = _LogitsTap(self.predictor.model)
            log.info("SAM 3.1 loaded in %.1f s on %s", time.perf_counter() - t0, self.gpu)
            if self.s.warm_up:
                self._warm_up()
            self._load_s = time.monotonic() - self._load_t0
        except ImportError as e:  # a broken install, not a broken GPU: say which
            self._error = RpcError(
                "E_NO_GPU", f"PyTorch or SAM 3 is missing from the engine runtime ({e})"
            )
            log.error("SAM 3.1 load failed: %s", e)
        except BaseException as e:
            self._error = e
            log.error("SAM 3.1 load failed: %s", e)

    def _configure_detector(self) -> None:
        """PRF-R10 to R13 and R16: plain attributes the 3.1 builder hardcodes."""
        m = self.predictor.model
        m.batched_grounding_batch_size = self.s.det_batch
        m.score_threshold_detection = self.s.score_threshold_detection
        m.new_det_thresh = self.s.new_det_thresh
        m.recondition_every_nth_frame = self.s.recondition_every_nth_frame
        m.hotstart_delay = self.s.hotstart_delay

    def _warm_up(self) -> None:
        """One throwaway click so the artist's first click is not the slow one (NFR-03)."""
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="sam3roto_warmup_") as d:
            img = np.full((576, 1024, 3), 96, np.uint8)
            cv2.rectangle(img, (400, 200), (620, 380), (220, 220, 220), -1)
            for i in range(2):
                cv2.imwrite(str(Path(d) / f"{i:05d}.jpg"), img)
            with self._ctx():
                sid = self._req(type="start_session", resource_path=d)["session_id"]
                try:
                    self._req(
                        type="add_prompt",
                        session_id=sid,
                        frame_index=0,
                        points=[[0.5, 0.5]],
                        point_labels=[1],
                        obj_id=0,
                    )
                finally:
                    self._req(type="close_session", session_id=sid)
        assert self.tap is not None
        self.tap.clear()
        log.info("SAM 3.1 warm-up %.2f s", time.perf_counter() - t0)

    def _ready(self) -> None:
        self._loader.join()
        if self._error is not None:
            raise self._error

    @contextmanager
    def _ctx(self) -> Iterator[None]:
        import torch

        try:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                yield
        except torch.OutOfMemoryError as e:
            raise AdapterOOM(str(e)) from e

    def _req(self, **r: Any) -> dict[str, Any]:
        return self.predictor.handle_request(r)

    def capabilities(self) -> dict[str, Any]:
        """PERFORMANCE 10. Reads the device, never waits for the model load. The driver
        version is not available through torch; B5a adds it."""
        import importlib.util

        import torch

        props = torch.cuda.get_device_properties(0)
        triton = importlib.util.find_spec("triton") is not None
        return {
            "gpu": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "vram_total_gb": round(props.total_memory / 2**30, 2),
            "torch": torch.__version__,
            "cuda": torch.version.cuda or "",
            "kernels": ["triton"] if triton else [],  # no FA3: it needs sm_90
            "precisions": ["bfloat16", "float16", "float32"],
            "compile_available": triton,
        }

    def configure(self, settings: dict[str, Any]) -> None:
        for key in _NEXT_JOB:
            if key in settings:
                setattr(self.s, _PERF_KEYS[key], settings[key])
        self._ready()  # applied after the load, never halfway through it
        self._configure_detector()

    def release(self) -> None:
        raise NotImplementedError(
            "releasing the GPU inside a running engine comes with the arbiter (B5a)"
        )

    def info(self) -> dict[str, object]:
        out: dict[str, object] = {"model": MODEL_NAME, "gpu": self.gpu}
        if self._loader.is_alive():  # the app estimates the time left (decision 0015)
            out |= {"state": "loading", "loading_s": time.monotonic() - self._load_t0}
        elif self._error is not None:
            out["state"] = "error"
            out["error"] = str(self._error)
        else:
            import torch

            free, total = torch.cuda.mem_get_info()
            out |= {"state": "ready", "vram_used": total - free, "vram_total": total}
            if self._load_s is not None:
                out["load_s"] = self._load_s
        return out

    # Session ----------------------------------------------------------------

    def _state(self) -> dict[str, Any]:
        assert self.sid is not None
        return self.predictor._all_inference_states[self.sid]["state"]

    def open(self, frames_dir: Path, frame_count: int) -> None:
        self._ready()
        self.close()
        with self._ctx():
            self.sid = self._req(type="start_session", resource_path=str(frames_dir))["session_id"]
        st = self._state()
        self.h, self.w, self.n = st["orig_height"], st["orig_width"], st["num_frames"]
        if self.n != frame_count:
            raise RuntimeError(f"{frames_dir} has {self.n} frames, expected {frame_count}")
        self._loaded, self._fresh = ("click", 0), False

    def close(self) -> None:
        if self.sid is not None:
            with self._ctx():
                self._req(type="close_session", session_id=self.sid)
        self.sid = None
        self._texts.clear()
        self._clicks.clear()
        self._up.clear()
        self._loaded = None
        if self.tap is not None:
            self.tap.clear()

    def _reset(self) -> None:
        self._req(type="reset_session", session_id=self.sid)
        self._up.clear()
        assert self.tap is not None
        self.tap.clear()
        self._loaded, self._fresh = None, False

    def _new_id(self) -> int:
        meta = self._state().get("tracker_metadata", {})
        return max(int(meta.get("max_obj_id", -1)), max(self._up.values(), default=-1)) + 1

    def _rel(self, pts: list[tuple[float, float]]) -> list[list[float]]:
        return [[min(max(x / self.w, 0.0), 1.0), min(max(y / self.h, 0.0), 1.0)] for x, y in pts]

    def _mask(self, outputs: dict[str, Any], up: int) -> tuple[np.ndarray, float | None]:
        ids = [int(i) for i in outputs["out_obj_ids"]]
        if up not in ids:
            return np.zeros((self.h, self.w), bool), None
        k = ids.index(up)
        return np.asarray(outputs["out_binary_masks"][k], bool), float(outputs["out_probs"][k])

    def _result(self, obj: str, frame: int, outputs: dict[str, Any]) -> MaskResult:
        up = self._up[obj]
        mask, score = self._mask(outputs, up)
        assert self.tap is not None
        low = self.tap.frames.get(frame, {}).get(up)
        return MaskResult(obj, mask, None if low is None else low.astype(np.float32), score)

    # Click group --------------------------------------------------------------

    def _send(self, obj: str, frame: int, seed_only: bool = False) -> dict[str, Any]:
        """Send `obj`'s recorded prompt on `frame` to the loaded click group (only its seed
        clicks while they are being corrected)."""
        p = self._clicks[obj].prompts[frame]
        pts: list[tuple[float, float]] = []
        labels: list[int] = []
        if p.box is not None and not seed_only:
            x0, y0, x1, y1 = p.box
            pts += [(x0, y0), (x1, y1)]
            labels += [2, 3]
        if seed_only:
            pts += p.seed_points
            labels += p.seed_labels
        else:  # the artist's negatives drop the seed clicks they contradict (0012 item 3)
            s_pts, s_labels = keep_seed_clicks(
                p.seed_points, p.seed_labels, p.seed_radii, p.points, p.labels
            )
            pts += s_pts + p.points
            labels += s_labels + p.labels
        if obj not in self._up:
            self._up[obj] = self._new_id()
        return self._req(
            type="add_prompt",
            session_id=self.sid,
            frame_index=frame,
            points=self._rel(pts),
            point_labels=labels,
            obj_id=self._up[obj],
        )["outputs"]

    def _seed(self, obj: str, seed: _Seed) -> None:
        """Seed clicks, a negative click in each nearby neighbour, then correction clicks
        until SAM reproduces the seed mask on its frame (decisions 0007, 0010)."""
        frame, mask = seed.frame, seed.mask
        pts = seed_points(mask)
        if not pts:
            return
        neg = neighbour_clicks(mask, seed.neighbours, NEIGHBOUR_MARGIN * max(self.w, self.h))
        avoid = np.logical_or.reduce(seed.neighbours) if seed.neighbours else None
        p = self._clicks[obj].prompts.setdefault(frame, _Prompt())
        p.seed_points, p.seed_labels = pts + neg, [1] * len(pts) + [0] * len(neg)
        got, _ = self._mask(self._send(obj, frame, seed_only=True), self._up[obj])
        for _ in range(SEED_ROUNDS):
            if mask_iou(got, mask) >= SEED_IOU:
                break
            fix = correction_click(mask, got, avoid)
            if fix is None:
                break
            p.seed_points.append(fix[0])
            p.seed_labels.append(fix[1])
            got, _ = self._mask(self._send(obj, frame, seed_only=True), self._up[obj])
        radii = interior_radii(mask, p.seed_points)
        p.seed_radii = [r if lab == 1 else 0.0 for r, lab in zip(radii, p.seed_labels, strict=True)]
        if p.points or p.box is not None:
            self._send(obj, frame)  # the artist's prompt on top of the seed

    def _load_clicks(self) -> None:
        """Make the click group the loaded state, rebuilding it if needed, and run any
        pending seeds."""
        if self._loaded != ("click", 0):
            self._reset()
            for obj, c in self._clicks.items():
                for frame in sorted(c.prompts):
                    self._send(obj, frame)
            self._loaded = ("click", 0)
        for obj, c in self._clicks.items():
            while c.seeds:
                self._seed(obj, c.seeds.pop(0))

    def _to_clicks(self, obj: str) -> _ClickObj:
        """`obj`'s click-group record; a text object moves over, seeded from its mask."""
        for t in self._texts:
            if obj in t.masks:
                mask = t.masks.pop(obj)
                if self._loaded == ("text", self._texts.index(t)):
                    self._loaded = None  # its detector track must not be reused
                self._clicks[obj] = _ClickObj(seeds=[_Seed(t.frame, mask)])
                break
        return self._clicks.setdefault(obj, _ClickObj())

    def _prompt(
        self,
        frame: int,
        obj: str,
        base: np.ndarray | None = None,
        neighbours: Sequence[np.ndarray] = (),
        **change: Any,
    ) -> MaskResult:
        """Set part of `obj`'s prompt on `frame` and send it. A first prompt on a frame
        with a `base` mask is seeded from it before the change goes on top (decision 0012
        item 3); pending seeds run first, so seed corrections never fight the artist's
        clicks."""
        self._ready()
        with self._ctx():
            c = self._to_clicks(obj)
            if (
                base is not None
                and base.any()
                and frame not in c.prompts
                and all(s.frame != frame for s in c.seeds)
            ):
                nbs = [np.asarray(n, bool) for n in neighbours]
                c.seeds.append(_Seed(frame, base.astype(bool), nbs))
            self._load_clicks()
            p = c.prompts.setdefault(frame, _Prompt())
            for k, v in change.items():
                setattr(p, k, v)
            r = self._result(obj, frame, self._send(obj, frame))
            r.seeded = bool(p.seed_points)
            if not r.seeded and (own := self._own_memory(obj, frame)) is not None:
                r.logits = own
                r.mask = lg.to_mask(own, self.h, self.w)
            return r

    def _own_memory(self, obj: str, frame: int) -> np.ndarray | None:
        """`obj`'s logits on `frame` tracked from that frame's own memory alone (decision
        0017): one tracker step, nothing stored. After a click upstream has encoded the
        frame's output into memory (`propagate_in_video_preflight` in
        `add_sam2_new_points`). None if that output is not a conditioning one, or in a
        one-frame session, where the step reports no object (measured: logits all -1024)."""
        if self.n < 2:
            return None
        model = self.predictor.model
        up = self._up[obj]
        states = model._get_sam2_inference_states_by_obj_ids(self._state(), [up])
        if len(states) != 1:
            return None
        st = states[0]
        cond = st["output_dict"]["cond_frame_outputs"].get(frame)
        if cond is None or cond.get("maskmem_features") is None:
            return None
        tracker = model.tracker
        _, pred = tracker._run_single_frame_inference(
            inference_state=st,
            output_dict={"cond_frame_outputs": {frame: cond}, "non_cond_frame_outputs": {}},
            frame_idx=frame,
            batch_size=tracker._get_obj_num(st),
            is_init_cond_frame=False,
            point_inputs=None,
            mask_inputs=None,
            reverse=False,
            run_mem_encoder=False,
        )
        return pred[st["obj_id_to_idx"][up], 0].float().cpu().numpy()

    def add_points(
        self,
        frame: int,
        obj: str,
        pts: list[tuple[float, float]],
        labels: list[int],
        base: np.ndarray | None = None,
        neighbours: Sequence[np.ndarray] = (),
    ) -> MaskResult:
        return self._prompt(frame, obj, base, neighbours, points=list(pts), labels=list(labels))

    def add_box(self, frame: int, obj: str, box: tuple[float, float, float, float]) -> MaskResult:
        return self._prompt(frame, obj, box=tuple(box))

    # Text groups ---------------------------------------------------------------

    def _detect(self, t: _Text) -> tuple[dict[str, Any], dict[str, int]]:
        """Load `t`: reset, run its text, match its masks to the detections."""
        self._reset()
        out = self._req(type="add_prompt", session_id=self.sid, frame_index=t.frame, text=t.text)[
            "outputs"
        ]
        dets = {
            int(i): np.asarray(m, bool)
            for i, m in zip(out["out_obj_ids"], out["out_binary_masks"], strict=True)
        }
        match = match_detections(t.masks, dets)
        self._up = dict(match)
        self._loaded, self._fresh = ("text", self._texts.index(t)), True
        return out, match

    def _load_text(self, t: _Text) -> None:
        if self._loaded == ("text", self._texts.index(t)) and self._fresh:
            return
        _, match = self._detect(t)
        for obj in [o for o in t.masks if o not in match]:
            # No detection matches it (now): track it as a click object instead.
            seed = _Seed(t.frame, t.masks.pop(obj), t.neighbours.pop(obj, []))
            self._clicks[obj] = _ClickObj(seeds=[seed])
        t.resolved = True

    def add_concept(self, frame: int, text: str, score_threshold: float) -> list[MaskResult]:
        self._ready()
        with self._ctx():
            t = _Text(text, frame, {})
            self._texts.append(t)
            out, _ = self._detect(t)
            results = []
            for i, m, prob in zip(
                out["out_obj_ids"], out["out_binary_masks"], out["out_probs"], strict=True
            ):
                if float(prob) < score_threshold:
                    continue  # stays tracked upstream, never reported
                key = f"_concept_{self._keys}"
                self._keys += 1
                t.masks[key] = np.asarray(m, bool)
                self._up[key] = int(i)
                results.append(self._result(key, frame, out))
            return results

    def rename_object(self, old: str, new: str) -> None:
        for t in self._texts:
            if old in t.masks:
                t.masks[new] = t.masks.pop(old)
            if old in t.neighbours:
                t.neighbours[new] = t.neighbours.pop(old)
        if old in self._clicks:
            self._clicks[new] = self._clicks.pop(old)
        if old in self._up:
            self._up[new] = self._up.pop(old)

    # Window restarts and propagation ------------------------------------------------

    def add_mask(
        self,
        frame: int,
        obj: str,
        mask: np.ndarray,
        concept: str | None = None,
        neighbours: Sequence[np.ndarray] = (),
    ) -> None:
        if not mask.any():
            return
        nbs = [np.asarray(n, bool) for n in neighbours]
        if concept is None:
            seed = _Seed(frame, mask.astype(bool), nbs)
            self._clicks.setdefault(obj, _ClickObj()).seeds.append(seed)
            return
        t = next((t for t in self._texts if t.text == concept and t.frame == frame), None)
        if t is None:
            t = _Text(concept, frame, {}, resolved=False)
            self._texts.append(t)
        t.masks[obj] = mask.astype(bool)
        t.neighbours[obj] = nbs
        t.resolved = False

    def passes(self, objs: list[str]) -> list[list[str]]:
        self._ready()
        with self._ctx():
            for t in self._texts:
                if not t.resolved:
                    self._load_text(t)
        out = [[o for o in objs if o in t.masks] for t in self._texts]
        out.append([o for o in objs if o in self._clicks])
        return [g for g in out if g]

    def propagate(
        self, start: int, end: int, direction: Direction, objs: list[str] | None
    ) -> Iterator[FrameMasks]:
        self._ready()
        known = [*(o for t in self._texts for o in t.masks), *self._clicks]
        want = [o for o in (objs if objs is not None else known) if o in known]
        if not want:
            return
        text = next((t for t in self._texts if want[0] in t.masks), None)
        if text is not None and any(o not in text.masks for o in want):
            raise ValueError("propagate takes one group at a time; see passes()")
        with self._ctx():
            if text is not None:
                self._load_text(text)
                self._fresh = False
            else:
                self._load_clicks()
            want = [o for o in want if o in self._up]
            if not want:
                return
            if text is None:
                # Upstream picks the pass from its action history; ask for a tracker pass
                # over exactly these objects.
                self._state()["action_history"][:] = [
                    {"type": "add", "frame_idx": None, "obj_ids": [self._up[o] for o in want]}
                ]
            gen = self.predictor.handle_stream_request(
                {
                    "type": "propagate_in_video",
                    "session_id": self.sid,
                    "propagation_direction": "forward" if direction == "fwd" else "backward",
                    "start_frame_index": start,
                    "max_frame_num_to_track": abs(end - start),
                }
            )
            try:
                for r in gen:
                    f = int(r["frame_index"])
                    yield FrameMasks(f, [self._result(o, f, r["outputs"]) for o in want])
                    assert self.tap is not None
                    self.tap.take(f)
            finally:
                gen.close()

    def remove_object(self, obj: str) -> None:
        # Rebuilt from the record on next use; never removed inside a detector session.
        for t in self._texts:
            t.masks.pop(obj, None)
            t.neighbours.pop(obj, None)
        if self._clicks.pop(obj, None) is not None and self._loaded == ("click", 0):
            self._loaded = None
        self._up.pop(obj, None)
