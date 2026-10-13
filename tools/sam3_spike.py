# pyright: reportMissingImports=false
"""B2 spike: SAM 3.1 on a real plate (BUILD_PLAN B2, docs/sam3_api_notes.md).

Windows GPU box only. Run from the repo root:

    uv run python tools/sam3_spike.py plates/ELOT0191.s3r --out spike_out
    uv run python tools/sam3_spike.py plates/ELOT0191.s3r --out spike_out --prepare-only

Builds the model-frame cache exactly as `engine.session_open` does, then drives the
predictor through `handle_request` and records load time, VRAM, prompt latency,
propagation fps (1 and 4 objects), output shapes, determinism and chunk seeding. Writes
`results.json` and overlay JPEGs to `--out`. Not part of the app; the adapter (B3) is.

Prompt coordinates are model-frame pixels for ELOT0191 (2048x1152, frame index 0 = plate
1001). Pass `--prompts FILE.json` with the same keys for another plate.
"""

import argparse
import hashlib
import json
import os
import platform
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sam3roto.core.project import Project
from sam3roto.engine.sam3_compat import load_model_builder
from sam3roto.io import model_frames
from sam3roto.io.model_frames import ModelFrames
from sam3roto.io.model_input import ColorParams, transform_hash
from sam3roto.io.sequence import scan

WEIGHTS = Path(os.environ.get("LOCALAPPDATA", "")) / "SAM3Roto" / "models" / "sam3.1_multiplex.pt"
WEIGHTS_SHA256 = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"

# ELOT0191 prompts, model-frame pixels on frame index 0.
DEFAULT_PROMPTS: dict[str, Any] = {
    "objects": {
        "person": [[1034, 276], [1004, 676], [580, 840]],
        "headrest_left": [[123, 430]],
        "headrest_mid": [[512, 440]],
        "door_speaker": [[1720, 880]],
    },
    "box": [389, 102, 1413, 1147],  # person, x0 y0 x1 y1
    "texts": ["person", "headrest"],
}
OVERLAY_COLORS = [(255, 64, 64), (64, 220, 64), (64, 128, 255), (255, 200, 0), (220, 64, 255)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def build_frames(project_dir: Path) -> ModelFrames:
    """Same cache folder and parameters as `engine.server.Engine.session_open`."""
    proj = Project.load(project_dir)
    plate, color = proj.plate, proj.color
    assert color.gain is not None, "project has no exposure gain"
    params = ColorParams(color.w, color.ev, color.knee, color.long_edge)
    th = transform_hash(
        plate.pattern, plate.first, plate.last, plate.rgb_source, params, color.gain
    )
    seq = scan(plate.pattern, allow_gaps=plate.hold_missing)
    t0 = time.perf_counter()
    mf = model_frames.build(
        seq,
        plate.rgb_source,
        color.gain,
        color.knee,
        color.long_edge,
        project_dir / "cache" / "model_frames" / th,
        hold_missing=plate.hold_missing,
    )
    assert mf is not None
    print(f"model frames: {mf.count} at {mf.width}x{mf.height} in {time.perf_counter() - t0:.1f} s")
    return mf


def describe(outputs: dict[str, Any]) -> dict[str, str]:
    out = {}
    for k, v in outputs.items():
        if hasattr(v, "shape"):
            out[k] = f"{type(v).__name__} {tuple(v.shape)} {v.dtype}"
        else:
            out[k] = f"{type(v).__name__} {v!r}"[:200]
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def mask_of(outputs: dict[str, Any], obj_id: int, shape: tuple[int, int]) -> np.ndarray:
    ids = list(outputs["out_obj_ids"])
    if obj_id not in ids:
        return np.zeros(shape, bool)
    return np.asarray(outputs["out_binary_masks"][ids.index(obj_id)], bool)


def interior_points(mask: np.ndarray, n: int) -> list[list[float]]:
    """Up to `n` well-separated interior points (distance-transform maxima), model px."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    pts: list[list[float]] = []
    for _ in range(n):
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        r = float(dist[y, x])
        if r <= 1.0:
            break
        pts.append([float(x), float(y)])
        cv2.circle(dist, (int(x), int(y)), round(r * 1.5), 0.0, -1)
    return pts


def save_overlay(path: Path, frame: np.ndarray, masks: list[np.ndarray], pts=()) -> None:
    img = frame.astype(np.float32)
    for i, m in enumerate(masks):
        c = np.array(OVERLAY_COLORS[i % len(OVERLAY_COLORS)], np.float32)
        img[m] = img[m] * 0.45 + c * 0.55
    out = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
    for i, m in enumerate(masks):
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = OVERLAY_COLORS[i % len(OVERLAY_COLORS)]
        cv2.drawContours(out, cnts, -1, (c[2], c[1], c[0]), 2)
    for x, y in pts:
        cv2.drawMarker(out, (round(x), round(y)), (0, 255, 255), cv2.MARKER_CROSS, 30, 3)
    small = cv2.resize(out, (out.shape[1] // 2, out.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 88])


class Spike:
    def __init__(self, args: argparse.Namespace, mf: ModelFrames) -> None:
        import torch

        self.torch = torch
        self.args = args
        self.mf = mf
        self.out: Path = args.out
        self.shape = (mf.height, mf.width)
        self.prompts = DEFAULT_PROMPTS
        if args.prompts:
            self.prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
        self.results: dict[str, Any] = {}
        self.predictor: Any = None
        self._peak_device_used = 0
        self._poll = False

    # Memory ---------------------------------------------------------------

    def gb(self, n: int) -> float:
        return round(n / 2**30, 3)

    def mem(self) -> dict[str, float]:
        c = self.torch.cuda
        free, total = c.mem_get_info()
        return {
            "allocated_gb": self.gb(c.memory_allocated()),
            "max_allocated_gb": self.gb(c.max_memory_allocated()),
            "reserved_gb": self.gb(c.memory_reserved()),
            "max_reserved_gb": self.gb(c.max_memory_reserved()),
            "device_used_gb": self.gb(total - free),
        }

    @contextmanager
    def device_peak(self) -> Iterator[dict[str, float]]:
        """Poll device-wide used memory (what nvidia-smi shows) every 100 ms."""
        box: dict[str, float] = {}
        self._peak_device_used = 0
        self._poll = True

        def run() -> None:
            while self._poll:
                free, total = self.torch.cuda.mem_get_info()
                self._peak_device_used = max(self._peak_device_used, total - free)
                time.sleep(0.1)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        try:
            yield box
        finally:
            self._poll = False
            t.join()
            box["peak_device_used_gb"] = self.gb(self._peak_device_used)

    # Requests -------------------------------------------------------------

    def req(self, **r: Any) -> dict[str, Any]:
        return self.predictor.handle_request(r)

    def rel(self, pts: list[list[float]]) -> list[list[float]]:
        h, w = self.shape
        return [[x / w, y / h] for x, y in pts]

    def frame(self, i: int) -> np.ndarray:
        return model_frames.read(self.mf.path(self.mf.first + i))

    def timed_prompt(self, **r: Any) -> tuple[dict[str, Any], float]:
        self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = self.req(type="add_prompt", **r)
        self.torch.cuda.synchronize()
        return res, time.perf_counter() - t0

    def propagate(
        self,
        sid: str,
        start: int,
        count: int,
        on_frame: Callable[[int, dict[str, Any]], None] | None = None,
        direction: str = "forward",
        evict: bool = False,
    ) -> dict[str, Any]:
        """Propagate and time it. fps excludes the first 5 frames (warm-up)."""
        stamps: list[float] = []
        mem_trace: list[tuple[int, float]] = []
        self.torch.cuda.reset_peak_memory_stats()
        with self.device_peak() as dev:
            t0 = time.perf_counter()
            for n, r in enumerate(
                self.predictor.handle_stream_request(
                    {
                        "type": "propagate_in_video",
                        "session_id": sid,
                        "propagation_direction": direction,
                        "start_frame_index": start,
                        "max_frame_num_to_track": count,
                        "evict_cached_frame_outputs": evict,
                    }
                )
            ):
                stamps.append(time.perf_counter())
                if on_frame is not None:
                    on_frame(r["frame_index"], r["outputs"])
                if n % 20 == 0:
                    mem_trace.append((n, self.gb(self.torch.cuda.memory_allocated())))
        frames = len(stamps)
        total = stamps[-1] - t0 if stamps else 0.0
        steady = (stamps[-1] - stamps[4]) / (frames - 5) if frames > 10 else float("nan")
        return {
            "frames": frames,
            "seconds": round(total, 2),
            "fps_overall": round(frames / total, 2) if total else None,
            "fps_steady": round(1.0 / steady, 2) if steady == steady else None,
            "first_frame_s": round(stamps[0] - t0, 3) if stamps else None,
            "allocated_trace_gb": mem_trace,
            **self.mem(),
            **dev,
        }

    def new_session(self, folder: Path | None = None, **kw: Any) -> str:
        t0 = time.perf_counter()
        sid = self.req(type="start_session", resource_path=str(folder or self.mf.folder), **kw)
        self.results.setdefault("start_session_s", []).append(round(time.perf_counter() - t0, 2))
        return sid["session_id"]

    def close(self, sid: str) -> None:
        self.req(type="close_session", session_id=sid)

    # Steps ----------------------------------------------------------------

    def load(self) -> None:
        torch = self.torch
        r = self.results
        r["env"] = {
            "gpu": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
            "python": platform.python_version(),
        }
        try:
            import triton

            r["env"]["triton"] = triton.__version__
        except ImportError:
            r["env"]["triton"] = None
        # PRF-G04 VRAM reserve. Without a cap the Windows driver's sysmem fallback spills
        # past physical VRAM into system RAM (34 GB reserved on a 20 GB card in run 4):
        # frames stall for tens of seconds, then a raw CUDA error instead of a clean OOM.
        free, total = torch.cuda.mem_get_info()
        cap = free - int(self.args.vram_reserve_gb * 2**30)
        torch.cuda.set_per_process_memory_fraction(cap / total)
        r["vram_cap_gb"] = self.gb(cap)
        if not self.args.skip_sha:
            t0 = time.perf_counter()
            digest = sha256(WEIGHTS)
            r["sha256_s"] = round(time.perf_counter() - t0, 1)
            assert digest == WEIGHTS_SHA256, f"weights hash mismatch: {digest}"
        builder = load_model_builder()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        self.predictor = builder.build_sam3_multiplex_video_predictor(
            checkpoint_path=str(WEIGHTS),
            use_fa3=False,
            compile=self.args.compile,
            warm_up=self.args.compile,
        )
        torch.cuda.synchronize()
        r["load_s"] = round(time.perf_counter() - t0, 1)
        r["after_load"] = self.mem()
        if self.args.det_batch:
            self.predictor.model.batched_grounding_batch_size = self.args.det_batch
        r["det_batch"] = self.predictor.model.batched_grounding_batch_size
        print(f"loaded in {r['load_s']} s, {r['after_load']}")

    def points_one_object(self) -> np.ndarray:
        """Click prompt, refine latency, then 1-object forward propagation over the shot."""
        r = self.results["points_1obj"] = {}
        sid = self.new_session()
        r["after_start_session"] = self.mem()
        pts = self.prompts["objects"]["person"]
        res, t_first = self.timed_prompt(
            session_id=sid, frame_index=0, points=self.rel(pts[:1]), point_labels=[1], obj_id=1
        )
        r["first_click_s"] = round(t_first, 3)
        r["outputs_points"] = describe(res["outputs"])
        res, t_refine = self.timed_prompt(
            session_id=sid,
            frame_index=0,
            points=self.rel(pts),
            point_labels=[1] * len(pts),
            obj_id=1,
        )
        r["refine_click_s"] = round(t_refine, 3)
        # A click on a frame that is not yet tracked (new image features).
        _, t_other = self.timed_prompt(
            session_id=sid, frame_index=120, points=self.rel(pts[:1]), point_labels=[1], obj_id=9
        )
        r["click_new_frame_s"] = round(t_other, 3)
        self.req(type="remove_object", session_id=sid, obj_id=9, is_user_action=False)
        m0 = mask_of(res["outputs"], 1, self.shape)
        save_overlay(self.out / "points_f0000.jpg", self.frame(0), [m0], pts)

        n = self.mf.count
        packed = np.zeros((n, *self.shape), bool)

        def keep(i: int, o: dict[str, Any]) -> None:
            packed[i] = mask_of(o, 1, self.shape)
            if i in (0, 60, 120, 180, n - 1):
                save_overlay(self.out / f"points_1obj_f{i:04d}.jpg", self.frame(i), [packed[i]])
            if i == n - 1:
                r["outputs_propagate"] = describe(o)

        r["propagate"] = self.propagate(sid, 0, n, keep)
        r["empty_frames"] = int((~packed.any(axis=(1, 2))).sum())
        self.close(sid)
        print("points_1obj", json.dumps(r["propagate"]))
        return packed

    def determinism(self, ref: np.ndarray, frames: int = 40) -> None:
        sid = self.new_session()
        pts = self.prompts["objects"]["person"]
        self.req(
            type="add_prompt",
            session_id=sid,
            frame_index=0,
            points=self.rel(pts[:1]),
            point_labels=[1],
            obj_id=1,
        )
        self.req(
            type="add_prompt",
            session_id=sid,
            frame_index=0,
            points=self.rel(pts),
            point_labels=[1] * len(pts),
            obj_id=1,
        )
        ious: list[float] = []
        self.propagate(
            sid, 0, frames - 1, lambda i, o: ious.append(iou(mask_of(o, 1, self.shape), ref[i]))
        )
        self.close(sid)
        self.results["determinism"] = {"frames": len(ious), "min_iou": round(min(ious), 5)}
        print("determinism", self.results["determinism"])

    def points_four_objects(self) -> None:
        r = self.results["points_4obj"] = {}
        sid = self.new_session()
        objs = list(self.prompts["objects"].items())
        lat = []
        for k, (_, pts) in enumerate(objs, start=1):
            _, t = self.timed_prompt(
                session_id=sid,
                frame_index=0,
                points=self.rel(pts),
                point_labels=[1] * len(pts),
                obj_id=k,
            )
            lat.append(round(t, 3))
        r["click_s"] = lat
        n = self.mf.count

        def keep(i: int, o: dict[str, Any]) -> None:
            if i in (0, n - 1):
                ms = [mask_of(o, k, self.shape) for k in range(1, len(objs) + 1)]
                save_overlay(self.out / f"points_4obj_f{i:04d}.jpg", self.frame(i), ms)
                r[f"obj_ids_f{i}"] = [int(x) for x in o["out_obj_ids"]]

        r["propagate"] = self.propagate(sid, 0, n, keep)
        self.close(sid)
        print("points_4obj", json.dumps(r["propagate"]))

    def box(self) -> None:
        r = self.results["box"] = {}
        sid = self.new_session()
        x0, y0, x1, y1 = self.prompts["box"]
        h, w = self.shape
        xywh = [x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h]
        res, t = self.timed_prompt(
            session_id=sid, frame_index=0, bounding_boxes=[xywh], bounding_box_labels=[1]
        )
        o = res["outputs"]
        r["latency_s"] = round(t, 3)
        r["outputs"] = describe(o)
        r["obj_ids"] = [int(x) for x in o["out_obj_ids"]]
        r["probs"] = [round(float(p), 3) for p in o["out_probs"]]
        ms = [np.asarray(m, bool) for m in o["out_binary_masks"]]
        save_overlay(self.out / "box_f0000.jpg", self.frame(0), ms)
        # Can a click follow a box prompt in the same session?
        try:
            pts = self.prompts["objects"]["headrest_left"]
            res2 = self.req(
                type="add_prompt",
                session_id=sid,
                frame_index=0,
                points=self.rel(pts),
                point_labels=[1],
                obj_id=50,
            )
            r["click_after_box_obj_ids"] = [int(x) for x in res2["outputs"]["out_obj_ids"]]
        except Exception as e:
            r["click_after_box_error"] = f"{type(e).__name__}: {e}"
        r["propagate"] = self.propagate(sid, 0, 60)
        self.close(sid)
        print("box", json.dumps({k: v for k, v in r.items() if k != "outputs"}))

    def text(self) -> None:
        """Text concept prompts. Upstream resets the session on every text or box prompt,
        dropping earlier clicks, so the click comes after: text, propagate, then a missed
        object added by click (id above the detector's), then propagate again."""
        r = self.results["text"] = {}
        sid = self.new_session()
        for text in self.prompts["texts"]:
            res, t = self.timed_prompt(session_id=sid, frame_index=0, text=text)
            o = res["outputs"]
            r[text] = {
                "latency_s": round(t, 3),
                "obj_ids": [int(x) for x in o["out_obj_ids"]],
                "probs": [round(float(p), 3) for p in o["out_probs"]],
                "outputs": describe(o),
            }
            ms = [np.asarray(m, bool) for m in o["out_binary_masks"]]
            save_overlay(self.out / f"text_{text}_f0000.jpg", self.frame(0), ms)
        n = min(self.mf.count, 100)
        last: dict[str, Any] = {}

        def keep_as(tag: str) -> Callable[[int, dict[str, Any]], None]:
            def keep(i: int, o: dict[str, Any]) -> None:
                last["ids"] = [int(x) for x in o["out_obj_ids"]]
                if i == n - 1:
                    ms = [np.asarray(m, bool) for m in o["out_binary_masks"]]
                    save_overlay(self.out / f"text_{tag}_f{i:04d}.jpg", self.frame(i), ms)

            return keep

        r["propagate"] = self.propagate(sid, 0, n - 1, keep_as("prop"))
        r["obj_ids_last_frame"] = last.get("ids")
        print("text", json.dumps(r["propagate"]))
        state = self.predictor._all_inference_states[sid]["state"]
        max_id = state.get("tracker_metadata", {}).get("max_obj_id", -1)
        click_id = int(max_id) + 100
        pts = self.prompts["objects"]["door_speaker"]
        res, t = self.timed_prompt(
            session_id=sid,
            frame_index=0,
            points=self.rel(pts),
            point_labels=[1] * len(pts),
            obj_id=click_id,
        )
        c = r["click_after_text"] = {
            "detector_max_obj_id": int(max_id),
            "obj_id": click_id,
            "latency_s": round(t, 3),
            "obj_ids": [int(x) for x in res["outputs"]["out_obj_ids"]],
        }
        c["propagate"] = self.propagate(sid, 0, n - 1, keep_as("click"))
        c["obj_ids_last_frame"] = last.get("ids")
        self.close(sid)
        print("text+click", json.dumps({k: v for k, v in c.items() if k != "propagate"}))

    def probe_logits(self) -> None:
        """Wrap the internal mask upsamplers once to see where logits live."""
        model = self.predictor.model
        seen: dict[str, str] = {}

        def wrap(name: str, arg: str | int) -> Callable[[], None]:
            orig = getattr(model, name)

            def f(*a: Any, **kw: Any) -> Any:
                v = kw.get(arg) if isinstance(arg, str) else a[arg]
                if v is not None and v.numel() > 0 and name not in seen:
                    lo, hi = float(v.min()), float(v.max())
                    seen[name] = f"{tuple(v.shape)} {v.dtype} range {lo:.1f}..{hi:.1f}"
                return orig(*a, **kw)

            setattr(model, name, f)
            return lambda: delattr(model, name)

        undo = [
            wrap("build_outputs", "tracker_low_res_masks_global"),
            wrap("_convert_low_res_mask_to_video_res", 0),
        ]
        try:
            sid = self.new_session()
            pts = self.prompts["objects"]["person"]
            self.req(
                type="add_prompt",
                session_id=sid,
                frame_index=0,
                points=self.rel(pts),
                point_labels=[1] * len(pts),
                obj_id=1,
            )
            self.propagate(sid, 0, 5)
            self.close(sid)
            sid = self.new_session()
            self.req(
                type="add_prompt", session_id=sid, frame_index=0, text=self.prompts["texts"][0]
            )
            self.propagate(sid, 0, 5)
            self.close(sid)
        finally:
            for u in undo:
                u()
        self.results["logits_probe"] = seen
        print("logits", seen)

    def seed_with_mask(self, sid: str, frame: int, obj_id: int, mask: np.ndarray) -> dict[str, Any]:
        """Route 1 for chunk seeding: the tracker's `add_new_masks`, reached by swapping it
        in for `add_new_points` inside `add_sam2_new_points` (which does the bookkeeping)."""
        torch = self.torch
        model = self.predictor.model
        state = self.predictor._all_inference_states[sid]["state"]
        tracker = model.tracker
        m = torch.from_numpy(mask).to("cuda")[None]

        def add_new_points(inference_state: Any, frame_idx: int, obj_id: int, **_: Any) -> Any:
            return tracker.model.add_new_masks(inference_state, frame_idx, [obj_id], m)

        tracker.add_new_points = add_new_points
        try:
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, out = model.add_sam2_new_points(
                    state,
                    frame,
                    obj_id=obj_id,
                    points=torch.zeros(1, 2),
                    labels=torch.ones(1, dtype=torch.int32),
                    clear_old_points=True,
                    rel_coordinates=True,
                )
        finally:
            del tracker.add_new_points
        return out

    def chunk_seeding(self, ref: np.ndarray) -> None:
        """Open a window starting mid-shot and seed it from the unchunked run's mask."""
        r = self.results["chunk_seeding"] = {}
        lo = self.args.chunk_start
        hi = self.mf.count - 1
        folder = model_frames.window(self.mf, self.mf.first + lo, self.mf.first + hi)
        n = hi - lo + 1
        seed = ref[lo]
        r["window"] = [lo, hi]

        def run(label: str, seed_fn: Callable[[str], dict[str, Any]]) -> None:
            sid = self.new_session(folder)
            try:
                out = seed_fn(sid)
            except Exception as e:
                r[label] = {"error": f"{type(e).__name__}: {e}"}
                self.close(sid)
                print(label, r[label])
                return
            ious: list[float] = []
            seed_iou = iou(mask_of(out, 1, self.shape), seed)

            def keep(i: int, o: dict[str, Any]) -> None:
                m = mask_of(o, 1, self.shape)
                ious.append(iou(m, ref[lo + i]))
                if i == n - 1:
                    save_overlay(
                        self.out / f"chunk_{label}_f{lo + i:04d}.jpg",
                        self.frame(lo + i),
                        [m, ref[lo + i]],
                    )

            prop = self.propagate(sid, 0, n - 1, keep)
            self.close(sid)
            a = np.array(ious)
            r[label] = {
                "seed_frame_iou": round(seed_iou, 4),
                "iou_mean": round(float(a.mean()), 4),
                "iou_min": round(float(a.min()), 4),
                "iou_p05": round(float(np.percentile(a, 5)), 4),
                "iou_at": {
                    str(k): round(float(a[k]), 4) for k in (0, 1, 10, 50, len(a) - 1) if k < len(a)
                },
                "fps_steady": prop["fps_steady"],
            }
            print(label, r[label])

        run("mask", lambda sid: self.seed_with_mask(sid, 0, 1, seed))
        pts = interior_points(seed, 3)
        r["points_used"] = pts
        run(
            "points",
            lambda sid: self.req(
                type="add_prompt",
                session_id=sid,
                frame_index=0,
                points=self.rel(pts),
                point_labels=[1] * len(pts),
                obj_id=1,
            )["outputs"],
        )
        ys, xs = np.nonzero(seed)
        h, w = self.shape
        box = [xs.min() / w, ys.min() / h, (xs.max() - xs.min()) / w, (ys.max() - ys.min()) / h]
        run(
            "box",
            lambda sid: self.req(
                type="add_prompt",
                session_id=sid,
                frame_index=0,
                bounding_boxes=[box],
                bounding_box_labels=[1],
            )["outputs"],
        )

    def detector_batch(self) -> None:
        """Text propagation memory and speed vs the detector's frame batch. The builder
        hardcodes `batched_grounding_batch_size=16`, which ran out of a 17.4 GB cap."""
        model = self.predictor.model
        default = model.batched_grounding_batch_size
        r: dict[str, Any] = {"builder_default": default}
        self.results["detector_batch"] = r
        n = min(self.mf.count, 100)
        try:
            for b in (16, 8, 4, 2, 1):
                model.batched_grounding_batch_size = b
                sid = self.new_session()
                try:
                    res = self.req(
                        type="add_prompt",
                        session_id=sid,
                        frame_index=0,
                        text=self.prompts["texts"][-1],
                    )
                    ids = [int(x) for x in res["outputs"]["out_obj_ids"]]
                    r[str(b)] = {"objects": ids, **self.propagate(sid, 0, n - 1)}
                    r[str(b)].pop("allocated_trace_gb")
                except self.torch.OutOfMemoryError as e:
                    r[str(b)] = {"error": f"OutOfMemoryError: {str(e)[:160]}"}
                finally:
                    self.close(sid)
                    self.torch.cuda.empty_cache()
                print("detbatch", b, json.dumps(r[str(b)]))
        finally:
            model.batched_grounding_batch_size = default

    def long_shot(self, frames: int = 500) -> None:
        """Shots never exceed 500 frames (user, 2026-10-13). Does an unchunked 500-frame
        session with 4 objects fit, and does `evict_cached_frame_outputs` stop the growth?
        ELOT0191 has 240 frames, so the folder plays it forward and back (hard links)."""
        r: dict[str, Any] = {"frames": frames, "objects": len(self.prompts["objects"])}
        self.results["long"] = r
        folder = self.out / f"pingpong_{frames}"
        folder.mkdir(exist_ok=True)
        n, period = self.mf.count, 2 * (self.mf.count - 1)
        for i in range(frames):
            k = i % period
            src = self.mf.path(self.mf.first + (k if k < n else period - k))
            dst = folder / f"{i:05d}.jpg"
            if not dst.exists():
                try:
                    os.link(src, dst)
                except OSError:
                    dst.write_bytes(src.read_bytes())
        for evict in (False, True):
            key = f"evict_{str(evict).lower()}"
            sid = self.new_session(folder)
            try:
                for k, pts in enumerate(self.prompts["objects"].values(), start=1):
                    self.req(
                        type="add_prompt",
                        session_id=sid,
                        frame_index=0,
                        points=self.rel(pts),
                        point_labels=[1] * len(pts),
                        obj_id=k,
                    )
                r[key] = self.propagate(sid, 0, frames - 1, evict=evict)
            except self.torch.OutOfMemoryError as e:
                r[key] = {"error": f"OutOfMemoryError: {str(e)[:300]}", **self.mem()}
            finally:
                self.close(sid)
                self.torch.cuda.empty_cache()
            print("long", key, json.dumps(r[key]))

    def offload_session(self) -> None:
        """Does `start_session` accept the offload flags, and what do they save?"""
        r = self.results["offload"] = {}
        flags: list[dict[str, Any]] = [
            {"offload_video_to_cpu": True},
            {"offload_state_to_cpu": True},
        ]
        for kw in flags:
            key = next(iter(kw))
            try:
                self.torch.cuda.reset_peak_memory_stats()
                sid = self.new_session(**kw)
                r[key] = {"after_start_session": self.mem()}
                pts = self.prompts["objects"]["person"]
                self.req(
                    type="add_prompt",
                    session_id=sid,
                    frame_index=0,
                    points=self.rel(pts),
                    point_labels=[1] * len(pts),
                    obj_id=1,
                )
                r[key]["propagate"] = self.propagate(sid, 0, 60)
                self.close(sid)
            except Exception as e:
                r[key] = {"error": f"{type(e).__name__}: {e}"}
            print("offload", key, r[key])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("project", type=Path)
    ap.add_argument("--out", type=Path, default=Path("spike_out"))
    ap.add_argument("--prompts", help="JSON file with the DEFAULT_PROMPTS keys")
    ap.add_argument("--prepare-only", action="store_true", help="build model frames and stop")
    ap.add_argument("--skip-sha", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile + warm-up (PRF-G06)")
    ap.add_argument("--chunk-start", type=int, default=100, help="window start for chunk seeding")
    ap.add_argument(
        "--vram-reserve-gb", type=float, default=1.5, help="headroom left free (PRF-G04)"
    )
    ap.add_argument(
        "--det-batch", type=int, help="detector frames per batch (upstream builder: 16)"
    )
    ap.add_argument(
        "--steps",
        default="points,determinism,four,box,detbatch,text,logits,chunk,offload,long",
        help="comma-separated subset to run",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mf = build_frames(args.project)
    if args.prepare_only:
        save_overlay(
            args.out / "frame0_prompts.jpg",
            model_frames.read(mf.path(mf.first)),
            [],
            [p for v in DEFAULT_PROMPTS["objects"].values() for p in v],
        )
        return
    s = Spike(args, mf)
    steps = set(args.steps.split(","))
    s.results["model_frames"] = {"count": mf.count, "size": [mf.width, mf.height]}
    path = args.out / "results.json"

    def save() -> None:
        # After every step: the box can be powered off mid-run (session 4).
        s.results["peak_overall"] = s.mem()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(s.results, indent=2), encoding="utf-8")
        tmp.replace(path)

    s.load()
    save()
    box: dict[str, np.ndarray] = {}

    def points() -> None:
        box["ref"] = s.points_one_object()

    plan: list[tuple[str, Callable[[], None]]] = [
        ("points", points),
        ("determinism", lambda: s.determinism(box["ref"])),
        ("four", s.points_four_objects),
        ("box", s.box),
        ("detbatch", s.detector_batch),
        ("text", s.text),
        ("logits", s.probe_logits),
        ("chunk", lambda: s.chunk_seeding(box["ref"])),
        ("offload", s.offload_session),
        ("long", s.long_shot),
    ]
    try:
        for name, step in plan:
            if name not in steps:
                continue
            try:
                step()
            except Exception as e:
                # Record and go on: one upstream bug should not cost the other numbers.
                tb = traceback.format_exc()
                s.results.setdefault("errors", {})[name] = f"{type(e).__name__}: {e}"
                print(f"step {name} failed:\n{tb}")
                for sid in list(s.predictor._all_inference_states):
                    s.close(sid)
            s.torch.cuda.empty_cache()
            save()
    finally:
        save()
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
