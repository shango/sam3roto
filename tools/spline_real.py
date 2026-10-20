"""B4: the spline pipeline (PRD 9) on real SAM 3.1 masks from a project.

Reports, per shape, the PRD 9 metrics (slide against the flow prediction, fit IoU, key
density, topology churn, needs-key frames) and an independent slide check, writes
`splines/<obj>.json` in the project (with --save) and draws overlays.

Independent slide ("anchor slide"): a real shot has no ground-truth material points, so
each control point is tied at the key frame to KLT corners inside the object (within
--anchor-radius plate px of the point, or the whole object with 0, for rigid objects). A
similarity transform from the key frame to frame t, fitted to those corners' tracks, gives
the point's material position at t; slide is the tangential part of the solved point minus
that position. KLT corners and DIS flow are separate trackers, so this does not re-measure
the solver's own input. The normal part ("anchor normal") checks the reference itself: it
stays small only where the anchors really follow the outline.

Masks and flow are computed on a crop around the object (its union box over the range plus
a margin) at plate resolution, with the same sampling as a full-frame resize.

    uv run python tools/spline_real.py plates/ELOT0191_b3.s3r obj_0001 --out plates/b4/person
    uv run python tools/spline_real.py plates/ELOT0191_b3mix.s3r obj_0003 --anchor-radius 0 \
        --set disagree_px=2.0 --out plates/b4/headrest_disagree2
"""

import argparse
import dataclasses
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sam3roto.core.project import Project
from sam3roto.core.prompts import PromptLog
from sam3roto.io.model_frames import ModelFrames, read
from sam3roto.io.model_input import ColorParams, transform_hash
from sam3roto.splines import storage
from sam3roto.splines.bezier import evaluate
from sam3roto.splines.cleanup import cleanup
from sam3roto.splines.flow import dense_flow
from sam3roto.splines.pipeline import SolvedShape, SplineJobSettings, solve_object
from sam3roto.splines.smooth import interpolate_keys
from sam3roto.splines.track import TrackSettings, normals, tangents
from sam3roto.store import logits as lg
from sam3roto.store.masks import MaskStore

AREA_MIN = 0.0002  # PRD 9 stage 1, fraction of the frame area
EDGE_PX = 4.0  # control points this close to the plate border are cut by the frame edge
UP = 2  # overlay upscale of the model frame crop


@dataclass
class Crop:
    """Plate px box [x0, x1) x [y0, y1) and the model px box holding its flow."""

    x0: int
    y0: int
    x1: int
    y1: int
    mx0: int
    my0: int
    mx1: int
    my1: int

    @property
    def size(self) -> tuple[int, int]:
        return self.x1 - self.x0, self.y1 - self.y0


def _resample(src: np.ndarray, sx: float, sy: float, ox: float, oy: float, size: tuple[int, int]):
    """Bilinear samples of `src` for each pixel of a `size` crop, where crop pixel (x, y)
    maps to src (sx * x + ox, sy * y + oy). With the offsets of `_plate_to` this equals a
    full-frame `cv2.resize` (half-pixel centres) cut to the crop."""
    m = np.array([[sx, 0.0, ox], [0.0, sy, oy]])
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    return cv2.warpAffine(src, m, size, flags=flags, borderMode=cv2.BORDER_REPLICATE)


def _plate_to(scale: float, plate0: int, src0: int) -> float:
    """Offset for `_resample`: crop px 0 is plate px `plate0`; src px 0 is `src0`."""
    return (plate0 + 0.5) * scale - 0.5 - src0


class RealShot:
    def __init__(self, folder: Path, obj: str, first: int | None, last: int | None) -> None:
        self.folder, self.obj = folder, obj
        self.proj = Project.load(folder)
        plate, c = self.proj.plate, self.proj.color
        assert c.gain is not None
        th = transform_hash(
            plate.pattern,
            plate.first,
            plate.last,
            plate.rgb_source,
            ColorParams(c.w, c.ev, c.knee, c.long_edge),
            c.gain,
        )
        mf = ModelFrames.load(folder / "cache" / "model_frames" / th)
        if mf is None:
            raise SystemExit(
                f"{folder}: model frames missing; open the project in the engine first"
            )
        self.mf = mf
        self.pw, self.ph = plate.width, plate.height
        self.sx, self.sy = mf.width / self.pw, mf.height / self.ph
        store = MaskStore(folder / "masks.sqlite")
        try:
            frames = store.frames(obj)
            lo = max(frames[0], plate.first if first is None else first)
            hi = min(frames[-1], plate.last if last is None else last)
            self.frames = list(range(lo, hi + 1))
            self.recs = [store.get(obj, f, logits=True) for f in self.frames]
        finally:
            store.close()
        if any(r is None for r in self.recs):
            raise SystemExit(f"{obj}: frames without masks in {lo}-{hi}")
        self.gray = [cv2.cvtColor(read(mf.path(f)), cv2.COLOR_RGB2GRAY) for f in self.frames]

    def crop(self, margin_px: int = 64) -> Crop:
        """Union box of the object's components that survive cleanup's `area_min` (stray
        specks far from the object would otherwise blow the crop up), plus a margin."""
        union = np.zeros((self.mf.height, self.mf.width), bool)
        min_px = AREA_MIN * self.mf.width * self.mf.height
        for r in self.recs:
            assert r is not None
            _, lab, stats, _ = cv2.connectedComponentsWithStats(r.mask.astype(np.uint8))
            keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= min_px)
            union |= np.isin(lab, keep[keep > 0])
        ys, xs = np.nonzero(union)
        x0 = max(0, int(np.floor(xs.min() / self.sx)) - margin_px)
        y0 = max(0, int(np.floor(ys.min() / self.sy)) - margin_px)
        x1 = min(self.pw, int(np.ceil((xs.max() + 1) / self.sx)) + margin_px)
        y1 = min(self.ph, int(np.ceil((ys.max() + 1) / self.sy)) + margin_px)
        mx0, my0 = max(0, int(x0 * self.sx) - 4), max(0, int(y0 * self.sy) - 4)
        mx1 = min(self.mf.width, int(np.ceil(x1 * self.sx)) + 4)
        my1 = min(self.mf.height, int(np.ceil(y1 * self.sy)) + 4)
        return Crop(x0, y0, x1, y1, mx0, my0, mx1, my1)

    def masks(self, cr: Crop, source: str, thr: float) -> list[np.ndarray]:
        """Stage 1 on the crop: bilinear logits (or nearest mask plus 1 px blur), cleanup."""
        crop_area = cr.size[0] * cr.size[1]
        frac = AREA_MIN * self.pw * self.ph / crop_area
        out = []
        for r in self.recs:
            assert r is not None
            if source == "logits" and r.logits is not None:
                lh, lw = r.logits.shape
                ax, ay = lw / self.pw, lh / self.ph
                z = _resample(
                    r.logits, ax, ay, _plate_to(ax, cr.x0, 0), _plate_to(ay, cr.y0, 0), cr.size
                )
                soft = 1.0 / (1.0 + np.exp(-np.clip(z - lg.logit(thr), -60.0, 60.0)))
            else:
                m = np.array([[self.sx, 0.0, cr.x0 * self.sx], [0.0, self.sy, cr.y0 * self.sy]])
                flags = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
                hard = cv2.warpAffine(r.mask.astype(np.float32), m, cr.size, flags=flags)
                soft = cv2.GaussianBlur(hard, (0, 0), 1.0)
            out.append(cleanup(soft.astype(np.float32), area_min=frac, hole_min=frac))
        return out

    def flows(self, cr: Crop, cache: Path | None = None, workers: int = 4) -> "Flows":
        """DIS flow both ways between neighbouring frames, model px, cut to the crop. With
        `cache`, kept in a float16 .npz keyed by object, frames and crop (PRD 8 flow cache
        is not built yet; this is the tool's own)."""
        t_count = len(self.frames)
        name = (
            f"{self.obj}_{self.frames[0]}_{self.frames[-1]}_{cr.mx0}_{cr.my0}_{cr.mx1}_{cr.my1}.npz"
        )
        path = cache / name if cache else None
        if path and path.exists():
            z = np.load(path)
            fwd, bwd = z["fwd"], z["bwd"]
        else:

            def one(ab: tuple[int, int]) -> np.ndarray:
                f = dense_flow(self.gray[ab[0]], self.gray[ab[1]])  # model px
                return f[cr.my0 : cr.my1, cr.mx0 : cr.mx1].astype(np.float16)

            with ThreadPoolExecutor(workers) as ex:
                fwd = np.stack(list(ex.map(one, [(t, t + 1) for t in range(t_count - 1)])))
                bwd = np.stack(list(ex.map(one, [(t + 1, t) for t in range(t_count - 1)])))
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, fwd=fwd, bwd=bwd)
        model = {(t, t + 1): fwd[t] for t in range(t_count - 1)}
        model |= {(t + 1, t): bwd[t] for t in range(t_count - 1)}
        return Flows(model, cr, self.sx, self.sy)


class Flows:
    """Plate px flow on the crop, from cached model px flow (as `dense_flow(..., scale)`)."""

    def __init__(self, model: dict[tuple[int, int], np.ndarray], cr: Crop, sx: float, sy: float):
        self.model, self.cr, self.sx, self.sy = model, cr, sx, sy
        self.get = lru_cache(maxsize=6)(self._get)

    def _get(self, a: int, b: int) -> np.ndarray:
        cr = self.cr
        ox, oy = _plate_to(self.sx, cr.x0, cr.mx0), _plate_to(self.sy, cr.y0, cr.my0)
        f = _resample(self.model[(a, b)].astype(np.float32), self.sx, self.sy, ox, oy, cr.size)
        return f / np.array([self.sx, self.sy], np.float32)

    def __call__(self, a: int, b: int) -> np.ndarray:
        return self.get(a, b)


@dataclass
class Anchors:
    key: np.ndarray  # (M, 2) model px at the key frame
    pos: np.ndarray  # (T, M, 2) model px
    alive: np.ndarray  # (T, M) bool


def klt_anchors(shot: RealShot, key: int, max_corners: int = 3000) -> Anchors:
    """KLT corners inside the object's key-frame mask (eroded 4 model px), tracked frame to
    frame both ways from the key with a forward-backward check; a corner dies for good when
    it fails the check or leaves the object's (eroded) mask."""
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inside = [cv2.erode(r.mask.astype(np.uint8), k3) for r in shot.recs if r is not None]
    pts = cv2.goodFeaturesToTrack(
        shot.gray[key], max_corners, 0.003, 4, mask=inside[key], blockSize=7
    )
    if pts is None:
        raise SystemExit("no KLT corners inside the object at the key frame")
    p0 = pts.reshape(-1, 2).astype(np.float32)
    t_count, m = len(shot.gray), len(p0)
    pos = np.zeros((t_count, m, 2), np.float32)
    alive = np.zeros((t_count, m), bool)
    pos[key], alive[key] = p0, True
    lk = {"winSize": (21, 21), "maxLevel": 3}
    for d in (1, -1):
        cur, ok, t = p0.copy(), np.ones(m, bool), key
        while 0 <= t + d < t_count:
            nxt = t + d
            fwd, st1, _ = cv2.calcOpticalFlowPyrLK(shot.gray[t], shot.gray[nxt], cur, None, **lk)  # type: ignore[call-overload]
            back, st2, _ = cv2.calcOpticalFlowPyrLK(shot.gray[nxt], shot.gray[t], fwd, None, **lk)  # type: ignore[call-overload]
            fb = np.linalg.norm(back - cur, axis=1)
            xi = np.clip(np.round(fwd[:, 0]).astype(int), 0, shot.mf.width - 1)
            yi = np.clip(np.round(fwd[:, 1]).astype(int), 0, shot.mf.height - 1)
            ok &= (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.5) & (inside[nxt][yi, xi] > 0)
            cur = fwd
            pos[nxt], alive[nxt] = cur, ok
            t = nxt
    return Anchors(p0, pos, alive)


def klt_material(
    shot: RealShot,
    cr: Crop,
    s: SolvedShape,
    dense: np.ndarray,
    key: int,
    an: Anchors,
    radius_px: float,
    min_anchors: int = 8,
) -> np.ndarray:
    """Material position of each point at each frame of the shape, (T, N, 2) crop plate px
    (NaN where fewer than `min_anchors` corners near the point are still tracked): the
    key-frame point moved by the similarity its corners' tracks give from the key frame."""
    sx, sy = shot.sx, shot.sy
    off = np.array([cr.x0, cr.y0], float)
    kp = (dense[key - s.first, :, :2] + off + 0.5) * [sx, sy] - 0.5  # model px
    near = (
        np.linalg.norm(an.key[None] - kp[:, None], axis=2) < radius_px * sx
        if radius_px > 0
        else np.ones((len(kp), len(an.key)), bool)
    )
    mat = np.full((dense.shape[0], len(kp), 2), np.nan)
    for i in range(dense.shape[0]):
        t = s.first + i
        cache: dict[bytes, np.ndarray | None] = {}
        for j in range(len(kp)):
            sel = near[j] & an.alive[t]
            if sel.sum() < min_anchors:
                continue
            h = sel.tobytes()
            if h not in cache:
                cache[h] = cv2.estimateAffinePartial2D(
                    an.key[sel], an.pos[t][sel], method=cv2.LMEDS
                )[0]
            a = cache[h]
            if a is not None:
                mat[i, j] = (a[:, :2] @ kp[j] + a[:, 2] + 0.5) / [sx, sy] - 0.5 - off
    return mat


def silhouette_material(
    masks: list[np.ndarray], s: SolvedShape, dense: np.ndarray, key: int, blur: float = 3.0
) -> np.ndarray:
    """Material positions for a rigid object from its silhouette: the key-frame mask is
    registered to each frame's mask with an affine ECC warp, warm-started from the
    neighbouring frame, outward from the key. Needs no texture and no flow. (T, N, 2) crop
    plate px, NaN where ECC fails."""
    kp = dense[key - s.first, :, :2]
    mat = np.full((dense.shape[0], len(kp), 2), np.nan)
    mat[key - s.first] = kp

    def soft(m: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur((m >= 0.5).astype(np.float32), (0, 0), blur)

    tmpl = soft(masks[key])
    full = np.ones(tmpl.shape, np.uint8)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    for d in (1, -1):
        w = np.eye(2, 3, dtype=np.float32)
        t = key + d
        while s.first <= t <= s.last:
            try:
                _, w = cv2.findTransformECC(
                    tmpl, soft(masks[t]), w, cv2.MOTION_AFFINE, crit, full, 5
                )
            except cv2.error:
                break
            mat[t - s.first] = kp @ w[:, :2].T + w[:, 2]
            t += d
    return mat


def slide_stats(
    shot: RealShot, cr: Crop, s: SolvedShape, dense: np.ndarray, key: int, mat: np.ndarray
) -> tuple[dict[str, Any], np.ndarray]:
    """Tangential (slide) and normal error of the solved points against their material
    positions, excluding points cut by the plate border; and per point slide for overlays."""
    pts = dense[:, :, :2]
    tg = np.stack([tangents(p) for p in pts])
    nm = np.stack([normals(p) for p in pts])
    e = pts - mat
    tan = np.abs(np.einsum("tnd,tnd->tn", e, tg))
    nrm = np.abs(np.einsum("tnd,tnd->tn", e, nm))
    xy = pts + np.array([cr.x0, cr.y0], float)
    edge = (
        (xy[..., 0] < EDGE_PX)
        | (xy[..., 1] < EDGE_PX)
        | (xy[..., 0] > shot.pw - 1 - EDGE_PX)
        | (xy[..., 1] > shot.ph - 1 - EDGE_PX)
    )
    gap = np.abs(np.arange(s.first, s.last + 1) - key)[:, None].repeat(pts.shape[1], axis=1)
    valid = ~np.isnan(tan) & (gap > 0)
    body = valid & ~edge
    out: dict[str, Any] = {
        "measured": float(valid.sum() / max((gap > 0).sum(), 1)),
        "edge_points": float((valid & edge).sum() / max(valid.sum(), 1)),
    }
    if body.any():
        out |= {
            "ref_slide_p50": float(np.percentile(tan[body], 50)),
            "ref_slide_p95": float(np.percentile(tan[body], 95)),
            "ref_slide_max": float(tan[body].max()),
            "ref_normal_p95": float(np.percentile(nrm[body], 95)),
        }
        for lo, hi in ((1, 20), (21, 60), (61, 999)):
            sel = body & (gap >= lo) & (gap <= hi)
            if sel.any():
                out[f"ref_slide_p95_gap{lo}_{hi}"] = float(np.percentile(tan[sel], 95))
    if (valid & edge).any():
        out["edge_slide_p95"] = float(np.percentile(tan[valid & edge], 95))
    return out, np.where(valid, tan, np.nan)


def overlays(
    shot: RealShot,
    cr: Crop,
    shapes: list[SolvedShape],
    dense: dict[str, np.ndarray],
    frames: list[int],
    masks: list[np.ndarray],
    out: Path,
    colour: dict[str, np.ndarray],
) -> None:
    """Spline (white), SAM mask edge (blue), control points coloured by slide (green under
    1 px, yellow under 3 px, red above, grey unmeasured) on the model frame crop."""
    sx, sy = shot.sx, shot.sy
    for t in frames:
        img = cv2.cvtColor(shot.gray[t], cv2.COLOR_GRAY2BGR)
        img = img[cr.my0 : cr.my1, cr.mx0 : cr.mx1].copy()
        img = cv2.resize(img, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)

        def px(p: np.ndarray) -> np.ndarray:
            u = (p + [cr.x0, cr.y0] + 0.5) * [sx, sy] - 0.5 - [cr.mx0, cr.my0]
            return np.round(u * UP).astype(np.int32)

        edge = (masks[t] >= 0.5).astype(np.uint8)
        cs, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            cv2.polylines(
                img, [px(c.reshape(-1, 2).astype(float))], True, (255, 140, 0), 1, cv2.LINE_AA
            )
        for s in shapes:
            if not s.first <= t <= s.last:
                continue
            shp = dense[s.id][t - s.first]
            cv2.polylines(img, [px(evaluate(shp, 16))], True, (255, 255, 255), 1, cv2.LINE_AA)
            sl = colour[s.id][t - s.first]
            for j, p in enumerate(px(shp[:, :2])):
                v = sl[j]
                c = (
                    (128, 128, 128)
                    if np.isnan(v)
                    else (0, 200, 0)
                    if v < 1
                    else (0, 220, 255)
                    if v < 3
                    else (0, 0, 255)
                )
                cv2.circle(img, (int(p[0]), int(p[1])), 4, c, -1, cv2.LINE_AA)
                if j % 4 == 0:
                    cv2.putText(
                        img,
                        str(j),
                        (int(p[0]) + 5, int(p[1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
        cv2.putText(
            img, str(shot.frames[t]), (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2
        )
        cv2.imwrite(str(out / f"overlay_{shot.frames[t]}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def _override(st: SplineJobSettings, sets: list[str]) -> SplineJobSettings:
    """Apply `field=value` overrides to TrackSettings or the job settings (decision 0002
    ablations). Tuples take comma-separated values."""

    def cast(old: Any, v: str) -> Any:
        if isinstance(old, tuple):
            return tuple(float(x) for x in v.split(","))
        if isinstance(old, bool):
            return v.lower() in ("1", "true", "yes", "on")
        return type(old)(float(v))

    names = {f.name for f in dataclasses.fields(TrackSettings)}
    track = {
        k: cast(getattr(st.track, k), v) for k, v in (kv.split("=", 1) for kv in sets) if k in names
    }
    job = {
        k: cast(getattr(st, k), v) for k, v in (kv.split("=", 1) for kv in sets) if k not in names
    }
    return dataclasses.replace(st, track=dataclasses.replace(st.track, **track), **job)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("project", type=Path)
    ap.add_argument("obj")
    ap.add_argument("--key", type=int, help="topology key frame (default: first prompted frame)")
    ap.add_argument("--rekey", default="", help="comma-separated re-key frames")
    ap.add_argument("--first", type=int)
    ap.add_argument("--last", type=int)
    ap.add_argument("--source", choices=("logits", "mask"), default="logits")
    ap.add_argument("--threshold", type=float, default=0.5, help="PRF-R09 mask threshold")
    ap.add_argument(
        "--reference",
        choices=("klt", "silhouette"),
        default="klt",
        help="independent slide reference: KLT corners, or silhouette ECC (rigid objects)",
    )
    ap.add_argument("--anchor-radius", type=float, default=120.0, help="plate px; 0 = whole object")
    ap.add_argument("--set", action="append", default=[], help="TrackSettings or job field=value")
    ap.add_argument("--overlay", default="", help="comma-separated plate frames to draw")
    ap.add_argument("--save", action="store_true", help="write splines/<obj>.json in the project")
    ap.add_argument("--flow-cache", type=Path, default=Path("plates/b4/_flow"))
    ap.add_argument("--workers", type=int, default=1, help="threads in the solve (same result)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    shot = RealShot(a.project, a.obj, a.first, a.last)
    info = next(o for o in shot.proj.objects if o.id == a.obj)
    anchors = PromptLog(a.project / "prompts.jsonl").anchors(a.obj)
    key_frame = (
        a.key or info.key_frame or next((f for f in anchors if f in shot.frames), shot.frames[0])
    )
    key = shot.frames.index(key_frame)
    rekeys = [shot.frames.index(int(f)) for f in a.rekey.split(",") if f] or [
        shot.frames.index(f) for f in info.rekey_frames if f in shot.frames
    ]
    sp = info.spline
    st = _override(SplineJobSettings(sp.max_points, sp.fit_tol, sp.key_tol, sp.smoothing), a.set)
    cr = shot.crop()
    t_load = time.perf_counter()
    masks = shot.masks(cr, a.source, a.threshold)
    t_masks = time.perf_counter()
    flows = shot.flows(cr, a.flow_cache)
    t_flow = time.perf_counter()
    print(
        f"{a.obj}: frames {shot.frames[0]}-{shot.frames[-1]}, key {key_frame}, crop"
        f" {cr.size[0]}x{cr.size[1]} at ({cr.x0}, {cr.y0}); load {t_load - t0:.1f} s,"
        f" masks {t_masks - t_load:.1f} s, flow {t_flow - t_masks:.1f} s",
        flush=True,
    )
    shapes = solve_object(
        a.obj,
        masks,
        flows,
        key,
        rekeys,
        st,
        progress=lambda d, n: print(f"  shape {d}/{n}", flush=True),
        frame_area=shot.pw * shot.ph,
        workers=a.workers,
    )
    t_solve = time.perf_counter()
    an = klt_anchors(shot, key)
    report: dict[str, Any] = {
        "project": str(a.project),
        "obj": a.obj,
        "frames": [shot.frames[0], shot.frames[-1]],
        "key": key_frame,
        "rekeys": [shot.frames[r] for r in rekeys],
        "source": a.source,
        "reference": a.reference,
        "anchor_radius": a.anchor_radius,
        "anchors": len(an.key),
        "settings": dataclasses.asdict(st),
        "crop": dataclasses.asdict(cr),
        "seconds": {
            "load": t_load - t0,
            "masks": t_masks - t_load,
            "flow": t_flow - t_masks,
            "solve": t_solve - t_flow,
        },
        "shapes": [],
    }
    dense: dict[str, np.ndarray] = {}
    colour: dict[str, np.ndarray] = {}
    for s in shapes:
        d = interpolate_keys(s.keys, s.first, s.last)
        dense[s.id] = d
        row: dict[str, Any] = {
            "id": s.id,
            "mode": s.mode,
            "frames": [shot.frames[s.first], shot.frames[s.last]],
            "points": s.point_count,
            "keys": len(s.keys),
            "needs_key": len(s.needs_key),
            "needs_key_frames": [shot.frames[t] for t in s.needs_key][:40],
            **s.metrics,
        }
        if len(d) >= 3:  # chatter an artist sees: second difference of the exported points
            jit = np.linalg.norm(d[2:, :, :2] - 2 * d[1:-1, :, :2] + d[:-2, :, :2], axis=2)
            row |= {
                "jitter_p50": float(np.median(jit)),
                "jitter_p95": float(np.percentile(jit, 95)),
            }
        # References are tied to the object key frame: shapes born elsewhere are not measured.
        if s.first <= key <= s.last and s.last > s.first:
            if a.reference == "silhouette":
                mat = silhouette_material(masks, s, d, key)
            else:
                mat = klt_material(shot, cr, s, d, key, an, a.anchor_radius)
            stats, colour[s.id] = slide_stats(shot, cr, s, d, key, mat)
            row |= stats
        else:
            colour[s.id] = np.full(d.shape[:2], np.nan)
        report["shapes"].append(row)
        print(
            "  "
            + ", ".join(
                f"{n} {v:.3f}" if isinstance(v, float) else f"{n} {v}"
                for n, v in row.items()
                if n != "needs_key_frames"
            ),
            flush=True,
        )
    (a.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if a.save:
        moved = []
        for s in shapes:
            keys = {t: v.copy() for t, v in s.keys.items()}
            for v in keys.values():
                v[:, 0::2] += cr.x0
                v[:, 1::2] += cr.y0
            moved.append(dataclasses.replace(s, keys=keys))
        print("saved", storage.save(a.project, a.obj, moved, shot.frames[0]))
    want = [int(f) for f in a.overlay.split(",") if f]
    if not want:
        n = len(shot.frames) - 1
        want = sorted({shot.frames[i] for i in (0, n // 4, key, (3 * n) // 4, n)})
    overlays(shot, cr, shapes, dense, [shot.frames.index(f) for f in want], masks, a.out, colour)
    print(f"done in {time.perf_counter() - t0:.1f} s; report {a.out / 'report.json'}")


if __name__ == "__main__":
    main()
