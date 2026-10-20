"""Track-then-fit (PRD 9, stage 4).

Points are fitted once on the key frame and then carried by optical flow; each frame a
small least-squares problem pulls them onto the mask edge, and only the normal component
of that correction is kept, so points never slide along the outline.
"""

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from sam3roto.splines.bezier import coverage_iou, cubic
from sam3roto.splines.fit import _reparam, contour_from_mask
from sam3roto.splines.flow import sample
from sam3roto.splines.parallel import Ahead, pmap


@dataclass(frozen=True)
class TrackSettings:
    w_c: float = 1.0  # stay on the mask edge
    w_f: float = 0.5  # follow image motion
    w_s: float = 0.2  # keep spacing
    w_a: float = 0.1  # smooth motion
    normal_samples: tuple[float, ...] = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0)  # px off the curve
    # PRD 9 says 2 px; at that value any object slower than 2 px/frame against a static
    # background gets half its motion. See docs/decisions/0002-spline-flow-prediction.md.
    disagree_px: float = 0.5  # inside/outside flow disagreement that favours inside
    affine_depth_px: float = 8.0  # interior region used for the shape's affine motion
    local_px: tuple[float, float] = (0.5, 2.0)  # local deviation blended in over this range
    edge_px: float = 2.0  # local flow trusted only this close to the mask edge
    # Decision 0008 item 3: keep only the normal part of the local deviation from the affine
    # motion (along an edge its tangential part is the aperture problem).
    local_normal_only: bool = True
    # Decision 0008 item 4: register the key-frame mask to each frame's mask (affine ECC) and
    # use that motion where the registered mask matches (IoU ramp), for textureless rigid
    # objects where interior flow under-reads the motion.
    silhouette_prior: bool = True
    silhouette_iou: tuple[float, float] = (0.95, 0.98)
    # Handle carry: each segment keeps the previous frame's handles (moved with its anchors)
    # unless refitting them to this frame's contour fits better by more than this mean
    # distance in px. Handles then stop following SAM's sub-pixel edge noise, which otherwise
    # keeps a key on every frame. 0 refits every frame. Decision 0008 approval 7.
    handle_carry_px: float = 0.25
    refit_px: float = 2.5  # drift guard: mean contour distance
    refit_frames: int = 3
    min_iou: float = 0.92


@dataclass
class TrackResult:
    shapes: np.ndarray  # (T, N, 6)
    predictions: np.ndarray  # (T, N, 2) flow predictions (key frame: the fit itself)
    needs_key: list[int] = field(default_factory=list)  # frame indices flagged by drift guard
    contour_dist: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (T,) mean |d|
    iou: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (T,)


def tangents(pts: np.ndarray) -> np.ndarray:
    t = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)


def normals(pts: np.ndarray) -> np.ndarray:
    """Outward unit normals for a clockwise (y-down) closed polygon."""
    t = tangents(pts)
    return np.stack([t[:, 1], -t[:, 0]], axis=1)


def _bbox(inside: np.ndarray, margin: int) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of the True pixels grown by `margin`, clipped to the array."""
    rows, cols = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
    if not len(rows):
        return None
    h, w = inside.shape
    return (
        max(int(cols[0]) - margin, 0),
        max(int(rows[0]) - margin, 0),
        min(int(cols[-1]) + 1 + margin, w),
        min(int(rows[-1]) + 1 + margin, h),
    )


@dataclass(frozen=True)
class DistanceField:
    """Signed distance to the 0.5 contour on a crop around the mask, px, positive outside.

    Exact inside the crop: every inside pixel is in the mask's bounding box, so the nearest
    edge pixel of any crop pixel is in the crop too. Samples beyond the crop clamp to its
    border, `SD_MARGIN` px from the mask; control points live within a few px of the edge.
    """

    d: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    x0: int
    y0: int

    def at(self, pts: np.ndarray) -> np.ndarray:
        return sample(self.d, pts - (self.x0, self.y0))

    def grad(self, pts: np.ndarray) -> np.ndarray:
        q = pts - (self.x0, self.y0)
        return np.stack([sample(self.gx, q), sample(self.gy, q)], axis=1)


SD_MARGIN = 32  # px
FRAME_PAD = 4  # px of "outside" added beyond a plate border the mask touches
ECC_MAX_PX = 512  # silhouette registration works on boxes downscaled to this long side


def signed_distance(soft: np.ndarray) -> DistanceField:
    """Distance field of `soft` (FR-SPL-03), on the mask's bounding box plus `SD_MARGIN`."""
    inside = soft >= 0.5
    box = _bbox(inside, SD_MARGIN)
    if box is None:  # empty mask: everything is far outside
        far = np.full((1, 1), float(SD_MARGIN), np.float32)
        zero = np.zeros((1, 1), np.float32)
        return DistanceField(far, zero, zero, 0, 0)
    x0, y0, x1, y1 = box
    h, w = inside.shape
    # Beyond the plate is outside the mask, as in `contour_from_mask` (zero padding): an
    # outline cut by the frame edge runs along it at -0.5 px and needs an edge there.
    px0, py0 = FRAME_PAD * (x0 == 0), FRAME_PAD * (y0 == 0)
    px1, py1 = FRAME_PAD * (x1 == w), FRAME_PAD * (y1 == h)
    crop = np.pad(inside[y0:y1, x0:x1], ((py0, py1), (px0, px1)))
    x0, y0 = x0 - px0, y0 - py0
    # Exact Euclidean distance (OpenCV's precise mask); same as scipy's EDT, about 10x
    # faster, which matters for person-sized shapes at UHD (B4).
    d_in = cv2.distanceTransform(crop.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d_out = cv2.distanceTransform((~crop).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d = np.where(crop, 0.5 - d_in, d_out - 0.5).astype(np.float32)
    gy, gx = (np.asarray(g) for g in np.gradient(d))
    return DistanceField(d, gx, gy, x0, y0)


def affine_motion(flow: np.ndarray, sd: DistanceField, depth: float) -> np.ndarray | None:
    """Robust (Huber) affine fit to the flow deep inside the mask; (2, 3) or None."""
    ys, xs = np.nonzero(sd.d < 0.5 - depth)  # more than `depth` px inside
    xs, ys = xs + sd.x0, ys + sd.y0
    if len(xs) < 50:
        return None
    step = max(1, len(xs) // 4000)
    xs, ys = xs[::step].astype(np.float64), ys[::step].astype(np.float64)
    f = flow[ys.astype(int), xs.astype(int)].astype(np.float64)
    a = np.stack([xs, ys, np.ones_like(xs)], axis=1)
    w = np.ones(len(xs))
    sol = np.zeros((3, 2))
    for _ in range(5):  # IRLS with Huber weights, 1 px scale
        sw = np.sqrt(w)[:, None]
        sol, *_ = np.linalg.lstsq(a * sw, f * sw, rcond=None)
        r = np.linalg.norm(a @ sol - f, axis=1)
        w = np.where(r <= 1.0, 1.0, 1.0 / np.maximum(r, 1e-9))
    return sol.T


def predict(
    pts: np.ndarray,
    flow: np.ndarray,
    settings: TrackSettings,
    sd: DistanceField | None = None,
) -> np.ndarray:
    """Stage 4 step 2: flow prediction for each control point.

    Local flow is the median on short normal segments inside and outside the curve (inside
    only when they disagree). Flow near a motion boundary is blurred, so when `sd` (the current
    mask's distance field) is given, the shape's affine motion from deep-interior flow is used
    and the local flow only where it deviates from it by more than `local_px` (non-rigid
    parts), and only for points within `edge_px` of the edge: a point that has left the
    object samples background flow and would be left behind.
    """
    n = normals(pts)
    offs = np.asarray(settings.normal_samples)
    inside = pts[:, None, :] - n[:, None, :] * offs[None, :, None]
    outside = pts[:, None, :] + n[:, None, :] * offs[None, :, None]
    k = len(offs)
    f_in = sample(flow, inside.reshape(-1, 2)).reshape(-1, k, 2)
    f_out = sample(flow, outside.reshape(-1, 2)).reshape(-1, k, 2)
    m_in = np.median(f_in, axis=1)
    m_out = np.median(f_out, axis=1)
    m_all = np.median(np.concatenate([f_in, f_out], axis=1), axis=1)
    disagree = np.linalg.norm(m_in - m_out, axis=1) > settings.disagree_px
    local = pts + np.where(disagree[:, None], m_in, m_all)
    aff = None if sd is None else affine_motion(flow, sd, settings.affine_depth_px)
    if sd is None or aff is None:
        return local
    rigid = pts + np.c_[pts, np.ones(len(pts))] @ aff.T
    dev = local - rigid
    if settings.local_normal_only:
        dev = np.einsum("ij,ij->i", dev, n)[:, None] * n
    lo, hi = settings.local_px
    w = np.clip((np.linalg.norm(dev, axis=1) - lo) / (hi - lo), 0.0, 1.0)
    w = np.where(np.abs(sd.at(pts)) <= settings.edge_px, w, 0.0)
    return rigid + w[:, None] * dev


def register_silhouette(
    key_mask: np.ndarray, mask: np.ndarray, w0: np.ndarray, blur: float = 3.0
) -> tuple[np.ndarray, float]:
    """Affine warp (2, 3) taking key-frame mask coordinates to `mask`, by ECC on blurred
    masks over their joint box, warm-started from `w0`; and the IoU of the warped key mask
    with `mask` (0 when ECC fails). Boxes over `ECC_MAX_PX` are registered downscaled."""
    k_in, m_in = key_mask >= 0.5, mask >= 0.5
    box = _bbox(k_in | m_in, 48)
    if box is None or not k_in.any() or not m_in.any():
        return w0, 0.0
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    f = min(1.0, ECC_MAX_PX / max(bw, bh))
    size = (max(8, round(bw * f)), max(8, round(bh * f)))
    sc = np.array([size[0] / bw, size[1] / bh])  # scaled px = sc * (box px + 0.5) - 0.5
    c = 0.5 * (sc - 1.0)
    b = np.array([x0, y0], np.float64)

    def soft(m: np.ndarray) -> np.ndarray:
        crop = m[y0:y1, x0:x1].astype(np.float32)
        if f < 1.0:
            crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(crop, (0, 0), max(1.0, blur * f))

    # Plate coordinates -> box coordinates -> scaled box coordinates (x_s = sc * x + c).
    a0 = w0[:, :2].astype(np.float64)
    t0 = a0 @ b + w0[:, 2] - b
    a_s = a0 * sc[:, None] / sc[None, :]
    ws = np.c_[a_s, sc * t0 + c - a_s @ c].astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    tmpl, img = soft(k_in), soft(m_in)
    try:
        _, ws = cv2.findTransformECC(
            tmpl, img, ws, cv2.MOTION_AFFINE, crit, np.ones(tmpl.shape, np.uint8), 5
        )
    except cv2.error:
        return w0, 0.0
    a_s = ws[:, :2].astype(np.float64)
    a = a_s * sc[None, :] / sc[:, None]
    t = (ws[:, 2] - c + a_s @ c) / sc
    w = np.c_[a, t + b - a @ b]
    warped = cv2.warpAffine(tmpl, ws, size) >= 0.5
    sub = img >= 0.5
    union = np.logical_or(warped, sub).sum()
    return w, float(np.logical_and(warped, sub).sum() / max(union, 1))


def solve(
    pred: np.ndarray,
    cur: np.ndarray,
    prev: np.ndarray | None,
    sd: DistanceField,
    rest: np.ndarray,
    settings: TrackSettings,
) -> np.ndarray:
    """Stage 4 step 3: minimise the PRD 9 energy, warm-started from the prediction.

    `rest` are the key frame's neighbour spacings, rescaled by the caller for the shape's
    current size so the spacing term does not fight uniform scaling. The Jacobian is
    analytic.
    """
    n = len(pred)
    wc, wf, ws, wa = (np.sqrt(w) for w in (settings.w_c, settings.w_f, settings.w_s, settings.w_a))
    accel = prev is not None
    rows = n * (4 + (2 if accel else 0))
    eye = np.eye(2 * n)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = x.reshape(n, 2)
        r = [wc * sd.at(p), wf * (p - pred).ravel()]
        r.append(ws * (np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1) - rest))
        if accel:
            r.append(wa * (p - 2 * cur + prev).ravel())
        return np.concatenate(r)

    def jacobian(x: np.ndarray) -> np.ndarray:
        p = x.reshape(n, 2)
        j = np.zeros((rows, 2 * n))
        idx = np.arange(n)
        g = sd.grad(p)
        j[idx, 2 * idx] = wc * g[:, 0]
        j[idx, 2 * idx + 1] = wc * g[:, 1]
        j[n : 3 * n] = wf * eye
        d = np.roll(p, -1, axis=0) - p
        u = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
        nxt = (idx + 1) % n
        r0 = 3 * n
        j[r0 + idx, 2 * idx] -= ws * u[:, 0]
        j[r0 + idx, 2 * idx + 1] -= ws * u[:, 1]
        j[r0 + idx, 2 * nxt] += ws * u[:, 0]
        j[r0 + idx, 2 * nxt + 1] += ws * u[:, 1]
        if accel:
            j[4 * n :] = wa * eye
        return j

    fit = least_squares(residuals, pred.ravel(), jac=jacobian, method="trf")  # type: ignore[arg-type]
    return fit.x.reshape(n, 2)


def normal_snap(
    solved: np.ndarray,
    pred: np.ndarray,
    sd: DistanceField | None = None,
    corners: np.ndarray | None = None,
) -> np.ndarray:
    """Stage 4 step 4: keep only the normal component of the correction.

    The normal is the curve normal from neighbour points, except at `corners` where that is
    ill-defined (a sharp tip) and can discard the pull back to the edge; there the mask's
    distance-field gradient (the true edge normal) is used. Smooth points keep the curve
    normal because on jittery masks the gradient is noisy.
    """
    n = normals(pred)
    if sd is not None and corners is not None and corners.any():
        g = sd.grad(pred)
        mag = np.linalg.norm(g, axis=1, keepdims=True)
        use = corners[:, None] & (mag > 0.5)
        n = np.where(use, g / np.maximum(mag, 1e-12), n)
    along = np.einsum("ij,ij->i", solved - pred, n)
    return pred + along[:, None] * n


def _local_frames(pts: np.ndarray) -> np.ndarray:
    """Per-point rotation angle of the neighbour chord."""
    t = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    return np.arctan2(t[:, 1], t[:, 0])


def _rotate(v: np.ndarray, ang: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1)


class HandleModel:
    """Stage 4 step 5: handles from neighbour points, fitted to the contour.

    Fallback directions are the key frame's handle directions expressed relative to the
    neighbour chord (so corners stay corners). When the frame's contour is usable, both
    handles of every segment are solved by linear least squares against the contour run
    between its anchors; smooth (non-corner) anchors then get a shared tangent direction so
    the curve stays G1, and lengths are re-solved for those directions.
    """

    def __init__(self, key: np.ndarray, carry_px: float = 0.0) -> None:
        self.key = key
        self.carry_px = carry_px
        self._relative(key)
        cos = -np.einsum("ij,ij->i", self.in_dir, self.out_dir)
        self.smooth = cos > 0.995  # in and out handles collinear at the key frame

    def _relative(self, shape: np.ndarray) -> None:
        """Handle directions relative to the neighbour chord and lengths relative to the
        segment, the state that moves handles with their anchors."""
        pts = shape[:, :2]
        ang = _local_frames(pts)
        self.in_dir = _rotate(shape[:, 2:4] - pts, -ang)
        self.out_dir = _rotate(shape[:, 4:6] - pts, -ang)
        chord = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1) + 1e-9
        self.out_ratio = np.linalg.norm(self.out_dir, axis=1) / chord
        self.in_ratio = np.linalg.norm(self.in_dir, axis=1) / np.roll(chord, 1)
        self.in_dir /= np.linalg.norm(self.in_dir, axis=1, keepdims=True) + 1e-12
        self.out_dir /= np.linalg.norm(self.out_dir, axis=1, keepdims=True) + 1e-12

    def restart(self) -> None:
        """Carry from the key frame again (each tracking direction starts there)."""
        self._relative(self.key)

    def handles(self, pts: np.ndarray, contour: np.ndarray | None) -> np.ndarray:
        n = len(pts)
        ang = _local_frames(pts)
        chord = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        v_out = _rotate(self.out_dir, ang) * (self.out_ratio * chord)[:, None]
        v_in = _rotate(self.in_dir, ang) * (self.in_ratio * np.roll(chord, 1))[:, None]
        carried = (v_out.copy(), v_in.copy())
        runs = _contour_runs(pts, contour)
        if runs is not None:
            for i, run in enumerate(runs):
                j = (i + 1) % n
                fit = _free_handles(pts[i], pts[j], run)
                if fit is not None:
                    v_out[i], v_in[j] = fit
            # Shared tangent at smooth anchors, then lengths for those directions.
            u_out = v_out / (np.linalg.norm(v_out, axis=1, keepdims=True) + 1e-12)
            u_in = v_in / (np.linalg.norm(v_in, axis=1, keepdims=True) + 1e-12)
            shared = u_out - u_in
            shared /= np.linalg.norm(shared, axis=1, keepdims=True) + 1e-12
            d_out = np.where(self.smooth[:, None], shared, u_out)
            d_in = np.where(self.smooth[:, None], -shared, u_in)
            for i, run in enumerate(runs):
                j = (i + 1) % n
                a0 = float(np.linalg.norm(v_out[i]))
                b0 = float(np.linalg.norm(v_in[j]))
                a, b = _solve_lengths(pts[i], pts[j], d_out[i], d_in[j], run, a0, b0)
                v_out[i], v_in[j] = d_out[i] * a, d_in[j] * b
            if self.carry_px > 0:
                v_out, v_in = self._carry(pts, runs, carried, (v_out, v_in))
        out = np.empty((n, 6))
        out[:, :2] = pts
        out[:, 2:4] = pts + v_in
        out[:, 4:6] = pts + v_out
        if self.carry_px > 0:
            self._relative(out)
        return out

    def _carry(
        self,
        pts: np.ndarray,
        runs: list[np.ndarray],
        carried: tuple[np.ndarray, np.ndarray],
        refit: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per segment, the carried handles unless the refit is better by `carry_px`. A
        smooth anchor between a carried and a refit segment keeps the carried tangent, and
        the refit segment's lengths are solved again for it, so the curve stays G1."""
        n = len(pts)
        (c_out, c_in), (r_out, r_in) = carried, refit
        keep = np.array(
            [
                _segment_error(pts[i], c_out[i], c_in[(i + 1) % n], pts[(i + 1) % n], run)
                <= _segment_error(pts[i], r_out[i], r_in[(i + 1) % n], pts[(i + 1) % n], run)
                + self.carry_px
                for i, run in enumerate(runs)
            ]
        )
        v_out, v_in = r_out.copy(), r_in.copy()
        for i in np.flatnonzero(keep):
            j = (i + 1) % n
            v_out[i], v_in[j] = c_out[i], c_in[j]
        for i in np.flatnonzero(~keep):
            j = (i + 1) % n
            d_out, d_in = _unit(v_out[i]), _unit(v_in[j])
            mixed = False
            if self.smooth[i] and keep[i - 1]:  # anchor i: incoming segment carried
                d_out, mixed = -_unit(c_in[i]), True
            if self.smooth[j] and keep[j]:  # anchor j: outgoing segment carried
                d_in, mixed = -_unit(c_out[j]), True
            if mixed:
                a0, b0 = float(np.linalg.norm(v_out[i])), float(np.linalg.norm(v_in[j]))
                a, b = _solve_lengths(pts[i], pts[j], d_out, d_in, runs[i], a0, b0)
                v_out[i], v_in[j] = d_out * a, d_in * b
        return v_out, v_in


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def _segment_error(
    p0: np.ndarray, v_out: np.ndarray, v_in: np.ndarray, p3: np.ndarray, run: np.ndarray
) -> float:
    """Mean distance from the contour run to one cubic segment (densely sampled)."""
    poly = cubic(np.array([p0, p0 + v_out, p3 + v_in, p3]), np.linspace(0.0, 1.0, 48))
    return float(np.linalg.norm(run[:, None] - poly[None], axis=2).min(axis=1).mean())


def _contour_runs(pts: np.ndarray, contour: np.ndarray | None) -> list[np.ndarray] | None:
    """Contour samples between consecutive anchors, or None if they are out of order."""
    if contour is None:
        return None
    m = len(contour)
    idx = np.argmin(np.linalg.norm(contour[None] - pts[:, None], axis=2), axis=1)
    steps = (np.roll(idx, -1) - idx) % m
    if steps.sum() != m or (steps < 3).any():
        return None
    return [contour[(idx[i] + np.arange(steps[i] + 1)) % m] for i in range(len(pts))]


def _free_handles(
    p0: np.ndarray, p3: np.ndarray, run: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Least-squares P1, P2 of one cubic with fixed ends; returns handle vectors."""

    def lsq(u: np.ndarray) -> np.ndarray:
        b = np.stack([(1 - u) ** 3, 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u**2, u**3], axis=1)
        rhs = run - np.outer(b[:, 0], p0) - np.outer(b[:, 3], p3)
        sol, *_ = np.linalg.lstsq(b[:, 1:3], rhs, rcond=None)
        return sol

    u = _chord(run)
    sol = lsq(u)
    for _ in range(2):
        u = _reparam(np.array([p0, sol[0], sol[1], p3]), run, u)
        sol = lsq(u)
    chord = float(np.linalg.norm(p3 - p0))
    vo, vi = sol[0] - p0, sol[1] - p3
    if not (0 < np.linalg.norm(vo) < 1.5 * chord and 0 < np.linalg.norm(vi) < 1.5 * chord):
        return None
    return vo, vi


def _chord(run: np.ndarray) -> np.ndarray:
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(run, axis=0), axis=1))])
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(run))


def _solve_lengths(
    p0: np.ndarray,
    p3: np.ndarray,
    d0: np.ndarray,
    d3: np.ndarray,
    run: np.ndarray,
    a0: float,
    b0: float,
) -> tuple[float, float]:
    """Linear least squares for the two handle lengths of one segment."""
    u = _chord(run)
    b1, b2 = 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u**2
    base = cubic(np.array([p0, p0, p3, p3]), u)
    A = np.stack([(b1[:, None] * d0).ravel(), (b2[:, None] * d3).ravel()], axis=1)
    sol, *_ = np.linalg.lstsq(A, (run - base).ravel(), rcond=None)
    chord = float(np.linalg.norm(p3 - p0))
    a, b = float(sol[0]), float(sol[1])
    if not (0 < a < chord and 0 < b < chord):
        return a0, b0
    return a, b


def _contour(mask: np.ndarray) -> np.ndarray | None:
    try:
        return contour_from_mask(mask)
    except ValueError:
        return None


def _registrations(
    masks: Sequence[np.ndarray], key: int, direction: int
) -> Iterator[tuple[np.ndarray, float]]:
    """Silhouette registration of the key-frame mask to each frame, outward from `key` in
    `direction`, each warm-started from the one before (it never depends on the tracking)."""
    w = np.eye(2, 3)
    t = key
    while 0 <= t + direction < len(masks):
        w, iou = register_silhouette(masks[key], masks[t + direction], w)
        yield w, iou
        t += direction


def track(
    key_shape: np.ndarray,
    key: int,
    masks: Sequence[np.ndarray],
    flows: Callable[[int, int], np.ndarray],
    settings: TrackSettings | None = None,
    cancelled: Callable[[], bool] | None = None,
    pool: Executor | None = None,
) -> TrackResult:
    """Track a key-frame shape through every frame, both directions from `key`.

    `masks` are soft plate-resolution masks per frame index; `flows(a, b)` returns dense
    flow from frame a to frame b in plate pixels. With a `pool` the work that does not depend
    on the tracking runs ahead on it and the two directions run at once (`flows` is then
    called from its threads); the result is the same.
    """
    st = settings or TrackSettings()
    t_count, n = len(masks), len(key_shape)
    shapes = np.zeros((t_count, n, 6))
    preds = np.zeros((t_count, n, 2))
    shapes[key] = key_shape
    preds[key] = key_shape[:, :2]
    key_pts = key_shape[:, :2]
    rest0 = np.linalg.norm(np.roll(key_pts, -1, axis=0) - key_pts, axis=1)
    perim0 = rest0.sum()
    # Submitted first: the direction loops below wait for them (`Ahead`).
    regs: dict[int, Ahead[tuple[np.ndarray, float]]] = {}
    if st.silhouette_prior:
        regs = {d: Ahead(pool, _registrations(masks, key, d)) for d in (1, -1)}
    sds = pmap(pool, signed_distance, masks)
    others = [t for t in range(t_count) if t != key]
    contours = dict(zip(others, pmap(pool, lambda t: _contour(masks[t]), others), strict=True))

    def run(direction: int) -> None:
        hm = HandleModel(key_shape, st.handle_carry_px)
        reg = iter(regs[direction]) if regs else None
        prev: np.ndarray | None = None
        cur = key_pts
        t = key
        while 0 <= t + direction < t_count:
            if cancelled and cancelled():
                raise InterruptedError
            nxt = t + direction
            pred = predict(cur, flows(t, nxt), st, sds[t])
            if reg is not None:
                w_sil, sil_iou = next(reg)
                lo, hi = st.silhouette_iou
                c = float(np.clip((sil_iou - lo) / (hi - lo), 0.0, 1.0))
                if c > 0.0:
                    pred = c * (key_pts @ w_sil[:, :2].T + w_sil[:, 2]) + (1.0 - c) * pred
            sd = sds[nxt]
            pp = np.roll(pred, -1, axis=0) - pred
            rest = rest0 * (np.linalg.norm(pp, axis=1).sum() / perim0)
            solved = solve(pred, cur, prev, sd, rest, st)
            pts = normal_snap(solved, pred, sd, ~hm.smooth)
            shapes[nxt] = hm.handles(pts, contours[nxt])
            preds[nxt] = pred
            prev, cur, t = cur, pts, nxt

    pmap(pool, run, (1, -1))
    # Drift guard (stage 4 step 6).
    dist = np.array([float(np.mean(np.abs(sds[t].at(shapes[t, :, :2])))) for t in range(t_count)])
    iou = np.array(pmap(pool, lambda t: coverage_iou(shapes[t], masks[t]), range(t_count)))
    flagged = set(np.flatnonzero(iou < st.min_iou).tolist())
    run_len = 0
    for t in range(t_count):
        run_len = run_len + 1 if dist[t] > st.refit_px else 0
        if run_len >= st.refit_frames:
            flagged.add(t)
    return TrackResult(shapes, preds, sorted(flagged), dist, iou)
