"""Synthetic shot generator (PRD section 14).

Writes linear EXR sequences plus ground truth: a textured shape over a textured
background, ground-truth coverage masks, and ground-truth material points (points fixed
to the object outline whose plate positions are known every frame).

Usage:
    uv run python tools/make_synthetic.py OUT_DIR --shape star --motion rotate --frames 48
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

SHAPES = ("star", "blob", "car")
MOTIONS = ("static", "translate", "rotate", "scale", "wobble", "occlusion", "enter")
SUPERSAMPLE = 4
TEX_SIZE = 512


@dataclass(frozen=True)
class ShotSpec:
    shape: str = "star"
    motion: str = "static"
    frames: int = 48
    width: int = 640
    height: int = 360
    first: int = 1001
    radius: float = 90.0  # object size in px
    material_points: int = 32
    sam_noise: bool = False  # 1-2 px boundary jitter and occasional holes
    peak: float = 1.0  # max linear highlight on the object (up to 50.0)
    exposure: float = 1.0  # global plate scale (0.01 for a dark plate)
    seed: int = 0


@dataclass
class Shot:
    spec: ShotSpec
    plates: np.ndarray  # (T, H, W, 3) float32 linear
    coverage: np.ndarray  # (T, H, W) float32 visible object coverage, 0..1
    masks: np.ndarray  # (T, H, W) bool, coverage >= 0.5
    noisy_masks: np.ndarray  # (T, H, W) bool, SAM-like masks (== masks if sam_noise off)
    points: np.ndarray  # (T, N, 2) float32 material points, plate px, y down
    visible: np.ndarray  # (T, N) bool, point inside frame and not occluded
    outline: np.ndarray  # (T, 720, 2) float32 dense GT outline; index = material parameter

    @property
    def frame_numbers(self) -> list[int]:
        return [self.spec.first + i for i in range(self.spec.frames)]


def _densify(poly: np.ndarray, n: int = 720) -> np.ndarray:
    """Resample a closed polygon to `n` points evenly spaced by arc length."""
    closed = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], axis=1)


def _shape_polygon(shape: str, radius: float, rng: np.random.Generator) -> np.ndarray:
    """Dense clockwise (in y-down coordinates) outline centred on the origin."""
    if shape == "star":
        ang = np.arange(10) * np.pi / 5 - np.pi / 2
        r = np.where(np.arange(10) % 2 == 0, radius, radius * 0.45)
        poly = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)
    elif shape == "blob":
        ang = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        r = np.full_like(ang, 1.0)
        for k in range(2, 6):
            r += rng.uniform(0.04, 0.12) * np.cos(k * ang + rng.uniform(0, 2 * np.pi))
        poly = np.stack([radius * r * np.cos(ang), radius * r * np.sin(ang)], axis=1)
    elif shape == "car":
        # Side profile, unit box roughly [-1, 1] x [-0.45, 0.35], y down.
        unit = [
            (-1.0, 0.25), (-0.98, 0.0), (-0.85, -0.08), (-0.45, -0.12), (-0.25, -0.42),
            (0.30, -0.45), (0.55, -0.15), (0.92, -0.08), (1.0, 0.05), (0.98, 0.25),
            (0.75, 0.25), (0.70, 0.35), (0.50, 0.35), (0.45, 0.25), (-0.45, 0.25),
            (-0.50, 0.35), (-0.70, 0.35), (-0.75, 0.25),
        ]  # fmt: skip
        poly = np.array(unit) * radius * 1.3
    else:
        raise ValueError(f"unknown shape {shape!r}")
    poly = _densify(poly.astype(np.float64))
    # Shoelace area > 0 means clockwise on screen when y points down.
    x, y = poly[:, 0], poly[:, 1]
    if np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y) < 0:
        poly = poly[::-1]
    return poly


def _texture(rng: np.random.Generator, tint: tuple[float, float, float], lo: float, hi: float):
    """Tileable multi-octave value noise, (TEX_SIZE, TEX_SIZE, 3) float32 linear."""
    acc = np.zeros((TEX_SIZE, TEX_SIZE), np.float32)
    for cells, amp in ((8, 1.0), (32, 0.5), (128, 0.35)):
        grid = rng.random((cells, cells)).astype(np.float32)
        tiled = np.tile(grid, (3, 3))
        up = cv2.resize(tiled, (TEX_SIZE * 3, TEX_SIZE * 3), interpolation=cv2.INTER_CUBIC)
        acc += amp * up[TEX_SIZE : 2 * TEX_SIZE, TEX_SIZE : 2 * TEX_SIZE]
    acc = (acc - acc.min()) / (acc.max() - acc.min())
    return (lo + (hi - lo) * acc)[..., None] * np.array(tint, np.float32)


def _sample(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return cv2.remap(
        tex,
        (u % TEX_SIZE).astype(np.float32),
        (v % TEX_SIZE).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


def _pose(spec: ShotSpec, t: int) -> tuple[float, float, float, float]:
    """(cx, cy, angle_rad, scale) of the object at frame index t."""
    cx, cy = spec.width / 2, spec.height / 2
    ang, scale = 0.0, 1.0
    m = spec.motion
    if m == "translate":
        cx += 2.0 * t - spec.frames
        cy += 0.5 * t - spec.frames / 4
    elif m == "rotate":
        ang = np.deg2rad(1.0 * t)
    elif m == "scale":
        scale = 0.8 + 0.4 * t / max(spec.frames - 1, 1)
    elif m == "occlusion":
        cx += 1.0 * t - spec.frames / 2
    elif m == "enter":
        start = -spec.radius * 1.5
        cx = start + (spec.width / 2 - start) * t / max(spec.frames - 1, 1)
    return cx, cy, ang, scale


def _outline(spec: ShotSpec, local: np.ndarray, t: int) -> np.ndarray:
    """Plate-space outline at frame t."""
    pts = local
    if spec.motion == "wobble":
        phi = np.arctan2(local[:, 1], local[:, 0])
        pts = local * (1.0 + 0.06 * np.sin(3 * phi + 0.3 * t))[:, None]
    cx, cy, ang, scale = _pose(spec, t)
    c, s = np.cos(ang), np.sin(ang)
    rot = np.array([[c, -s], [s, c]])
    return (pts @ rot.T) * scale + np.array([cx, cy])


def _rasterize(poly: np.ndarray, width: int, height: int) -> np.ndarray:
    """Anti-aliased coverage of a polygon, (H, W) float32 in 0..1."""
    big = np.zeros((height * SUPERSAMPLE, width * SUPERSAMPLE), np.uint8)
    # Pixel centres sit at integer coordinates; supersampled pixel k covers [k/S - 0.5 ...].
    scaled = (poly + 0.5) * SUPERSAMPLE - 0.5
    cv2.fillPoly(big, [np.round(scaled * 16).astype(np.int32)], 255, cv2.LINE_8, shift=4)
    small = cv2.resize(big, (width, height), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0


def _occluder(spec: ShotSpec, t: int) -> np.ndarray:
    """Vertical bar sweeping right to left across the object."""
    w = spec.width
    x0 = w * 0.85 - (w * 0.7) * t / max(spec.frames - 1, 1)
    bar = np.array([[x0, -10], [x0 + 40, -10], [x0 + 40, spec.height + 10], [x0, spec.height + 10]])
    return _rasterize(bar, spec.width, spec.height)


def _noisy_mask(
    spec: ShotSpec, outline: np.ndarray, occ: np.ndarray | None, rng: np.random.Generator
) -> np.ndarray:
    """SAM-like mask: smooth 1-2 px normal jitter of the boundary plus occasional holes."""
    n = len(outline)
    tangent = np.roll(outline, -1, axis=0) - np.roll(outline, 1, axis=0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    knots = rng.uniform(-2.0, 2.0, 24)
    jitter = np.interp(np.arange(n) * 24 / n, np.arange(25), np.append(knots, knots[0]))
    cov = _rasterize(outline + normal * jitter[:, None], spec.width, spec.height)
    mask = cov >= 0.5
    if rng.random() < 0.15:
        inside = np.argwhere(mask)
        if len(inside):
            y, x = inside[rng.integers(len(inside))]
            cv2.circle(mask.view(np.uint8), (int(x), int(y)), int(rng.integers(2, 4)), 0, -1)
    if occ is not None:
        mask &= occ < 0.5
    return mask


def make_shot(spec: ShotSpec) -> Shot:
    if spec.shape not in SHAPES or spec.motion not in MOTIONS:
        raise ValueError(f"shape must be one of {SHAPES}, motion one of {MOTIONS}")
    rng = np.random.default_rng(spec.seed)
    local = _shape_polygon(spec.shape, spec.radius, rng)
    mat_idx = np.linspace(0, len(local), spec.material_points, endpoint=False).astype(int)
    bg_tex = _texture(rng, (0.55, 0.6, 0.7), 0.02, 0.35)
    obj_tex = _texture(rng, (0.9, 0.55, 0.3), 0.05, 0.8)
    occ_tex = _texture(rng, (0.3, 0.7, 0.35), 0.05, 0.5)
    if spec.peak > 1.0:
        # Specular hot spots on the object texture, up to `peak` linear.
        yy, xx = np.mgrid[0:TEX_SIZE, 0:TEX_SIZE]
        for _ in range(6):
            cx, cy = TEX_SIZE / 2 + rng.uniform(-0.4, 0.4, 2) * spec.radius
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            obj_tex += (spec.peak * np.exp(-d2 / (2 * 6.0**2)))[..., None].astype(np.float32)

    h, w, n_t = spec.height, spec.width, spec.frames
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    background = _sample(bg_tex, xs, ys)
    plates = np.empty((n_t, h, w, 3), np.float32)
    coverage = np.empty((n_t, h, w), np.float32)
    noisy = np.empty((n_t, h, w), bool)
    points = np.empty((n_t, spec.material_points, 2), np.float32)
    outlines = np.empty((n_t, len(local), 2), np.float32)
    visible = np.empty((n_t, spec.material_points), bool)

    for t in range(n_t):
        outline = _outline(spec, local, t)
        alpha = _rasterize(outline, w, h)
        cx, cy, ang, scale = _pose(spec, t)
        c, s = np.cos(ang), np.sin(ang)
        lx, ly = (xs - cx) / scale, (ys - cy) / scale
        u, v = c * lx + s * ly, -s * lx + c * ly  # inverse rotation into object space
        obj = _sample(obj_tex, u + TEX_SIZE / 2, v + TEX_SIZE / 2)
        img = background * (1 - alpha[..., None]) + obj * alpha[..., None]
        occ = None
        if spec.motion == "occlusion":
            occ = _occluder(spec, t)
            img = img * (1 - occ[..., None]) + _sample(occ_tex, xs, ys) * occ[..., None]
            alpha = alpha * (1 - occ)
        plates[t] = img * spec.exposure
        coverage[t] = alpha
        noisy[t] = _noisy_mask(spec, outline, occ, rng) if spec.sam_noise else alpha >= 0.5
        pts = outline[mat_idx]
        points[t] = pts
        outlines[t] = outline
        px = np.clip(np.round(pts).astype(int), [0, 0], [w - 1, h - 1])
        in_frame = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        unoccluded = occ[px[:, 1], px[:, 0]] < 0.5 if occ is not None else True
        visible[t] = in_frame & unoccluded

    return Shot(spec, plates, coverage, coverage >= 0.5, noisy, points, visible, outlines)


def write_shot(shot: Shot, out_dir: Path) -> Path:
    """Write `plate/plate.####.exr`, `gt.npz` and `spec.json`. Returns the plate pattern path."""
    from sam3roto.io.exr import write_rgb

    plate_dir = out_dir / "plate"
    plate_dir.mkdir(parents=True, exist_ok=True)
    for frame, rgb in zip(shot.frame_numbers, shot.plates, strict=True):
        write_rgb(plate_dir / f"plate.{frame:04d}.exr", rgb)
    np.savez_compressed(
        out_dir / "gt.npz",
        coverage=shot.coverage.astype(np.float16),
        masks=shot.masks,
        noisy_masks=shot.noisy_masks,
        points=shot.points,
        outline=shot.outline,
        visible=shot.visible,
    )
    (out_dir / "spec.json").write_text(json.dumps(asdict(shot.spec), indent=2), encoding="utf-8")
    return plate_dir / "plate.####.exr"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--shape", choices=SHAPES, default="star")
    ap.add_argument("--motion", choices=MOTIONS, default="static")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--sam-noise", action="store_true")
    ap.add_argument("--peak", type=float, default=1.0)
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    spec = ShotSpec(
        shape=a.shape,
        motion=a.motion,
        frames=a.frames,
        width=a.width,
        height=a.height,
        sam_noise=a.sam_noise,
        peak=a.peak,
        exposure=a.exposure,
        seed=a.seed,
    )
    print(write_shot(make_shot(spec), a.out))


if __name__ == "__main__":
    main()
