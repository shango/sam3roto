"""Decision 0012 item 3, measured in one session (M2.6, GPU): a correction on a frame SAM
tracked, from SAM's own memory against seeded from the mask on screen.

One session per case and method: three clicks on the person on frame 0, propagate to the
end, then the same correction click on frame `--at`, either alone (SAM refines from its
memory of the tracked frame) or with the tracked mask as the base (the engine's way: seed
clicks first, then the artist's click), then propagate on from that frame.

Cases: a redundant positive click inside the person and a redundant negative click on the
background (both should change nothing), and a negative click on the hands (a real cut).
Writes `results.json` and one overlay per case: the tracked mask (yellow), SAM's memory
(green) and seeded (magenta), the click as a cross.

    uv run python tools/correction_compare.py plates/ELOT0191.s3r plates/m2/s15/compare
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sam3_spike import build_frames

from sam3roto.engine.seeding import mask_iou
from sam3roto.io import model_frames

PERSON = [(1034.0, 276.0), (1004.0, 676.0), (580.0, 840.0)]  # model px on frame 1001
HANDS = (1040.0, 920.0)  # model px on frame 1026 (`--at` 25)
OUTSIDE = (1500.0, 420.0)  # the car window, well clear of the person
FAR = 150  # px: "the rest of the mask" is everything farther than this from the click


def _run(a: Any, start: int, end: int) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for group in a.passes(["person"]):
        for fm in a.propagate(start, end, "fwd", group):
            for r in fm.masks:
                out[fm.frame] = r.mask
    return out


def _interior(mask: np.ndarray) -> tuple[float, float]:
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return float(x), float(y)


def _far(mask: np.ndarray, pt: tuple[float, float]) -> np.ndarray:
    yy, xx = np.mgrid[: mask.shape[0], : mask.shape[1]]
    return (xx - pt[0]) ** 2 + (yy - pt[1]) ** 2 > FAR**2


def one(
    a: Any, folder: Path, n: int, at: int, pt: tuple[float, float], label: int, seeded: bool
) -> dict[str, Any]:
    a.open(folder, n)
    a.add_points(0, "person", PERSON, [1, 1, 1])
    track = _run(a, 0, n - 1)
    before = track[at]
    t0 = time.perf_counter()
    r = a.add_points(at, "person", [pt], [label], base=before if seeded else None)
    latency = time.perf_counter() - t0
    after = _run(a, at, n - 1)
    a.close()
    fix = r.mask
    far = _far(before, pt)
    x, y = round(pt[0]), round(pt[1])
    later = range(at + 1, n)
    return {
        "mask": fix,
        "before": before,
        "latency_s": round(latency, 3),
        "click_honoured": bool(fix[y, x]) == bool(label),
        "iou_with_tracked": round(mask_iou(fix, before), 4),
        "iou_far_from_click": round(mask_iou(fix & far, before & far), 4),
        "area_ratio": round(float(fix.sum() / max(before.sum(), 1)), 4),
        "propagated_iou_with_tracked": round(
            float(np.mean([mask_iou(after[f], track[f]) for f in later])), 4
        ),
        "propagated_area_ratio": round(
            float(np.mean([after[f].sum() / max(track[f].sum(), 1) for f in later])), 4
        ),
        "after": after,
    }


def overlay(img: np.ndarray, res: dict[str, dict[str, Any]], pt: tuple[float, float]) -> np.ndarray:
    out = img.copy()
    colours = {"before": (0, 220, 255), "memory": (0, 200, 0), "seeded": (255, 0, 255)}
    masks = {"before": res["memory"]["before"], **{k: v["mask"] for k, v in res.items()}}
    for name, m in masks.items():
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, colours[name], 3 if name == "before" else 2)
    x, y = round(pt[0]), round(pt[1])
    cv2.drawMarker(out, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 40, 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("project", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", type=int, default=45)
    ap.add_argument("--at", type=int, default=25)
    a_ = ap.parse_args()
    from sam3roto.engine.sam3_adapter import Sam31Adapter

    mf = build_frames(a_.project)
    n, at = a_.frames, a_.at
    folder = model_frames.window(mf, mf.first, mf.first + n - 1)
    a_.out.mkdir(parents=True, exist_ok=True)
    adapter = Sam31Adapter()
    adapter._ready()
    # The tracked mask on `at` decides the redundant clicks' places.
    adapter.open(folder, n)
    adapter.add_points(0, "person", PERSON, [1, 1, 1])
    tracked = _run(adapter, 0, n - 1)[at]
    adapter.close()
    assert not tracked[round(OUTSIDE[1]), round(OUTSIDE[0])], "OUTSIDE is on the person"
    assert tracked[round(HANDS[1]), round(HANDS[0])], "HANDS is not on the person"
    cases = {
        "inside_positive": (_interior(tracked), 1),
        "outside_negative": (OUTSIDE, 0),
        "cut_the_hands": (HANDS, 0),
    }
    img = cv2.imread(str(mf.path(mf.first + at)))
    assert img is not None
    summary: dict[str, Any] = {"frames": n, "at": at, "frame": mf.first + at, "cases": {}}
    for name, (pt, label) in cases.items():
        res = {
            method: one(adapter, folder, n, at, pt, label, method == "seeded")
            for method in ("memory", "seeded")
        }
        both = round(mask_iou(res["memory"]["mask"], res["seeded"]["mask"]), 4)
        later = range(at + 1, n)
        both_later = round(
            float(
                np.mean(
                    [mask_iou(res["memory"]["after"][f], res["seeded"]["after"][f]) for f in later]
                )
            ),
            4,
        )
        summary["cases"][name] = {
            "click": [round(pt[0], 1), round(pt[1], 1)],
            "label": label,
            "memory_vs_seeded_iou": both,
            "memory_vs_seeded_iou_propagated": both_later,
            **{
                m: {k: v for k, v in r.items() if k not in ("mask", "before", "after")}
                for m, r in res.items()
            },
        }
        cv2.imwrite(
            str(a_.out / f"{name}.jpg"), cv2.resize(overlay(img, res, pt), None, fx=0.5, fy=0.5)
        )
        print(name, json.dumps(summary["cases"][name], indent=1))
    adapter.close()
    (a_.out / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {a_.out / 'results.json'}")


if __name__ == "__main__":
    main()
