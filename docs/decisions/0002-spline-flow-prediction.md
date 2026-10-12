# 0002: Spline flow prediction changes (PRD 9, stage 4 step 2)

Date: 2026-10-12. Status: accepted by the project owner 2026-10-12 (supersedes PRD 9 stage 4 step 2, step 5 handle directions, and stage 5 re-key alignment and blend where they differ). **Must be revisited on the GPU box (Phase B4)** with real SAM 3.1 masks: re-measure slide on real shots and re-confirm or revise each item before thresholds are frozen.

Measured with `tools/spline_bench.py` (car shape, 480x320, 40 frames, key frame 0, DIS PRESET_MEDIUM on the 8-bit model frames). Metric: p95 tangential slide against ground-truth material points.

| Motion | PRD as written | + 0.5 px disagreement | + affine prior (adopted) |
| --- | --- | --- | --- |
| translate (2.1 px/frame) | 30.8 px | 7.9 px | 1.9 px |
| rotate (1 deg/frame) | 17.0 px | 13.2 px | 2.5 px |
| scale | 8.0 px | 7.8 px | 1.1 px |

**1. Disagreement threshold 2 px -> 0.5 px.** Against a static background, inside and outside flow disagree by the object's speed. With a 2 px threshold any object slower than 2 px/frame takes the median of inside and outside samples, which roughly halves its motion, and the error accumulates as tangential slide.

**2. Affine motion prior.** DIS blurs flow across motion boundaries: 3-8 px inside an edge it under-reads motion by about 5 % (1.89 vs 2.0 px), while deeper than 8 px it is accurate (1.99). The prediction is now the shape's robust (Huber IRLS) affine motion fitted to flow more than 8 px inside the current mask, plus each point's local normal-segment flow where that deviates from the affine motion by more than 0.5 px, fully from 2 px. Rigid motion is carried by the accurate interior flow; non-rigid parts (limbs) still follow local flow. Falls back to local flow when the interior is under 50 px.

**Also:** the spacing term's rest lengths are the key frame's spacings scaled by the current perimeter ratio, so the term keeps relative spacing without resisting uniform scale. Handle directions are the key frame's handle directions relative to the neighbour chord (preserves corners), rather than plain Catmull-Rom, which would round every corner.

## Further changes (same day, measured over shapes {star, car, blob} x seeds {0, 1, 2})

- **Edge-gated local flow.** A point's local flow deviation is used only while the point is within 2 px of the mask edge. A point that has left the object samples background flow and was left behind (runaway to 51 px on a noisy star tip).
- **Corner normals from the distance field.** Normal snap uses the mask's signed-distance gradient at corner points, where the neighbour-chord normal is ill-defined at sharp tips. Smooth points keep the curve normal, because on jittery masks the gradient is noisy (using it everywhere doubled static noisy slide).
- **Free handle fit.** Both handles per segment are solved against the contour, then smooth anchors are made G1 (wobble fit IoU 0.944 -> 0.966).
- **Contour smoothing between corners** (Gaussian, sigma 1.5 px) before the key fit.
- **Contour tracks use the PRD IoU rule** (a containment rule was tried and reverted: it kept a fixed-topology shape alive across a split, fit IoU 0.86).
- **Born shapes are fitted on their largest frame** (not their first) when the object key frame is outside the track; shapes born as slivers otherwise get 4 points and cannot grow.
- **Re-key keeps point identity.** Corner points snap to detected corners, smooth points project onto the new contour, handles are refitted. Schneider's own anchor placement moved points 10 to 40 px along the outline. Falls back to full refit + cyclic alignment only beyond 4x fit_tol.
- **Re-key blend.** The re-key frame is exactly the refit; the 5 frames before it blend in; frames after use only the new track.

Known gaps (strict xfail tests): thin sharp tips under 2 px jitter with non-rigid motion; occluder-cut edges (handled by the drift guard flagging "needs key"). Next lever if real footage needs it: key-frame-anchored flow (direct key -> t refinement) to stop chained-flow drift, then CoTracker3 per PRD 15.
