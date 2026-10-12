# 0002: Spline flow prediction changes (PRD 9, stage 4 step 2)

Date: 2026-10-12. Status: proposed, needs sign-off (deviates from PRD 9).

Measured with `tools/spline_bench.py` (car shape, 480x320, 40 frames, key frame 0, DIS PRESET_MEDIUM on the 8-bit model frames). Metric: p95 tangential slide against ground-truth material points.

| Motion | PRD as written | + 0.5 px disagreement | + affine prior (adopted) |
| --- | --- | --- | --- |
| translate (2.1 px/frame) | 30.8 px | 7.9 px | 1.9 px |
| rotate (1 deg/frame) | 17.0 px | 13.2 px | 2.5 px |
| scale | 8.0 px | 7.8 px | 1.1 px |

**1. Disagreement threshold 2 px -> 0.5 px.** Against a static background, inside and outside flow disagree by the object's speed. With a 2 px threshold any object slower than 2 px/frame takes the median of inside and outside samples, which roughly halves its motion, and the error accumulates as tangential slide.

**2. Affine motion prior.** DIS blurs flow across motion boundaries: 3-8 px inside an edge it under-reads motion by about 5 % (1.89 vs 2.0 px), while deeper than 8 px it is accurate (1.99). The prediction is now the shape's robust (Huber IRLS) affine motion fitted to flow more than 8 px inside the current mask, plus each point's local normal-segment flow where that deviates from the affine motion by more than 0.5 px, fully from 2 px. Rigid motion is carried by the accurate interior flow; non-rigid parts (limbs) still follow local flow. Falls back to local flow when the interior is under 50 px.

**Also:** the spacing term's rest lengths are the key frame's spacings scaled by the current perimeter ratio, so the term keeps relative spacing without resisting uniform scale. Handle directions are the key frame's handle directions relative to the neighbour chord (preserves corners), rather than plain Catmull-Rom, which would round every corner.
