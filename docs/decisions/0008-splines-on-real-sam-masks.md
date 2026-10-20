# 0008: Splines on real SAM 3.1 masks (B4 revisit of decision 0002)

Date: 2026-10-13. Status: **accepted** (all five approvals, project owner, 2026-10-13; approvals 6 to 8 on 2026-10-14). Revisits decision 0002 as it required ("must be revisited on the GPU box with real SAM 3.1 masks before thresholds are frozen"). Evidence: ELOT0191 (UHD 3840x2160, 240 frames, SAM 3.1 logits from B3), `tools/spline_real.py`, raw results in `plates/b4/` (not in git).

## Problem

Decision 0002 tuned the spline tracker on synthetic shots: textured shapes over a textured background, with SAM-like noise added. On real SAM 3.1 masks the tracker meets things the synthetic shots do not have:

- **Textureless objects.** The ELOT0191 headrests are smooth, out-of-focus leather. Optical flow (DIS) has nothing to lock onto inside them.
- **Outlines cut by the frame.** The person and one headrest run off the edge of the plate.
- **Big, complex outlines.** The whole person is one outline 6,720 px long at UHD, with ragged SAM noise where the legs meet the seat.
- **Non-rigid motion.** The person talks with both hands, which leave and rejoin the body outline.
- **Mask jitter.** SAM's edges move by about a pixel from frame to frame even where the object does not.

## How slide was measured without ground truth

A real shot has no ground-truth material points, so B4 uses two independent references for where each control point should be:

- **KLT corners:** corner features inside the object, tracked with Lucas-Kanade (a different tracker from DIS), with a forward-backward check. A similarity transform from the key frame, fitted to the corners near each point (or all of them for a rigid object), gives the point's material position.
- **Silhouette registration** (rigid, unoccluded objects only): the key-frame mask is registered to each frame's mask with an affine ECC warp, warm-started frame to frame.

A reference is only trusted where its own error across the outline (the "normal" error) is small. Both agree on headrest 3 (slide p95 34.6 and 32.6 px, below). Neither works on the person (KLT measures 21% of points, normal error 68 px), so the person is judged by fit IoU, the drift guard and overlays.

## Findings and changes

### 1. Fixed: corners used up the point budget (fit, stage 3)

With more corners than `max_points`, the fit kept every second corner by position. On the person (69 corners, almost all on the ragged legs) that spent all 32 points there and gave the head none: the spline cut straight across the forehead at the key frame (fit IoU 0.878). Now the strongest corners are kept, at most half the budget, and the rest of the points go where the fit error is.

| Person key frame, fit IoU | 32 points | 64 points | 96 points |
| --- | --- | --- | --- |
| Before | 0.878 | 0.927 | 0.996 |
| After | **0.986** | **0.994** | 0.996 |

Headrests unchanged (they have fewer corners than points). New test `test_corners_do_not_use_up_the_point_budget`.

### 2. Fixed: the frame edge was not an edge (tracker, stage 4)

The contour of an object cut by the frame runs along the plate border, but the distance field the tracker snaps to did not treat the border as an edge, so those points read as deep inside the mask, were pulled inward and set off the drift guard on almost every frame. The distance field now counts beyond the plate as outside. New tests in `tests/unit/test_spline_pipeline.py`.

| Headrest 2 (cut by the left frame edge) | Needs key (of 240) | Fit IoU mean / min |
| --- | --- | --- |
| 0002 as built | 184 | 0.929 / 0.647 |
| With fixes 1 and 2 | 20 | 0.977 / 0.954 |
| With fixes 1 and 2 and proposals 3 and 4 | **0** | 0.982 / 0.969 |

(No slide figure here: the visible part of this headrest changes as the camera pans past the frame edge, so neither reference holds; the KLT normal error is 36 px.)

### 3. Proposed: local flow only across the edge (decision 0002 item 2, edge-gated local flow)

On headrest 3 the points on its right edge bunched together (spacing 36 to 39 px at the key frame, 7 px sixty frames later; one point slid 50 px down the edge). Along a straight edge the image cannot say how far a point moved along it (the aperture problem), so the tangential part of local flow is noise, and normal snap keeps whatever tangential error the prediction had. **Change:** use only the normal part of local flow's deviation from the shape's overall motion; the motion along the edge comes from the whole shape. On textured synthetic shots it changes nothing; on headrest 3 it halves slide p95 and removes every needs-key flag (table in 4).

### 4. Proposed: silhouette prior for the shape's overall motion (decision 0002 item 2, affine prior)

Inside a textureless object DIS under-reads the motion: headrest 3's mask moved 74.5 px in 60 frames, DIS's interior affine said 65.3 (12% short; the synthetic shots showed 5% near edges). **Change:** each frame, register the key-frame mask to the new mask (affine ECC, warm-started from the last frame). Where the registered key mask matches the new mask (IoU 0.98 or more; blended down to flow alone at 0.95), the registration gives the shape's motion. It is anchored to the key frame, so it does not drift, and it needs no texture. Non-rigid shapes (the person) fall back to flow on their own, because the registered mask stops matching.

Headrest 3 (rigid, unoccluded), slide against the KLT reference (independent of the silhouette prior):

| Tracker | Slide p50 | Slide p95 | p95 by distance from the key: 1-20 / 21-60 / 61+ frames | Needs key | Fit IoU mean |
| --- | --- | --- | --- | --- | --- |
| 0002 as built | 5.0 px | 34.6 px | 8.8 / 27.8 / 50.1 | 26 | 0.965 |
| 0002 with PRD's 2 px disagreement | 5.9 | 34.6 | 9.6 / - / - | 33 | 0.965 |
| 0002, spacing weight 1.0 | 6.3 | 26.2 | 9.0 / - / - | 117 | 0.959 |
| + local flow across the edge only (3) | 5.4 | 18.4 | 5.8 / 12.7 / 20.9 | 0 | 0.979 |
| + silhouette prior (4) | **1.1** | **3.3** | 3.1 / 3.2 / 3.5 | 0 | 0.972 |

(The 0002 ablation rows were measured against the silhouette reference, which agreed with KLT within 2 px on the as-built row.) With both changes slide no longer grows with distance from the key; the 3.3 px left matches the KLT reference's own error (its normal error is 3.4 px), so the real slide is likely lower. Visually the right-edge points stay evenly spaced over the whole shot.

Synthetic shots with ground-truth material points (3 shapes x 2 seeds, 40 frames; max p95 slide over the six runs, px):

| Motion | 0002 | 3 only | 3 + 4 |
| --- | --- | --- | --- |
| static | 0.63 | 0.63 | 0.38 |
| static, SAM noise | 4.25 | 4.25 | 3.15 |
| translate | 3.28 | 3.30 | **0.57** |
| translate, SAM noise | 4.36 | 4.38 | 4.70 |
| rotate | 3.45 | 2.94 | **0.61** |
| rotate, SAM noise | 4.11 | 4.05 | 2.99 |
| scale | 2.20 | 2.20 | **0.64** |
| scale, SAM noise | 4.79 | 4.80 | 3.86 |
| wobble (non-rigid) | 5.28 | 5.28 | 5.25 |
| wobble, SAM noise | 6.13 | 6.13 | 6.53 |
| occlusion (known gap) | 82.1 | 67.9 | 70.3 |

With both changes as defaults, every spline test passes (83, and the two known-gap strict xfails still fail), so every gate in `tests/thresholds.toml` holds. Noisy translate gets slightly worse at its maximum (4.36 to 4.70) while its median holds (2.04 to 1.98). Raw table: `plates/b4/synthetic_cmp.txt`.

### 5. Person: one shape cannot follow a gesturing person (no change proposed)

The person (`obj_0001` in `ELOT0191_b3.s3r`, clicked at 1121) is one outline about 6,720 px long, cut by the bottom of the frame. Over the shot the person turns, leans and talks with both hands, which leave and rejoin the body outline. Tracked as one 32-point shape from the key frame at 1121:

| Person, one 32-point shape keyed at 1121 | Needs key (of 240) | Fit IoU mean / min |
| --- | --- | --- |
| 0002 as built | 240 | 0.682 / 0.553 |
| With fixes 1 and 2 | 234 | 0.927 / 0.851 |
| With fixes 1 and 2 and proposals 3 and 4 | 204 | 0.934 / 0.853 |
| Same, plus a re-key every 20 frames (12 re-keys) | 143 | 0.957 / 0.757 |

Re-keys every 20 frames lift the mean fit and remove 61 of the 204 flags, but the worst frame gets worse (0.853 to 0.757) and the exported points jump at the re-keys (second difference p95 11.8 to 56.7 px). A diagnostic rerun (`plates/b4/person_rekey20_diag/diag.json`) shows why:

- **Every re-key lost point identity.** The identity-preserving refit (each point projected onto the new outline) missed the outline by more than 4 px at all 12 re-keys, so each fell back to a full refit aligned by cyclic shift. A full refit puts its 32 points in different places along a 6,720 px outline, and the best cyclic shift still moves the points a median 83 to 701 px.
- **The 5-frame blend before each re-key then cuts across the body.** It interpolates between two unrelated point layouts. All 12 worst frames lie in these blends:

| Person, re-key every 20 frames | Frames | Fit IoU mean | Fit IoU min |
| --- | --- | --- | --- |
| Re-key frames | 12 | 0.992 | 0.985 |
| Inside the 5-frame blends | 60 | 0.909 | 0.757 |
| All other frames | 168 | **0.972** | **0.911** |

Outside the blends the re-keys do what they should (0.934 / 0.853 without them). **Proposed (stage 5):** when a re-key falls back to a full refit, do not blend into it (a clean cut at the re-key frame instead of shapes that cut across the object); and, before falling back, let the identity-preserving refit slide each point a bounded distance along the new outline so the fallback becomes rare. Both are re-key behaviour from decision 0002, so they wait for approval (item 5 below). The drift-guard flags right after re-keys in the first 60 frames (1003, 1022, 1042) fall inside these blends too.

**As built (approval 5, 2026-10-13).** The 12 refits were saved (`plates/b4/person_rekey20_dump/`) and studied offline. Two causes, neither of them the outline really changing:

- **Nearest samples out of order.** At 8 of the 12 re-keys a point's nearest contour sample lay out of sequence (a point of a moved arm lands on the body edge), so no handles could be fitted and the identity refit missed by 73 to 320 px. Points now project onto the outline in order, by dynamic programming over the contour samples (`rekey.ordered_projection`, a concave cost so a point that cannot keep its place takes the move instead of dragging its neighbours).
- **An absolute 4 px test that no 32-point fit meets.** Even a full refit of the person misses by 8.3 to 28.1 px, so every re-key fell back, including 1161, where the identity refit was as good (13.9 vs 13.3 px, IoU 0.995 vs 0.994). The identity refit is now kept unless it misses by more than 4x fit_tol **and** by more than twice the full refit's miss (`FALLBACK_RATIO`).
- **The bounded slide was tried and not adopted.** Two versions (every point within 25% of its gap; only the ends of segments over 4 px, within 40%) left the error unchanged or higher while moving points. The misses come from whole features between two anchors (a hand), which no slide can follow with a fixed point count.
- **No blend into a re-laid re-key**, as approved (`RekeyResult.relaid` lists them).

| Person, re-key every 20 frames (12 re-keys) | Identity kept | Fit IoU mean | Fit IoU min | Worst frames |
| --- | --- | --- | --- | --- |
| Before | 0 of 12 | 0.957 | 0.757 | all in blends that cut across the body |
| As built | 3 of 12 (1001, 1161, 1240; points move a median 2 to 3 px) | **0.966** | **0.792** | ends of drifted 20-frame stretches just before a re-key, flagged by the drift guard |

The blends that remain (identity kept) are clean: IoU mean 0.985, min 0.954. At the 9 re-laid re-keys the points jump in one frame instead of over 5 (second difference p95 56.7 to 200.8 px). That is the cost of a clean cut, and why the person workflow stays one object per body part (approval 3).

What the overlays show: head and shoulders stay on the SAM edge over the whole shot. A hand that moves away from the body has no points of its own (it lay against the body at the key frame), so the spline cuts straight across it (frame 1180). 120 frames from the key (frame 1001) the person has turned and swung an arm wide, and the shape lags behind. Fixes 1 and 2 are what lift the fit; proposals 3 and 4 help a little (needs key 234 to 204) and do no harm on a non-rigid shape. Neither slide reference works on the person (KLT measures 21% of the points and its own normal error is 59 px), so the person is judged by fit IoU, the drift guard and the overlays.

SAM also opens short-lived gaps between arm and body. Stage 2 makes each a subtract shape, as PRD 9 specifies: 9 on this shot, 5 of them lasting one or two frames.

This is the case the drift guard and re-key frames (FR-SPL-03) exist for, and the usual way to roto a gesturing person is several shapes (head, torso, each arm and hand), which the app already allows: click each part as its own object (M3 object split).

### 6. Key density and chatter come from SAM's edges (no change yet)

Every frame comes out as a key (key density about 100 per 100 frames) because the points follow SAM's edge jitter: on headrest 3 the exported points move a median 0.9 px per frame (second difference; p95 2.1 px) on a smoothly moving rigid object. Raising the solver's acceleration weight does not help (normal snap re-applies the mask edge every frame), and heavier smoothing trades fit for keys:

| Headrest 3, rigid | Kept keys of 240 | Fit IoU min |
| --- | --- | --- |
| Savitzky-Golay window 5, `key_tol` 0.5 px (PRD) | 240 | 0.963 |
| window 5, 2 px | 152 | 0.964 |
| window 9, 2 px | 91 | 0.958 |
| window 15, 2 px | 57 | 0.935 |

The fix belongs in stage 1, before the fit: temporal smoothing of the logits (flow-compensated, as PRD 9 stage 1 step 4 already allows for "chatter" objects). Proposed as follow-up work, measured with the jitter metric `tools/spline_real.py` now reports; key density stays "reported, no gate".

#### Item 6, measured in session 10 (2026-10-14, branch `m5-temporal-smoothing`)

Built behind two settings, both off by default until the owner decides: `SplineJobSettings.temporal_radius` (stage 1 step 4: each frame's soft mask becomes the tent-weighted mean of its neighbours within the radius, each warped into the frame along the chained DIS flow; `splines/temporal.py`) and `TrackSettings.handle_carry_px` (stage 4 step 5: each segment keeps the previous frame's handles, moved with its anchors, unless refitting them to this frame's contour is better by more than this mean distance; a smooth anchor between a carried and a refit segment keeps the carried tangent, so the curve stays G1). Fit IoU is always measured against the unsmoothed masks.

**Shot facts from the owner (2026-10-14):** ELOT0138 (kitchen) is locked off on a tripod, so its objects really are static and every key after the first few is noise. ELOT0191 (the woman in the car) was likely handheld: headrest 3's 0.9 px frame-to-frame motion is real camera shake, unchanged by smoothing, and keys on most frames are correct there.

**Why keys stayed at about 100 per 100 frames:** two causes. (1) SAM's edges flicker (0.2 to 0.3 px per frame on ELOT0138) and wander slowly (about 0.5 px over tens of frames), right at `key_tol` 0.5 px. (2) Handles are refitted to the contour on every frame and move more than the points (pressure cooker: with smoothing, points alone would need 74 keys, points and handles 226).

ELOT0138, locked off, key frame 1121, whole-object KLT reference (keys of 240; IoU mean / min; slide p95 against KLT):

| Object | Current defaults | `temporal_radius` 2 | + `handle_carry_px` 0.25 | + `key_tol` 1.0 |
| --- | --- | --- | --- | --- |
| Refrigerator | 240; 0.987 / 0.985; 3.1 px | 239; 0.987 / 0.983; 1.0 | 149; 0.995 / 0.990; 1.0 | 96; same |
| Microwave | 196; 0.995 / 0.991; 2.9 | 216; 0.997 / 0.992; 1.3 | 98; 0.997 / 0.992; 1.3 | 39; same |
| Pressure cooker | 238; 0.988 / 0.972; 2.6 | 226; 0.972 / 0.942; 2.3 | 88; 0.986 / 0.941; 2.3 | 42; same |

- Jitter p50 (second difference of exported points) on the three objects: 0.27 to 0.34 px now, 0.08 to 0.09 with radius 2, about 0.04 with radius 4. Radius 4 costs fit IoU (refrigerator mean 0.968, cooker min 0.934), so radius 2 is the proposal.
- Handle carry alone (radius 0): keys 240, 164, 174; fit IoU rises on all three (0.994, 0.995, 0.990 mean).
- **Pressure cooker IoU min 0.941 is an engine problem**, the same as item 9's island and block: from the 1212 window restart SAM's cooker mask leaks into the shelf below (points move up to 24 px on a static object; overlay `plates/b4/tsm_cooker_r2_hc0.25/overlay_1240.jpg`). With radius 2 the key fit needs 15 points instead of 29 on the smoother key-frame mask, and the 15-point shape follows the leak less (good for an artist, lower IoU against the leaking mask). Before 1212 its IoU is 0.988 or more. With radius 2 on by default this object would fail `rigid_iou_min` 0.95 until the engine follow-up is fixed.
- **People improve too** (radius 2 + carry 0.25): man needs-key 14 to 0, IoU mean 0.936 to 0.969, min 0.905 to 0.948; woman needs-key 18 to 9, mean 0.955 to 0.965, min 0.874 to 0.872. Keys stay high on people (they move).
- ELOT0191 headrest 3 (handheld): keys 240 to 217, IoU mean 0.972 to 0.990, slide p95 3.3 to 2.2 px.
- Synthetic (car, star, blob; ground-truth slide): radius 2 halves jitter and noisy-shot slide (car static 1.77 to 0.91 px); carry 0.25 cuts keys (car scale 37 to 7, star rotate 27 to 16) with fit IoU equal or better. Every existing spline test passes with both off (defaults unchanged).

**Needs the owner (session 10 proposal):** (a) make `temporal_radius` 2 the default (approval 2 covers it) and `handle_carry_px` 0.25 (new: a stage 4 change, needs approval); (b) whether `key_tol` 1.0 px should be the default instead of PRD 9's 0.5 (a PRD change; artists can already set it per object, FR-SPL-06); (c) the engine follow-up for restarts (item 9), which also clears the cooker. "A handful of keys" on a static object needs (a) and (b) together, or a longer radius that costs fit.

### 7. Logits stay the mask source (confirmed)

The logits path and the stored-mask path give the same outline (IoU 0.991), and the logits contour is smooth, so the key fit reaches `fit_tol` with 13 points where the stair-stepped mask needs 28. Over time the 28-point shape follows the mask more closely (fit IoU 0.987 vs 0.972) only because it has more points. Fewer points for the same key fit is what artists want, so PRD 9 stage 1 (bilinear on logits) stands.

### 8. Speed at UHD: person-sized shapes are far below NFR-05 (partly fixed)

NFR-05 asks for 10 frames/s per 32-point shape; the test that checks it uses a synthetic shape at 2K and passes. The ELOT0191 person at UHD (a box of about 2000x2000 plate px) solved at 1.0 frame/s. Half the time was the exact distance transform (SciPy). **Fixed:** OpenCV's exact transform gives the same values (within 4e-6 px) about 11 times faster: 1.0 to 1.7 frames/s. The rest is spread over the 4x-supersampled IoU of the whole shape (drift guard and metrics), contour-track warping, and silhouette registration (about 0.07 s per frame at 512 px). Getting person-sized UHD shapes to 10 frames/s needs band-limited IoU and distance fields (only the few pixels around the edge matter); proposed as follow-up work, with an NFR-05 test at UHD on a person-sized shape.

**Measured in sessions 12 and 13 (approval 4, branch `m5-band-fields`).** Bench: `tools/spline_bench.py` `solve_case`, the whole spline job (`solve_object`) on a synthetic person-sized shape (blob, radius 750 px, wobbling, SAM-like edge noise, 24 frames) in an 1800x2048 crop of a UHD plate, flow precomputed; this box (8 vCPU EPYC 7543P). Every step below keeps the result exactly (oracle tests against the code it replaced):

| Step | Frames/s |
| --- | --- |
| Before (session 12) | 1.59 |
| Temporal smoothing only in a band around edges and changes | 1.59 (no measurable gain on this case) |
| Fit IoU at 4x only in tiles along the outline, 1x elsewhere (59 to 15 ms a call) | 1.77 |
| Contour-track warp: median one flow channel at a time (69 to 18 ms a frame) | 2.07 |
| Threads inside the solve (`workers`: per-frame work, registration ahead, both directions at once) | 3.07 (4 threads), 3.26 (8 threads, key mid-shot) |

**Where the time goes now.** Per frame, about 100 ms of silhouette registration (OpenCV ECC on a 512 px box, up to 100 iterations) and about 60 ms of Python-heavy tracking (handle fit, solver, prediction) run one frame after another and do not overlap well (the Python parts hold the GIL). With exact methods, 10 frames/s on a person-sized UHD shape is out of reach on this machine. Options that change results slightly, each to be measured on the real-shot gates before use: registration on a 256 px box or with a looser stop; skipping registration where it cannot help (it only counts above IoU 0.95); fewer IoU checks; a compiled handle fit. A 2K shape still meets NFR-05 (13 to 18 frames/s in the slow test).

**Owner's choice (2026-10-20, approval 9):** stop at the exact methods. NFR-05's 10 frames/s stays the check for 2K shapes; person-sized UHD shapes get a regression gate at the speed reached (`tests/thresholds.toml` `[speed] uhd_person_fps` 2.5, measured 3.15 to 3.26 with threads; `test_spline_job_throughput_person_sized_at_uhd`, slow). The result-changing options above are not pursued for now.

### 9. Second real shot: ELOT0138 (measured after acceptance, current defaults)

ELOT0138 (sent by the project owner, 2026-10-13): a kitchen, UHD, 1001-1240 with frames 1082, 1085 and 1086 missing (held, FR-PRJ-01 hold missing), camera locked off. Seven objects clicked on 1121 and propagated both ways in one SAM 3.1 run (`plates/ELOT0138.s3r`, 277 s for 7 objects); splines solved from key frame 1121 (`plates/b4/e138_<obj>/`).

| Object | Kind | Needs key (of 240) | Fit IoU mean / min | Slide p95 vs KLT (reference's own normal error) | Jitter p50 | Key density |
| --- | --- | --- | --- | --- | --- | --- |
| Refrigerator (`obj_0003`) | rigid, static | 0 | 0.987 / 0.985 | 2.7 px (8.9) | 0.32 px | 100 |
| Microwave (`obj_0004`), cut by the frame | rigid, static | 0 | 0.995 / 0.991 | 3.0 px (3.4) | 0.27 px | 82 |
| Pressure cooker (`obj_0006`) | rigid, static | 0 | 0.988 / 0.972 | 2.7 px (2.7) | 0.34 px | 99 |
| Man (`obj_0001`) | person | 14 | 0.936 / 0.905 | reference unusable (39) | 0.23 px | 84 |
| Woman (`obj_0002`) | person | 18 | 0.955 / 0.874 | reference unusable (31) | 0.19 px | 98 |
| Butcher block (`obj_0005`) | rigid, static | 6 | 0.955 / 0.713 | 6.4 px (68) | 0.24 px | 86 |
| Island (`obj_0007`) | rigid, static | 239 | 0.568 / 0.459 | not meaningful | | |

- **Rigid objects hold.** No needs-key frames, fit IoU 0.97 or more, and slide at the KLT reference's own error: the camera does not move, so the true slide is close to zero and what is measured is the reference's noise.
- **People track far better than on ELOT0191** (14 and 18 needs-key frames against 204): they stand and gesture moderately. SAM's masks change most around the three held frames (1083 to 1087, where the plate jumps two frames at once).
- **Key density is still about 100 on objects that do not move.** This is item 6 in its plainest form: SAM's edge flicker (0.2 to 0.3 px per frame) is all there is to follow. ELOT0138's static objects are the benchmark for approval 2 (temporal logits smoothing): the target is a handful of keys over the shot.
- **The island and the butcher block are an engine problem, not a spline one.** With a block resting on an island, SAM 3.1 reinterprets the object whenever a click object restarts from its stored mask (decision 0007: interior clicks plus correction clicks), which happens at the start of a propagation run in a new process and at every window restart. Frame-to-frame IoU drops to 0.51 (block) and 0.63 (island) at 1121 and 1122, and to 0.58 at the 1212 restart, while the other five objects stay at 0.98 or more there. The island's key-frame mask (the prompt) lacks its left panel, which every propagated frame has, so its key fit does not match the shot. Proposed as engine follow-up work (decision 0007 territory, needs its own approval): use the other objects' masks as negative clicks when a click object restarts, and keep the propagation run in the same process as the prompts in the CLI (as the UI will).

## Thresholds (`tests/thresholds.toml`)

**Frozen 2026-10-13** after the second real shot (item 9). The synthetic gates were re-measured with this decision's defaults over shapes {star, car, blob} x seeds {0, 1, 2}, as the provisional M0 values were, with about the same 20% margin:

| Gate | M0 provisional | Measured max now | Frozen |
| --- | --- | --- | --- |
| `static_slide_p95` | 0.75 px | 0.38 | **0.45** |
| `static_noise_slide_p95` | 5.0 | 3.15 | **3.75** |
| `rotate_slide_p95` | 4.0 | 0.61 | **0.75** |
| `rotate_noise_slide_p95` | 5.5 | 3.01 | **3.6** |

Fit IoU stays at PRD 9's gates (mean 0.95, min 0.90). A new `[real]` section gates the four rigid, unoccluded objects of the two shots (ELOT0191 headrest 3; ELOT0138 refrigerator, microwave, pressure cooker): no needs-key frames, fit IoU mean 0.96 and min 0.95 or more, slide p95 against KLT corners 4.0 px or less (measured 2.6 to 3.3, the reference's own error), and the reference covering at least 95% of frames. `tests/unit/test_spline_real_shots.py` runs them under `-m slow` when `plates/` holds the projects (plates are never in git), with whole-object KLT anchors (`--anchor-radius 0`). First gated run (2026-10-13): headrest 3 failed because the test used the tool's default 120 px anchor radius while its limit came from a whole-object run; on this textureless object the local radius left the reference covering 64% of frames at 4.5 px, with the spline itself unchanged. Fixed 2026-10-14: all four run with whole-object anchors and pass, every frame measured. The owner accepted M5's "acceptable on 2 real shots" for rigid objects on 2026-10-14; people stay a workflow matter (item 5) and key density waits on approval 2. People and part-or-whole objects are not gated: their numbers depend on the workflow (item 5) and on the engine finding in item 9. Key density stays reported without a gate until approval 2's smoothing.

## Approvals (all given by the project owner, 2026-10-13)

Done on approval: items 3 and 4 are the defaults (`TrackSettings`); every spline test passes and the NFR-05 bench stays at 13.3 to 17.9 frames/s at 2K. Approval 5 is built (item 5, "As built"). The other follow-ups (approvals 2 and 4) are B4 work items in `docs/BUILD_PLAN.md`.

1. Make items 3 and 4 the defaults (`TrackSettings.local_normal_only`, `TrackSettings.silhouette_prior`), replacing decision 0002 items "edge-gated local flow" (tangential part) and "affine motion prior" (as the only source of the shape's motion).
2. Follow-up for item 6: temporal logits smoothing in stage 1, measured on ELOT0191 and the second shot.
3. Person-sized, non-rigid objects (item 5): no tracker change. The slide gates stay on rigid and hard-surface objects; a gesturing person is judged by fit IoU and the drift guard, and the documented workflow is one object per body part (M3 object split).
4. Follow-up for item 8: band-limited distance fields and IoU, with an NFR-05 test at UHD on a person-sized shape.
5. Re-key changes from item 5: no blend into a re-key that fell back to a full refit, and a bounded slide along the outline in the identity-preserving refit before falling back.

6. (2026-10-14, item 6) `temporal_radius` 2 is the default (`SplineJobSettings`), completing approval 2.
7. (2026-10-14, item 6) `handle_carry_px` 0.25 is the default (`TrackSettings`, stage 4 step 5).
8. (2026-10-14, item 6) `key_tol` default 1.0 px instead of 0.5 (PRD 9 and FR-SPL-06 defaults changed; projects keep the value stored per object). Until decision 0010 (neighbour negatives at click restarts, approved the same day, built after A10) clears the shelf leak, the pressure cooker's real-shot gate covers 1001-1211 (`tests/unit/test_spline_real_shots.py`).
9. (2026-10-20, item 8) UHD speed: keep the exact methods (about 3 frames/s with threads for a person-sized UHD shape), NFR-05's 10 frames/s gated at 2K, a regression gate at the UHD speed reached; merge and start M2.

## Artist-facing impact

Splines on hard-surface objects (the PRD's first success criterion) stay on the material instead of sliding along the outline, including on plain surfaces with no texture. Objects cut by the frame no longer flag "needs key" on every frame. Person-sized outlines get points where the shape needs them. Nothing changes in the file formats or hosts.
