# 0017: A prompt's mask is its frame tracked from its own memory

Date: 2026-10-21 (session 21). Status: **accepted by the owner 2026-10-21** after trying it ("Working well"). Built in session 21 (branch `m2-ui-shell`). It changes the masks stored for prompted frames (PRD 7 anchors), not a file format or the PRD.

## Problem

The owner, M2 exit test (2026-10-21, project `plates/ELOT0191_pl01_raw_4K_v01_roto2`): two screenshots, "frame 1 (marked) then frame 2". On the clicked frame 1001 (4 clicks: 3 positive, 1 negative on the seat) the mask has specks and holes in the jacket, half fills the two gaps between arm and body, and takes in a piece of the seat at the elbow. Frame 1002, tracked from it, is clean and cuts both gaps out.

Session 19 had found that SAM 3.1 gets unsure with more clicks on one frame (16 clicks: 10.2% of the frame unsure, 304 holes), and the owner chose a guide line hint (fewer clicks) over mask cleanup (session 20). Even with 4 clicks the clicked frame is visibly worse than its neighbour, and adding the clicks that would fix the gaps makes it worse still (6 clicks: 7.25% unsure, 71 specks, 242 holes).

## Cause

On a prompted frame upstream's multiplex tracker decodes the clicks from the bare image features (`is_init_cond_frame`, no memory). Every other frame is decoded from features conditioned on the memory of that output, and comes out clean even when the prompted output was noisy. The logits show it: on 1001 they are soft and carry the image's texture (the jacket's quilting, the necklace, the gaps mid gray); on 1002 they are saturated.

## Decision

After a prompt, the adapter runs one more tracker step on the prompted frame, as a tracked frame whose only memory is that frame's own prompt output (`Sam31Adapter._own_memory`: `_run_single_frame_inference` with `is_init_cond_frame=False`, no points, an output dict holding only the frame's conditioning output, nothing stored). Upstream has already encoded that memory after the click (`propagate_in_video_preflight(run_mem_encoder=True)` in `add_sam2_new_points`). The result (logits and mask) is what the engine stores and shows for the prompt. The upstream session is not changed: propagation still starts from the click output's memory.

Corrections keep the click output. A correction is a prompt seeded from the mask on screen (decision 0012 item 3: seed clicks reproduce the tracked mask, the artist's clicks go on top); the step pulls it back towards the tracked mask and loses small edge edits. Prompts made from scratch (the first frame, a frame with no mask, a box) get the step. `MaskResult.seeded` and the prompt reply's `seeded` say which; the guide line's fewer clicks hint now shows only for corrections.

## Measured (session 21, RTX A4500, scripts in `plates/m2/s21/scripts/`)

ELOT0191 frame 1001, the person. Unsure = |logit| < 1, share of the frame; specks = islands besides the largest; holes = background pieces not touching the edge.

| Prompt | Click output (stored before) | Own memory (stored now) | IoU with the tracked next frame |
| --- | --- | --- | --- |
| Owner's 4 clicks | 2.70%, 21 specks, 33 holes | 0.53%, 0 specks, 4 holes | 0.98 |
| Owner's 4 clicks + a negative in each gap | 7.25%, 71 specks, 242 holes | 0.76%, 0 specks, 3 holes (the two gaps and 14 px) | 0.99 |
| Session 19's 16 clicks | 10.17%, 26 specks, 304 holes | 1.14%, 7 specks, 22 holes | 0.99 |

- The step inside the session equals the frame tracked onto a duplicate of itself (a folder holding the frame twice, clicks on the first, propagated to the second): IoU 0.9991 to 0.9998 (`inplace_check.py`, `anchor_check.py`). Distance 0 and the memory filed one frame earlier give the same result (IoU 0.9996 or more).
- Every click the click output honours, the step honours (4/4, 6/6, 15/16 with the same miss).
- No side effects: the same clicks sent again give the same mask (IoU 1.0); propagation 0..7 after the step equals propagation without it (worst IoU 1.0).
- Time: 0.02 to 0.04 s per prompt (a click's mask was 0.03 to 0.07 s after the frame's first).
- Corrections (session 19's 3 clicks on 1033, `correction_check.py`): the click output is 3.34% unsure, 2 specks, 28 holes; the step with all the session's memory, or with the frame's own memory alone, leaves 0.45 to 0.55% unsure but drops the correction's positive click at the edge of the gap (the edge moves back a pixel or two to the tracked one). Hence corrections are left alone.
- Also seen: the same four clicks propagated twice gave different 1002 masks in the owner's project. The 20:35 run started in a fresh session and seeded 1001 from its stored (noisy) mask; the seed's correction clicks landed in the half-filled gaps as negatives, so SAM cut the gaps out. The 20:31 run, in the prompt session, filled them. With this decision the stored anchor no longer has those holes, so a fresh-session restart seeds from the clean mask; a negative click in each gap gives the cut-out result either way.

## Not done

- Corrections stay as noisy as SAM 3.1's click output (3.3% unsure with 3 clicks on 1033). A clean correction would need the step to keep the artist's edit; not found yet.
- Concept (text) prompts are untouched: their masks come from the detector.
