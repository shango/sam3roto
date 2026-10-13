# 0007: SAM 3.1 object groups, box prompts, window restarts and logits size (B3)

Date: 2026-10-13. Status: **accepted by the project owner 2026-10-13**, all four approvals as written (logits at native 288x288). Replaces decision 0006 item 3 (concept prompts per window) and adds correction clicks to 0006 item 2 (click seeding). Evidence: B3 probes on ELOT0191, RTX A4500 20 GB, `tools/sam3_probe_b3.py`, raw results in `plates/probe_b3/` (not in git), details in `docs/sam3_api_notes.md`.

## Problem

Decision 0006 item 3 said each window restarts a text (concept) prompt and then adds the carried objects as clicks. The B3 probes show SAM 3.1 cannot do that, and that the way SAM 3.1 handles text objects and clicked objects is more different than we assumed:

- SAM 3.1 tracks objects in two ways. **Text objects** go through the detector pass: every frame the detector looks for the text again and keeps the tracks aligned with what it finds. **Clicked objects** go through the tracker-only pass.
- One session cannot mix them. A text prompt followed by a click, with no propagation in between, loses the text objects after the prompt frame (only the click object is tracked). Forcing the detector pass instead crashes inside upstream (`N_obj (4) should equal prev_N_obj (3)`). The detector pass also hides any track it does not re-detect, so a clicked object (a door speaker under the text "headrest") cannot ride along in it.
- Upstream's box prompt is not "this object": it is an example for the detector ("find things like this"), and it wipes every other object in the session.

## What we measured (ELOT0191, 2048x1152, A4500)

| Measure | Result |
| --- | --- |
| 3 text objects ("headrest"), detector pass | 4.4 fps |
| Same 3 objects as clicked objects, tracker pass | 2.1 fps (each clicked object gets its own tracker state; text objects share one) |
| Restart a text window at frame 100 by running the text again and matching new detections to the carried objects (mask IoU 0.5 or more), vs an unbroken run, 100 frames | IoU mean 0.997, 0.996, 0.995 (worst frame 0.972) |
| Same restart with 3 clicks per object (0006 item 2) | 0.992, 0.993, and **0.42** for the middle headrest: the clicks selected headrest plus seat back |
| Same, plus the mask's box as corner points | middle headrest 0.59 (the box let it spill into the window behind) |
| Same, plus correction clicks: after the seed clicks, compare SAM's mask with the carried mask on the restart frame and click the centre of the largest error (positive if missed, negative if extra), up to 4 times | 0.992, **0.991**, 0.993 (worst frame 0.981) |
| Person (click object) restarted with 3 clicks, as in B2 | 0.9993; with the box 0.9988 |
| Box sent to the tracker as two corner points (as in SAM 2), vs click masks | IoU 0.988 (person), 0.993 (headrest); tracked 60 frames, no empty frames; no session reset |
| Upstream box prompt on the same headrest (touches the frame edge) | found nothing |
| A click on frame 150 after a text pass over 0 to 99, then propagate | works (no stale tracking window) |
| Text masks with detector batch 2 or 1 instead of 4 | not identical: worst IoU 0.9991 (2), 0.988 (1) |

## Decision (proposed)

1. **Object groups.** Every object belongs to one group: a **text group** (the objects one text prompt found, as long as the artist has not clicked or boxed them) or the **click group** (clicked and boxed objects, and text objects the artist has corrected with clicks). A propagation runs one pass per group over each window: text groups on the detector pass, the click group on the tracker pass. Each object is still written once per frame. A shot with only one text prompt, or only clicks, runs one pass as today; mixing costs one extra pass over the frames per extra group.
2. **Box prompts go to the tracker as corner points.** The app's box means "this object" (FR-SEG-02), so it becomes a single-object tracker prompt and no longer wipes other objects. A box and clicks on the same frame for the same object are sent together.
3. **Window restarts (replaces 0006 item 3).** A text group restarts by running its text on the restart frame and giving each carried object the detection that overlaps its mask most (mask IoU 0.5 or more); other detections are dropped. A carried text object with no match is tracked in the click group for that window. The click group restarts from clicks at the most interior points of each mask (0006 item 2) **plus up to 4 correction clicks** on the restart frame until SAM's mask matches the carried one (IoU 0.98). This is how SAM itself is trained to take corrections; each extra click costs about 0.03 s. The box does not help and is not used for restarts.
4. **One text per group.** A SAM 3.1 session holds one text prompt at a time, so two text prompts make two text groups, each with its own pass.
5. **PRF-R16 "Detector frame batch" becomes a Project setting** (0006 item 5 already says so if masks differ, and they do). Default stays 4.
6. **Store logits at SAM 3.1's own resolution (288x288)** instead of resizing them to 1/4 plate resolution (PRD 8). It is the same information: the export and the PRF-R09 threshold upsample them exactly as SAM 3.1 does. Disk: about 6 times smaller for UHD plates (518,400 values per object and frame at 1/4 UHD vs 82,944), 1.8 times for 2K.

New instances entering mid-shot (FR-SEG-08, M3, "Should"): text passes keep detecting them, but B3 does not turn them into app objects yet; M3 decides how.

## Artist-facing impact

- Text-prompted shots keep SAM 3.1's detector tracking across window boundaries (faster, and identical to an unbroken run within IoU 0.995).
- Box prompts select one object, as expected, and never wipe other objects.
- A shot that mixes a text prompt and clicked objects takes longer to propagate (one pass per group).
- Correcting a text object with a click moves it to the click group, so later propagations track it the clicked way.

## Approvals requested

1. Object groups with one pass per group (items 1 and 4).
2. Box prompts as tracker corner points (item 2).
3. Window restarts: text groups re-run their text and match; click group seeded by interior clicks plus correction clicks (item 3).
4. Logits stored at 288x288 instead of 1/4 plate resolution (item 6).

## What approval unlocks

The rest of B3: the `Sam31Adapter` built on these rules, the engine's per-group passes, GPU tests for each rule, then the PRD 7, PRD 8, NFR-06 and PERFORMANCE.md edits and merging `m0-sam31-spike` to `main`.
