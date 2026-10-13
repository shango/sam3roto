# 0006: SAM 3.1 chunking, seeding and memory controls (PRD 7, NFR-06, PERFORMANCE 6.1)

Date: 2026-10-13. Status: **accepted by the project owner 2026-10-13**, all items, with the logits option for PRF-R09 (approval 5). Supersedes PRD 7 (`add_mask` seeding) and NFR-06 (frame count) where they differ; the PRD and PERFORMANCE.md edits landed with B3. **Item 3 is replaced by decision 0007** (SAM 3.1 cannot run a text prompt and clicks in one pass), and item 2 gained correction clicks there. Evidence: the B2 spike on the RTX A4500 20 GB, `docs/sam3_api_notes.md` "Spike results (B2)", raw results in `plates/spike_out/`.

## Problem

PRD 7 runs shots in windows of `chunk_len` frames and starts each window from the previous window's mask with `add_mask`. SAM 3.1 has no `add_mask`: the predictor raises `NotImplementedError`, and reaching the tracker's internal `add_new_masks` fails an upstream assertion. The spike also showed that memory grows with every tracked frame, so a long shot does not fit in one pass on 20 GB, and that some PRD and PERFORMANCE assumptions about SAM 3.1 settings do not hold.

## What we measured

- **Memory grows during tracking:** about 10 MB per frame with 1 object and 26 MB per frame with 4 objects (2048x1152 model frames). The growth is the tracker's own per-frame state; upstream's `evict_cached_frame_outputs` does not reduce it.
- **500 frames, 4 objects, one pass:** out of memory near frame 360 under a 17.4 GB cap on the A4500. On the 32 GB RTX 5090 the same shot should fit (about 20 GB estimated), but around 10 objects would not (about 35 GB estimated).
- **Restarting a window from clicks:** 3 clicks placed inside the previous window's mask reproduce an unbroken run closely: mean IoU 0.9993, worst frame 0.988 (the restart frame itself), 0.9996 at the end of a 140-frame window. Same result in two runs.
- **Concept (text) prompts:** the detector processes 16 frames at once by default and needs more than 17.4 GB that way. At 4 frames: 4.44 fps, 12.5 GB peak; at 1 frame: 3.96 fps, 9.4 GB.
- **Windows memory spill:** without a cap, the NVIDIA Windows driver lets GPU memory spill into system RAM. Frames stall for 20 to 30 s, then the job dies with a raw CUDA error instead of a clean out-of-memory that PRD 7's retry can catch.

## Decision (proposed)

1. **Shots are at most 500 frames** (project owner, 2026-10-13). NFR-06 becomes "4K, 500 frames, 32 objects (with chunking)". PRF-R02 (chunk length) range becomes 40 to 500. Longer shots are outside the verified range; the app warns at import.

2. **Chunking stays; windows restart from clicks instead of `add_mask`.** For each object still visible on the restart frame (the first frame of the 10-frame overlap), the engine places up to 3 positive clicks at the most interior points of its mask (distance-transform maxima, spread apart), plus one click in each additional separate piece of the mask. Objects that are empty on the restart frame are not carried; they come back only through a new prompt or a concept detection. Unchanged from PRD 7: the 10-frame overlap, masks in the overlap come from the later window, and user prompt frames (anchors) are never overwritten. The click-per-piece rule is new and untested; B3 adds a synthetic test where an occluder splits the object.

3. **Concept prompts restart each window.** A text or box prompt resets a SAM 3.1 session, wiping any clicks. So each window runs the concept prompt first, then adds the carried objects as clicks (with ids above the detector's), and drops any new detection that overlaps a carried object (mask IoU 0.5 or more on the restart frame) so the carried object keeps its identity and name. "Concept prompt first, then clicks" is verified with a propagation in between; B3 tests the direct order and the matching rule on ELOT0191 and a synthetic "entering" shot.

4. **The VRAM estimator picks the chunk length.** PRF-R02 stays the artist's ceiling; the engine uses the longest window up to it that the estimator says fits, from the machine profile's per-frame cost per object (A4500 numbers now, the 5090 profile in B5a). Out of memory still halves once (PRF-R14). On a 5090, most shots with a handful of objects should run as one window.

5. **New setting PRF-R16 "Detector frame batch"** (`batched_grounding_batch_size`): frames the concept detector processes at once. Range 1 to 16, default 4 (provisional, from the A4500; the 5090 profile replaces it), scope `next_job`, level Machine. It changes speed and memory only; B3 checks that masks are identical across values, and if they are not it becomes a Project setting.

6. **The VRAM reserve is enforced** (PRF-G04, no spec change). At start the engine caps PyTorch at the free memory minus the reserve (`torch.cuda.set_per_process_memory_fraction`), so running out of memory is always a clean error PRD 7 can handle, never a spill into system RAM.

7. **PERFORMANCE corrections.** PRF-R09 (output mask threshold) maps to an upstream argument SAM 3.1 ignores. Recommended: the engine applies the threshold itself to the logits it already stores for PRD 8 (output-affecting, stays a Project setting). PRF-R10 to R13 map to detector values the 3.1 builder hardcodes; the engine sets them on the model after build, and B3 verifies each one takes effect.

8. **Warm-up after load.** The engine runs one throwaway prompt after loading the model, so the artist's first click takes about 0.7 s instead of 1.3 s (NFR-03).

Context, not a deviation: five upstream bugs are patched in `sam3roto.engine.sam3_compat` (Windows attention kernel, click masks dropped, `start_session` argument, detector window off by one frame, plus the torchvision CUDA build in `pyproject.toml`). Each has a test; all must be rechecked whenever the sam3 pin moves.

## Approvals requested

1. NFR-06: 500 frames maximum (item 1).
2. Restart windows from clicks instead of `add_mask` (item 2) and the concept-prompt order and matching (item 3).
3. Estimator-chosen chunk length (item 4).
4. New setting PRF-R16 (item 5).
5. PRF-R09: threshold the stored logits in the engine (recommended), or drop the setting. **Chosen: threshold the stored logits.**

## Artist-facing impact

- Most shots: nothing visible. Masks across a window boundary match an unbroken run (IoU 0.999 measured).
- Text-prompted shots: the first preview frame arrives about 10 s after propagation starts (upstream holds the first 15 frames to confirm detections), then about 4 fps on the A4500 at 2048x1152.
- The Performance tab gains "Detector frame batch"; "Output mask threshold" starts working.
- Shots over 500 frames get a warning at import.

## What approval unlocks

B3: the real `Sam31Adapter` with click restarts and estimator-chosen windows, GPU tests for items 2, 3, 5 and 7, then the PRD 7, NFR-06 and PERFORMANCE.md edits, and merging `m0-sam31-spike` to `main` (M0 exit).
