# 0004: LTX-2.5 Alpha Gen as the soft-edge matte pass (PRD 2, 3, 8, 10.1, 13)

Date: 2026-10-12. Status: **proposed**. LTX-2.x Community License approved in writing by the project owner 2026-10-12; build items 1 to 5 stay gated on the spike. Supersedes PRD 2 "Out of v1: soft-edge matting" and v2 backlog item 1 (ViTMatte or MatAnyone 2) if accepted.

## Problem

SAM 3.1 masks are hard-edged. Even with logits coverage (PRD 10.1 option a), hair, motion blur and translucency come out too hard for final comp (PRD 16 risk "Mask edges too hard"). In the project owner's tests, the LTX-2.5 22B IC-LoRA Alpha Gen produced far better mattes than SAM 3.

Alpha Gen cannot replace SAM: it takes no prompt or mask and picks the "main subject" itself, so it cannot select, track, or separate objects.

## Decision (proposed)

Hybrid. SAM 3.1 stays the backbone; LTX only adds coverage.

| Job | Owner |
| --- | --- |
| Prompts, tracking, anchors, chunking, object IDs | SAM 3.1 (unchanged) |
| Splines (PRD 9) | SAM 3.1 masks (unchanged; never vectorize the soft matte) |
| Cryptomatte IDs and layer order | SAM 3.1 objects (unchanged) |
| Soft-edge coverage for alpha and Cryptomatte | LTX matte, gated by the dilated SAM mask |

Gating (`ltx_matte * dilate(sam_mask)`) is what makes Alpha Gen usable per object: it removes anything LTX chose that SAM did not (on ELOT0191 it may pick the car rather than the person).

## Hardware

Artist workstations are RTX 5090, 32 GB of VRAM (project owner, 2026-10-12). This closes PRD 16 "Lowest GPU and VRAM on artist workstations" and matches LTX-2.5's documented local minimum (NVIDIA, 32 GB+, CUDA 12.7+, Python 3.12). Runtime stays fully offline; no hard constraint changes.

- SAM 3.1 and LTX do not stay resident together. The engine unloads one before loading the other.
- Transformer precision: the 5090 (Blackwell) runs FP8 and NVFP4 natively, and the cu128 PyTorch pin already covers RTX 50-series. Two candidates, both official distilled checkpoints (Alpha Gen requires distilled): INT8 (about 21.5 GB) as the quality baseline, and NVFP4 (about 18.7 GB) for speed and about 3 GB more headroom for larger crops. The spike picks one by comparing matte edges.
- The A4000 build box (16 GB) cannot run the spike. It needs a 5090.
- Alpha Gen always uses an empty prompt, so the empty-prompt conditioning is computed once and cached. The 12B Gemma text encoder is never loaded at runtime or shipped. **Verify in the spike** that the cached tensor gives identical output.
- The model card says full-HD 145-frame clips need H100-class GPUs. Expect crops of about 1280x704 or less at 121 frames on 32 GB; the existing OOM pattern (halve, retry once) applies to crop size and chunk length.

## Changes if accepted

1. **`engine/matte_adapter.py`**: `MatteAdapter` protocol, `LtxAlphaGenAdapter`, `FakeMatteAdapter` (CPU tests). Likely its own process and venv: `ltx_pipelines` dependencies may conflict with the torch 2.10.0 pin. Confirm in the spike.
2. **`io/`**: per-object crop path. Stabilized bbox from the SAM track, plate pixels through the PRD 6 transform, padded to multiples of 32, capped at 1920x1088 and at a `matte_max_res` preference. Lossless frames, not JPEG q95. Downscale the crop only when it exceeds the cap.
3. **`engine/chunking.py`**: second planner for LTX: `8n+1` windows of at most 121 frames, overlapping, crossfaded at seams (different from SAM's seeding overlap).
4. **`store/masks.py`**: `mattes` table (obj, frame, version, crop bbox, scale, float16 zstd, job). Schema version bump, migration, fixture (working agreement 3).
5. **`export/shot.py`**: coverage source `"matte"`. Upscale (guided by the plate when the crop was downscaled), gate, then the existing holdouts, layer order, alpha and Cryptomatte writers unchanged.
6. **Docs**: PRD 2 (move soft-edge matting into scope), PRD 3 (32 GB VRAM), PRD 8 schema, PRD 10.1 coverage options, PRD 13 weights package, `dependencies.md` row for LTX-2.5.

## No artist prep (project owner, 2026-10-13)

Every LTX input constraint is met by the app. The artist picks objects and turns on the matte pass; nothing else. The matte that comes out matches the plate exactly (frame range, data and display windows, pixel aspect).

- **Frame count:** any shot length, including shots shorter than one window. The planner (item 3) splits the shot into `8n+1` windows; a last window that falls short is padded (mirrored frames) and the padding is trimmed after inference. Never ask for, round or truncate the artist's frame range.
- **Size and aspect:** any plate size, aspect and pixel aspect. The crop (item 2) is padded to multiples of 32 and downscaled only above the cap; the result is unpadded and upscaled back to plate pixels before gating.
- **Color and format:** frames go through the PRD 6 transform from the EXR plate automatically, as for SAM. No artist-side conversion, proxy or export step.
- **Frame rate:** whatever the model expects is passed internally; the plate's own rate is never changed.
- **Memory:** crop size and window length come from the VRAM estimator and the OOM retry (halve, retry once), not from the artist.
- **Tests:** item 1's `FakeMatteAdapter` asserts the `8n+1` and multiple-of-32 rules on every call, and a CPU test round-trips odd shot lengths (1, 7, 122, 500 frames) and odd plate sizes to the exact plate frame range and windows.

## Licensing (approved by the project owner 2026-10-12, working agreement 4)

LTX-2.x Community License: commercial and production use at no cost for organizations under 10 million USD annual recurring revenue. Weights are gated on Hugging Face. Ship them like SAM: never in the app installer; a separate internal weights package with SHA-256 verification. Ship the license text.

## Sequencing

Does not block Phase B. Order: B1, B2, B3 (real SAM adapter and logits), **then a spike**: Alpha Gen on an ELOT0191 crop vs SAM 3.1 logits coverage, recording peak VRAM, time per 121-frame chunk, and an edge comparison in Nuke. Build items 1 to 5 only if the spike confirms the gain. B4 (spline stability) is unaffected.

## Artist-facing impact

Hair, motion blur and translucent edges in alpha and Cryptomatte. Splines and object selection behave exactly as before. Matte pass adds GPU time per object, so it is an export option, not automatic.

## Sources

- LTX Alpha Gen docs: https://docs.ltx.io/open-source-model/vfx-post-production/alpha-gen
- LTX-2.5 system requirements: https://docs.ltx.io/open-source-model/getting-started/system-requirements
- Model card: https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen
