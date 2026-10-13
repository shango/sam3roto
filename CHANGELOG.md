# Changelog

## Unreleased

### Added
- `tools/spline_real.py` (B4): the spline pipeline on a project's real SAM 3.1 masks, on a crop around the object at plate resolution, with the PRD 9 metrics, an independent slide check against KLT corners or silhouette registration, a jitter metric, overlays, a flow cache and `--set` overrides for ablations. Results and decision 0008 (accepted).
- `TrackSettings.local_normal_only` and `TrackSettings.silhouette_prior`, on by default (decision 0008, accepted): local flow only across the edge, and the shape's motion from registering the key-frame mask to each frame's mask. On a textureless ELOT0191 headrest, slide p95 against KLT corners goes from 34.6 to 3.3 px; on clean synthetic translate, rotate and scale shots slide is about 5 times lower. The 2K bench stays above NFR-05 (13.3 to 17.9 frames/s).
- `solve_object(..., frame_area=)`: masks may be crops of the plate; the 0.02% region threshold stays relative to the plate.
- `Sam31Adapter`, the real SAM 3.1 engine adapter (B3, decision 0007, accepted): loads on a background thread (weights SHA-256, VRAM cap from PRF-G04, detector settings PRF-R10 to R13 and R16, one warm-up click), one propagation pass per object group (text groups on SAM 3.1's detector pass, clicked objects on its tracker pass), box prompts as single-object tracker corner points, window restarts by re-running the text (text objects) or by interior plus correction clicks (clicked objects), logits captured from every upstream path. GPU tests on ELOT0191 (`tests/gpu/test_sam31_adapter.py`).
- `SamAdapter.passes` and a `concept` argument on `add_mask`; the engine runs one pass per group in each window and reads each object's text from the prompt log (`PromptLog.concept`).
- Mask logits stored with every mask (PRD 8, PRF-R08): float16 at SAM 3.1's own 288x288, zstd, versioned blob (`store.logits`); `MaskStore.get(..., logits=True)`. New dependency `zstandard` (BSD-3, approved).
- PRF-R09 output mask threshold works: the engine thresholds the logits instead of upstream's ignored argument.
- Export coverage from logits (PRD 10.1 option a) is now the default, falling back to the cleaned mask for frames without logits; `sam3roto-cli export --coverage logits|mask|splines`.
- `tools/check_masks.py`: coverage, logits and frame-to-frame IoU of stored masks after a propagation.
- `tools/sam3_probe_b3.py`: B3 probes (box as corner points, text then click, three restart methods, click outside an earlier pass, detector batch, seeding variants).
- Decision 0007 accepted by the project owner: object groups, box prompts as tracker corners, window restarts, logits at native size.
- PRD_3D: a single still image opens as a one-frame shot (FR-3D-IN-05) and the Reconstruct tab has a Single view / Multi-view switch (FR-3D-RC-08), as asked by the project owner.
- Decision 0006 accepted by the project owner: shots up to 500 frames, SAM 3.1 chunk windows restart from clicks, concept prompt per window, estimator-chosen chunk length, new PRF-R16 detector frame batch, enforced VRAM reserve, output mask threshold applied to stored logits.
- `tools/sam3_spike.py`: B2 spike on a real plate (load, prompt latency, propagation fps and VRAM for 1 and 4 objects, determinism, box and text prompts, chunk seeding, offload, detector batch, 500-frame memory). Saves results after every step and keeps going past a failed step. First results in `docs/sam3_api_notes.md` (A4500: 3.1 fps for 1 object, 1.9 fps for 4 at 2048x1152; clicks 0.65 s on a new frame, 0.04 s refine).
- Decision 0005 (two modes, separate 3D runtime, license exclusions) accepted by the project owner.
- Docs, PRD v1.1: 3D Object mode spec (`docs/PRD_3D.md`: SAM 3D Objects, MV-SAM3D, optional Depth Anything 3), performance controls spec for both modes (`docs/PERFORMANCE.md`: presets, VRAM estimator, schema-driven Performance tab, HUD, benchmark), decision 0005 (proposed), pending and excluded 3D dependencies, build plan items A13, A14, B5a and Phase C.
- Repo scaffold, CI on `windows-latest`, import-rules test (PRD 4).
- `io.model_input` color transform (FR-COL-01), EXR read/write via OIIO, sequence scan with gap handling (FR-PRJ-01/02/03).
- `tools/make_synthetic.py` v1: textured shapes, 7 motions, GT masks and material points, SAM-like noise, highlights and dark plates.
- `core`: project model, append-only prompt log, atomic JSON writes, migrations entry point.
- `store`: versioned `masks.sqlite` (WAL, COCO RLE), job undo, cleanup.
- Engine process with JSON-RPC transport, `SamAdapter` protocol, `FakeSamAdapter`, chunked propagation with anchors, in/out, cancel and OOM retry; model-frame JPEG cache; `sam3roto-cli`.
- `engine.shutdown` RPC method (docs/decisions/0001).
- `engine` extra on Windows: sam3 pinned to upstream commit `0570b3a` (SAM 3.1 multiplex), plus `einops` and `psutil` that sam3 imports without declaring. `docs/sam3_api_notes.md` records the request API and offline-loading rules.
- `engine.sam3_compat`: `pkg_resources` stand-in (setuptools 81+ removed it; sam3 still imports it) and `load_model_builder()`, the one way to import sam3.
- Decision 0004 (proposed): LTX-2.5 Alpha Gen soft-edge matte pass gated by SAM masks; B3a spike added to the build plan. Artist GPU set to RTX 5090, 32 GB (PRD 3).
- `export`: Cryptomatte writer (MurmurHash3_x86_32 port, uint32_to_float32, manifest metadata, 6 FLOAT rank pairs, ZIP), holdouts and layer order, per-object HALF alpha, `export_manifest.json` v1, frame range and naming templates; `sam3roto-cli export`; `tools/decode_crypto.py` (FR-EXP-01/02/06/07, docs/decisions/0003).

### Fixed
- Spline re-keys (decision 0008 approval 5): points project onto the new outline in order (nearest samples came out of order at 8 of 12 ELOT0191 person re-keys, so no handles could be fitted); the identity refit is kept unless a full refit with the same point count is more than twice as close (an absolute 4 px test no 32-point person fit meets); a re-key whose points were laid out anew is a clean cut instead of a 5-frame blend that cut across the shape (person fit IoU min 0.757 to 0.792, mean 0.957 to 0.966). `RekeyResult.relaid` lists those re-keys.
- Spline distance fields use OpenCV's exact distance transform instead of SciPy's (same values within 4e-6 px, about 11 times faster): a person-sized shape at UHD solves at 1.7 instead of 1.0 frames/s (still below NFR-05 at that size; decision 0008 item 8).
- Spline fit: with more corners than `max_points`, every second corner by position was kept, so the budget could go entirely to a ragged stretch of outline. The strongest corners are kept now, at most half the budget (ELOT0191 person, key frame fit IoU 0.878 to 0.986 at 32 points).
- Spline tracker: the plate border was not an edge in the distance field, while the contour of an object cut by the frame runs along it. Those points were pulled inward and set off the drift guard on almost every frame.
- Engine progress counted overlap frames twice in chunked propagation (done went past total); it now counts each frame once per pass.
- SAM 3.1 on Windows (B2 spike, `engine.sam3_compat`, applied by `load_model_builder()`): attention no longer requires FlashAttention, which PyTorch's Windows wheels lack; click-only objects keep their masks on the first click and during propagation (3.1 dropped tracker masks for frames with no detector output); `start_session` no longer fails on the `offload_state_to_cpu` argument 3.1 does not take; text and box propagation no longer crash on the last frame of the window (the detector's window was one frame short). GPU tests for each, plus a CPU property test of the window bounds.
- The engine extra pins `torchvision==0.25.0` from the cu128 index. It came in through timm as PyPI's CPU wheel, so box and text prompts failed in `roi_align` on CUDA.
- `.gitignore` covers `/models/` (a local weights folder's LICENSE was not ignored).
- `io.exr.write_exr` wrote FLOAT when every channel asked for the same format (OIIO ignores uniform `channelformats`). All-HALF files, including `write_rgb` and synthetic plates, are now really HALF.

### Changed
- `tests/thresholds.toml` frozen from the B4 measurements (decision 0008): synthetic slide gates tightened (static 0.75 to 0.45 px, static with SAM noise 5.0 to 3.75, rotate 4.0 to 0.75, rotate with noise 5.5 to 3.6), and a `[real]` section for rigid objects on ELOT0191 and ELOT0138 run by `tests/unit/test_spline_real_shots.py` (`-m slow`, needs `plates/`).
- Decision 0004 (proposed): new "No artist prep" section. The app meets every LTX input rule itself (`8n+1` windows padded and trimmed, crops padded to multiples of 32, color, frame rate, memory) and the matte matches the plate exactly; the artist never prepares footage (project owner, 2026-10-13).
- PRD 7, 8 and NFR-06, PERFORMANCE 6.1 updated for decisions 0006 and 0007: shots up to 500 frames (PRF-R02 range 40 to 500), window restarts without `add_mask`, object groups, logits at 288x288, PRF-R09 via logits, PRF-R10 to R13 set as model attributes, new PRF-R16 "Detector frame batch" (Project setting, default 4: masks differ slightly between values), PRF-G04 enforced by a PyTorch memory cap.
- Spline tracker works on the shape's bounding box (distance fields with a 32 px margin, contour extraction, drift-guard IoU), exact vs full frame: 2048x1080 solve went from 0.9 to 13-21 fps per 32-point shape (NFR-05, `test_spline_solve_throughput_at_2k`, marker `slow`). `tools/spline_bench.py --size WxH`; its fps now excludes flow, which is per shot and shared.
- Model-frame build uses a 64K-entry half-float lookup table (exact vs the reference transform) and 4 reader threads: 4K, 240 frames went from 233 s to 13 s.
