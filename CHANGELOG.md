# Changelog

## Unreleased

### Added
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
- `.gitignore` covers `/models/` (a local weights folder's LICENSE was not ignored).
- `io.exr.write_exr` wrote FLOAT when every channel asked for the same format (OIIO ignores uniform `channelformats`). All-HALF files, including `write_rgb` and synthetic plates, are now really HALF.

### Changed
- Spline tracker works on the shape's bounding box (distance fields with a 32 px margin, contour extraction, drift-guard IoU), exact vs full frame: 2048x1080 solve went from 0.9 to 13-21 fps per 32-point shape (NFR-05, `test_spline_solve_throughput_at_2k`, marker `slow`). `tools/spline_bench.py --size WxH`; its fps now excludes flow, which is per shot and shared.
- Model-frame build uses a 64K-entry half-float lookup table (exact vs the reference transform) and 4 reader threads: 4K, 240 frames went from 233 s to 13 s.
