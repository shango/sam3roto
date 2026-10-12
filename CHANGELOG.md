# Changelog

## Unreleased

### Added
- Repo scaffold, CI on `windows-latest`, import-rules test (PRD 4).
- `io.model_input` color transform (FR-COL-01), EXR read/write via OIIO, sequence scan with gap handling (FR-PRJ-01/02/03).
- `tools/make_synthetic.py` v1: textured shapes, 7 motions, GT masks and material points, SAM-like noise, highlights and dark plates.
- `core`: project model, append-only prompt log, atomic JSON writes, migrations entry point.
- `store`: versioned `masks.sqlite` (WAL, COCO RLE), job undo, cleanup.
- Engine process with JSON-RPC transport, `SamAdapter` protocol, `FakeSamAdapter`, chunked propagation with anchors, in/out, cancel and OOM retry; model-frame JPEG cache; `sam3roto-cli`.
- `engine.shutdown` RPC method (docs/decisions/0001).

### Changed
- Spline tracker works on the shape's bounding box (distance fields with a 32 px margin, contour extraction, drift-guard IoU), exact vs full frame: 2048x1080 solve went from 0.9 to 13-21 fps per 32-point shape (NFR-05, `test_spline_solve_throughput_at_2k`, marker `slow`). `tools/spline_bench.py --size WxH`; its fps now excludes flow, which is per shot and shared.
- Model-frame build uses a 64K-entry half-float lookup table (exact vs the reference transform) and 4 reader threads: 4K, 240 frames went from 233 s to 13 s.
