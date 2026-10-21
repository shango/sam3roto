# SAM 3 Roto

Internal Windows desktop app (PySide6) with two modes. **Roto mode** (AI rotoscoping): input linear sRGB EXR sequence. A model-input color transform feeds SAM 3.1, which segments and tracks objects (click, box, or text concept prompts). Outputs: Cryptomatte EXRs, per-object alpha, and temporally stable editable splines: a Nuke `.nk` Roto script and a `.rbj` file for the Silhouette importer.

**3D Object mode** (v1.1): image sequence or video in; the same SAM 3.1 engine masks the object; the app picks views; a separate 3D worker runs SAM 3D Objects (one view) or MV-SAM3D (several views), optionally with Depth Anything 3; outputs GLB, OBJ, splat PLY and cameras.

**Source of truth: `docs/PRD.md` (Build PRD v1.1)** for shared and Roto behavior, **`docs/PRD_3D.md`** for 3D Object mode, **`docs/PERFORMANCE.md`** for every performance setting (both modes). Read the sections for the current milestone before writing code. If the PRD is wrong or impossible, write a note in `docs/decisions/` and ask before deviating.

**Status and handoff: `docs/BUILD_PLAN.md`.** Read its status table and handoff log first when resuming; update both after each chunk of work.

## Working agreement

1. One milestone at a time, branch `m<N>-<topic>`. Do not start the next until exit criteria pass (PRD section 15).
2. Tests first for `splines`, `export`, `io.model_input`, `store`. Tests name the FR/NFR ID they cover.
3. Never change a file format without bumping its version, adding a migration and a fixture.
4. Ask before adding a dependency; record its license in `docs/decisions/dependencies.md`. No GPL code in `src/`. No non-commercial models without written approval.
5. UI thread stays free: anything over 50 ms goes to a worker.
6. Run `ruff`, `pyright`, and non-GPU tests before every commit; `pytest -m gpu` before merging a milestone.
7. Keep `CHANGELOG.md` and `docs/sam3_api_notes.md` current.
8. No em dashes in user-facing strings or docs.

## Hard constraints

- Windows 10/11 x64, NVIDIA GPU, CUDA only. No macOS, Linux, AMD, or CPU inference in v1.
- Python 3.12. PyTorch pinned 2.10.0 + cu128. `sam3` pinned to a commit with SAM 3.1. `triton-windows`.
- `opencv-python-headless` only (full OpenCV bundles Qt plugins that conflict with PySide6).
- Fully offline at runtime. No telemetry, licensing, or cloud calls.
- Weights (`facebook/sam3.1`, gated) never committed or bundled in the app installer. Loaded from `%LOCALAPPDATA%\SAM3Roto\models`, SHA-256 verified.
- Ship the SAM License text and Meta attribution.

## Architecture (PRD sections 4, 7, 8)

- Two processes. UI (`sam3roto.ui`) never imports torch. Engine (`sam3roto.engine`) owns the GPU and is the only writer of masks.
- JSON-RPC 2.0 over a Windows named pipe (`multiprocessing.connection`, `AF_PIPE`, authkey). Masks travel via `masks.sqlite`, never over the pipe.
- All sam3 calls go through `SamAdapter` in `sam3roto.engine.adapter`. M0 documents the exact upstream request names in `docs/sam3_api_notes.md`.
- Anchors: frames with a user prompt are never overwritten by propagation.
- Chunking: windows of `chunk_len` (default 200) with 10-frame overlap, seeded by mask prompts; OOM halves `chunk_len` and retries once.
- Storage: a project folder holding its project file `<name>.s3r` (JSON, atomic writes; decision 0016, schema 3; `project.json` before), append-only `prompts.jsonl`, `masks.sqlite` (WAL, versioned COCO RLE). Coordinates: plate pixels, top-left origin, y down.
- Import rules (enforced by test): `core`, `store`, `io`, `splines`, `export`, `perf`, `recon` never import Qt or torch. Only `engine` imports sam3; only `engine3d` imports sam3d_objects, depth_anything_3, pytorch3d, kaolin, spconv, gsplat. `engine` and `engine3d` never import each other.

## Performance controls (PERFORMANCE.md)

- Every tunable is declared once in `sam3roto.perf.schema` (label, help, range, apply scope `live` / `next_job` / `restart`, level machine / project, preset values). The Performance tab, CLI flags and `engine.configure` are generated from it. Never add an ad-hoc setting elsewhere.
- Output-affecting settings live in the project; speed-only settings in `%LOCALAPPDATA%\SAM3Roto\settings.toml`. Every job stores a full settings snapshot.
- Before any GPU job, the VRAM estimator checks the budget; over budget returns `E_VRAM_BUDGET`. Preset values marked provisional are replaced by M0 / C0 measurements, with a changelog note.

## 3D Object mode (PRD_3D.md, decision 0005)

- Separate GPU worker `sam3roto.engine3d` in its own bundled runtime (`{app}\runtime3d\`). It must never share a venv with the Roto engine or change the torch 2.10.0 pin.
- All upstream calls go through `ReconAdapter`; `FakeReconAdapter` for CPU tests.
- GPU arbiter: Exclusive residency by default; one worker holds weights at a time (SAM 3D Objects needs 32 GB).
- License guard: no nvdiffrast, no pymeshfix/MeshFix, no bpy, no CC BY-NC DA3 weights (LARGE, GIANT, NESTED) without written approval. Use `rendering_engine="pytorch3d"`, DA3-BASE or DA3-SMALL. 3D dependencies are **pending approval** in `docs/decisions/dependencies.md`.
- C0 (Windows spike on the 5090) gates all other 3D work except CPU-only C1.

## Color transform, model input only (PRD section 6)

Sanitize (non-finite and negatives to 0) -> shot-wide exposure g = clamp(0.9 / P99(Y), 2^-8, 2^8) * 2^ev, never per frame -> soft rolloff above knee 0.8 -> piecewise sRGB OETF -> uint8 -> JPEG q95 4:4:4, long edge capped 2048. Cached under `cache/model_frames/<transform_hash>/`. Viewer uses a separate OCIO display transform.

## Spline stability, non-negotiable (PRD section 9)

Never fit each frame independently.
- Fit topology once on a key frame: fixed point count, clockwise, Schneider fit (or VTracer, MIT). Never Potrace (GPL).
- Track: DIS flow sampled inside and outside the curve (Agarwala et al. 2004), least-squares energy (contour distance, flow, spacing, acceleration), then apply only the normal component of each correction.
- Re-key only at artist-marked frames, aligned by best cyclic shift and direction, never by index.
- Savitzky-Golay smoothing, then RDP key reduction (`key_tol` 1.0 px, decision 0008) as in rotobot-nuke (MIT; port, don't depend).
- Metrics gated in tests: tangential slide p95, fit IoU, key density, topology churn. Thresholds in `tests/thresholds.toml`, only ever tightened.

## Outputs (PRD section 10)

- Cryptomatte: layer `CryptoObject`, channels `CryptoObject00..02.RGBA` (6 rank pairs), FLOAT only, ZIP. IDs = MurmurHash3_x86_32 seed 0 of the UTF-8 name, exponent-fix conversion; metadata `cryptomatte/<7-hex key>/{name,hash=MurmurHash3_32,conversion=uint32_to_float32,manifest}`. Port from Psyop Cryptomatte (BSD-3). Overlaps resolve front to back by layer order.
- Per-object alpha: EXR HALF, channel `A`, plate data/display windows preserved.
- `.rbj` v1 JSON (schema in `schemas/rbj_v1.schema.json`): points `[x, y, in_x, in_y, out_x, out_y]`, absolute handles, plate px, y down.
- Nuke `.nk` writer `sam3roto.export.nuke` (decision 0011): one Roto node per object plus Clamp, Merge (max) of all; Bezier shapes, linear keys, holes as `minus`, y flip by plate height (`.rbj` measures from the plate corner), vertex-relative tangents. Nothing installed in Nuke. Testable with `nuke -t`.
- Silhouette importer `hosts/silhouette/sam3roto_sfx`: `fx` Action. Reference: Tokgan `tokgan_silhouette_import` (MIT). Round-trip tests through the Silhouette 2026 MCP server (offline mode). `.fxs` direct writer is v2.

## Packaging: Inno Setup (PRD section 13)

- `tools/build_installer.ps1`: pinned python-build-standalone 3.12 -> install locked deps into its site-packages (`uv pip install --python ... -r requirements.lock`) -> app + sam3 wheels -> prune, precompile -> smoke test -> `ISCC.exe installer\sam3roto.iss`.
- Nothing is pip-installed on artist machines. No PyInstaller.
- `sam3roto.iss`: fixed `AppId` GUID, `{autopf}\SAM3Roto`, admin with per-user override dialog, x64compatible, lzma2/ultra64 solid, `CloseApplications=yes`, `SignTool` if a cert exists, DiskSpanning if the payload is too large.
- Optional task: Silhouette action copy (Nuke needs nothing installed: the app writes `.nk`, decision 0011).
- Weights: each artist downloads `sam3.1_multiplex.pt` from Hugging Face by hand, as Weights setup instructs (decision 0014); no weights installer, no download in the app.

## Tests (PRD section 14)

Markers: none (CI, CPU), `gpu`, `nuke`, `silhouette`, `slow`. `tools/make_synthetic.py` generates textured linear EXR shots with ground-truth masks and material points (static, translate, rotate, scale, wobble, occlusion, entering) plus a SAM-like edge-noise mode. Stability tests on these are the most important tests in the repo.

## Repo layout

```
docs/ (PRD.md, PRD_3D.md, PERFORMANCE.md, sam3_api_notes.md, sam3d_api_notes.md, pilot.md, decisions/)  schemas/
src/sam3roto/{core,store,io,rpc,engine,splines,export,ui,perf,recon,engine3d}/
third_party/patches/ (vendored MV-SAM3D patches, PRD_3D 7)
hosts/silhouette/sam3roto_sfx/
tools/ (make_synthetic.py, build_installer.ps1, build_runtime3d.ps1, decode_crypto.py)
installer/ (sam3roto.iss, assets/)
tests/ (unit, golden, gpu, hosts, thresholds.toml)
pyproject.toml  uv.lock  CHANGELOG.md
```

## Two-machine build

- Phase A on a Linux box with no GPU: everything CPU-only. The engine runs there with `FakeSamAdapter` (`--adapter fake`, driven by synthetic ground truth), on a Unix socket instead of `AF_PIPE`. Linux is a dev convenience only, never a v1 target.
- Phase B on the Windows GPU box: `uv sync --extra engine`, SAM 3.1 spike, real `Sam31Adapter`, GPU/host tests, installer.
- Only `sam3roto.engine` may import torch, sam3 or triton; `ui` never imports `engine` (it spawns `python -m sam3roto.engine`). Same for `engine3d`, spawned with the 3D runtime's python. On Linux, `engine3d` runs with `--adapter fake`.

## Commands

- `uv sync` (CPU parts) or `uv sync --extra engine` (Windows + NVIDIA)
- Before each commit: `uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pyright --pythonplatform Windows && uv run pytest`
- `uv run pytest -m gpu` (also `nuke`, `silhouette`, `slow`) on the GPU box
- `uv run python tools/make_synthetic.py OUT --shape car --motion rotate --sam-noise`
- `uv run sam3roto-cli new PLATE.####.exr SHOT` (makes `SHOT/SHOT.s3r`), then `uv run sam3roto-cli segment SHOT/SHOT.s3r --click F X Y --propagate both [--adapter fake --fake-gt gt.npz]`
