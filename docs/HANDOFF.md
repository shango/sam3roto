# Handoff: SAM 3 Roto build

Last updated: 2026-10-13, planning update (PRD v1.1: two modes and performance controls, decision 0005). Before that: 2026-10-12, end of session 2 (last Linux session) and decision 0004. **The next session runs on the Windows GPU box (Phase B).** Read this first, then `docs/BUILD_PLAN.md` (status table + handoff log), then the PRD sections for the work you pick up.

**New in v1.1 (2026-10-13).** The app gets a second mode, 3D Object (`docs/PRD_3D.md`): image sequence or video in, SAM 3.1 masks from the existing engine, view selection, SAM 3D Objects / MV-SAM3D reconstruction in a separate 3D worker runtime, GLB/OBJ/PLY/camera exports. Both modes get a Performance tab driven by one settings schema (`docs/PERFORMANCE.md`). Decision 0005 is **proposed**: ask the user to sign it off before C0. Roto Phase B order is unchanged.

## Where things are

| Item | Value |
| --- | --- |
| Repo | remote `github.com/shango/sam3roto` (private). Linux checkout was `/home/sgold/dev/repos/pproto` |
| Branches | `main` has everything: M0, M1, M5 (splines), M4 (export), all CPU subsets. Old milestone branches are merged; start new work on a fresh `m<N>-<topic>` branch |
| CI | GitHub Actions on `windows-latest`: ruff, pyright, pytest (CPU only) |
| Tests | 188 passed + 2 strict xfails (known spline gaps), about 2 min on Linux. `-m slow` adds the NFR-05 2K throughput test |
| Test plate | `ELOT0191_pl01_raw_4K_v01`: UHD 3840x2160, half, DWAA, frames 1001-1240, linear sRGB (confirmed by user), person in a car. **Git-ignored: copy it to `plates\` on the Windows box by hand.** The Linux project `plates/ELOT0191.s3r` holds a Linux plate path; recreate it on Windows with `sam3roto-cli new` |

## First steps on the Windows box

1. `git clone` (or `git pull` on `main`), install `uv`, then `uv sync` and run the CPU checks:
   `uv run ruff check .`, `uv run ruff format --check .`, `uv run pyright`, `uv run pytest`, and `uv run pytest -m slow` (NFR-05 on this CPU; target 10 fps per 32-point shape at 2K). Make sure each step's exit code is checked; piping into `tail` once hid a pyright error.
2. **B1:** `uv sync --extra engine`: torch 2.10.0+cu128, triton-windows 3.6 (verify the pairing), then install `sam3` from a pinned commit with SAM 3.1 (pin it in `pyproject.toml`, record the commit in `docs/sam3_api_notes.md`). The user needs gated access to `facebook/sam3.1` on Hugging Face; weights go to `%LOCALAPPDATA%\SAM3Roto\models`, SHA-256 verified, never committed.
3. **B2 M0 spike:** SAM 3.1 on a real 2K EXR shot (ELOT0191 model frames are 2048x1152). Write `docs/sam3_api_notes.md` (exact upstream request names, mask and logits shapes), record fps and peak VRAM.
4. **B3:** real `Sam31Adapter` in `src/sam3roto/engine/sam3_adapter.py` (currently a stub raising `NotImplementedError`) behind the `SamAdapter` protocol; `-m gpu` tests. Store logits (PRD 8: float16, 1/4 res, zstd); `zstandard` (BSD) is approved: `uv add zstandard`. Then switch the export coverage default to (a) logits (decision 0003 item 4).
5. **B3a, LTX spike (decision 0004, proposed):** only on an RTX 5090 (32 GB); the A4000 cannot run LTX-2.5. Read 0004 first. Separate venv for `ltx_pipelines` (do not disturb the torch 2.10.0 pin). Compare Alpha Gen on an ELOT0191 crop (at most 1920x1088, multiples of 32, `8n+1` frames, empty prompt) against SAM 3.1 logits coverage. Record peak VRAM, time per 121-frame chunk, INT8 vs NVFP4, and whether a cached empty-prompt tensor matches a live Gemma encode. Report to the user before building anything. If no 5090 is available yet, skip to B4 and come back.
6. **B4, the user's top priority:** run `solve_object` on real SAM masks from ELOT0191 and at least one more shot, and **revisit every item of decision 0002** (spline flow prediction, re-key) on real masks before freezing `tests/thresholds.toml`. The user considers spline stability critical to get right.
7. **A10 (do it here, hosts are testable here):** `.rbj` writer, `schemas/rbj_v1.schema.json` (`jsonschema` approved: `uv add jsonschema`), Nuke importer `hosts/nuke/sam3roto_nuke` (test with `nuke -t`), Silhouette importer `hosts/silhouette/sam3roto_sfx` (Silhouette 2026 MCP server, offline mode). The user's priority is Nuke and Silhouette compatibility.
8. **B6:** check every layer is pickable in Nuke's Cryptomatte gizmo, including a name whose hash needed the exponent fix (decision 0003 item 5).
9. **A13 + A14 (CPU, any machine, can slot in any time):** `sam3roto.perf` schema, presets, settings store, snapshot, estimator, CLI flags, fake-engine `engine.capabilities` / `configure` / `release_gpu` (PERFORMANCE 4-13); project schema 2 + migration + fixture (PRD 8, PRD_3D 8). Extend `tests/unit/test_import_rules.py` for `perf`, `recon`, `io.media`, `engine3d` (PRD_3D 4).
10. **B5a with A11:** build the Performance tab from the schema, the status-bar HUD, the GPU arbiter, and the benchmark; write `perf/profiles/rtx_5090.toml` from the M0 measurements.
11. **C0, 3D spike (5090 only, after the user signs off decision 0005):** read PRD_3D 3, 7, 14 and decision 0005 first. Build the separate 3D runtime (never touch the Roto venv). Upstream pins torch 2.5.1 + cu121, which has no sm_120 kernels: use a cu128 torch and build pytorch3d, kaolin, spconv, gsplat into a wheelhouse. Install MV-SAM3D at `abb04b5` (it ships its own patched `sam3d_objects`) and DA3 at `3d835ec` with **DA3-BASE** (Apache). Do not install nvdiffrast, pymeshfix or bpy; apply patches 1-3, try patch 4. Run the repo's example scene single view and 8 views; record peak VRAM and time per stage; write `docs/sam3d_api_notes.md` and the 3D rows of the 5090 profile. Report to the user before starting C2. If a CUDA extension will not build, write the blocker in a decision note and ask; the documented fallback is a WSL2 worker.
12. Then A11 UI (against the real engine, named pipes), A12/B7 installer, B8 pilot; Phase C (C1 to C5) per BUILD_PLAN.

## Done

- **A1 scaffold:** pyproject (uv, Python 3.12), CI, CLAUDE.md, import-rules test, CHANGELOG.
- **A2 color transform** (`io/model_input.py`): reference implementation + exact half-float LUT fast path. Model frames for the real plate: 13 s for 240 frames at 4K.
- **A3 synthetic generator** (`tools/make_synthetic.py`): 3 shapes, 7 motions, GT masks, GT material points, dense GT outline, SAM-like noise.
- **A4/A5 core + store:** project.json model, prompts.jsonl, masks.sqlite (WAL, versioned, job undo).
- **A6 EXR I/O + sequences** (OIIO), multi-part RGB source selection. Fixed in session 2: uniform HALF writes had been written as FLOAT.
- **A7 engine:** JSON-RPC over `multiprocessing.connection` (AF_PIPE on Windows, AF_UNIX on Linux), `SamAdapter` protocol, `FakeSamAdapter`, anchors, in/out, cancel, chunking with overlap, OOM retry, `sam3roto-cli`. NFR-08 kill test passes on Linux and Windows CI.
- **A8 export** (`src/sam3roto/export/`): `murmur.py`, `cryptomatte.py` (holdouts, layer order, rank packing, metadata, frame writer), `alpha.py`, `shot.py` (`export_shot` + `export_manifest.json`), `sam3roto-cli export`, `tools/decode_crypto.py` (reads the manifest exactly as Nuke's gizmo does). Remaining for M4 exit: Nuke gizmo pick check (B6), export dialog (A11), logits coverage (B3), name freezing (A11).
- **A9 splines** (`src/sam3roto/splines/`): stages 1-6, `pipeline.solve_object`, `storage.py` (`splines/<obj>.json`). 2K perf done: 13-21 fps per 32-point shape at 2048x1080 on the WSL box (bbox-cropped distance fields, exact). Bench: `uv run python tools/spline_bench.py [--size 2048x1080]`. Gates: `tests/thresholds.toml` (provisional).

## Decisions

- `0001-engine-shutdown.md`: added `engine.shutdown` RPC (not in PRD 7). Adopted.
- `0002-spline-flow-prediction.md`: signed off 2026-10-12. **Revisit on real masks in B4.**
- `0003-export-semantics.md`: holdout = A * (1 - B); alpha gets holdouts, Cryptomatte gets holdouts + layer order; mask coverage until logits exist; manifest stores the pixel float's bits (deviates from the PRD's "raw hash" wording, approved by the user for Nuke compatibility); name freezing deferred to A11.
- `0005-two-mode-app-3d-objects.md`: **proposed 2026-10-13, needs sign-off.** Two modes, separate 3D runtime and worker, GPU arbiter (Exclusive default), performance schema, license exclusions (nvdiffrast, pymeshfix/MeshFix, bpy, CC BY-NC DA3 weights). Pending dependency rows in `dependencies.md`.
- `0004-ltx-alpha-gen-matte.md`: **proposed.** Hybrid: SAM 3.1 keeps selection, tracking, splines and Cryptomatte IDs; LTX-2.5 Alpha Gen adds soft-edge coverage, gated by the dilated SAM mask. Code gated on the B3a spike.
- `dependencies.md`: `jsonschema` (add in A10) and `zstandard` (add in B3) approved. LTX-2.5 weights (LTX-2.x Community License) approved 2026-10-12.
- Artist GPU: RTX 5090, 32 GB (PRD 3).

## Known gaps and open issues

- **Spline known gaps** (strict xfail tests in `tests/unit/test_spline_stability.py`): thin sharp tips plus 2 px jitter plus non-rigid motion; occluder-cut edges (the drift guard flags these "needs key", which is tested).
- **Drift:** chained-flow drift is about 2.5-3.5 px p95 over 40 frames of rotation on synthetic shots. Next lever: key-frame-anchored flow refinement, then CoTracker3 (PRD 15 budgets +20%).
- **Flow cache** (`cache/flow/<transform_hash>/`, PRD 8) not built. DIS is about 0.12-0.17 s per 2K frame pair.
- **Overscan:** `read_rgb` returns the data window, and model frames assume data window = display window. Open decision (PRD 16). Export writes arrays over the data window with the plate's windows copied.
- **Warnings:** `pycocotools` warns under numpy 2 (DeprecationWarning in `mask.decode`). Harmless.
- **BLAS threading:** OpenBLAS is pinned to 1 thread in `sam3roto/__init__.py` and `tests/conftest.py`; small solves were 4x slower multithreaded. Anything importing numpy before `sam3roto` must set `OPENBLAS_NUM_THREADS=1` itself, as `tools/spline_bench.py` does. Re-check on Windows (the wheel may use a different BLAS).

## Working conventions

- Before each commit: ruff check, ruff format --check, pyright (also `--pythonplatform Windows`), pytest, each with its exit code checked.
- Do not use `# fmt: skip` inside expressions (ruff RUF028).
- Measure with `tools/spline_bench.py` across shapes and seeds before changing tracker defaults.
- Explain decision docs in plain language (problem, each change, artist-facing impact, what approval unlocks) before asking the user to sign off.
- No em dashes anywhere. Commit trailer: `Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>`.
