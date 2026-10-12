# Handoff: SAM 3 Roto build

Last updated: 2026-10-12, end of session 3 (first Windows session). **The next session continues on this Windows GPU box with B2, the SAM 3.1 spike**, once the user has installed NVIDIA driver 597.16. Read this first, then `docs/BUILD_PLAN.md` (status table + handoff log), `docs/sam3_api_notes.md`, then the PRD sections for the work you pick up.

## Where things are

| Item | Value |
| --- | --- |
| Repo | remote `github.com/shango/sam3roto` (private). Windows checkout: `C:\Users\Shadow\Documents\dev\sam3roto` |
| Branches | `main`: M0, M1, M5, M4 CPU subsets. **`m0-sam31-spike`** (pushed, not merged): B1 (sam3 pin, compat shim, API notes). Continue B2 on it; merge to `main` when M0's GPU exit criteria pass |
| Machine | Windows 11, NVIDIA RTX A4500 20 GB (Ampere, sm_86), 8 vCPU (AMD EPYC 7543P). Driver was 565.90 (CUDA 12.7); the user is installing **R595 U9 (597.16)**, Production Branch |
| Weights | `%LOCALAPPDATA%\SAM3Roto\models\sam3.1_multiplex.pt` (+ `LICENSE`), 3,502,755,717 bytes, SHA-256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`. Never in git (`/models/` and `*.pt` are ignored) |
| Test plate | `plates\ELOT0191_pl01_raw_4K_v01\` (240 frames, 1001-1240, UHD half DWAA, linear sRGB). Project `plates\ELOT0191.s3r` created with Windows paths, gain 0.9044 (matches Linux). `plates\project.json` is a stray Linux copy, unused. `plates/` is git-ignored |
| Tests | CPU: 192 passed + 2 strict xfails, about 2 min 15 s. `-m slow`: 1 passed (NFR-05: 10.0-18.1 fps per shape at 2048x1080). `-m gpu`: 2 passed (sam3 import only) |
| Not installed here | Nuke, Silhouette, Inno Setup. Needed for A10 host testing, B6 and B7: ask the user |

## Environment quirks on this box

- **uv** was installed with `winget install astral-sh.uv` (0.13.0). If `uv` is not on PATH in a shell, it lives at `%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe`. In Git Bash: `export PATH="$(cygpath "$LOCALAPPDATA")/Microsoft/WinGet/Packages/astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe:$PATH"`.
- **Python 3.12.15** is uv-managed (`%APPDATA%\uv\python\cpython-3.12.15-windows-x86_64-none`). There is no system Python. uv's `cpython-3.12` minor-version link is broken ("Missing expected target directory for Python minor version link"); if `.venv` must be recreated, pass `--python "%APPDATA%\uv\python\cpython-3.12.15-windows-x86_64-none\python.exe"`. With `.venv` in place, plain `uv sync --extra engine` works.
- **Always use `uv run`** for ruff, pyright and pytest. Calling `.venv\Scripts\pyright` directly cannot find an interpreter and reports 138 bogus missing-import errors.
- **Git identity** is set repo-local (`shango <shannon.gold@gmail.com>`, matching history). Line-ending warnings (LF to CRLF) on commit are harmless.
- **BLAS:** numpy on Windows also uses scipy-openblas, so the single-thread pin in `sam3roto/__init__.py` still applies (resolves the open question from session 2).

## B1 result (done)

- `pyproject.toml` engine extra (Windows only): `torch==2.10.0` (cu128 index), `triton-windows>=3.6,<3.7` (3.6.0.post26 installed), `sam3` from git at `0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc`, plus `einops` and `psutil` (sam3 imports them without declaring them; approved by the user).
- `[tool.uv] override-dependencies = ["numpy>=2.0"]`: sam3 declares `numpy<2`, which looks stale. **Confirm in the spike that inference runs on numpy 2.**
- `sam3roto.engine.sam3_compat`: sam3 does `import pkg_resources`, which setuptools 81+ removed. The module registers an `importlib.resources` stand-in when needed. **Import sam3 only via `sam3_compat.load_model_builder()`.** setuptools stays current (84.0.0).
- `torch.cuda.is_available()` was already True on the old driver; GPU work was held for the driver update at the user's request.

## Next steps

1. **Check the driver:** `nvidia-smi` must show 597.16. Rerun `uv run pytest -m gpu` (2 import tests).
2. **B2 spike** (new script, for example `tools/sam3_spike.py`, engine-only imports). Follow `docs/sam3_api_notes.md`:
   - `build_sam3_multiplex_video_predictor(checkpoint_path=<verified local path>, use_fa3=False, ...)`. Never let `checkpoint_path` be None (that downloads from Hugging Face). Verify the SHA-256 before loading.
   - Model frames for ELOT0191 at 2048x1152 (built by the engine's model-frame cache, PRD 6), `start_session` on the JPEG folder, then a point prompt, a box prompt (upstream wants xywh, relative coords by default) and a text prompt, then `propagate_in_video` over at least 100 frames.
   - Record: model load time, peak VRAM (`torch.cuda.max_memory_allocated`, and also `nvidia-smi`), single-frame prompt latency (NFR-03), propagation fps for 1 and 4 objects (NFR-04), every `outputs` key with shape and dtype, and whether logits are reachable (PRD 8 stores float16 logits at 1/4 res).
   - Note: `sam3/model/sam3_multiplex_base.py` calls `torch.cuda.get_device_properties(0)` at import time, so some sam3 imports need a GPU.
3. **Chunk seeding (open, blocks B3 design):** PRD 7 seeds each chunk window with `add_mask`. The SAM 3.1 multiplex model rejects the predictor's `add_mask` request (`NotImplementedError`). Test whether `Sam3VideoTrackingMultiplexDemo.add_new_masks(inference_state, frame_idx, obj_ids, masks)` can be reached through the `Sam3MultiplexTracking` wrapper's state; otherwise compare seeding by points or box from the previous mask, or no chunking with `offload_state_to_cpu` / `evict_cached_frame_outputs` if memory allows 240+ frames. Write `docs/decisions/0004-...md`, explain it in plain language, and get the user's sign-off before B3.
4. Fill in "Spike results (B2)" in `docs/sam3_api_notes.md`, set the NFR-03/04 numbers, update CHANGELOG and BUILD_PLAN, then merge `m0-sam31-spike` to `main`.
5. **B3:** real `Sam31Adapter` (`src/sam3roto/engine/sam3_adapter.py`, still a stub) behind the `SamAdapter` protocol, `-m gpu` tests. Store logits with `zstandard` (approved: `uv add zstandard`), then switch export coverage to logits (decision 0003 item 4).
6. **B4, the user's top priority:** run `solve_object` on real SAM masks from ELOT0191 and at least one more shot; revisit every item of decision 0002 before freezing `tests/thresholds.toml`.
7. **A10:** `.rbj` writer, `schemas/rbj_v1.schema.json` (`jsonschema` approved), Nuke and Silhouette importers. Host testing needs Nuke and Silhouette on this box.
8. Then B6 (Cryptomatte gizmo pick check, decision 0003 item 5), A11 UI, A12/B7 installer, B8 pilot.

## Done (all sessions)

- **A1 scaffold:** pyproject (uv, Python 3.12), CI, CLAUDE.md, import-rules test, CHANGELOG.
- **A2 color transform** (`io/model_input.py`): reference implementation + exact half-float LUT fast path.
- **A3 synthetic generator** (`tools/make_synthetic.py`): 3 shapes, 7 motions, GT masks, GT material points, dense GT outline, SAM-like noise.
- **A4/A5 core + store:** project.json model, prompts.jsonl, masks.sqlite (WAL, versioned, job undo).
- **A6 EXR I/O + sequences** (OIIO), multi-part RGB source selection.
- **A7 engine:** JSON-RPC over `multiprocessing.connection` (AF_PIPE on Windows), `SamAdapter` protocol, `FakeSamAdapter`, anchors, in/out, cancel, chunking with overlap, OOM retry, `sam3roto-cli`.
- **A8 export:** Cryptomatte, per-object alpha, `export_manifest.json`, `sam3roto-cli export`, `tools/decode_crypto.py`. Remaining for M4 exit: Nuke gizmo pick check (B6), export dialog (A11), logits coverage (B3), name freezing (A11).
- **A9 splines:** stages 1-6, `pipeline.solve_object`, `splines/<obj>.json`, 2K perf. Bench: `uv run python tools/spline_bench.py --size 2048x1080`.
- **B1** (this session): see above.

## Decisions

- `0001-engine-shutdown.md`: `engine.shutdown` RPC. Adopted.
- `0002-spline-flow-prediction.md`: signed off; **revisit on real masks in B4.**
- `0003-export-semantics.md`: holdouts, layer order, mask coverage until logits, manifest stores pixel-float bits (user-approved for Nuke), name freezing deferred to A11.
- `dependencies.md`: `jsonschema`, `zstandard`, `einops`, `psutil` approved; sam3's transitive dependencies and the numpy override recorded.
- **Pending:** 0004 chunk seeding on SAM 3.1 (after the spike).

## Known gaps and open issues

- **Chunk seeding on SAM 3.1:** see Next steps item 3.
- **Spline known gaps** (strict xfails in `tests/unit/test_spline_stability.py`): thin sharp tips with 2 px jitter and non-rigid motion; occluder-cut edges (flagged "needs key").
- **Drift:** about 2.5-3.5 px p95 over 40 frames of rotation on synthetic shots. Next lever: key-frame-anchored flow refinement, then CoTracker3.
- **Flow cache** (`cache/flow/<transform_hash>/`, PRD 8) not built.
- **Overscan:** model frames assume data window = display window. Open decision (PRD 16).
- **Warnings:** `pycocotools` DeprecationWarning under numpy 2. Harmless.

## Working conventions

- Before each commit: `uv run ruff check .`, `uv run ruff format --check .`, `uv run pyright`, `uv run pyright --pythonplatform Windows`, `uv run pytest`, each with its exit code checked (piping into `tail` once hid a pyright error).
- Do not use `# fmt: skip` inside expressions (ruff RUF028).
- Measure with `tools/spline_bench.py` across shapes and seeds before changing tracker defaults.
- Explain decision docs in plain language (problem, each change, artist-facing impact, what approval unlocks) before asking the user to sign off.
- Ask before adding any dependency, even one an upstream package forgot to declare.
- No em dashes anywhere. Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
