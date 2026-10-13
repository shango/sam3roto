# Handoff: SAM 3 Roto build

Last updated: 2026-10-13, end of session 5. **The next session starts B3, the real `Sam31Adapter`**, on this Windows GPU box, on branch `m0-sam31-spike` (pushed at `932f237`). B2 (the SAM 3.1 spike) is done and decision 0006 is accepted.

Read in this order: this file, `docs/BUILD_PLAN.md` (status table and handoff log), `docs/sam3_api_notes.md` (all of it: request API, "SAM 3.1 behaviour the adapter must respect", "Spike results (B2)"), `docs/decisions/0006-sam31-chunking-and-memory.md`, then PRD 7 (engine), PRD 8 (storage, logits), PERFORMANCE 6.1, 9 and 13.

## Where things are

| Item | Value |
| --- | --- |
| Repo | remote `github.com/shango/sam3roto` (private). Windows checkout: `C:\Users\Shadow\Documents\dev\sam3roto` |
| Branches | `main`: M0, M1, M5, M4 CPU subsets. **`m0-sam31-spike`** (pushed, not merged): B1, B2, five sam3 fixes, decision 0006. Do B3 here; merge to `main` after B3 (M0 exit). `m9-perf-schema`: cut from `m0-sam31-spike` at `36c87c5` for A14/A13, no commits yet |
| Machine | Windows 11 **Shadow cloud PC** (VM), NVIDIA RTX A4500 20 GB (Ampere, sm_86, WDDM with display), driver **597.16**, 8 vCPU EPYC 7543P |
| Weights | `%LOCALAPPDATA%\SAM3Roto\models\sam3.1_multiplex.pt` (+ `LICENSE`), 3,502,755,717 bytes, SHA-256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`. Never in git |
| Test plate | `plates\ELOT0191_pl01_raw_4K_v01\` (240 frames, 1001-1240, UHD half DWAA, linear sRGB). Project `plates\ELOT0191.s3r`, gain 0.9044, model frames 2048x1152 cached. `plates/` is git-ignored |
| Spike output | `plates\spike_out\`: `results_run3.json` to `results_run7.json`, `run*.log`, overlay JPEGs, `pingpong_500\` (500-frame hard-link folder) |
| Tests | CPU: **195 passed + 2 strict xfails**, about 2 min 15 s. `-m gpu`: **7 passed** (`tests/gpu/test_sam3_import.py`: imports and the five fixes). `-m slow`: 1 passed (NFR-05) |
| Untracked on purpose | `tests/fixtures/project_v1/` (A14 migration fixture, belongs on `m9-perf-schema`) |
| Not installed here | Nuke, Silhouette, Inno Setup (needed for A10 host tests, B6, B7: ask the user) |

## What B2 established (details in `docs/sam3_api_notes.md`)

- **Five upstream fixes** live in `sam3roto.engine.sam3_compat` and are applied by `load_model_builder()`, the only way to import sam3: (1) `pkg_resources` stand-in (B1); (2) flash-only attention widened to memory-efficient/math (Windows torch has no FlashAttention); (3) `_build_sam2_output` keeps tracker masks on a cache miss (click-only objects were empty); (4) `init_state` accepts `offload_state_to_cpu=False`; (5) detector window made inclusive (text/box propagation crashed on the window's last frame). Plus `torchvision==0.25.0` from the cu128 index in `pyproject.toml`. Recheck all of them whenever the sam3 pin moves.
- **A4500 numbers at 2048x1152:** load 16 to 26 s (3.66 GB); first click on a frame 0.65 to 0.71 s, refine 0.03 s, box 0.63 s, text 0.60 s, first prompt in a fresh process 1.30 s; propagation 1 click object 3.1 fps (9.7 GB peak), 4 objects 1.9 fps (13.5 GB), text 3 objects 4.4 fps at detector batch 4 (12.5 GB); memory grows about 10 MB/frame (1 object), 26 MB/frame (4 objects); deterministic.
- **Upstream behaviour the adapter must handle:** text and box prompts reset the session (concept prompt first, then clicks); detector ids start at 0 (click ids go above `state["tracker_metadata"]["max_obj_id"]`); always pass `start_frame_index`; `output_prob_thresh` and `force_tracker_propagation` are ignored; `evict_cached_frame_outputs` does not save memory; `offload_state_to_cpu` does not exist; detector settings are hardcoded in the builder; logits are only reachable inside the model (288x288 float32 at `_convert_low_res_mask_to_video_res`).
- **Windows memory:** without a cap the driver spills GPU memory into system RAM (stalls, then a raw CUDA error). `torch.cuda.set_per_process_memory_fraction((free_at_start - reserve) / total)` turns that into a clean `torch.OutOfMemoryError`.
- **Rerun the spike:** `uv run python tools/sam3_spike.py plates/ELOT0191.s3r --out plates/spike_out --skip-sha [--steps points,determinism,four,box,detbatch,text,logits,chunk,offload,long] [--det-batch 4] [--vram-reserve-gb 1.5]`. It saves `results.json` after every step (copy it to `results_runN.json` before the next run) and records a failing step and continues. Full run is about 20 minutes; keep other GPU and heavy CPU work off the box while it measures.

## B3 plan (decision 0006, accepted)

`src/sam3roto/engine/sam3_adapter.py` is still a stub behind the `SamAdapter` protocol (`engine/adapter.py`). The engine (`engine/server.py`) already does windows (`engine/chunking.py`, `plan_windows`), anchors, cancel and OOM halving, and seeds each window with `adapter.add_mask` (`server.py:334`). Recommended shape: keep the protocol and the server unchanged where possible, and put the SAM 3.1 specifics inside the adapter.

1. **Build and load:** `load_model_builder()`, verify the weights SHA-256, `build_sam3_multiplex_video_predictor(checkpoint_path=<verified>, use_fa3=False)` (never `checkpoint_path=None`: that downloads). Set the VRAM cap from PRF-G04 before loading. Set `predictor.model.batched_grounding_batch_size` from PRF-R16 (default 4). Run one warm-up prompt after load (NFR-03).
2. **Prompts:** relative coordinates (points `[x / W, y / H]`; boxes `(x0, y0, x1, y1)` to relative xywh). Map upstream integer ids to app ids (`obj_0001`) inside the adapter; click ids above the detector's `max_obj_id`. Concept and box prompts reset the session, so the adapter replays carried objects as clicks after them.
3. **`add_mask` as click seeding** (0006 item 2): up to 3 positive clicks at spread-apart distance-transform maxima of the mask, plus one per additional separate piece; skip empty masks. The spike's `interior_points()` in `tools/sam3_spike.py` is the measured starting point (IoU 0.9993 vs an unbroken run).
4. **Concept prompts per window** (0006 item 3): run the concept prompt first in each window, then add carried objects as clicks, and drop new detections with mask IoU 0.5 or more against a carried object on the restart frame.
5. **OOM:** catch `torch.OutOfMemoryError` and raise `AdapterOOM` so the server halves the window once (PRF-R14). Chunk length from the VRAM estimator (0006 item 4) needs `sam3roto.perf` (A13); until then keep PRF-R02.
6. **Logits** (PRD 8, decision 0003 item 4, 0006 item 7): capture per-object 288x288 logits at `_convert_low_res_mask_to_video_res`, resize to 1/4 plate resolution with the plate's aspect, store float16 with zstd (`uv add zstandard`, already approved). PRF-R09 threshold applies to these logits. Then switch export coverage to logits.
7. **Detector settings** PRF-R10 to R13: set as model attributes after build; verify each takes effect.
8. **GPU tests** (`tests/gpu/`, marker `gpu`): adapter round trip on ELOT0191 (click, box, text, propagate both directions); click seeding across a window boundary; concept prompt per window with matching; masks identical across detector batch values (if not, PRF-R16 becomes a Project setting); logits shape and threshold; a click on a frame outside an earlier full pass (suspected stale `tracking_bounds`, `sam3_multiplex_tracking.py:331-334`); a box-only session after fix 5; a synthetic occluder-split object for the click-per-piece rule. Also run the engine CLI end to end: `uv run sam3roto-cli segment plates/ELOT0191.s3r --click F X Y --propagate both` (M1 exit for Phase B).
9. **Doc edits that land with B3:** PRD 7 (seeding by clicks), NFR-06 (500 frames), PERFORMANCE.md (PRF-R02 range 40 to 500, new PRF-R16, R09 via logits, R10 to R13 as attributes, PRF-G04 enforcement), CHANGELOG, BUILD_PLAN, this file. Then merge `m0-sam31-spike` to `main`.

## After B3

1. **B4, the user's top priority:** `solve_object` on real SAM masks from ELOT0191 and at least one more shot; revisit every item of decision 0002 before freezing `tests/thresholds.toml`.
2. **A14 then A13** (CPU, on `m9-perf-schema`, rebased on the merged `main`). A14: project schema 2 adds `mode`, `plate.kind`, renames the never-read `plate.colorspace` to `plate.source_colorspace` (value carried over), a `performance` block (`{"roto"|"3d": {"preset", "overrides"}}`, preset names validated in `perf`, not `core`) and `reconstructions` (`rec_0001` ids); migration 1 to 2 in `core.migrations` deep-copies and hardcodes its defaults; tests compare the migrated `tests/fixtures/project_v1/project.json` with a golden v2 file. A13: `sam3roto.perf` schema, presets, settings store, snapshot, VRAM estimator (seed `perf/profiles/` with the A4500 numbers from B2), CLI flags, fake-engine `engine.capabilities` / `configure` / `release_gpu`; `settings.toml` needs a TOML writer (small in-repo writer tested against `tomllib`, unless the user prefers `tomli-w`). Extend `tests/unit/test_import_rules.py` for `perf`, `recon`, `io.media`, `engine3d`.
3. **A10:** `.rbj` writer, `schemas/rbj_v1.schema.json` (`jsonschema` approved), Nuke and Silhouette importers.
4. Then B6 (Cryptomatte gizmo pick check, decision 0003 item 5), A11 UI with B5a (Performance tab, HUD, GPU arbiter, benchmark), A12/B7 installer, B8 pilot.
5. **Needs a 32 GB card (RTX 5090), not this box:** B3a (LTX spike, decision 0004), C0 (3D spike, decision 0005: separate runtime, cu128 torch, build pytorch3d/kaolin/spconv/gsplat for sm_120, MV-SAM3D `abb04b5`, DA3-BASE `3d835ec`, no nvdiffrast/pymeshfix/bpy, report before C2), the 5090 performance profile, and a one-pass 500-frame check with several objects.

## Environment quirks on this box

- **Shadow cloud PC:** the host can power the VM off without warning (twice on 2026-10-13). It looks like a crash but is a clean shutdown: check the System event log (User32 1074, Kernel-Power 109, no Event 41 or BugCheck) before suspecting the driver or code. Run long GPU jobs in the background with a log file and incremental results.
- **uv** (0.13.0, winget). If not on PATH: `%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe`; in Git Bash `export PATH="$(cygpath "$LOCALAPPDATA")/Microsoft/WinGet/Packages/astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe:$PATH"`.
- **Python 3.12.15** is uv-managed, no system Python. The `cpython-3.12` minor-version link is broken; to recreate `.venv` pass `--python "%APPDATA%\uv\python\cpython-3.12.15-windows-x86_64-none\python.exe"`. With `.venv` in place, `uv sync --extra engine` works.
- **Always use `uv run`** for ruff, pyright and pytest (`.venv\Scripts\pyright` directly reports bogus missing imports).
- **sam3 source with examples** (notebooks, README) is the uv git checkout: `%LOCALAPPDATA%\uv\cache\git-v1\checkouts\804cfa1801d6fcf0\0570b3a\`. The installed copy is `.venv\Lib\site-packages\sam3\`. The Grep tool skips `.venv` (git-ignored); use `grep -rn` in Bash.
- Some sam3 imports need a GPU (`torch.cuda.get_device_properties(0)` at import).
- **Git identity** is repo-local (`shango <shannon.gold@gmail.com>`). LF to CRLF warnings are harmless.
- **BLAS:** numpy on Windows uses scipy-openblas; the single-thread pin in `sam3roto/__init__.py` applies.

## Done (all sessions)

- **A1 scaffold**, **A2 color transform**, **A3 synthetic generator**, **A4/A5 core + store**, **A6 EXR I/O + sequences**, **A7 engine** (JSON-RPC, `SamAdapter`, `FakeSamAdapter`, anchors, in/out, cancel, chunking, OOM retry, CLI), **A8 export** (remaining for M4: Nuke gizmo pick check B6, export dialog A11, logits coverage B3, name freezing A11), **A9 splines** (bench: `uv run python tools/spline_bench.py --size 2048x1080`).
- **B1:** engine extra (torch 2.10.0 cu128, triton-windows 3.6, sam3 `0570b3a`, einops, psutil, numpy 2 override), `sam3_compat`, weights in `%LOCALAPPDATA%`.
- **B2:** spike, five fixes, measurements, decision 0006.

## Decisions

- `0001-engine-shutdown.md`: `engine.shutdown` RPC. Adopted.
- `0002-spline-flow-prediction.md`: signed off; **revisit on real masks in B4.**
- `0003-export-semantics.md`: holdouts, layer order, mask coverage until logits, manifest stores pixel-float bits (user-approved for Nuke), name freezing deferred to A11.
- `0004-ltx-alpha-gen-matte.md`: **proposed**; code gated on the B3a spike (32 GB card). LTX-2.x Community License approved 2026-10-12.
- `0005-two-mode-app-3d-objects.md`: **accepted 2026-10-13**; 3D dependency rows still pending until C0 confirms the list.
- `0006-sam31-chunking-and-memory.md`: **accepted 2026-10-13**, PRF-R09 via stored logits. 500-frame shots, click restarts, concept prompt per window, estimator chunk length, PRF-R16, VRAM reserve enforced, warm-up.
- `dependencies.md`: `jsonschema`, `zstandard`, `einops`, `psutil` approved; torchvision cu128 recorded (B2).
- Next free decision number: **0007**. Artist GPU: RTX 5090, 32 GB (PRD 3).

## Known gaps and open issues

- **Untested 3.1 paths (B3 tests them):** text prompt then clicks without a propagation in between; a click outside an earlier full pass (stale `tracking_bounds`); box-only sessions after fix 5; the batched detector may ignore a box `geometric_prompt` on re-detection (`sam3_multiplex_detector.py:803-806`, from code reading only).
- **Spline known gaps** (strict xfails in `tests/unit/test_spline_stability.py`): thin sharp tips with 2 px jitter and non-rigid motion; occluder-cut edges (flagged "needs key"). Drift about 2.5 to 3.5 px p95 over 40 frames of synthetic rotation.
- **Flow cache** (`cache/flow/<transform_hash>/`, PRD 8) not built.
- **Overscan:** model frames assume data window = display window. Open decision (PRD 16).
- **Warnings:** `pycocotools` DeprecationWarning under numpy 2; timm `timm.models.layers` FutureWarning. Harmless.

## Working conventions

- Before each commit: `uv run ruff check .`, `uv run ruff format --check .`, `uv run pyright`, `uv run pyright --pythonplatform Windows`, `uv run pytest`, each with its exit code checked. Before merging a milestone: `uv run pytest -m gpu`.
- Text appended through a Bash heredoc can get the wrong line endings; run `uv run ruff format` on the file afterwards.
- Do not use `# fmt: skip` inside expressions (ruff RUF028).
- Explain decision docs in plain language (problem, each change, artist-facing impact, what approval unlocks) before asking the user to sign off.
- Ask before adding any dependency, even one an upstream package forgot to declare.
- Commit or push only when the user asks.
- No em dashes anywhere. Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
