# Handoff: SAM 3 Roto build

Last updated: 2026-10-13, session 7. **B3 is done and merged to `main`** (the real `Sam31Adapter`, decision 0007 accepted; M0 exit). Session 6 ended in a host power-off before its commit; session 7 found the work intact, reran every check (GPU 16 passed in one clean run) and committed it. **B4** (splines on real SAM masks, the project owner's top priority) runs on branch `m5-real-masks`, on this Windows GPU box, on ELOT0191 only for now (owner, 2026-10-13). Branch state: see "Where things are".

Read in this order: this file, `docs/BUILD_PLAN.md` (status table and handoff log), `docs/decisions/0007-sam31-object-groups-and-box-prompts.md`, `docs/sam3_api_notes.md` ("How the adapter drives SAM 3.1"), `docs/decisions/0002-spline-flow-prediction.md` (B4 revisits it), then PRD 9 and 14.

## Where things are

| Item | Value |
| --- | --- |
| Repo | remote `github.com/shango/sam3roto` (private). Windows checkout: `C:\Users\Shadow\Documents\dev\sam3roto` |
| Branches | `main`: M0 (B1 to B3 merged from `m0-sam31-spike`, 2026-10-13), M1, M5, M4 CPU subsets. **`m5-real-masks`**: B4, cut from `main` after the merge. `m9-perf-schema`: cut from `m0-sam31-spike` at `36c87c5` for A14/A13, no commits yet; rebase it on `main` before starting |
| Machine | Windows 11 **Shadow cloud PC** (VM), NVIDIA RTX A4500 20 GB (Ampere, sm_86, WDDM with display), driver 597.16, 8 vCPU EPYC 7543P |
| Weights | `%LOCALAPPDATA%\SAM3Roto\models\sam3.1_multiplex.pt` (+ `LICENSE`), SHA-256 `0567debe...41cb6` (full value in `sam3_adapter.WEIGHTS_SHA256`). Never in git |
| Test plate | `plates\ELOT0191_pl01_raw_4K_v01\` (240 frames, 1001-1240, UHD half DWAA, linear sRGB), project `plates\ELOT0191.s3r` (gain 0.9044, model frames 2048x1152 cached, scale 0.5333). `plates/` is git-ignored |
| B3 outputs | `plates\probe_b3\` (probe `results_run1..3.json`, logs, overlays, GPU test logs). `plates\ELOT0191_b3.s3r`: CLI run, person clicked at 1121 and propagated both ways (real SAM masks with logits for B4). `plates\ELOT0191_b3mix.s3r`: CLI run with text "headrest" (obj_0002 to 0004) plus the clicked person (obj_0001), 2 passes per window, 4 min 13 s; all 4 objects on all 240 frames, the person identical to the click-only run. Check either with `uv run python tools/check_masks.py plates/ELOT0191_b3mix.s3r obj_0001,obj_0002,obj_0003,obj_0004 --around 1211,1031` |
| Tests | CPU: **215 passed + 2 strict xfails** (217 collected), about 2 min 40 s. `-m gpu`: **16 passed** in one run on the committed code (session 7, 5 min 14 s, log `plates\probe_b3\gpu_tests_session7.log`): `tests/gpu/test_sam3_import.py` (7) and `tests/gpu/test_sam31_adapter.py` (9, needs `plates/`). `-m slow`: 1 (NFR-05) |
| Fixtures | `tests/fixtures/project_v1/` (schema 1 input) and `project_v2/` (golden migration result), committed on `m9-perf-schema` (A14) |
| Not installed here | Nuke, Silhouette, Inno Setup (A10 host tests, B6, B7: ask the user) |

## What B3 established

- **SAM 3.1 has two tracking paths that cannot mix in one pass** (details and numbers in `docs/sam3_api_notes.md`): text objects use the detector pass (multiplexed: 3 headrests at 4.4 fps), clicked objects the tracker-only pass (one state per object: 3 objects at 2.1 fps). A text prompt then a click loses the text objects; forcing a detector pass crashes upstream; removing objects from a detector session desyncs it.
- **Decision 0007 (accepted):** object groups with one pass each; box prompts as tracker corner points (labels 2 and 3); text windows restart by re-running the text and matching (IoU 0.995+); click windows restart from interior clicks plus up to 4 correction clicks (fixed a headrest that came back with its seat, 0.42 to 0.991); logits stored at 288x288.
- **`Sam31Adapter`** (`src/sam3roto/engine/sam3_adapter.py`): background load (CUDA check, weights SHA-256, VRAM cap from PRF-G04, detector settings PRF-R10 to R13 and R16, logits hooks, warm-up click); bf16 autocast and inference mode entered around every call (upstream's constructor-time autocast is thread-local and the engine runs inference on a worker thread); upstream session rebuilt from the adapter's own prompt record when switching group; `action_history` set before each tracker pass. `info()` never blocks.
- **Engine** (`server.py`): one adapter pass per group per window, each object written once per frame; the concept text of each carried object comes from the prompt log (`PromptLog.concept`); PRF-R09 thresholds the logits; logits stored with every mask (PRF-R08); progress counts overlap frames once.
- **Logits:** the multiplex tracker's `add_new_points` returns `None` for low-res masks, so the click hook reads `output_dict_per_obj`. Stored blobs average 99 KB per object and frame. `store.logits.to_mask` reproduces upstream masks exactly (IoU 1.0 on all 240 CLI frames).
- **Export** coverage defaults to logits (PRD 10.1 a), shifted by PRF-R09, falling back to the cleaned mask for frames without logits.
- **CLI end to end on the real engine (M1 exit for Phase B):** `sam3roto-cli segment plates/ELOT0191_b3.s3r --click 1121 1856 525 --click 1121 1800 1425 --click 1121 1238 1575 --propagate both --start 1121 --chunk-len 100`: 240 frames, 2 windows each way, 2 min 38 s including model load and frame build; window boundaries invisible (frame-to-frame IoU 0.98 to 0.99 there, shot median 0.991).
- **Rerun the probes:** `uv run python tools/sam3_probe_b3.py plates/ELOT0191.s3r --out plates/probe_b3 --skip-sha [--steps boxpts,textclick,restart,seedbox,stale,detbatch]`.

## Next steps

1. Done in session 7: `m0-sam31-spike` merged to `main`. Done in session 9: `m9-perf-schema` rebased on `main`, A14 committed there.
2. **B4 (top priority, `m5-real-masks`):** run `splines.pipeline.solve_object` on the real masks in `plates/ELOT0191_b3.s3r` (person) and `ELOT0191_b3mix.s3r` (headrests, small rigid objects). ELOT0191 only for now (owner, 2026-10-13); the second real shot for the M5 exit comes later; measure the decision 0002 metrics (tangential slide, fit IoU, key density, topology churn); revisit every item of 0002; only then freeze `tests/thresholds.toml` (only ever tightened). The stored logits allow sub-pixel contours (`store.logits.upsample`), worth comparing with the mask path in stage 1.
3. **A14 and A13 done in session 9 on `m9-perf-schema`** (built in a second worktree, `C:\Users\Shadow\Documents\dev\sam3roto-m9`, with its own `.venv` including the engine extra). CPU suite 512 passed; `-m gpu` not yet run on this branch (it needs `plates/`, so run it from the main checkout before merging). **Careful across branches:** code on `m9-perf-schema` saves projects as schema 2, which `main` and `m5-real-masks` refuse ("newer than this app") until it merges; do not save the `plates/*.s3r` B4 projects from this branch. Implementation notes against PERFORMANCE: validation is driven by the `Control` metadata in `perf.schema` rather than pydantic models (same single source, no second declaration); a GPU without a profile uses the closest profile by VRAM unscaled, marked unmeasured (memory use depends on model and load, not card size); torch.compile stays off in every preset until measured; PRF-R01 (`long_edge`) is still set only at project creation (`color.long_edge`), so `--set long_edge` and `engine.configure` refuse it (unify with the Performance tab in M2). Left for B5a: real `release_gpu`, driver version in capabilities, the GPU arbiter, the estimator preflight (`E_VRAM_BUDGET`) and estimator-picked chunk length in the engine, the 5090 profile, `logs/perf.jsonl` (FR-PRF-10).
4. **A10:** `.rbj` writer, schema, Nuke and Silhouette importers.
5. Then B6, A11 with B5a, A12/B7, B8.
6. **3D mode (owner's notes, 2026-10-13):** test photos are in **`plates/SECA_Bodyscan/`** (git-ignored): 14 portrait JPEGs, about 4536x8064, `IMG_6591.jpg` to `IMG_6612.jpg` with gaps in the numbering (a photo set around the subject, not a frame sequence), plus a camera-data RTF from the photographer. C1 must accept an ordered image set without treating number gaps as missing frames, and honour EXIF orientation. Single-image mode stays: PRD_3D now has FR-3D-IN-05 (one still image) and FR-3D-RC-08 (Single view / Multi-view switch on the Reconstruct tab).
7. **Needs a 32 GB card (RTX 5090):** B3a (LTX spike, decision 0004), C0 (3D spike, decision 0005), the 5090 performance profile (redo the B2/B3 numbers there: PRF-R16 default, chunk length, objects per pass), and a one-pass 500-frame check with several objects.

## Environment quirks on this box

- **Shadow cloud PC:** the host can power the VM off without warning. It looks like a crash but is a clean shutdown: check the System event log (User32 1074, Kernel-Power 109, no BugCheck) before suspecting the driver or code. An Event 41 at the next boot right after a User32 1074 means the host cut power partway through its own shutdown (session 6 end, 11:25), still not our code. Run long GPU jobs in the background with a log file and incremental results, and **ask the owner to commit at each green checkpoint** (session 6 lost nothing, but only by luck).
- **uv** (0.13.0, winget). If not on PATH: `%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe`; in Git Bash `export PATH="$(cygpath "$LOCALAPPDATA")/Microsoft/WinGet/Packages/astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe:$PATH"`.
- **Python 3.12.15** is uv-managed, no system Python. The `cpython-3.12` minor-version link is broken; to recreate `.venv` pass `--python "%APPDATA%\uv\python\cpython-3.12.15-windows-x86_64-none\python.exe"`. With `.venv` in place, `uv sync --extra engine` works. `uv add --no-sync` while a GPU job runs, then sync after it.
- **Always use `uv run`** for ruff, pyright and pytest (`.venv\Scripts\pyright` directly reports bogus missing imports).
- **sam3 source with examples** is the uv git checkout: `%LOCALAPPDATA%\uv\cache\git-v1\checkouts\804cfa1801d6fcf0\0570b3a\`. The installed copy is `.venv\Lib\site-packages\sam3\`. The Grep tool skips `.venv` (git-ignored); use `grep -rn` in Bash.
- Some sam3 imports need a GPU (`torch.cuda.get_device_properties(0)` at import).
- `torch.cuda.set_per_process_memory_fraction` limits memory the caching allocator *reserves*: call `torch.cuda.empty_cache()` before tightening it in a test.
- Bash heredocs containing Python with nested quotes can fail to parse; write the script to the scratchpad and run it instead.
- **Git identity** is repo-local (`shango <shannon.gold@gmail.com>`). LF to CRLF warnings are harmless.
- **BLAS:** numpy on Windows uses scipy-openblas; the single-thread pin in `sam3roto/__init__.py` applies.

## Done (all sessions)

- **A1 scaffold**, **A2 color transform**, **A3 synthetic generator**, **A4/A5 core + store**, **A6 EXR I/O + sequences**, **A7 engine** (JSON-RPC, `SamAdapter`, `FakeSamAdapter`, anchors, in/out, cancel, chunking, OOM retry, CLI), **A8 export** (remaining for M4: Nuke gizmo pick check B6, export dialog A11, name freezing A11), **A9 splines** (bench: `uv run python tools/spline_bench.py --size 2048x1080`).
- **B1:** engine extra, `sam3_compat`, weights in `%LOCALAPPDATA%`.
- **B2:** spike, five upstream fixes, measurements, decision 0006.
- **B3:** probes, decision 0007, `Sam31Adapter`, engine groups and logits, export logits coverage, GPU tests, CLI end to end.

## Decisions

- `0001-engine-shutdown.md`: `engine.shutdown` RPC. Adopted.
- `0002-spline-flow-prediction.md`: signed off; **revisit on real masks in B4.**
- `0003-export-semantics.md`: holdouts, layer order, coverage (now logits by default, B3), manifest stores pixel-float bits (Nuke), name freezing deferred to A11.
- `0004-ltx-alpha-gen-matte.md`: **proposed**; code gated on the B3a spike (32 GB card). LTX-2.x Community License approved 2026-10-12. New section "No artist prep" (owner, 2026-10-13): the app meets every LTX input rule itself (`8n+1` windows with padding trimmed after, crops padded to multiples of 32, color, frame rate, memory); the artist never preps footage and the matte matches the plate's frame range and windows exactly.
- `0005-two-mode-app-3d-objects.md`: **accepted 2026-10-13**; 3D dependency rows pending until C0.
- `0006-sam31-chunking-and-memory.md`: **accepted 2026-10-13**; item 3 replaced by 0007.
- `0007-sam31-object-groups-and-box-prompts.md`: **accepted 2026-10-13**: object groups, box as tracker corners, window restarts, logits at 288x288.
- `dependencies.md`: `jsonschema` (add at A10), `zstandard` (added B3), `einops`, `psutil` approved; torchvision cu128 recorded (B2).
- Next free decision number: **0008**. Artist GPU: RTX 5090, 32 GB (PRD 3).

## Known gaps and open issues

- **New instances mid-shot (FR-SEG-08, M3):** text passes keep detecting them but the engine ignores ids it does not know. M3 decides how they become objects.
- **Refining a frame the loaded session has not tracked** (for example after a group switch rebuilt the click group) uses only the clicks sent for that frame: a lone negative click there gives a poor mask. The UI (M2) should send the frame's positives too, or the engine could pass the stored mask as context.
- **A clicked or boxed text object** moves to the click group for good (seeded from its mask on the text frame); later passes track it the slower clicked way.
- **Text passes hold output** for `hotstart_delay` frames plus a postprocess batch (about 10 s before the first frame at 15). Cancel is checked per delivered frame, so it can take that long to stop at the very start of a text pass (FR-SEG-05 says 2 frames).
- **Two objects on the same region in one click group** (the same person clicked as two objects): the multiplexed tracker gives the region to the first.
- **Unwanted detections** in a text pass (below the concept threshold, or unmatched at a restart) are tracked upstream and not reported: wasted work, never removed (removal desyncs upstream).
- **Spline known gaps** (strict xfails in `tests/unit/test_spline_stability.py`): thin sharp tips with 2 px jitter and non-rigid motion; occluder-cut edges ("needs key"). Drift about 2.5 to 3.5 px p95 over 40 frames of synthetic rotation.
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
