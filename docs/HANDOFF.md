# Handoff: SAM 3 Roto build

Last updated: 2026-10-14, session 11 (in progress). **`main`** holds everything through B4, A13 and A14 plus `m5-temporal-smoothing` (key density defaults, decisions 0009 and 0010; merged and pushed in session 11 after CPU 528 passed + 2 xfail, GPU 16 passed and the 4 real-shot gates on `c1feb58`). Projects save as schema 2, schema 1 migrates on open. **Next: A10 on `m6-host-importers`.**

**Commit and push at every green checkpoint** (owner, session 11): this box is powered off by its host without warning (session 10's successor was cut at 08:40 by User32 1074 while waiting on the owner's answers; nothing was lost). Keep this file current before each commit.

**Owner's decisions, session 11 (2026-10-14), being built now:**
1. Spline defaults: `temporal_radius` 2 and `handle_carry_px` 0.25 on by default (0008 approvals 6 and 7). The pressure cooker's real-shot gate covers 1001-1211 until the engine restart fix lands (the SAM mask leaks into the shelf from the 1212 restart); the fix brings back the full range.
2. `key_tol` default 1.0 px (PRD 9 changed from 0.5). Existing projects keep the value stored per object.
3. Engine fix for click-object restarts (other objects' masks as negative clicks at restarts; CLI propagation in the prompting process) **approved, build after A10**: decision 0010.
4. Decision 0009's nine questions deferred to B3a (ask again before B3a starts).

**A10 progress (branch `m6-host-importers`, pushed):** part 1 done: `.rbj` writer `sam3roto.export.rbj`, `schemas/rbj_v1.schema.json` (force-included into the wheel as `sam3roto/schemas/`, checked), validation, golden `tests/fixtures/rbj_v1/sh010.rbj`, `export_shot` writes `{shot}.rbj` (manifest version 2, `files.rbj`), CLI `--no-rbj`, `jsonschema` added. Part 2 next: Nuke importer `hosts/nuke/sam3roto_nuke` and Silhouette action `hosts/silhouette/sam3roto_sfx` (stdlib only, conversion math CPU-tested; `nuke` and `silhouette` round-trip tests skip here: neither host is installed). Host research done in session 11 and summarised in decision 0011 (proposed): `.rbj` coordinates now measure from the plate corner (+0.5, built); Nuke keys must be set linear per key (`interpolationType = rp.InterpolationType.eLinearInterpolationType + 1`, measured on 17.1); Nuke has no clean subtract, so holes need the owner's choice (0011 item 3, recommended: one Roto node per object plus a Clamp); RotoBridge (`github.com/shango/rotobridge`, no LICENSE) has a different `.rbj`, adapter question for the owner (0011 item 4). Raw research sources (not in git): scratchpad `ref_*` folders of session 11. Silhouette facts: world origin at the centre, y down, units of plate height, x times pixel aspect; `Shape(Shape.Bezier)`, `shape.createPath(frame)`, `ShapePath.points` as (in, point, out) tuples, `blendMode = fx.Blend_Subtract`, opacity keys for lifetime, `session_time = plate_frame - session.startFrame`; `fx.Action` subclass plus `fx.addAction`.

**Session 11 plan:** (a) done: defaults, PRD 9, gate change, docs; merged to `main`. (b) A10 (`.rbj` writer, schema, importers) on a new branch from `main`. (c) Then decision 0010 on the GPU box. Branch state: see "Where things are".

Read in this order: this file, `docs/BUILD_PLAN.md` (status table and handoff log), `docs/decisions/0007-sam31-object-groups-and-box-prompts.md`, `docs/sam3_api_notes.md` ("How the adapter drives SAM 3.1"), `docs/decisions/0002-spline-flow-prediction.md` (B4 revisits it), then PRD 9 and 14.

## Where things are

| Item | Value |
| --- | --- |
| Repo | remote `github.com/shango/sam3roto` (private). Windows checkout: `C:\Users\Shadow\Documents\dev\sam3roto` |
| Branches | `main`: M0, M1, M4 CPU subset, M5 (B4), A13, A14 (all merged 2026-10-14, pushed). **`m5-temporal-smoothing`** (pushed, cut from `main` after the merges): `splines/temporal.py`, `SplineJobSettings.temporal_radius`, `TrackSettings.handle_carry_px` (both off), `tests/unit/test_spline_temporal.py`, decision 0009, results in 0008. The old worktree `..\sam3roto-m9` (branch `m9-perf-schema`, merged) can be removed with `git worktree remove ..\sam3roto-m9` once the owner agrees |
| Machine | Windows 11 **Shadow cloud PC** (VM), NVIDIA RTX A4500 20 GB (Ampere, sm_86, WDDM with display), driver 597.16, 8 vCPU EPYC 7543P |
| Weights | `%LOCALAPPDATA%\SAM3Roto\models\sam3.1_multiplex.pt` (+ `LICENSE`), SHA-256 `0567debe...41cb6` (full value in `sam3_adapter.WEIGHTS_SHA256`). Never in git |
| Test plate | `plates\ELOT0191_pl01_raw_4K_v01\` (240 frames, 1001-1240, UHD half DWAA, linear sRGB), project `plates\ELOT0191.s3r` (gain 0.9044, model frames 2048x1152 cached, scale 0.5333). `plates/` is git-ignored |
| B3 outputs | `plates\probe_b3\` (probe `results_run1..3.json`, logs, overlays, GPU test logs). `plates\ELOT0191_b3.s3r`: CLI run, person clicked at 1121 and propagated both ways (real SAM masks with logits for B4). `plates\ELOT0191_b3mix.s3r`: CLI run with text "headrest" (obj_0002 to 0004) plus the clicked person (obj_0001), 2 passes per window, 4 min 13 s; all 4 objects on all 240 frames, the person identical to the click-only run. Check either with `uv run python tools/check_masks.py plates/ELOT0191_b3mix.s3r obj_0001,obj_0002,obj_0003,obj_0004 --around 1211,1031` |
| Tests | CPU: **528 passed + 2 strict xfails** on `m5-temporal-smoothing` (session 10, about 2 min 35 s) (merged `main` had 522 passed + 2 strict xfails). `-m slow tests/unit/test_spline_real_shots.py`: 4 passed on `main` (about 3 min, needs `plates/`). `-m gpu`: **16 passed** on merged `main` (session 10, 4 min 42 s, log `plates\probe_b3\gpu_tests_session10.log`): `tests/gpu/test_sam3_import.py` (7) and `tests/gpu/test_sam31_adapter.py` (9, needs `plates/`). `-m slow`: NFR-05 plus the real-shot gates |
| Fixtures | `tests/fixtures/project_v1/` (schema 1 input) and `project_v2/` (golden migration result), A14 |
| Not installed here | Nuke, Silhouette, Inno Setup (A10 host tests, B6, B7: ask the user) |

## What B4 found so far (decision 0008, accepted)

- **Tool:** `uv run python tools/spline_real.py PROJECT.s3r OBJ --out DIR [--reference klt|silhouette] [--anchor-radius PX] [--set field=value] [--source logits|mask] [--rekey F,F]`. Works on a crop around the object at plate resolution (resampling checked: IoU 1.0 against a full-frame upsample), caches flow in `plates/b4/_flow/`, writes `report.json` and overlays (white spline, blue SAM edge, points green under 1 px slide, yellow under 3, red above). Results of every run so far: `plates/b4/` (`abl_<obj>_<variant>`, `person_*`).
- **No ground truth on real shots:** slide is measured against KLT corners (independent of DIS) or silhouette registration (rigid, unoccluded only). Trust a reference only where its `ref_normal_p95` is small. Headrest 3 (`obj_0003` in `ELOT0191_b3mix.s3r`) is the clean rigid case; headrest 4 is occluded by the person and headrest 2 is cut by the frame, so their slide numbers are not meaningful.
- **Fixed (in code, tests):** corner budget in the fit (person key fit IoU 0.878 to 0.986 at 32 points); the frame edge as an edge of the distance field (headrest 2 needs-key 184 to 20); `solve_object(frame_area=)` for crops.
- **Defaults since 0008 was accepted:** `local_normal_only` and `silhouette_prior`. Headrest 3 slide against KLT: p95 34.6 to 3.3 px, p50 5.0 to 1.1, no growth with distance from the key, needs-key 26 to 0. Synthetic ground truth: clean translate, rotate, scale slide about 5x lower; every spline test passes with both on; 2K bench 13.3 to 17.9 frames/s (NFR-05). Registration runs downscaled to 512 px (`ECC_MAX_PX`).
- **Not fixed:** chatter from SAM's edges (0.9 px median per frame on a rigid headrest) makes every frame a key; fix belongs in stage 1 (temporal logits smoothing), proposed as follow-up.
- **Logits stay** the mask source: same outline as the stored mask, half the points for the same fit.
- **Person (one 32-point shape, gesturing):** fixes lift fit IoU mean 0.682 to 0.934; re-keys every 20 frames reach 0.957 but the worst frame drops to 0.757 and points jump at re-keys. Cause (`plates/b4/person_rekey20_diag`, script `plates/b4/rekey_diag.py`): every re-key fell back to a full refit (points moved a median 83 to 701 px along the outline) and the 5-frame blend into it cuts across the body; outside the blends IoU is 0.972 / 0.911. Proposed: no tracker change, one object per body part; no blend into a fallback refit, bounded slide in the identity-preserving refit (0008 item 5).
- **UHD speed:** person-sized shapes solve at 1.7 frames/s (NFR-05 asks 10); band-limited fields proposed as follow-up (0008 item 8).
- **Second real shot ELOT0138** (owner, 2026-10-13; `plates/ELOT0138_pl01_raw_4K_v01/`, frames 1082, 1085, 1086 missing, held): project `plates/ELOT0138.s3r`, 7 objects clicked on 1121 (man, woman, fridge, microwave, butcher block, pressure cooker, island), one SAM 3.1 run in 277 s. Splines (0008 item 9, `plates/b4/e138_<obj>/`): rigid objects 0 needs-key, fit IoU 0.97 or more, slide at the reference's noise; people 14 and 18 needs-key; key density about 100 even on static objects (approval 2's benchmark). Scripts: `plates/b4/prompt_elot0138.sh`, `refine_elot0138.sh`, `split_island_elot0138.sh`, `splines_elot0138.sh`; overlays `plates/b4/mask_overlay.py PROJECT FRAME OUT.jpg`, contact sheets `plates/b4/contact.py`.
- **Engine finding (ELOT0138, not yet fixed):** a click object restarting from its stored mask (new process, or a window restart; decision 0007) can be reinterpreted by SAM 3.1 when it is ambiguous (block on island: IoU 0.51 to 0.63 at 1121, 1122 and the 1212 restart). Proposed: other objects' masks as negative clicks at restarts; keep the CLI's propagation in the prompting process. Needs approval (0007 territory).

- **Shot facts (owner, 2026-10-14):** ELOT0138 (kitchen) is locked off on a tripod; its objects are static, so it is the key density benchmark. ELOT0191 (woman in a car) was likely handheld: headrest 3's frame-to-frame motion (0.9 px) is real camera shake, so keys on most frames are right there.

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

1. Done in session 7: `m0-sam31-spike` merged to `main`. Done in session 10 (owner, 2026-10-14): `m5-real-masks` and `m9-perf-schema` merged to `main`; the worktree `..\sam3roto-m9` is no longer needed.
2. **B4 (merged to `main` in session 10):** ELOT0191 measured, decision 0008 accepted, its tracker changes are the defaults. Approval 5 built in session 9 (ordered projection, relative fallback, no blend into a re-laid re-key; the bounded slide did not help and was left out, see 0008 item 5 "As built"; offline refit tools `plates/b4/rekey_*.py`). ELOT0138 (second real shot) measured in session 9 (0008 item 9). `tests/thresholds.toml` frozen in session 9 (synthetic gates tightened, `[real]` section, `tests/unit/test_spline_real_shots.py` under `-m slow`, about 7 minutes). Headrest 3 gate failure solved in session 10: the test used the tool's default 120 px anchor radius while the limit came from a whole-object run (`--anchor-radius 0`); the spline was identical. All four rigid objects now gate with whole-object anchors and pass (`plates/b4/gates_tests_session10.log`). M5's spline exit ("acceptable on 2 real shots") **accepted by the owner on 2026-10-14 for rigid objects**; still open before v1.0: the two follow-ups below and the stability report UI (with M2). Then the approved follow-ups: temporal logits smoothing in stage 1 (approval 2, benchmark: ELOT0138's static objects), band-limited fields with an NFR-05 test at UHD (approval 4). **Session 10 (key density, approval 2):** built and measured on `m5-temporal-smoothing`, both settings off by default; full table in 0008 "Item 6, measured in session 10". Run them with `--set temporal_radius=2 --set handle_carry_px=0.25 [--set key_tol=1.0]` on `tools/spline_real.py`; results in `plates/b4/tsm_*`. Remaining follow-up: band-limited fields with an NFR-05 test at UHD (approval 4).
3. **A14 and A13 done in session 9 on `m9-perf-schema`** (built in a second worktree, `C:\Users\Shadow\Documents\dev\sam3roto-m9`, with its own `.venv` including the engine extra). Merged to `main` in session 10 after `-m gpu` on the merged code. Implementation notes against PERFORMANCE: validation is driven by the `Control` metadata in `perf.schema` rather than pydantic models (same single source, no second declaration); a GPU without a profile uses the closest profile by VRAM unscaled, marked unmeasured (memory use depends on model and load, not card size); torch.compile stays off in every preset until measured; PRF-R01 (`long_edge`) is still set only at project creation (`color.long_edge`), so `--set long_edge` and `engine.configure` refuse it (unify with the Performance tab in M2). Left for B5a: real `release_gpu`, driver version in capabilities, the GPU arbiter, the estimator preflight (`E_VRAM_BUDGET`) and estimator-picked chunk length in the engine, the 5090 profile, `logs/perf.jsonl` (FR-PRF-10).
4. **A10:** `.rbj` writer, schema, Nuke and Silhouette importers.
5. Then B6, A11 with B5a, A12/B7, B8.
6. **3D mode (owner's notes, 2026-10-13):** test photos are in **`plates/SECA_Bodyscan/`** (git-ignored): 14 portrait JPEGs, about 4536x8064, `IMG_6591.jpg` to `IMG_6612.jpg` with gaps in the numbering (a photo set around the subject, not a frame sequence), plus a camera-data RTF from the photographer. C1 must accept an ordered image set without treating number gaps as missing frames, and honour EXIF orientation. Single-image mode stays: PRD_3D now has FR-3D-IN-05 (one still image) and FR-3D-RC-08 (Single view / Multi-view switch on the Reconstruct tab).
7. **Needs a 32 GB card (RTX 5090):** B3a (LTX spike, decision 0004), C0 (3D spike, decision 0005), the 5090 performance profile (redo the B2/B3 numbers there: PRF-R16 default, chunk length, objects per pass), and a one-pass 500-frame check with several objects.
8. **Soft-edge mattes: research done in session 10**, filed as `docs/decisions/0009-soft-edge-matte-candidates.md` (proposed). Recommendation: B3a spikes three candidates side by side: a plate-guided refine (guided filter on SAM coverage with the plate as guide, optional closed-form solve in a logits trimap band, optional flow motion blur; no new model, OpenCV and SciPy only, runs on this box) as the baseline LTX must beat; LTX Alpha Gen (0004); and, only with the owner's written approval, SAM2Matting (CC BY-NC-SA) or ViTMatte-S for evaluation. Main LTX risk: gating cannot add an object LTX treats as background, so B3a measures LTX recall per object with and without tight crops. Nine open questions in its section 9.

## Environment quirks on this box

- **Shadow cloud PC:** the host can power the VM off without warning. It looks like a crash but is a clean shutdown: check the System event log (User32 1074, Kernel-Power 109, no BugCheck) before suspecting the driver or code. An Event 41 at the next boot right after a User32 1074 means the host cut power partway through its own shutdown (session 6 end, 11:25), still not our code. Run long GPU jobs in the background with a log file and incremental results, and **commit and push at each green checkpoint** (standing permission from the owner since session 11; sessions 6 and 8 lost nothing, but only by luck: both ended uncommitted). Session 11 started after a fifth power-off (2026-10-14 08:40, during an unanswered question; nothing lost).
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
- `0008-splines-on-real-sam-masks.md`: **accepted 2026-10-13** (B4): two tracker defaults, person workflow, three follow-ups; session 10 added the key density measurements and three questions for the owner (item 6).
- `0009-soft-edge-matte-candidates.md`: **proposed 2026-10-14** (research note): B3a candidates, license findings, nine questions for the owner.
- Next free decision number: **0010**. Artist GPU: RTX 5090, 32 GB (PRD 3).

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
- Commit and push at every green checkpoint, with this file updated first (owner, 2026-10-14, because the box powers off). Merging to `main` still needs the milestone checks and the owner's go-ahead.
- No em dashes anywhere. Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
