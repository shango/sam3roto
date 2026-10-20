# SAM 3 Roto: Build Plan

Source of truth: `docs/PRD.md` (v1.1), plus `docs/PRD_3D.md` (3D Object mode) and `docs/PERFORMANCE.md` (performance controls, both modes). This file tracks how the PRD milestones are executed across two machines, and is the handoff record between sessions. Update the status column after every chunk of work.

## Machines

| Machine | Role |
| --- | --- |
| Linux dev box (WSL2, no GPU) | Everything that is CPU-only: core, store, io, rpc, splines, export, `.rbj`, synthetic shots, UI shell against a fake engine, CI config |
| Windows box (NVIDIA GPU) | SAM 3.1 install and spike, real `SamAdapter`, GPU tests, Nuke and Silhouette round-trips, Inno Setup installer, pilot |
| Windows box with RTX 5090 (32 GB) | LTX spike (B3a), 3D spike and worker (Phase C), performance profile for the estimator |

Rule: no code path on Linux may import `torch` or `sam3`. The engine runs on Linux with `FakeSamAdapter` (deterministic masks from synthetic ground truth), so the RPC, store, chunking, cancel, and UI wiring are all testable before the GPU box is involved.

## Phases

### Phase A - Linux, CPU-only (now)

| # | Work | PRD | Status |
| --- | --- | --- | --- |
| A1 | Repo scaffold, `pyproject.toml`, `uv` env, ruff, pyright, pytest markers, CI workflow, CLAUDE.md, import-rules test | 4, 14, 17 | done |
| A2 | `io.model_input` color transform (pure numpy) + tests (FR-COL-01) | 6 | done |
| A3 | `tools/make_synthetic.py` v1: textured shapes, motions, GT masks, GT material points, SAM-like noise | 14 | done |
| A4 | `core`: project model, IDs, prompt log, atomic JSON writes, migrations stub | 8 | done |
| A5 | `store`: `masks.sqlite` (WAL), RLE encode/decode, versioning, job undo, cleanup | 8 | done |
| A6 | EXR read/write via OIIO, sequence pattern detection, gaps (FR-PRJ-01/02/03) | 5, 6 | done (model-frame JPEG writer moves to A7) |
| A7 | `rpc` schemas (pydantic) + transport over `multiprocessing.connection`; engine process with `FakeSamAdapter`; anchors, in/out, cancel, chunking logic; CLI client | 7 | done (real adapter in B3) |
| A8 | `export`: Cryptomatte writer (MurmurHash3 port, float conversion, manifest), decoder test, alpha writer, manifest sidecar | 10.1, 10.2 | done, merged (Nuke gizmo pick check in B6; export dialog with A11) |
| A9 | `splines` M5 pipeline on synthetic shots: cleanup, contours, key fit, flow, solver, normal snap, re-key, smoothing, RDP, metrics; stability tests; provisional thresholds | 9, 14 | done, merged (CPU subset; real-shot exit and 0002 revisit in B4) |
| A10 | `.rbj` writer + JSON schema + validation; Nuke and Silhouette importer code (untested in host) | 10.3-10.5 | CPU side done, merged to `main` 2026-10-14 (`.rbj` writer, schema, golden; Nuke `.nk` writer instead of an in-Nuke importer, decision 0011; Silhouette action `hosts/silhouette/sam3roto_sfx`); host round trips written, not run (B6) |
| A11 | PySide6 UI shell against the fake engine (offscreen Qt tests) | 11 | in progress on `m2-ui-shell` (M2 plan below) |
| A12 | `tools/build_installer.ps1`, `installer/sam3roto.iss`, `weights.iss` drafts | 13 | todo |
| A13 | `sam3roto.perf`: schema with field metadata, `presets.toml`, machine `settings.toml` store + migration, job snapshot + hash, VRAM estimator (pure), CLI `--preset` / `--set`, fake-engine `engine.capabilities` / `configure` / `release_gpu`, import-rules update; all CPU tests | PERFORMANCE 4-13 | done, merged (2026-10-14); real adapter release, driver version, arbiter, UI in B5a |
| A14 | Project schema 2 + migration + fixture (`mode`, `plate.kind`, `source_colorspace`, `performance`, `reconstructions`) | PRD 8, PRD_3D 8 | done, merged (2026-10-14) |

### Phase B - Windows, GPU (after pull)

| # | Work | PRD |
| --- | --- | --- |
| B1 | `uv sync --extra engine` with torch 2.10.0+cu128, triton-windows, sam3 pinned commit (done 2026-10-12) | 3, M0 |
| B2 | M0 spike: SAM 3.1 on a real 2K EXR shot; write `docs/sam3_api_notes.md`; record fps and peak VRAM | M0 |
| B3 | Real `Sam31Adapter` behind `SamAdapter`; GPU tests (`-m gpu`) (done 2026-10-13, decision 0007) | 7, 14 |
| B3a | LTX-2.5 Alpha Gen spike (decision 0004, proposed): Alpha Gen on an ELOT0191 crop vs SAM 3.1 logits coverage; peak VRAM, time per 121-frame chunk, INT8 vs NVFP4, cached empty-prompt check, edge comparison in Nuke. **Needs an RTX 5090**, not the A4000. Build 0004 items 1 to 5 only if it wins | 2, 10.1, 0004 |
| B4 | Revisit decision 0002 (spline flow prediction, re-key) on real SAM masks, then freeze `tests/thresholds.toml` from real measurements (ELOT0191 measured 2026-10-13, decision 0008 accepted; re-key fix built; ELOT0138 measured and `tests/thresholds.toml` frozen; real-shot gate passes on all four rigid objects (2026-10-14); key density settings built and on by default with `key_tol` 1.0 (0008 approvals 6 to 8, merged 2026-10-14); UHD speed follow-up done 2026-10-20 (exact band-limited IoU, faster contour warp, threads in the solve; 0008 approval 9); cooker gate on the whole shot again and block gate added after decision 0010) | 9, 14 |
| B5 | UI end-to-end with real engine, named pipes (`AF_PIPE`), preflight | M2, M3 |
| B5a | Performance wiring (M9): real `engine.capabilities` / `configure` / `release_gpu`, GPU arbiter, Performance tab and HUD, benchmark, `perf/profiles/rtx_5090.toml` from M0 measurements | PERFORMANCE, M9 |
| B6 | Nuke (`nuke -t`) and Silhouette (MCP) round-trip tests | M6 |
| B7 | Build installer, clean install/upgrade/uninstall | M7 |
| B8 | Pilot shots, hardening, v1.0 tag | M8 |

### Phase C - 3D Object mode (PRD_3D 14)

Runs in parallel with Phase B. Never changes the Roto engine runtime or the torch 2.10.0 pin. C0 is a hard gate for C2 to C5; C1 is CPU work and can start any time after A14.

| # | Work | Spec | Machine | Status |
| --- | --- | --- | --- | --- |
| C0 | Windows spike: separate 3D runtime, cu128 torch, build pytorch3d / kaolin / spconv / gsplat for sm_120 into a wheelhouse, MV-SAM3D (`abb04b5`) + DA3-BASE (`3d835ec`) on the example scene, single view and 8 views, license-clean (no nvdiffrast, MeshFix, bpy), vendored patches 1-3, attempt patch 4 (pytorch3d UV baker), `docs/sam3d_api_notes.md`, record peak VRAM and times, 3D rows of the 5090 profile. **Report to the user before C2** | PRD_3D 3, 7, 14; decision 0005 | 5090 | todo (0005 accepted 2026-10-13) |
| C1 | `io.media` (image sequences; movie once a decoder is approved), `recon.select`, view folder writer, `make_synthetic.py --motion orbit`, `FakeReconAdapter`, `engine3d` skeleton on the shared RPC | PRD_3D 5, 6, 7 | any | todo |
| C2 | `MvSam3dAdapter`, `Da3Adapter`, RPC, progress, cancel, OOM fallback, versioned outputs, `sam3roto-cli recon` | PRD_3D 7, 8 | 5090 | todo |
| C3 | 3D mode UI: mode switcher, Views / Reconstruct / Output tabs, view markers, 3D viewer (Qt Quick 3D `RuntimeLoader`) or turntable fallback | PRD_3D 10 | any + 5090 | todo |
| C4 | Exports: GLB, OBJ, PLY, cameras JSON, Nuke `.chan`, scale and pivot, manifest | PRD_3D 9 | any | todo |
| C5 | `tools/build_runtime3d.ps1`, Inno component, `SAM3Roto-Weights-sam3d.exe`, preflight, 3D pilot | PRD_3D 12, 14 | 5090 | todo |

## Branching

Per PRD 17.2: one branch per milestone, `m<N>-<topic>`, merged to `main` when its exit criteria (or the Linux-achievable subset) pass. Phase A branches note which exit criteria remain for Phase B.

## M2 plan (A11 then B5, branch `m2-ui-shell`, started 2026-10-20)

Exit (PRD 15): an artist cuts out one object with corrections, entirely in the app. Chunks, each committed green; Qt tests run offscreen (`QT_QPA_PLATFORM=offscreen`, no new test dependency) against the real engine process with the fake adapter.

| Chunk | Work | PRD | Status |
| --- | --- | --- | --- |
| M2.1 | App entry (`sam3roto` GUI script), dark theme, main window layout (toolbar, object dock, viewer, right tabs, timeline, status bar), `EngineBridge` (engine spawned off the UI thread, calls on a worker, notifications as Qt signals, engine loss detected), open project | 4, 11, FR-APP-02 (detection) | done 2026-10-20 |
| M2.2 | `io.display` (OCIO built-in CG config pinned, Linear Rec.709 (sRGB) to sRGB - Display, Un-tone-mapped), frame loader pool and LRU proxy cache, viewer (zoom, pan, F, Home, plate px readout), model view (M) | 6, 11, FR-COL-03, FR-COL-04, NFR-02 | done 2026-10-20 |
| M2.3 | Mask reader (read-only `masks.sqlite`, off the UI thread), overlays (35% fill, 1 px outline), object list (swatch, name, eye, lock, badges, drag to reorder layers), timeline (ruler, in/out, strips: tracked, anchor, stale, empty, needs key; playhead; transport) | 11, FR-LAY-01, FR-LAY-05 | done 2026-10-20 (M2.3a masks and object list, M2.3b timeline) |
| M2.4 | Tools (add point, remove point or Alt, box), prompt previews, propagate (P, Shift+P, Ctrl+P), progress and cancel (Esc), masks streaming in, undo stack, autosave and lock file | 11, FR-SEG-01, 02, 04 to 07, FR-APP-03, FR-PRJ-04 | done 2026-10-20 (decision 0012 accepted; M2.4a engine and store, M2.4b UI) |
| M2.5 | New project dialog (pattern, range, gaps and hold, RGB source), Shot info and Color tabs, preflight panel and weights dialog, engine crash banner and restart | FR-PRJ-01 to 03, FR-COL-02, FR-APP-01, FR-APP-02 | done 2026-10-20 (M2.5a New project dialog, crash banner and restart; M2.5b preflight panel, weights dialog; M2.5c Color tab, decision 0013 accepted) |
| M2.6 (B5) | Real engine over `AF_PIPE` on ELOT0191; the owner's hands-on test (M2 exit) | 15 | in progress: real engine in the app passes (GPU test), decision 0012 item 3 measured, NFR-01 watchdog; the owner's hands-on test started 2026-10-20 (session 16, M2.7 from its first findings) |
| M2.7 | From the owner's first hands-on test: next-step guide above the viewer and Next in the preflight and weights dialogs (FR-APP-07), Track backward / forward / both buttons, mask overlays that keep up with playback (NFR-02), a missing PyTorch reported as such (`E_NO_GPU`); decision 0014 (how artists get the weights) proposed | 11, FR-APP-07, NFR-02 | done 2026-10-20 (branch `m2-guidance`, merged into `m2-ui-shell`) |

### M2 exit test (the owner, on the GPU box)

PRD 15: an artist cuts out one object with corrections, entirely in the app. About 15 minutes.

1. `git pull`, then `uv sync --extra engine`.
2. `uv run sam3roto`. The preflight runs in the background; its panel opens only if a check fails.
3. File > New project (Ctrl+N). Browse to any frame in `plates/ELOT0191_pl01_raw_4K_v01/`, set the project to a new folder such as `plates/ELOT0191_m2exit.s3r`, Create. The model frames build (progress in the status bar, about a minute); the status bar then says the model is loading (20 to 30 s).
4. Press A (Add point) and click the person a few times (head, chest, a sleeve). Alt + click removes; Ctrl+Z and Ctrl+Shift+Z undo and redo.
5. Press P to propagate forward (Shift+P backward, Ctrl+P both) inside in/out (I and O set them at the current frame; the whole shot by default, about 90 s at 2.7 frames/s on the A4500). Esc cancels and keeps the finished frames.
6. Step with Left and Right or play with Space; where the mask is wrong, click to add or Alt + click to remove, then propagate again from there.
7. Optional: M shows the frames SAM sees; the Color tab changes them (the masks are then marked stale); close and reopen the project (the masks, the frame and in/out come back).

Pass: you call the person (or another object of your choice) cut out, with corrections, without leaving the app. Splines and export are not in the app yet (M4, M5 UI); `sam3roto-cli export PROJECT.s3r` writes the Cryptomatte and alpha EXRs from the masks made in the app.

Undo (decision 0012, accepted by the owner 2026-10-20, built in M2.4): `job.undo`, `job.redo`, `job.discard` hide, show and delete a job's mask versions; SAM forgets the objects an undo touched and picks them up again from the prompt log; corrections on frames that show a mask start from it.

## Roadmap to v1.0 and v1.1

Given to the owner on 2026-10-20 (session 13), on request. Estimates are in Claude Code sessions; sessions 1 to 12 (2026-10-12 to 14, about 4 a day) built M0, M1, the CPU sides of M4, M6 and M9, and M5 up to its UHD speed follow-up. Not started then: the UI, the installer, 3D mode.

| Order | Work | Sessions | Needs from the owner or outside |
| --- | --- | --- | --- |
| 1 | M5 finish: UHD spline speed (B4 follow-up, `m5-band-fields`) | 1 to 2 | nothing |
| 2 | M2 UI (A11 against the fake engine, then B5 with the real engine over `AF_PIPE`), stability report | 6 to 9 | the owner's hands-on test (exit: an artist cuts out one object in the app) |
| 3 | M3 partition and layers, NFR-06 check | 2 to 3 | nothing (A4500 is enough) |
| 4 | M4 finish: export dialog, name freezing | 1 | overscan decision (PRD 16) |
| 5 | M9 wiring (B5a): Performance tab and HUD, arbiter, VRAM preflight | 2 to 3 | RTX 5090 for its profile (half a session) |
| 6 | M6 host round trips (B6) | 1 to 2 | Nuke and Silhouette 2026 installed and licensed on a GPU box |
| 7 | M7 installer (A12, B7) | 2 to 3 | weights share path, code-signing cert or not, install default, a clean machine and a non-developer |
| 8 | M8 pilot, fixes, v1.0 tag | 2 to 4 | three pilot shots, pilot artists, dates |

Roto v1.0: about 17 to 27 sessions. B3a (LTX soft edges, 5090) is off the v1.0 path unless the owner wants soft edges in v1.0. 3D v1.1: C1 (CPU, about 2, any time), C0 on the 5090 (2 to 4, highest risk: pytorch3d, kaolin, spconv, gsplat on Windows sm_120; the WSL2 fallback adds about a week), C2 to C5 (8 to 12): about 12 to 18 sessions after the 5090 arrives. Time frame at 3 to 4 sessions a day: Roto feature-complete early to mid November 2026, v1.0 late November after the pilot; at 1 to 2 a day, mid-December. 3D: 2 to 4 weeks from the 5090's arrival.

## Handoff log

Full session handoff: `docs/HANDOFF.md`.

Newest first. One line per chunk.

- 2026-10-20 (session 16, M2.7 on `m2-guidance`, worktree `..\sam3roto-guide`, merged into `m2-ui-shell`): the owner's first hands-on test. A click did nothing visible: the development `.venv` had been rebuilt at 15:53 without the engine extra (no PyTorch), SAM 3.1 never loaded and each click undid itself; reinstalled with `uv sync --extra engine`. The owner installed the weights through Weights setup (the Claude app's own AppData is redirected, so the copy from earlier sessions was invisible to the owner's shell). Owner asked for success messages with Next everywhere, a Track forward button, overlays that keep up with playback, and a way for deployed artists to get the weights. Built: `ui.guide` (FR-APP-07), dialog Next buttons, Track buttons, overlays built ahead of the playhead on 3 workers with indexed fills (4 objects: about 15 to 60 frames/s), `E_NO_GPU` for a missing PyTorch, fake load hooks. Decision 0014 proposed (weights: A2 recommended, weights installer run by the app installer, plus a Hugging Face link in Weights setup). The owner says the mattes look clean in the overlay. Next: the owner continues the test; 0014 answers; export in the app.
- 2026-10-20 (session 15, M2.6 on `m2-ui-shell`): decision 0012 item 3 measured in one session (`tools/correction_compare.py`, results `plates/m2/s15/compare/`): from SAM's memory alone a click on a tracked frame starts fresh (redundant positive: IoU 0.218; any negative: empty), seeded keeps the person (0.978 to 0.988); the rule stays. The app on the real engine (`tests/gpu/test_ui_real_engine.py`, 1 passed: first prompt 30 s, clicks 0.07 s, correction 1.25 s, 2.7 frames/s, no UI stall over 100 ms). NFR-01 watchdog (`ui.watchdog`); the status bar says while SAM 3.1 loads. GPU suite 21 passed (`plates/m2/s15/gpu_all.log`). CPU 683 passed + 2 xfail. Handoff written for a context clear. Next: the owner's hands-on test (M2 exit).
- 2026-10-20 (session 15, M2.5c on `m2-ui-shell`): owner accepted decision 0013 as recommended, no Hugging Face token in Weights setup, no shared weights path (PRD 6, 7, 11, 13 updated). Color tab (`ui.color_tab`: w, EV, knee, gain, Apply, Revert, Recompute exposure; `MainWindow.apply_color`: question with the mask count, gain on a worker, `session.mark_stale`, save, reopen on new model frames; not an undo step), `io.model_input.COLOR_RANGES` and `rescale_gain`, `io.new_project.shot_gain`, `MaskStore.mark_stale` returns the count; model frames cached under their folder (`FrameLoader.cached`; the model view could show old frames). Checked on ELOT0191 b3mix with `tools/ui_snapshot.py --tab Color --model`. CPU 682 passed + 2 xfail. M2.5 done. Next: M2.6 (B5).
- 2026-10-20 (session 15, M2.5b on `m2-ui-shell`): decision 0013 proposed (Color tab changes mark masks stale: `session.mark_stale`, ordered writes; or a transform hash in `masks.sqlite`), waiting for the owner. Preflight panel (FR-APP-01: GPU and driver from `nvidia-smi`, minimum 570.65; CUDA from the engine's `--preflight` mode; weights SHA-256; opens at launch only on a failure; Help > Preflight check) and Weights setup dialog (install from a file on the share with hash check, progress, cancel; opened on `E_WEIGHTS`, then the engine restarts). Weights hash cached by size and mtime, shared by app and engine (`core.weights`). Checked on the A4500: all four pass. CPU 671 passed + 2 xfail, GPU preflight test 1 passed. Next: M2.5c after the owner answers 0013, then M2.6.
- 2026-10-20 (session 15, M2.5a on `m2-ui-shell`): the host powered off mid-chunk; work on disk intact. New project dialog (`ui.new_project`: pick a frame or type a pattern, range, size, gaps, RGB sources, long edge, default folder, Create off the UI thread; `io.new_project.create_project` moved out of the CLI; `io.sequence.pattern_from_file`, `shot_name`), engine crash banner and automatic restart (FR-APP-02: saved masks kept, a cut-off propagation kept as one undo step, undo and redo across the restart, a second loss within 30 s waits for the artist; `EngineBridge.restart` off the UI thread). Fixed a crash test race and a late strip refresh after close. CPU 653 passed + 2 xfail. Next: M2.5b.
- 2026-10-20 (session 14, M2.4 on `m2-ui-shell`): decision 0012 accepted by the owner (hide then delete with instant redo, corrections always from the mask on screen, 100 undo steps) and built. Engine and store: `job.undo`, `job.redo`, `job.discard`, reads skip undone jobs, `MaskStore.base`, prompt replay from the log for objects SAM does not hold, corrections seeded from the stored mask with contradicted seed clicks dropped (`keep_seed_clicks`). GPU (ELOT0191): after a reopen a lone negative click gives an empty mask; from the stored mask the leak goes and the person stays (IoU 0.982); affected GPU tests 4 passed (logs in `plates/m2/s14/`). UI: tools Q, A, R (or Alt), B with prompt markers, a new object when none is selected, propagate P, Shift+P, Ctrl+P with progress and Esc, `QUndoStack` (`ui.undo`), project lock file (`core.lock`), view state autosave. CPU 646 passed + 2 xfail. Next: M2.5.

- 2026-10-20 (end of session 13, M2.3b on `m2-ui-shell`): timeline (`ui.timeline`: ruler, in/out handles, one strip per visible object from `MaskStore.frame_states` (tracked, empty, stale) with anchors from the prompt log, playhead, scrub, click a strip to select its object), transport row (to in, step, play, to out, frame field), Space plays between in and out at the plate's fps, I/O set in/out, current frame and in/out restored on reopen (`ui.view_state`, `%LOCALAPPDATA%\SAM3Roto\view_state.json`). Checked on ELOT0191 b3mix. CPU 626 passed + 2 xfail. Handoff written for a context clear; next: decision 0012 (undo RPC), then M2.4.

- 2026-10-20 (session 13, M2.3a on `m2-ui-shell`): `MaskStore.reader` (read-only connection, the UI never writes masks; works after the engine closed the WAL file), `frame_states` and `frame_masks` (store tests first); overlays (`ui.overlays`: fill at 35%, front object on top, cosmetic 1 px outlines in plate px, built on a worker with per-frame invalidation on `mask_ready`); object list (`ui.objects`: swatch, name with unique rename, Show, Lock, drag to reorder, saved to `project.json` at once); Mask fill and Mask outline toggles; check boxes styled for the dark theme. Checked on ELOT0191 b3mix (person and three headrests). CPU 621 passed + 2 xfail.

- 2026-10-20 (session 13, M2.2 on `m2-ui-shell`): `io.display` (OCIO built-in `cg-config-v2.2.0_aces-v1.3_ocio-v2.4`, Linear Rec.709 (sRGB) to sRGB - Display, Un-tone-mapped: the piecewise sRGB encoding within 1/255), `io.frame_cache` (LRU by bytes), `ui.frames.FrameLoader` (PRF-G12 threads, PRF-G13 budget, PRF-G14 proxy size; the frame on screen overtakes prefetches), `ui.viewer.Viewer` (plate px scene, zoom, middle-button pan, F, Home), model view (M), Left/Right stepping, plate px readout; checked visually on ELOT0191 with `tools/ui_snapshot.py`. CPU 615 passed + 2 xfail.

- 2026-10-20 (session 13): owner chose option (a) for UHD speed (decision 0008 approval 9); `m5-band-fields` merged to `main` after CPU 600 passed + 2 xfail, real-shot gates 5 passed, speed tests 2 passed, GPU 18 passed. M2 started on `m2-ui-shell` (plan above). M2.1 done: `sam3roto` GUI entry, dark theme, main window with PRD 11's regions, `EngineBridge` (spawn and requests off the UI thread, immediate methods on their own worker, notifications and results on the UI thread, engine loss detected), open project with Shot info; offscreen Qt tests against the fake engine. CPU 606 passed + 2 xfail.

- 2026-10-20 (session 13, B4 UHD speed on `m5-band-fields`): roadmap and time frame given to the owner (section above). Step 2 done: `coverage_iou` renders at 4x only in tiles along the outline (1x fill elsewhere), pixel for pixel the whole-plate raster (oracle test with border and corner cuts, mutation-checked); 59 to 15 ms per call, whole job 1.59 to 1.77 frames/s, metrics identical. CPU 596 passed + 2 xfail. Step 3: `contours._warp` median per flow channel (69 to 18 ms, same values), 2.07 frames/s, CPU 597 passed + 2 xfail. Step 4: `solve_object(workers=)` thread pool for the per-frame work, registration ahead, both directions at once; same result for any worker count (test); 3.07 to 3.26 frames/s. CPU 600 passed + 2 xfail. Exact methods top out near 3.2 frames/s here (NFR-05 asks 10). Owner (decision 0008 approval 9): keep them, NFR-05 gated at 2K, UHD regression gate 2.5 frames/s; real-shot gates 5 passed; merge and start M2.

- 2026-10-14 (end of session 12, paused by the owner; B4 UHD speed on `m5-band-fields`): whole-job bench `spline_bench.solve_case` (person-sized UHD crop, flows precomputed): 1.59 frames/s against NFR-05's 10, time spread over tracking (IoU checks, registration, distance fields, cleanup), region tracking and smoothing. Step 1 done: band-limited temporal smoothing, exact on thresholds and near edges (oracle test). Next steps in HANDOFF "UHD spline speed". CPU 590 passed + 2 xfail.

- 2026-10-14 (session 12, decision 0010 on `m3-click-restarts`): items 1 and 2 built (neighbour negative clicks at click restarts; first windows inside the prompt session; CLI `--obj` groups), CPU 589 passed + 2 xfail, GPU restart tests plus two new ones pass. Item 3 measured on ELOT0138 (three runs) and ELOT0191 b3mix: block fixed on every frame, cooker's late change gone, island's 1121 jump is its prompt; other objects differ slightly (mean IoU 0.993 to 0.998) because restarts moved, no visible regression. Owner accepted: run A is the ELOT0138 reference, real-shot gates 5 passed (cooker whole shot, block added), GPU 18 passed; merged to `main`.
- 2026-10-14 (session 12, A10 part 3 on `m6-host-importers`): owner asked for a comparison with LTX-2.5 Alpha Gen, then to keep the current plan (decision 0004 unchanged). Silhouette action built: `hosts/silhouette/sam3roto_sfx` (`convert` pure, `action` on `fx`), import-rules test for `hosts/` (stdlib plus `fx`, Python 3.7 syntax), CPU tests through a fake `fx`, host round trip `tests/hosts/test_silhouette_roundtrip.py` written, never run (no Silhouette); both host tests share `tests/hosts/roundtrip_shot.py`. CPU 582 passed + 2 xfail. A10's CPU side is done; owner approved merging; GPU 16 passed; `m6-host-importers` merged to `main` (M6 exit still needs the host round trips, B6). Next: decision 0010 on `m3-click-restarts`.
- 2026-10-14 (end of session 11, A10 on `m6-host-importers`): `.rbj` writer, schema (in the wheel), validation, golden; `.rbj` measures from the plate corner (0011 item 1). Host research (rotobot-nuke, Tokgan, Boris FX and Foundry docs, RotoBridge's Nuke 17.1 measurements) found Nuke keys default to cubic and Nuke has no boolean subtract. Owner: "Should write to nuke format and .rbj", `.nk` script with one Roto node per object (decision 0011 accepted): `sam3roto.export.nuke` built and decoded back exactly in CPU tests; `tests/hosts/test_nuke_roundtrip.py` written, never run (no Nuke). CPU 555 passed + 2 xfail. Next: Silhouette action (part 3). Open: 0011 item 4 (RotoBridge).

- 2026-10-14 (session 11, resume): the host powered off at 08:40 (User32 1074) while a session waited on the owner's answers; nothing lost (fsck clean, branches match `origin`, CPU 528 passed + 2 xfail). Owner's decisions: `temporal_radius` 2 and `handle_carry_px` 0.25 on by default, cooker gate 1001-1211 until the engine fix; `key_tol` 1.0 px (PRD 9); decision 0010 (neighbour negatives at click restarts) accepted, built after A10; 0009 questions deferred to B3a. Standing rule from the owner: commit and push at every green checkpoint. Defaults built (one test fixed: the G1 handle test assumed the topology key frame survives key reduction), real-shot gates 4 passed, CPU 528 passed + 2 xfail, GPU 16 passed; `m5-temporal-smoothing` merged to `main`.

- 2026-10-14 (session 10, B4 key density on `m5-temporal-smoothing`): temporal mask smoothing (`temporal_radius`) and handle carry (`handle_carry_px`), both off by default. On locked-off ELOT0138 objects together: keys 240/196/238 to 149/98/88 of 240 (96/39/42 with `key_tol` 1.0), slide vs KLT halved, fit IoU equal or better except the cooker after the 1212 restart (SAM mask leaks into the shelf: engine follow-up). People improve (needs-key 14 to 0 and 18 to 9). Owner: ELOT0138 locked off, ELOT0191 handheld. Decision 0009 (soft-edge matte research) proposed. Defaults and `key_tol` await the owner.

- 2026-10-14 (session 10, B4): the ELOT0191 headrest 3 gate failure was the test, not the spline: it measured slide with 120 px local KLT anchors while the limit came from whole-object anchors (textureless object: 64% of frames covered, 4.5 px). All four rigid objects now gate with whole-object anchors and pass (2.6 to 3.3 px, every frame measured); new `rigid_ref_measured` gate; xfail removed. **M5 exit accepted by the owner for rigid objects** ("acceptable on 2 real shots": ELOT0191, ELOT0138); open M5 items before v1.0: temporal logits smoothing (key density), band-limited fields (UHD speed), stability report UI (with M2). Owner approved merging `m5-real-masks` and `m9-perf-schema` to `main`; both merged after ruff, pyright, CPU 522 passed + 2 xfail and GPU 16 passed on the merged code.

- 2026-10-13 (session 9, B4): ELOT0138 measured as the second real shot (7 objects, one SAM 3.1 run; 0008 item 9): rigid objects clean, people 14 and 18 needs-key, key density about 100 even when static. Engine finding: ambiguous click objects change at restarts (block on island), proposed follow-up. Owner asked for research on soft-edge mattes (HANDOFF next step 8).

- 2026-10-13 (session 9, B4): 0008 approval 5 built: ordered projection and a relative fallback in the re-key refit, no blend into a re-laid re-key (person fit IoU min 0.757 to 0.792); the bounded slide was tried and not adopted. Owner sent ELOT0138 (1001-1240, frames 1082, 1085, 1086 missing) as the second real shot.

- 2026-10-13 (session 9, B4): decision 0008 accepted by the owner (all five approvals); `local_normal_only` and `silhouette_prior` are the defaults (spline tests pass, 2K bench 13.3 to 17.9 frames/s). Owner chose the in-repo TOML writer for A13.

- 2026-10-13 (sessions 8 and 9, B4 on `m5-real-masks`): `tools/spline_real.py` runs the spline pipeline on ELOT0191's real SAM 3.1 logits with an independent slide reference (KLT corners or silhouette registration). Fixed: corner budget in the fit (person key fit IoU 0.878 to 0.986), the plate border as an edge of the distance field (frame-cut headrest needs-key 184 to 20), `solve_object(frame_area=)`, OpenCV exact distance transform (11x faster). Proposed behind flags (decision 0008): local flow only across the edge and a silhouette prior (rigid headrest slide p95 34.6 to 3.3 px; synthetic gates all pass with both on). Person: no tracker change, one object per body part. CPU 222 passed + 2 xfail. Session 8 ended in a host power-off (User32 1074, 14:15) before its commit; session 9 found everything intact, filled the person re-key result into 0008 and committed.
- 2026-10-13 (session 9, A13 on `m9-perf-schema`): `sam3roto.perf` (83 controls, presets, settings store, snapshot, estimator with the A4500 profile, in-repo TOML writer as the owner chose), engine `capabilities` / `configure` / `release_gpu` on the fake adapter, job snapshots in `jobs.params`, CLI `--preset` / `--set`, NFR-06 warning. CPU suite green. Built in a second worktree (`..\sam3roto-m9`) so ELOT0138 GPU and spline runs could use the main checkout at the same time.

- 2026-10-13 (session 9, A14 on `m9-perf-schema`, rebased on `main`): project schema 2 with migration 1 to 2, fixtures `project_v1` (input) and `project_v2` (golden), validation of the new fields, `rec_` ids; PRD 8 example moved to schema 2, PRD_3D 8 gains `view_mode` (FR-3D-RC-08). Next: A13 on the same branch.

- 2026-10-13 (session 7): session 6 ended in a host power-off (User32 1074 at 11:25) before its commit; all B3 work was on disk and intact. Rechecked: ruff, pyright (both platforms), CPU 215 passed + 2 xfail, GPU 16 passed in one run on the final code. B3 committed and `m0-sam31-spike` merged to `main` (M0 exit, owner's go-ahead). Decision 0004 gained "No artist prep" (owner: LTX frame counts and sizes are automated). B4 starts on `m5-real-masks`, ELOT0191 only for now.

- 2026-10-13 (session 6, B3 on `m0-sam31-spike`): B3 probes (`tools/sam3_probe_b3.py`) showed SAM 3.1 cannot mix text and clicked objects in one pass, so decision 0007 (accepted): object groups with one pass each, boxes as tracker corner points, text windows restart by re-running the text (IoU 0.995+), click windows by interior plus correction clicks (fixes a 0.42 headrest), logits stored at 288x288. Real `Sam31Adapter` (background load, VRAM cap, warm-up, autocast per thread, logits from all three upstream paths), engine passes per group, PRF-R09 via logits, export coverage from logits by default, `zstandard` added, progress overlap fix. GPU tests 9/9 on ELOT0191; CLI end to end on the real engine (M1 exit for Phase B): 240 frames, both directions, 2 windows each way, 2 min 38 s, logits reproduce masks exactly. PRD 7/8, NFR-06, PERFORMANCE 6.1 (PRF-R16 added as a Project setting), PRD_3D (single image, Single view / Multi-view switch, owner's request) updated.

- 2026-10-13 (session 5, B2 in progress on `m0-sam31-spike`): the session 4 "crash" was an external power-off of the Shadow cloud PC, nothing broken. Driver 597.16 confirmed. Four Windows/3.1 fixes in `sam3_compat` plus the torchvision cu128 pin; clicks, box, determinism, point seeding of chunks (IoU 0.999) and offload measured (`docs/sam3_api_notes.md`). Text-prompt crash fixed (detector window one frame short, fix 5); text at detector batch 4: 4.4 fps, 12.5 GB. 500 frames with 4 objects does not fit 20 GB unchunked (user: shots never exceed 500 frames). Decision 0006 accepted (PRF-R09 via stored logits); next is B3.

- 2026-10-13 (session 4 checkpoint): decision 0005 accepted by the user. CPU suite healthy (192 passed, 2 xfail). Driver 597.16 being installed (reboot); B2 resumes after `nvidia-smi` confirms it. Meanwhile A14 then A13 on `m9-perf-schema`; A14 fixture written. Plan details in HANDOFF.md.
- 2026-10-13 (planning, no code): PRD v1.1. Two modes: Roto + 3D Object (`docs/PRD_3D.md`, SAM 3D Objects + MV-SAM3D + optional DA3). Performance controls spec for both modes (`docs/PERFORMANCE.md`). Decision 0005 proposed (needs sign-off): separate 3D runtime and worker, GPU arbiter, license exclusions (nvdiffrast, MeshFix, bpy, CC BY-NC DA3 weights). New items A13, A14, B5a, Phase C (C0-C5). Phase B order unchanged.
- 2026-10-12 (end of session 3): `m0-sam31-spike` pushed (B1 + `pkg_resources` shim; setuptools back to 84). HANDOFF.md rewritten for the Windows box. Waiting on the user's driver update to 597.16, then B2 spike and decision 0004 (chunk seeding).
- 2026-10-12 (session 3, first Windows session, RTX A4500 20 GB, EPYC 7543P): CPU checks pass on Windows (188 + 2 xfail; NFR-05 10.0-18.1 fps per shape at 2K). B1 done on `m0-sam31-spike`: sam3 pinned to `0570b3a`, numpy 2 override, `pkg_resources` stand-in so setuptools 84 works (`engine/sam3_compat.py`), einops + psutil approved. Weights moved to `%LOCALAPPDATA%\SAM3Roto\models` (SHA-256 in api notes). ELOT0191 project recreated at `plates/ELOT0191.s3r` (gain 0.9044). Blocked for B2: user is updating the NVIDIA driver (565.90 -> 572+). Open: SAM 3.1 has no predictor-level `add_mask`, so chunk seeding (PRD 7) needs a decision after the spike. Nuke, Silhouette and Inno Setup are not installed on this box.
- 2026-10-12 (planning, no code): artist GPU is RTX 5090 32 GB (PRD 3, 16 updated). Decision 0004 proposed: LTX-2.5 Alpha Gen as soft-edge matte pass gated by SAM masks; LTX-2.x Community License approved by the user. New B3a spike after B3. B1 to B4 unchanged.
- 2026-10-12 (end of session 2, last Linux session): manifest switched to pixel-float bits for Nuke (user's call, decision 0003); `m4-export` merged to main; `jsonschema` approved. Next session on the Windows GPU box: see HANDOFF.md "First steps on the Windows box".
- 2026-10-12 (session 2): A8 export on `m4-export`: Cryptomatte + alpha + manifest + CLI, decoder test within 1e-6; fixed write_exr uniform-format bug (HALF was written as FLOAT). 187 tests pass. Decision 0003. Next: A10 `.rbj` + importers.
- 2026-10-12 (session 2): decision 0002 signed off by the user (revisit in B4 on real masks); `m5-splines` merged to main. Next: A8 export on `m4-export`.
- 2026-10-12 (session 2): A9 2K perf on `m5-splines`: bbox-cropped distance fields, contours and IoU (exact). 2048x1080: 0.9 -> 13-21 fps per 32-pt shape, NFR-05 met on the WSL box (slow test). 168 tests pass. Next: real-mask run, then merge after decision 0002 sign-off, then A8.
- 2026-10-12 (end of session 1): A9 stages 1-6 + pipeline + storage + stability tests done on `m5-splines` (pushed, not merged; needs decision 0002 sign-off). 162 tests pass, 2 strict xfails = known gaps. Next: real-mask run, 2K perf, then A8 export.
- 2026-10-12: A9 in progress on `m5-splines`: stage 1 cleanup, stage 3 fit, stage 4 tracker + metrics + `tools/spline_bench.py` done. Car 40f: p95 GT slide static 0.37, rotate 2.47, translate 1.87 px; fit IoU 0.96-0.98 all motions except occlusion/enter (need stage 2). ~18 fps at 480x320. Decision 0002 (flow prediction) needs sign-off. Todo: stage 2 contour tracks, stage 5 re-key, stage 6 smoothing + RDP, stability tests + thresholds.toml, orchestrator + splines/<obj>.json, 2K perf (crop EDT to bbox).
- 2026-10-12: First real plate (plates/ELOT0191_pl01_raw_4K_v01, UHD half DWAA, 1001-1240, linear sRGB confirmed; person in car). Model frames 2048x1152 look correct, gain 0.904. Model-frame build 18x faster via LUT.
- 2026-10-12: A4, A5, A7 done on `m1-engine-store`: engine + CLI run end to end with FakeSamAdapter; crash-safety (NFR-08) passes on Linux. Remaining M1 exit for B: CLI on a real shot with Sam31Adapter. Next: A9 splines (largest risk), then A8, A10.
- 2026-10-12: A1-A3, A6 done on `m0-spike`, merged to main. M0 GPU exit criteria (SAM spike, fps, VRAM, API notes) remain for B2.
- 2026-10-12: Plan created.
