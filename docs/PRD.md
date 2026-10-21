# SAM 3 Roto: Build PRD v1.1

Oct 12, 2026 · @Shannon · v1.1 Oct 13, 2026: two modes (decision 0005)

This is the build specification for Claude Code. It turns linear sRGB EXR plates into SAM 3.1 object mattes, Cryptomatte EXRs, and temporally stable Nuke and Silhouette roto splines, as an internal Windows desktop app. Where this document and earlier notes disagree, this document wins.

**v1.1: two modes.** The app now has a Roto mode (this document) and a 3D Object mode (`docs/PRD_3D.md`), sharing project, viewer, timeline, SAM 3.1 engine and installer. Performance controls for both modes are specified in `docs/PERFORMANCE.md`. This document stays the source of truth for everything shared and for Roto; `PRD_3D.md` wins on 3D-specific behavior and `PERFORMANCE.md` on performance settings. Decision record: `docs/decisions/0005-two-mode-app-3d-objects.md`.

## 1. Overview

**Problem.** Roto on live-action plates is slow, manual spline work. AI mattes help, but they arrive as raster alphas that compositors cannot edit, and auto-generated splines usually swim or rotate around the object, so artists redraw them.

**Product.** A Windows desktop app (PySide6) where a compositor or roto artist:

1. Opens a linear sRGB EXR sequence.
2. Selects objects by click, box, or text concept (SAM 3.1 partitions every instance into layers).
3. Propagates and corrects mattes across the shot.
4. Exports Cryptomatte EXRs, per-object alpha, and editable, temporally stable splines into Nuke and Silhouette.

In 3D Object mode (v1.1, `docs/PRD_3D.md`) the same selected and tracked object is reconstructed as a 3D mesh and Gaussian splat from one or several frames.

**Users.** Internal compositors and roto artists who know Nuke or Silhouette. They are not expected to know Python or ML.

**Success criteria (v1)**

| Criterion | Target | How it is measured |
| --- | --- | --- |
| Hard-surface object cut out, corrected, exported | One artist, no Python, no terminal | Pilot session on 3 real shots |
| Spline stability on a locked-off object | p95 tangential slide below the M0 threshold | Stability test suite (section 14) |
| Spline stability on a rotating synthetic object | p95 slide vs ground-truth material points below threshold | Synthetic test shots |
| Cryptomatte opens in Nuke | Every layer pickable by name in the Cryptomatte gizmo | Manual check + decoder test |
| Splines editable in host | Artist adjusts imported shapes without cleanup on a pilot shot | Nuke and Silhouette round-trip |
| Install | Clean install by a non-developer on a fresh workstation | Inno Setup installer, M7 exit |

Thresholds marked "M0" are set from measurements in milestone M0 and then frozen in `tests/thresholds.toml`.

## 2. Scope

v1 is a single-shot, single-user, local-GPU tool. It is built so that v2 features slot in without changing file formats.

**In v1**

- Input: one linear sRGB (Rec.709 primaries) EXR image sequence per project, half or float, single-part or multi-part (RGB from the first part or a named layer).
- Model-input color transform with artist controls and a model-view toggle.
- SAM 3.1 video segmentation: click, box, and text concept prompts; forward, backward, and bidirectional propagation; corrections on any frame.
- Object layers: rename, color, visibility, lock, merge, split, delete, holdouts.
- Mask cleanup, then stable spline generation (track-then-fit).
- Exports: Cryptomatte EXR, per-object alpha EXR, `.rbj` spline file, Nuke `.nk` Roto script, Silhouette importer.
- Inno Setup installer, offline after install.
- Performance controls with presets, VRAM budget check and benchmark, for both modes (`docs/PERFORMANCE.md`).
- 3D Object mode (`docs/PRD_3D.md`), built in Phase C after its Windows spike.

**Out of v1**

- Editing splines inside the app (artists edit in Nuke or Silhouette).
- Soft-edge matting for hair and motion blur.
- Movie files, DPX, log or ACES input in Roto mode (3D Object mode accepts movies and image sequences, PRD_3D 2).
- After Effects and Mocha exports.
- Multi-shot batch, render farm, or network use.
- macOS, Linux, AMD, CPU inference.

**v2 backlog (ordered)**

1. Matting refine pass: SAM mask to trimap to ViTMatte or MatAnyone 2 (licenses checked).
2. OCIO input transforms (ACEScg, LogC) for non-sRGB plates.
3. In-app spline editing with re-track from edited key.
4. Direct `.nk` and `.fxs` file writers (no host script needed).
5. After Effects and Mocha via RotoBridge.
6. Batch mode over a shot list.

## 3. Constraints and assumptions

The stack follows the official SAM 3 requirements: Python 3.12+, PyTorch 2.7+, and an NVIDIA GPU with CUDA 12.6 or later ([sam3 README](https://github.com/facebookresearch/sam3)).

| Area | Constraint | Notes |
| --- | --- | --- |
| OS | Windows 10 22H2 or Windows 11, x64 | No ARM |
| GPU | NVIDIA with CUDA 12.8 wheel support | cu128 wheels also cover RTX 50-series. Artist workstations: RTX 5090, 32 GB VRAM (project owner, 2026-10-12) |
| Python | 3.12 (portable, bundled) | Matches sam3 |
| PyTorch | Pinned 2.10.0 + cu128 | The sam3 README install command uses this build |
| SAM | `facebookresearch/sam3` pinned to a commit with SAM 3.1 support | SAM 3.1 needs the latest repo code, not an older install |
| Weights | `facebook/sam3.1` on Hugging Face, gated (manual approval by Meta) | Each artist downloads `sam3.1_multiplex.pt` by hand, as Weights setup instructs (decision 0014) |
| Triton | `triton-windows` | Official repo has hard CUDA and Triton paths ([issue #164](https://github.com/facebookresearch/sam3/issues/164)) |
| Optional speedups | flash-attn and cc\_torch skipped on Windows in v1 | Listed as optional in the README; revisit after M0 |
| Network | None at runtime | Installer and weights setup work offline (Weights setup opens the Hugging Face page in the browser; the app makes no network call) |
| License | SAM License | Commercial use allowed; ship license text and attribution |
| Hosts | Nuke 15+ (Roto nodes in a `.nk` script written by the app), Silhouette 2025+ (`fx` Python) | Exact versions confirmed in open decisions |

**Assumptions to confirm in M0**

- Plates are scene-linear with sRGB/Rec.709 primaries, not ACEScg labelled as sRGB.
- Typical shots: 2K to 4K, 50 to 300 frames, 1 to 10 objects.
- The SAM 3.1 video predictor runs on the team's lowest GPU for a 2K shot of 100 frames without chunking. If not, chunking (section 7) is mandatory from M1.
- The predictor accepts a JPEG folder as its video source; the README documents JPEG folders and MP4 files.

## 4. Architecture

Two OS processes share one project folder on disk. The UI never imports torch; the engine owns the GPU and is the only writer of masks.

&#91;embedded content: per-shot data flow · 8 stages, 1 GPU stage\]

Only the engine touches the GPU; everything below `masks.sqlite` is CPU work in the UI process's job runner and can be tested without SAM.

**Processes and threads**

| Process | Thread | Responsibility |
| --- | --- | --- |
| UI (`sam3roto.ui`) | Qt main | Widgets, viewer paint, user input. Never blocks more than 100 ms |
| UI | RPC client (QThread) | Sends requests, receives notifications, emits Qt signals |
| UI | Frame loader pool (QThreadPool, 4) | Reads viewer proxies from the disk cache (or EXRs through the display transform), fills the viewer's RAM cache |
| UI | Job runner (QThreadPool, 1) | CPU jobs: cleanup, spline solve, exports. Cancellable |
| Engine (`sam3roto.engine`) | Main | RPC server loop, request dispatch |
| Engine | Inference worker | Owns the SAM 3.1 predictor; one request at a time; checks a cancel flag between frames |
| Plate cache pass (child of the engine, `sam3roto.io.plate_cache`) | Thread pool | Reads each EXR once and writes the model frame and the viewer proxy, the frame on screen first; below-normal priority, so the UI and the model load keep their CPU (decision 0015) |
| UI | GPU arbiter | Starts GPU workers on demand and enforces GPU residency (PERFORMANCE PRF-G02): under Exclusive, one worker holds weights at a time |
| 3D worker (`sam3roto.engine3d`) | Main + inference worker | 3D Object mode only (PRD_3D 4, 7). Separate bundled runtime; same RPC transport |

The engine starts as a child process when the app starts, so SAM 3.1 loads while the artist picks or creates a project; a project opened later sends its settings with `engine.configure` (one needing a restart-scope value gets a new engine). It is restarted automatically if it dies (decision 0015). Spline solving and exports run in the UI process job runner (CPU, no torch); only segmentation needs the GPU.

**Modules**

| Package | Owns | May import |
| --- | --- | --- |
| `sam3roto.core` | Project model, prompt log, object model, IDs, schema versions | stdlib, numpy |
| `sam3roto.store` | `masks.sqlite`, RLE encode (pycocotools) and decode (numpy, so the UI's mask readers leave the GIL free, NFR-01), versioning | core, pycocotools |
| `sam3roto.io` | EXR read/write (OIIO), model-input transform, display transform (OCIO), frame caches | core |
| `sam3roto.engine` | Process entry, RPC server, SAM 3.1 wrapper, chunking | core, store, io, torch, sam3 |
| `sam3roto.rpc` | Message schemas (pydantic), client and server transport | core |
| `sam3roto.splines` | Cleanup, key fit, flow, track-then-fit solver, smoothing, key reduction, metrics | core, store, io, opencv, scipy |
| `sam3roto.export` | Cryptomatte, alpha, `.rbj` and Nuke `.nk` writers | core, store, io, splines |
| `sam3roto.ui` | PySide6 app | everything except engine and torch |
| `sam3roto.perf` | Performance schema, presets, VRAM estimator, settings storage (PERFORMANCE 12) | core |
| `sam3roto.io.media` | Image-sequence and movie ingest for 3D mode (PRD_3D 4) | core |
| `sam3roto.recon` | 3D reconstruction model, view selection, view folders, 3D exports (PRD_3D 4) | core, store, io, splines |
| `sam3roto.engine3d` | 3D worker process and adapters (PRD_3D 7) | core, rpc, recon, 3D runtime packages |
| `hosts/silhouette/sam3roto_sfx` | Silhouette importer (runs inside Silhouette) | stdlib + `fx` |

Import rules are enforced by a test (`tests/test_import_rules.py`) so `core`, `store`, `io`, `splines`, `export`, `perf` and `recon` stay usable from MatteTrace and RotoBridge. `engine` and `engine3d` never import each other; `ui` imports neither.

## 5. Functional requirements

Every FR has an ID that tests and commits reference (`FR-SEG-03`). "Must" ships in v1; "Should" ships in v1 if its milestone has room.

**Project and input**

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-PRJ-01 | Create a project from an EXR sequence path pattern (`plate.####.exr` or `%04d`) | Detects frame range and gaps; refuses with a clear message on gaps unless "hold missing frames" is ticked | Must |
| FR-PRJ-02 | Read plate metadata: resolution, data window, display window, pixel aspect, channels, parts | Values shown in Shot Info; stored in the project file | Must |
| FR-PRJ-03 | Choose RGB source when the EXR has several layers or parts | Dropdown of layer names; default `R,G,B` of first part | Must |
| FR-PRJ-04 | Save, autosave, reopen, and recover projects | Autosave every 60 s and after each operation; reopen restores objects, prompts, masks, view | Must |
| FR-PRJ-05 | Relink a moved plate path | Prompt on open if the plate is missing | Should |

**Color and viewing**

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-COL-01 | Build model-input frames with the transform in section 6 | Unit tests match reference values to 1/255 | Must |
| FR-COL-02 | Artist controls: exposure offset (EV), rolloff knee, auto-exposure recompute | Changing a control invalidates the model-frame cache and marks masks stale | Must |
| FR-COL-03 | Model-view toggle | Viewer shows exactly the 8-bit frames SAM receives | Must |
| FR-COL-04 | Display view through OCIO (sRGB display, built-in config) | Default view matches Nuke's sRGB viewer on the same plate | Must |

**Segmentation**

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-SEG-01 | Positive and negative click prompts on any frame | Mask preview for that frame within the latency target (section 12) | Must |
| FR-SEG-02 | Box prompt | Same as FR-SEG-01 | Must |
| FR-SEG-03 | Concept prompt (text) creates one layer per detected instance | Each instance gets a unique ID, name `<concept>_<n>`, and color | Must |
| FR-SEG-04 | Propagate forward, backward, or both from a frame, for all or selected objects | Progress per frame; masks stream into the viewer as they finish | Must |
| FR-SEG-05 | Cancel a running propagation | Stops within 2 frames; finished frames are kept | Must |
| FR-SEG-06 | Correction re-propagation stops at the next user-prompted frame of that object | Anchored frames are never overwritten by propagation | Must |
| FR-SEG-07 | In/out range for propagation | Frames outside the range are untouched | Must |
| FR-SEG-08 | Instances entering mid-shot in partition mode get new IDs | Verified on a test shot with an object entering frame | Should |

**Layers**

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-LAY-01 | Rename, recolor, show/hide, lock, delete objects | Lock prevents prompts and propagation from changing that object | Must |
| FR-LAY-02 | Merge two or more objects into one | New object has the union of masks and all prompts | Must |
| FR-LAY-03 | Split an object by connected components on the current frame | Each component becomes a new object, re-propagated from that frame | Should |
| FR-LAY-04 | Holdout: object A minus object B | Applied at export, non-destructive | Must |
| FR-LAY-05 | Layer order (front to back) | Drives Cryptomatte overlap resolution and host layer order | Must |

**Splines**

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-SPL-01 | Generate splines per object with the pipeline in section 9 | Runs as a cancellable job with progress | Must |
| FR-SPL-02 | Choose the topology key frame per object | Default = first prompted frame; artist can override | Must |
| FR-SPL-03 | Mark extra re-key frames | Topology refit at those frames only | Must |
| FR-SPL-04 | Spline overlay in the viewer with point IDs | Read-only in v1 | Must |
| FR-SPL-05 | Stability report per object | Shows the four metrics and flags frames over threshold | Must |
| FR-SPL-06 | Settings: max points, fit tolerance, key tolerance, smoothing | Saved per object; sensible defaults | Must |

**Export**

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-EXP-01 | Cryptomatte EXR sequence | Passes decoder test and Nuke gizmo check (section 10) | Must |
| FR-EXP-02 | Per-object alpha EXR sequences | Data and display windows match the plate | Must |
| FR-EXP-03 | `.rbj` spline file per project | Validates against the JSON schema in section 10 | Must |
| FR-EXP-04 | Nuke `.nk` Roto script (decision 0011) | Opens or pastes in Nuke 15+: one Roto node per object, a Clamp each, a Merge (max) of all | Must |
| FR-EXP-05 | Silhouette importer action | Builds shapes from `.rbj` in Silhouette | Must |
| FR-EXP-06 | Export holdouts and layer order | Reflected in Cryptomatte and host layers | Must |
| FR-EXP-07 | Export frame range and naming template | `{shot}_{layer}.{frame:04d}.exr` style tokens | Should |

**App**

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-APP-01 | Preflight on launch: GPU, driver, CUDA, weights present and hashed | Clear pass/fail panel with fix instructions | Must |
| FR-APP-02 | Engine crash recovery | UI shows a banner, restarts the engine, keeps all saved masks | Must |
| FR-APP-03 | Undo/redo for prompts, layer ops, and propagations | See section 11 | Must |
| FR-APP-04 | Log viewer and "copy diagnostics" | Copies versions, GPU, last 500 log lines | Should |
| FR-APP-05 | Mode switcher Roto / 3D Object | `Ctrl+1` / `Ctrl+2`; shared state kept; 3D mode shows "component not installed" if the 3D runtime is absent (PRD_3D 10) | Must |
| FR-APP-06 | Performance tab, presets, VRAM check, HUD | All `FR-PRF-*` in `docs/PERFORMANCE.md` | Must |
| FR-APP-07 | Next-step guide (owner, 2026-10-20: "the user should be guided slightly") | One line above the viewer says what just happened and the next step, with a button for it; a failure (a model that did not load, a click that made no mask) stays there until the next action; dialogs that succeed (preflight, weights) say so and offer Next | Must |

## 6. Color pipeline spec

The model sees display-referred 8-bit sRGB built by one shot-wide transform; the plate data is never modified. Implemented in `sam3roto.io.model_input` as a pure numpy function with no global state.

**Step 1: sanitize.** Non-finite values become 0 and negatives clamp to 0, per channel.

**Step 2: shot-wide exposure.** Sample up to 24 frames evenly across the shot, compute Rec.709 luminance, and take the 99th percentile over all sampled pixels.

```latex
Y = 0.2126R + 0.7152G + 0.0722B
```

```latex
g = \operatorname{clamp}\left(\frac{w}{P_{99}(Y)},\ 2^{-8},\ 2^{8}\right) \cdot 2^{ev}
```

Defaults: w = 0.9, ev = 0 (artist offset). Every channel is multiplied by g. The value of g is stored in the project file and only recomputed when the artist asks.

**Step 3: highlight rolloff.** Per channel, values above the knee k compress smoothly toward 1:

```latex
v' = \begin{cases} v & v \le k \\ k + (1-k)\left(1 - e^{-(v-k)/(1-k)}\right) & v > k \end{cases}
```

Default k = 0.8.

**Step 4: sRGB encode and quantize.** The piecewise IEC 61966-2-1 transfer function, then clamp and round:

```latex
V = \begin{cases} 12.92\,v & v \le 0.0031308 \\ 1.055\,v^{1/2.4} - 0.055 & v > 0.0031308 \end{cases}
```

Then `uint8 = round(clamp(V, 0, 1) * 255)`.

**Step 5: write model frames.** JPEG at quality 95, 4:4:4 chroma, to `cache/model_frames/<transform_hash>/%05d.jpg`. The long edge is capped at 2048 px (setting); the scale factor is stored so prompts and masks map back to plate pixels exactly.

| Parameter | Default | Range | Stored in |
| --- | --- | --- | --- |
| Exposure target w | 0.9 | 0.5 to 1.0 | project file color block |
| Exposure offset ev | 0 | -4 to +4 | same |
| Rolloff knee k | 0.8 | 0.5 to 0.95 | same |
| Long-edge cap | 2048 px | 1024 to plate size | same; set when the project is created, fixed after (decision 0013 item 5) |
| JPEG quality | 95 | fixed | code constant |

`transform_hash` is the SHA-1 of the plate path, frame range, RGB source, and the parameters above. Any change creates a new cache folder and marks existing masks "stale" (they stay visible, flagged in the timeline, until re-propagated).

**Display path (separate).** The viewer converts plate RGB to display with PyOpenColorIO using a built-in config's sRGB display view. It never touches model frames. The view is the same curve on each channel, so the app applies it as a table over every half-float value, which gives exactly OCIO's result about four times faster (decision 0015).

## 7. Segmentation engine spec

The engine wraps the official SAM 3.1 video predictor behind a small adapter so the rest of the app never touches sam3 APIs directly. If the upstream API changes, only the SAM 3.1 adapter (`sam3roto.engine.sam3_adapter`) changes.

**Tunables.** Every SAM 3.1 builder and tracker setting the app exposes (compile, max objects, multiplex bucket, FlashAttention 3, thresholds, recondition interval, chunking) is specified in `docs/PERFORMANCE.md` section 6.1 and passed to the engine through `engine.configure`. The adapter reads them at `open`; settings tagged `restart` rebuild the predictor.

**Upstream API (confirmed in M0, `docs/sam3_api_notes.md`).** The SAM 3.1 predictor is built with `build_sam3_multiplex_video_predictor(checkpoint_path=...)` (never without a path: that downloads) and driven through `handle_request()` with request dicts such as `start_session` (with a `resource_path` that is a JPEG folder or MP4) and `add_prompt` (with `session_id`, `frame_index`, and a text prompt) ([sam3 README](https://github.com/facebookresearch/sam3)). Point and box prompts, propagation, object removal, and session close are shown in the SAM 3.1 notebook `examples/sam3.1_video_predictor_example.ipynb`. The exact request names, output shapes and the upstream behaviour the adapter works around are in `docs/sam3_api_notes.md`.

**Adapter interface (`SamAdapter`, `sam3roto.engine.adapter`)**

```python
class SamAdapter(Protocol):
    def open(self, frames_dir: Path, frame_count: int) -> None: ...
    def add_points(self, frame: int, obj: str, pts: list[tuple[float, float]], labels: list[int]) -> MaskResult: ...
    def add_box(self, frame: int, obj: str, box: tuple[float, float, float, float]) -> MaskResult: ...
    def add_concept(self, frame: int, text: str, score_threshold: float) -> list[MaskResult]: ...  # one per instance
    def rename_object(self, old: str, new: str) -> None: ...   # adapter key -> app id
    def add_mask(self, frame: int, obj: str, mask: np.ndarray, concept: str | None = None) -> None: ...  # window restart
    def passes(self, objs: list[str]) -> list[list[str]]: ...   # one propagation pass per object group
    def propagate(self, start: int, end: int, direction: Literal['fwd', 'bwd'],
                  objs: list[str] | None) -> Iterator[FrameMasks]: ...
    def remove_object(self, obj: str) -> None: ...
    def close(self) -> None: ...
```

`MaskResult` carries the binary mask, the mask logits (SAM 3.1: 288x288 covering the whole frame), and a score. Coordinates in and out of the adapter are model-frame pixels; the engine converts to and from plate pixels.

**Object groups (decision 0007).** SAM 3.1 tracks text-prompted objects with its detector pass and clicked objects with a tracker-only pass, and cannot mix them in one pass. Each text prompt's objects form a text group (until the artist clicks or boxes one of them); clicked, boxed and corrected objects form the click group. A propagation runs one pass per group over each window; each object is written once per frame. A box prompt is one object: it goes to the tracker as two corner points.

**Object IDs.** The app owns stable object IDs (`obj_0001`...). The adapter keeps a two-way map to SAM's integer IDs per session. Concept prompts return new SAM IDs, which the engine registers as new app objects and announces via `objects_added`.

**Undo and corrections (decision 0012).** `job.undo` and `job.redo` hide and show the mask versions of one job; after either, SAM drops the objects the job touched. A prompt on an object the open session does not hold first replays that object's active clicks and boxes inside the session from `prompts.jsonl` (nothing written), so SAM holds the clicks it held before a reopen, an undo or a session change. The first click on a frame that already shows a mask (propagated, or from a concept prompt) starts from that mask: the adapter seeds it as a window restart does, then adds the artist's clicks (`add_points(..., base, neighbours)`); a box starts fresh.

**Anchors.** Every frame with a user prompt for an object is an anchor for that object. Propagation for that object stops before the next anchor in its direction (FR-SEG-06). Locked objects are excluded from propagation.

**Chunking and memory (decisions 0006, 0007).** Shots longer than `chunk_len` (PRF-R02, default 200 frames; the VRAM estimator may pick a shorter window) run in windows with a 10-frame overlap. Each window opens its own session and restarts every object still visible on its first frame (the restart frame) from the mask the previous window wrote there. SAM 3.1 has no `add_mask`, so a text group re-runs its text on the restart frame and each carried object takes the detection that overlaps its mask most (mask IoU 0.5 or more; unmatched carried objects join the click group for that window), and a click object is seeded with up to 3 clicks at the most interior points of its mask plus one per separate piece, then up to 4 correction clicks until SAM reproduces the mask (IoU 0.98). Objects empty on the restart frame are not carried. Masks inside the overlap come from the later window. The engine caps PyTorch below the free GPU memory minus the VRAM reserve (PRF-G04), so running out is a clean CUDA out-of-memory error: the engine frees the session, halves `chunk_len`, and retries once, then reports `E_OOM`.

**Mask writes.** The inference worker encodes each frame's masks to RLE and writes them to `masks.sqlite` in one transaction per frame, then sends `mask_ready`. The UI reads masks from SQLite, never over the pipe.

**RPC transport.** JSON-RPC 2.0 messages over a Windows named pipe using `multiprocessing.connection` (`AF_PIPE`, random authkey passed on the command line). One request in flight at a time for inference; `engine.status` and `cancel` are answered immediately from the main thread.

| Method | Params | Result |
| --- | --- | --- |
| `engine.status` | none | model version, GPU name, VRAM used/total, busy flag |
| `session.open` | project path; frame on screen, in, out and viewer proxy size (decision 0015); `wait` | frame count, model frame size, transform hash; returns once the frame on screen exists, while the other model frames and the proxies keep coming (prompts work meanwhile; a propagation waits for every model frame); with `wait`, once every model frame exists (decision 0015 item 6) |
| `prompt.points` | frame, obj, points, labels | mask preview for that frame |
| `prompt.box` | frame, obj, box | mask preview |
| `prompt.concept` | frame, text, score threshold | new obj ids with previews |
| `propagate` | start, end, direction, objs | job id; progress via notifications |
| `cancel` | job id | ack |
| `job.undo` | job id | objects and frames touched; their versions hidden (decision 0012) |
| `job.redo` | job id | objects and frames touched; the hidden versions shown again |
| `job.discard` | job ids, or all undone jobs | discarded job ids; their hidden versions deleted |
| `object.remove` | obj | ack |
| `session.close` | none | ack |
| `session.mark_stale` | none | masks flagged; every stored mask marked stale before the UI saves new colour settings (decision 0013) |
| `engine.capabilities` | none | GPU, compute capability, kernels and precisions available (PERFORMANCE 10) |
| `engine.configure` | settings dict | applied, needs_restart, rejected (PERFORMANCE 10) |
| `engine.release_gpu` | none | ack; weights and CUDA cache freed for the GPU arbiter |

| Notification | Payload |
| --- | --- |
| `progress` | job id, frame, done, total, fps |
| `cached` | frame: its viewer proxy is on disk (decision 0015) |
| `mask_ready` | frame, objs, mask version |
| `objects_added` | new obj ids, names, source prompt |
| `job_done` | job id, status (`ok`, `cancelled`, `failed`), error |
| `log` | level, message |

| Error code | Meaning | UI behavior |
| --- | --- | --- |
| `E_NO_GPU` | CUDA unavailable | Preflight panel |
| `E_WEIGHTS` | Weights missing or hash mismatch | Weights setup dialog |
| `E_OOM` | Out of memory after retry | Suggest lower long-edge cap or fewer objects |
| `E_BUSY` | Inference already running | Queue or ask to cancel |
| `E_SESSION` | No open session | Engine reopens and retries once |
| `E_INTERNAL` | Anything else | Banner, log, restart engine |
| `E_VRAM_BUDGET` | Estimator predicts the job will not fit (PERFORMANCE FR-PRF-04) | Preflight dialog with a lower preset or "Run anyway" |

## 8. Project and mask storage

A project is one self-contained folder holding its project file, `<name>.s3r` (decision 0016, schema 3): the inventory and setup of the project, in JSON. New project makes the folder and the file; the artist reopens the project by picking the `.s3r` file (File > Open, Open recent, or on the command line). Small human-readable state lives in JSON; masks live in SQLite for atomic, crash-safe writes from the engine while the UI reads.

```
shot_name/
  shot_name.s3r         project file: schema_version, plate, color, objects, layer order, spline settings
  prompts.jsonl         append-only prompt log (replayable)
  masks.sqlite          per-object per-frame masks, versioned (WAL mode)
  splines/<obj>.json    solved splines per object (internal format, pre-export)
  cache/
    model_frames/<transform_hash>/%05d.jpg
    flow/<transform_hash>/%05d.npz      optional flow cache
    viewer/<display_hash>/%05d.jpg      display proxies, made with the model frames (decision 0015)
  exports/              default export root
  logs/
```

**`shot_name.s3r` (abridged example)**

```json
{
  "schema_version": 2,
  "app_version": "1.1.0",
  "mode": "roto",
  "model": {"name": "sam3.1", "weights_sha256": "..."},
  "plate": {
    "pattern": "D:/shots/sh010/plate/sh010_plate.####.exr",
    "first": 1001, "last": 1120,
    "width": 2048, "height": 1152, "pixel_aspect": 1.0,
    "data_window": [0, 0, 2047, 1151], "display_window": [0, 0, 2047, 1151],
    "rgb_source": "R,G,B", "kind": "exr_sequence", "source_colorspace": "lin_srgb",
    "hold_missing": false, "fps": 24.0
  },
  "color": {"w": 0.9, "ev": 0.0, "knee": 0.8, "gain": 1.73, "long_edge": 2048},
  "performance": {"roto": {"preset": "balanced", "overrides": {}}, "3d": {"preset": "balanced", "overrides": {}}},
  "objects": [
    {"id": "obj_0001", "name": "car_1", "color": "#E8743B", "visible": true,
     "locked": false, "holdouts": ["obj_0003"], "key_frame": 1001,
     "rekey_frames": [], "spline": {"max_points": 32, "fit_tol": 1.0, "key_tol": 1.0, "smoothing": true}}
  ],
  "layer_order": ["obj_0003", "obj_0001"],
  "reconstructions": []
}
```

**`prompts.jsonl` (one line per prompt)**

```json
{"seq": 17, "t": "2026-10-12T10:41:03Z", "frame": 1040, "obj": "obj_0001", "kind": "pos_click", "data": {"x": 812.5, "y": 433.0}, "transform_hash": "9f1c..."}
```

Kinds: `pos_click`, `neg_click`, `box`, `concept`, `remove`. Coordinates are plate pixels, origin top-left, y down. Undoing a prompt appends a `remove` line that references `seq`; the log is never rewritten.

**`masks.sqlite`**

```sql
CREATE TABLE masks (
  obj TEXT NOT NULL,
  frame INTEGER NOT NULL,
  version INTEGER NOT NULL,
  rle BLOB NOT NULL,          -- COCO RLE (pycocotools), model-frame resolution
  logits BLOB,                -- optional float16 at the model's own size (SAM 3.1: 288x288), zstd
  h INTEGER NOT NULL, w INTEGER NOT NULL,
  area INTEGER NOT NULL, score REAL,
  source TEXT NOT NULL,       -- 'prompt' | 'propagate' | 'merge' | 'split'
  job TEXT, stale INTEGER DEFAULT 0,
  PRIMARY KEY (obj, frame, version)
);
CREATE TABLE jobs (id TEXT PRIMARY KEY, kind TEXT, started TEXT, finished TEXT, status TEXT, params TEXT);
```

The current mask for (obj, frame) is the highest version not written by an undone job (`jobs.status = 'undone'`). Undoing a prompt or a propagation hides the versions that job created and redo shows them again; they are deleted when the job can no longer be redone (`job.discard`: a new step after an undo, the project closed or reopened; decision 0012). A cleanup command keeps only the last 3 live versions per (obj, frame).

**Logits (decision 0007).** Stored as SAM 3.1 makes them (288x288 float16 covering the whole frame, about 6 times smaller than 1/4 resolution of a UHD plate, same information) and upsampled on read exactly as SAM 3.1 does (bilinear, half-pixel centres). Blob layout (`sam3roto.store.logits`, version byte 1): zstd of magic `S3LG`, version, height and width (uint16), then float16 values in row order. The PRF-R09 threshold and export coverage (PRD 10.1 a) read them.

**Schema version 3 (decision 0016).** The project file moves from `project.json` to `<name>.s3r` in the project folder; its content is unchanged (migration 2 to 3, fixture `tests/fixtures/project_v3/project_v3.s3r`). A project from before opens as it is and is converted in place when the app opens it: `<folder name>.s3r` is written (a folder named `X.s3r`, as projects were named before, gets `X.s3r` inside) before `project.json` is removed; the folder keeps its name. Several `.s3r` files in one folder are refused.

**Schema version 2 (v1.1).** `project.json` gains `mode`, `plate.kind`, `plate.source_colorspace`, a `performance` block (preset and overrides per mode, PERFORMANCE 2) and `reconstructions` (PRD_3D 8). Migration 1 to 2 with a fixture, per the rules below (`tests/fixtures/project_v1/` migrates to exactly `tests/fixtures/project_v2/`). Schema 1's `plate.colorspace` was never read; its value moves to `plate.source_colorspace`.

**Versioning rules**

- `schema_version` bumps on any breaking change to the project file, `prompts.jsonl`, or the SQLite schema, with a migration in `sam3roto.core.migrations`.
- All JSON writes are atomic: write to `*.tmp`, `fsync`, then `os.replace`.
- Plate paths are stored as given; a relink map handles moved plates (FR-PRJ-05).

## 9. Spline pipeline spec

Splines are fitted once on a key frame and then tracked, never refitted per frame; this is what stops them rotating around the object. The approach follows Agarwala et al.'s keyframe-based roto tracking, which uses optical flow on both sides of the curve ([ROAM paper, related work](https://arxiv.org/pdf/1612.01495)). All code lives in `sam3roto.splines` and runs on CPU.

**Stage 1: mask cleanup (per object, per frame)**

1. Decode the mask and upscale to plate resolution: bilinear on logits if stored, else nearest followed by a 1 px Gaussian on the boundary band.
2. Morphological open then close, radius 1 px at plate scale.
3. Drop components smaller than `area_min` (default 0.02% of frame area); fill holes smaller than `hole_min` (default 0.02%).
4. Temporal smoothing: each frame's soft mask becomes the tent-weighted mean of the masks within `temporal_radius` frames each side (default 2; 0 is off), each warped into the frame along the chained flow. Real motion is kept, while SAM's edge flicker (0.2 to 0.3 px per frame even on static objects), which would otherwise put a key on almost every frame, averages out. Fit IoU is still measured against the unsmoothed masks (decision 0008 item 6).

**Stage 2: contour tracks.** Every connected component and every hole above threshold is a contour. Contours are matched frame to frame by IoU after warping with flow (match if IoU > 0.5). A contour that appears starts a new shape; one that disappears ends it. Holes become separate shapes in the same layer, rendered as subtract in hosts.

**Stage 3: key-frame fit (once per shape, plus re-key frames)**

1. Extract a sub-pixel contour at the 0.5 level (`skimage.measure.find_contours` on the soft mask).
2. Detect corners: curvature peaks above `corner_k` with a minimum spacing of 8 px.
3. Fit piecewise cubic Beziers between corners with the Schneider algorithm, splitting until max error is at most `fit_tol` (default 1.0 px) or the shape reaches `max_points` (default 32).
4. Force clockwise order in plate coordinates (y down). The fitted point count is fixed for the shape's lifetime.

**Stage 4: track-then-fit (every frame, both directions from the key frame)**

1. Dense flow from t to t+1 with OpenCV DIS (`PRESET_MEDIUM`) on grayscale model frames, upscaled to plate pixels.
2. Predict each control point: sample flow on two short normal segments, 3 to 8 px inside and outside the curve; the prediction is the median of those samples. If inside and outside disagree by more than 2 px (occlusion or a boundary that moves against the background), weight the inside samples.
3. Solve for new point positions by minimizing:

```latex
E = \sum_i w_c\, d_{t+1}(p_i)^2 + w_f \lVert p_i - \hat p_i \rVert^2 + w_s \sum_i \left(\lVert p_{i+1} - p_i \rVert - \ell_i\right)^2 + w_a \lVert p_i^{t+1} - 2p_i^{t} + p_i^{t-1} \rVert^2
```

Here d is the signed distance to the mask contour at t+1 (bilinear-sampled distance transform), p-hat is the flow prediction, the spacing term keeps the key frame's spacing, and the last term penalizes acceleration. Solved with `scipy.optimize.least_squares` (trust region), warm-started from the prediction.

4. Normal-only snap: after the solve, the displacement of each point from its prediction is projected onto the local curve normal; only that component is applied. This step is what prevents points sliding along the outline.
5. Tangent handles: directions from neighbor points (Catmull-Rom style), lengths solved by 1-D least squares per segment against the contour samples. Each segment keeps the previous frame's handles, moved with its points, unless the refit is better by more than `handle_carry_px` (default 0.25 px mean contour distance; 0 refits every frame); a smooth point between a carried and a refit segment keeps the carried tangent (decision 0008 item 6).
6. Drift guard: if mean contour distance exceeds `refit_px` (default 2.5 px) for 3 frames in a row, or IoU of spline vs mask falls below 0.92, mark the frame "needs key". The artist can add a re-key frame; v1 never auto-rekeys silently.

| Weight | Default | Purpose |
| --- | --- | --- |
| w\_c | 1.0 | Stay on the mask edge |
| w\_f | 0.5 | Follow image motion |
| w\_s | 0.2 | Keep spacing |
| w\_a | 0.1 | Smooth motion |

**Stage 5: re-key frames.** At an artist-marked frame, refit as in stage 3 with the same point count where possible, then align to the tracked shape by the best cyclic shift and direction (minimum sum of squared distances), never by index. Blend tracked and refit positions over 5 frames each side.

**Stage 6: smoothing and key reduction**

1. Savitzky-Golay filter on each point's x and y trajectory (window 5, order 2), skipped on re-key frames and shape births.
2. Key reduction: Ramer-Douglas-Peucker over time on the whole shape (all points and handles as one vector), error = max point distance in pixels, tolerance `key_tol` (default 1.0 px; decision 0008 approval 8), measured against linear interpolation between kept keys. First and last frames are always kept. The same RDP-on-keyframes approach is used by [rotobot-nuke](https://pypi.org/project/rotobot-nuke/) (MIT); port, don't depend.

**Stability metrics (computed per shape, reported per object)**

| Metric | Definition | Gate |
| --- | --- | --- |
| Tangential slide (px) | For each point, the component of (actual position minus flow prediction) along the unit tangent; report mean and p95 | p95 below M0 threshold |
| Fit IoU | IoU of the spline rasterized at 4x supersampling vs the cleaned mask | Mean above 0.95, min above 0.90 |
| Key density | Kept keys per shape per 100 frames | Reported, no gate |
| Topology churn | Number of point-count changes per shape | 0 outside re-key frames |

On synthetic shots, slide is also measured against ground-truth material points (section 14), which is the true test of rotation.

## 10. Export specs

All exports read the current mask or spline versions, apply holdouts and layer order, and write to `exports/` unless the artist picks another folder. Every export writes a sidecar `export_manifest.json` with app version, model version, transform hash, and per-object mask versions, so any delivery can be traced.

### 10.1 Cryptomatte EXR

**Layer and channels.** Layer name `CryptoObject` (configurable). Channels `CryptoObject00.R/G/B/A`, `CryptoObject01.R/G/B/A`, `CryptoObject02.R/G/B/A`: 6 rank pairs, where R and B hold IDs and G and A hold coverage ([channel layout](https://cryptomatte-api.readthedocs.io/en/latest/code-ref/cryptomatte.html)). All crypto channels are 32-bit FLOAT, never HALF. Compression ZIP; never lossy (no DWAA/DWAB/B44).

**IDs.** Each object name is hashed with MurmurHash3\_x86\_32, seed 0, over its UTF-8 bytes. The float stored in pixels uses the spec's conversion: if the exponent bits are all 0 or all 1, flip bit 23, then reinterpret the 32 bits as float32. Object names must be unique and are frozen once exported.

**Metadata.** Header attributes under `cryptomatte/<key>/` where key is the first 7 hex digits of the hash of the layer name, with `name`, `hash` = `MurmurHash3_32`, `conversion` = `uint32_to_float32`, and `manifest` = JSON mapping each object name to its raw 8-digit hex hash, as in [Blender's implementation](https://projects.blender.org/archive/blender-archive/commit/47c77cd89c37595c5deeb00a9235d88c460ce356). Port the hash and conversion from the [Psyop reference](https://github.com/devernay/Cryptomatte) (BSD-3).

**Coverage.** Per object, coverage at plate resolution comes from (a) sigmoid of upscaled logits, (b) the cleaned mask with a 1 px anti-aliased edge, or (c) the rasterized splines (artist option, default a). Holdouts are subtracted. Overlaps resolve front to back by layer order: each object's coverage is limited to what the objects in front leave uncovered. Per pixel, sort (id, coverage) by coverage, keep the top 6, write in rank order.

**Windows.** Data window, display window, and pixel aspect copied from the plate frame.

**Acceptance.** A pure-Python decoder in tests rebuilds each object's matte from the file and matches the source coverage within 1e-6. Manual: every object is pickable by name in Nuke's Cryptomatte gizmo.

### 10.2 Per-object alpha

One sequence per object: `{shot}_{object}.{frame:04d}.exr`, single channel `A`, HALF, ZIP, holdouts applied, coverage source as in 10.1, plate windows preserved. Optional 16-bit PNG for editorial.

### 10.3 `.rbj` spline file

One JSON file per export holding all objects. Coordinates are plate pixels measured from the plate's top-left corner, y down: the plate covers 0 to width by 0 to height and pixel (i, j) is centred on (i + 0.5, j + 0.5), as in Nuke and Silhouette (decision 0011). Handles are absolute positions. RotoBridge consumes the same file; if the RotoBridge spec differs, an adapter maps it and this schema stays the app's contract.

```json
{
  "rbj_version": 1,
  "source": {"app": "sam3roto", "app_version": "1.0.0", "model": "sam3.1"},
  "plate": {"width": 2048, "height": 1152, "pixel_aspect": 1.0, "first": 1001, "last": 1120, "fps": 24.0},
  "coords": "pixels_top_left_y_down",
  "layers": [
    {"id": "obj_0001", "name": "car_1", "color": "#E8743B", "order": 1,
     "shapes": [
       {"id": "obj_0001_s0", "kind": "bezier", "closed": true, "mode": "add",
        "point_count": 18, "first": 1001, "last": 1120,
        "keys": [
          {"frame": 1001, "points": [[812.5, 433.0, 801.2, 440.1, 823.8, 425.9], "..."]}
        ]}
     ]}
  ]
}
```

Each point is `[x, y, in_x, in_y, out_x, out_y]`. Holes have `"mode": "subtract"`. A JSON Schema lives at `schemas/rbj_v1.schema.json` and every written file is validated against it.

### 10.4 Nuke `.nk` Roto script

The app writes `{shot}.nk` next to the `.rbj` (decision 0011, project owner 2026-10-14): a Nuke script the artist opens, imports (File > Import Script) or pastes, with nothing installed in Nuke. It is generated from the validated `.rbj` document in the Roto serialisation format of the [NDK guide](https://learn.foundry.com/nuke/developers/16.0/ndkdevguide/advanced/rotoformat.html).

- **One Roto node per object**, named after the object, tile colour and shape overlay colour from the object colour, output alpha, format set to the plate. Nuke's roto has no boolean subtract: the `minus` blend cuts everything drawn below it in the same node and gives negative alpha where a hole passes its outline, so each object gets its own node and a **Clamp** (alpha, 0 to 1) after it. A **Merge (max)** of all Clamps gives the combined matte.
- **Shapes:** one Bezier shape per `.rbj` shape, feather 0, a key on every kept frame with **linear** interpolation (key reduction assumes linear in-betweens; Nuke defaults to cubic). Holes use the `minus` blend mode. Shapes are stacked largest at the bottom, so a hole draws above its outline and an island inside a hole above the hole. A shape that does not span the export range gets a frame-range lifetime.
- **Coordinates:** the `.rbj` measures from the plate corner, so Nuke points are `(x, height - y)`; handles become tangents relative to their point (in handle to left tangent, out handle to right tangent).

### 10.5 Silhouette importer

A Silhouette action (`fx` Python module) that reads `.rbj` and creates a Roto node with one layer per object and Bezier shapes keyed per frame. Silhouette's scripting is built on an embedded Python `fx` module with Actions ([Scripting Guide](https://documentation.borisfx.com/wiki/sfx/index.php?title=Scripting_Guide)). Reference: Tokgan's MIT-licensed Silhouette importer (`samhodge-aiml/tokgan_silhouette_import`, linked from rotobot-nuke). Coordinate conversion follows the guide's Silhouette Coordinate System section and is locked by a round-trip test.

Automated testing: Silhouette 2026 ships an MCP server that exposes the `fx` API, including an offline mode that spawns headless Silhouette ([MCP preferences](https://borisfx.com/documentation/silhouette-2026.0/Silhouette-2026/Preferences-MCP.html)). Claude Code uses it to import a test `.rbj`, render the shapes, and compare against the source masks.

Fallback if scripting import fails on the studio's version: a direct `.fxs` writer modelled on [NukeFXSExporter](https://www.nukepedia.com/tools/python/import-export/nukefxsexporter/) (v2 backlog item 4).

## 11. UI spec

One main window, dark theme, laid out like a compositing app so Nuke and Silhouette artists feel at home. Built with PySide6 widgets; the viewer is a `QGraphicsView` on a `QOpenGLWidget` viewport.

**Layout**

| Region | Contents |
| --- | --- |
| Top toolbar | Mode switcher (Roto / 3D Object), tool buttons (Select, Add point, Remove point, Box), concept text field + Go, Splines button, Export menu |
| Left dock | Object list: color swatch, name, visibility eye, lock, stale/needs-key badges, drag to reorder layers |
| Center | Next-step guide (FR-APP-07; View > Guide hides it) above the viewer: plate or model view, mask overlay, spline overlay, prompt markers; below it the Track backward, Track both ways and Track forward buttons (propagate; owner, 2026-10-20, moved below the viewer 2026-10-21) |
| Right dock (tabs) | Object (name, holdouts, key frame, spline settings), Color (w, ev, knee, Recompute exposure, Apply; a change asks first when masks exist, marks them stale and is not an undo step, decision 0013), Shot info, Stability report, Performance (PERFORMANCE 11) |
| Bottom | Timeline: ruler with a green line under the cached frames (decision 0015), in/out handles, one coverage strip per visible object, playhead, transport |
| Status bar | Engine state, model version, GPU, performance HUD (fps, VRAM used and peak, CPU, ETA, cache; FR-PRF-07), job progress with cancel |

**Viewer behavior**

- Display: OCIO sRGB view of the plate from proxies on disk (`cache/viewer/`, half size by default, PRF-G14, made by the plate cache pass) through a RAM cache (default 4 GB, LRU). Paused and zoomed in past what the proxy holds, the frame at full resolution replaces it (decision 0015).
- A click waiting for its mask shows a moving ring; while SAM 3.1 loads, the guide line says the click is queued and about how long the load still takes (from the last load on this machine; decision 0015).
- Overlays: per-object fill at 35% opacity plus 1 px outline; toggle fill, outline, splines, prompts independently.
- Spline overlay: control points with IDs on hover; points flagged by the drift guard draw in the warning color.
- Zoom and pan: mouse wheel, middle drag, F to fit, 1:1 with `Home`. Coordinates shown in plate pixels.
- Model view (`M`): shows the 8-bit frame SAM receives.

**Timeline strip states** (per object, per frame): tracked, anchor (user prompt), stale, empty, needs key. Clicking a strip selects the object and jumps to the frame.

**Interactions**

| Action | Input | Result |
| --- | --- | --- |
| Pick a tool | `Q` Select, `A` Add point, `R` Remove point, `B` Box | Viewer tool |
| Select no object | `Ctrl+D`, or click empty space in the object list | The next prompt makes a new object |
| Add positive point | Add-point tool, left click | Prompt on current frame for selected object (or a new object if none selected) |
| Add negative point | Remove-point tool, or Alt + left click | Negative prompt |
| Box | Box tool, drag | Box prompt; creates an object if none selected |
| Concept | Type text, Enter | New layers for every instance found on the current frame |
| Propagate (Track) | `P` forward, `Shift+P` backward, `Ctrl+P` both, or the Track buttons below the viewer | For selected objects (all if none) within in/out |
| Cancel job | `Esc` or status-bar cancel | Stops within 2 frames |
| Set key frame | `K` on the current frame | Topology key for selected object |
| Mark re-key | `Shift+K` | Adds a re-key frame |
| Build splines | `S` | Runs the spline job for selected objects |
| Next / previous anchor | `]` / `[` | Jumps between anchor frames |
| Next flagged frame | `N` | Jumps to the next stale or needs-key frame |
| Play / step | `Space`, `Left` / `Right` | Plays cached proxies |
| Undo / redo | `Ctrl+Z` / `Ctrl+Shift+Z` | See below |

**Undo model (decision 0012).** A `QUndoStack` per open project, in memory only (closing the project clears it), limit 100 steps, holds commands for prompts, layer operations, settings, and propagation jobs (a cancelled job too: the frames it finished are one step). Undoing a prompt appends a `remove` line to the prompt log and hides the mask version it wrote, so the version before it shows again (`job.undo`); redoing it appends the same prompt again as a new line and shows the version again (`job.redo`). Undoing a propagation hides the mask versions that job wrote; redo is instant. Hidden versions are deleted once they can no longer be redone (`job.discard`). Undo and redo wait while a job runs (cancel it first). Undo never deletes files on disk outside `masks.sqlite` versions.

**Menus.** File: New project (a location and a name, default the shot's name; it makes `<location>/<name>/<name>.s3r`, decision 0016), Open project (the `.s3r` file), Open recent (the last 10 projects opened on this machine, kept in `%LOCALAPPDATA%\SAM3Roto\recent_projects.json`; a project that is gone can be taken off the list; owner, 2026-10-21; FR-PRJ-04), Quit. Edit: Undo, Redo, Deselect object. Track: the three directions, Cancel job. View: model view, overlays, guide, fit, frames, in/out. Help: Preflight check, Weights setup.

**Dialogs.** New project (plate pattern, range preview, RGB source), Weights setup (decision 0014: three steps; 1. get the file: the Hugging Face page opens in the browser, an account and Meta's approval are needed; 2. put it in place: Choose file copies it in with progress, cancel and the hash checked, Install from Downloads when it is there, or Open folder to move it in by hand; 3. the file is checked as soon as the dialog is active again, then Next; no download in the app, which stays offline), Export (type, range, objects, coverage source, naming template, destination), Preferences (machine paths: cache root, compile cache; everything performance-related lives in the Performance tab, PERFORMANCE 11).

## 12. Non-functional requirements

UI responsiveness targets are fixed now; model-dependent targets are provisional until M0 measures the real GPU. No inference speed is promised before M0.

| ID | Requirement | Target | Status |
| --- | --- | --- | --- |
| NFR-01 | UI main thread never blocks | No event-loop stall over 100 ms (watchdog logs violations in dev builds) | Fixed |
| NFR-02 | Viewer playback from proxy cache | 24 fps at 2K once cached | Fixed |
| NFR-03 | Single-frame prompt preview | Measured in M0; provisional goal under 1 s after session open | Provisional |
| NFR-04 | Propagation throughput | Measured in M0 per GPU, objects, resolution; shown live as fps | Provisional |
| NFR-05 | Spline solve throughput | At least 10 frames/s per shape of 32 points on a modern 8-core CPU | Fixed, verified in M5 |
| NFR-06 | Max shot size supported | 4K, 500 frames, 32 objects (with chunking); longer shots get a warning at import (decision 0006) | Fixed, verified in M3 |
| NFR-07 | App cold start to usable window | Under 10 s, model loading continues in the background | Fixed |
| NFR-08 | Crash safety | Kill the engine or the app at any moment: reopen loses at most the in-flight frame | Fixed, tested |
| NFR-09 | Determinism | Same inputs + same model + same GPU: masks IoU at least 0.999 between runs | Fixed, tested |
| NFR-10 | Offline | No network calls at runtime; enforced by a test that blocks sockets | Fixed |
| NFR-11 | Disk use | Cache size shown in Preferences; "Clear caches" never touches masks or prompts | Fixed |

**Logging.** JSON-lines logs in `%LOCALAPPDATA%\SAM3Roto\logs` and per project in `logs/`, rotating at 10 files of 10 MB. Every RPC request, job start and end, and error is logged with timings. No plate pixels or prompts text beyond what's in the project are written to logs.

**Autosave.** After every command and every 60 s while dirty. A lock file prevents two app instances from opening the same project.

**Accessibility and ergonomics.** All tools reachable from the keyboard; overlay colors from a palette distinguishable for common color-vision deficiencies; UI scales with Windows display scaling (125% to 200%).

## 13. Packaging and deployment (Inno Setup)

The app ships as an Inno Setup 6 installer that lays down a fully pre-built Python runtime with every package already installed. Nothing is pip-installed on the artist's machine, so installs are fast, offline, and identical everywhere. PyInstaller is not used: freezing CUDA PyTorch is fragile and hard to patch.

**Build pipeline (`tools/build_installer.ps1`, run on a clean Windows build machine)**

1. Download a pinned python-build-standalone CPython 3.12 (install\_only) and verify its SHA-256.
2. Install the locked dependency set into that runtime's own site-packages: `uv pip install --python build\python\python.exe -r requirements.lock` (exported from `uv.lock`, hashes required).
3. Install the app wheel and the pinned `sam3` wheel built from the chosen commit.
4. Prune: tests, `__pycache__`, docs, unused CUDA libs only if verified safe. Precompile `.pyc`.
5. Smoke test with the built runtime: import every module, open a 5-frame synthetic project, write one Cryptomatte frame (GPU optional).
6. Run `ISCC.exe installer\sam3roto.iss` to produce `SAM3Roto-Setup-<version>.exe`.

**Dependency notes**

- Use `opencv-python-headless`, not `opencv-python`: the full build bundles its own Qt plugins, which conflict with PySide6.
- PyTorch pinned to the cu128 build; `triton-windows` pinned to the matching version.
- `pycocotools` ships Windows wheels and is already a sam3 dependency.
- OpenImageIO and OpenColorIO from their PyPI wheels (`OpenImageIO`, `opencolorio`).

**`sam3roto.iss` requirements**

| Setting | Value |
| --- | --- |
| `AppId` | Fixed GUID, never changed (upgrades replace in place) |
| `AppVersion` | From `pyproject.toml` at build time |
| `DefaultDirName` | `{autopf}\SAM3Roto` |
| `PrivilegesRequired` | `admin`, with `PrivilegesRequiredOverridesAllowed=dialog` so a per-user install to `{localappdata}` is possible without IT |
| `ArchitecturesAllowed` / `ArchitecturesInstallIn64BitMode` | `x64compatible` |
| `Compression` / `SolidCompression` | `lzma2/ultra64`, `yes` |
| `DiskSpanning` | Enabled if the payload exceeds Inno's single-file size limit (check in M7) |
| `CloseApplications` | `yes` (closes a running app before upgrade) |
| `SignTool` | Internal code-signing cert, if one exists |
| `LicenseFile` | App license + SAM License + third-party notices |
| `MinVersion` | Windows 10 |

**Components and tasks**

- Core app (required): runtime, app, launcher shortcuts (Start menu; desktop optional). The shortcut runs `{app}\python\pythonw.exe -m sam3roto` with the app icon.
- Silhouette integration (optional task): copies the action to a scripts folder chosen on an installer page (default the studio's shared path).
- 3D Object mode (optional component, v1.1): the separate 3D runtime `{app}\runtime3d\` (PRD_3D 12). Its weights ship in `SAM3Roto-Weights-sam3d.exe`.
- Post-install: launches the preflight check if the user ticks "Run SAM 3 Roto".

**Model weights.** Not inside the app installer and no weights installer (decision 0014, owner 2026-10-20: "user will need to download and place the file manually, as instructed"). Each artist downloads `sam3.1_multiplex.pt` from `facebook/sam3.1` on Hugging Face (an account and Meta's manual approval needed) and Weights setup puts it into `%LOCALAPPDATA%\SAM3Roto\models` (copy with hash check, or moved in by hand). The SAM License ships with the app. No shared read-only path and no download in the app in v1. The app verifies SHA-256 on every launch (cached by file size and mtime).

**Uninstall and upgrade.** Uninstall removes `{app}` and host-integration blocks. It leaves models, logs, and projects unless "Remove models and logs" is ticked. Upgrades install over the old version via the fixed `AppId`; projects open in newer versions through migrations, never the reverse.

## 14. Test strategy

The spline module is tested without SAM, on synthetic shots with known ground truth, so stability is proven by numbers rather than by eye. Tests are marked by what they need, and CI runs everything that needs no GPU or host app.

| Marker | Needs | Runs where |
| --- | --- | --- |
| (none) | CPU only | CI (GitHub Actions `windows-latest`) on every push |
| `gpu` | NVIDIA GPU + weights | Developer machine, before merging a milestone |
| `nuke` | Nuke license, `nuke -t` | Developer machine |
| `silhouette` | Silhouette 2026 MCP server (offline mode) | Developer machine |
| `slow` | Long synthetic or real shots | Nightly or before release |

**Synthetic shot generator (`tools/make_synthetic.py`)** writes linear EXR sequences plus ground truth:

- A textured shape (star, blob, car silhouette) over a textured background, so optical flow has features.
- Ground-truth masks, and ground-truth material points: points fixed to the object's texture whose positions are known every frame.
- Motions: static (locked off), translate, rotate 1 degree per frame, scale, non-rigid wobble, partial occlusion, object entering frame.
- A "SAM-like" noise mode: 1 to 2 px random boundary jitter per frame and occasional small holes, to test cleanup and stability without the model.
- Bright highlights up to 50.0 linear and dark plates down to 0.01, to test the color transform.

**Spline stability tests (the most important tests in the repo)**

- Static shape with SAM-like noise: p95 tangential slide below `static_slide_p95`.
- Rotating shape: slide measured against ground-truth material points below `rotate_slide_p95`; no point-count change.
- Fit IoU above 0.95 mean on all motions.
- Re-key alignment: a refit frame never changes point order (cyclic shift test).

Thresholds live in `tests/thresholds.toml`, set in M0 from these tests and then only tightened, never loosened, without a written reason in the changelog.

**Golden-file tests**

- Color transform: fixed EXR in, expected uint8 PNG out, tolerance 1/255.
- Cryptomatte: write a 3-object frame, decode with the test decoder, compare coverage within 1e-6; check header keys and FLOAT channel types.
- `.rbj`: schema validation plus a stable snapshot of a synthetic export.
- Project migration: v1 fixtures load in every later version.

**Host round-trip tests**

- Nuke (`nuke -t`): load the `.nk` written for a synthetic export, render each object's Clamp, compare with the source spline raster (IoU at least 0.99, y-flip check on an asymmetric shape, a hole, linear in-betweens, lifetime).
- Silhouette (MCP offline): same comparison through Silhouette's renderer.

**GPU tests**

- Engine opens a session on a 20-frame synthetic shot, propagates a click prompt, IoU with ground truth at least 0.9.
- Chunked propagation equals unchunked within IoU 0.98 on overlap frames.
- OOM path: forced small `chunk_len` and a simulated OOM produce `E_OOM` handling without a crash.

**Real-shot acceptance (manual, before v1.0).** Three pilot shots chosen by the team: hard-surface object, person, and a multi-instance partition shot. Each is cut out, exported, and opened in Nuke and Silhouette by an artist, with notes logged in `docs/pilot.md`.

## 15. Milestones

Realistic total: 50 to 75 focused working days for one developer with Claude Code, roughly 10 to 15 weeks full-time or longer part-time. The spline work (M5) is the largest risk and the largest estimate. Because it is tested on synthetic shots, it can start right after M1 in parallel with the UI.

| Milestone | Deliverables | Exit criteria | Effort (days) |
| --- | --- | --- | --- |
| M0 Spike | Repo scaffold, `uv` env on Windows, color transform, SAM 3.1 script on a real 2K EXR shot, `docs/sam3_api_notes.md`, synthetic generator v1, thresholds set | Masks for a 100-frame real shot; fps and peak VRAM recorded on the lowest team GPU; all API calls documented | 4 to 6 |
| M1 Engine and store | Engine process, RPC, `SamAdapter`, `masks.sqlite`, prompt log, chunking, cancel, CLI client | CLI drives open, prompt, propagate, cancel on a real shot; crash-safety test passes | 6 to 9 |
| M2 UI shell | Main window, viewer with OCIO, model view, timeline strips, click and box tools, propagate, corrections, undo, autosave, preflight | An artist cuts out one object with corrections, entirely in the app | 9 to 13 |
| M3 Partition and layers | Concept prompts, multi-object flows, merge, split, holdouts, layer order, anchors | A crowd or traffic shot partitioned into stable layers; NFR-06 verified | 4 to 6 |
| M4 Cryptomatte and alpha | Cryptomatte writer, alpha writer, export dialog, export manifest | Decoder test passes; all layers pickable in Nuke's gizmo | 3 to 5 |
| M5 Stable splines | Cleanup, contour tracks, key fit, flow, solver, re-key, smoothing, key reduction, metrics, stability report UI | All stability tests pass on synthetic shots; acceptable on 2 real shots | 12 to 18 |
| M6 Host importers | `.rbj` writer + schema, Nuke `.nk` writer, Silhouette importer, round-trip tests | Round-trip IoU at least 0.99 in both hosts; artist edits imported roto without cleanup | 6 to 9 |
| M7 Installer | Build script, `sam3roto.iss`, host-integration tasks, uninstall (no weights package: decision 0014) | Clean install, upgrade, and uninstall on a fresh workstation by a non-developer | 3 to 5 |
| M8 Pilot and hardening | Three pilot shots, fixes, docs, v1.0 tag | Pilot notes closed or moved to v2 | 4 to 6 |
| M9 Performance controls (v1.1) | `sam3roto.perf` schema, presets, settings storage, snapshot, estimator, Performance tab and HUD, `engine.capabilities` / `configure` / `release_gpu`, GPU arbiter, benchmark, RTX 5090 profile | All `FR-PRF-*` tests pass; estimator within 10 percent of measured peaks on the 5090 | 5 to 8 |
| C0 to C5 3D Object mode (v1.1) | See `docs/PRD_3D.md` section 14 | See PRD_3D 14 | 26 to 42 |

**Order and parallelism**

1. M0, then M1 (everything depends on them).
2. M2 and M5 in parallel (M5 needs only store and synthetic shots).
3. M3 after M2; M4 after M3.
4. M6 after M5; M7 can start any time after M2; M8 last.
5. M9: schema, presets, estimator and storage are CPU work and can start any time; engine wiring after B3, Performance tab with M2.
6. Phase C (3D): C0 runs on the 5090 in its own runtime and does not block Roto; C1 is CPU work; C2 to C5 after C0 passes. The 3D mode reuses M1 (engine), M2 (viewer, timeline) and M9 (performance).

**Estimate assumptions.** Estimates assume no blocking surprises in the SAM 3.1 Windows install, Nuke and Silhouette licenses available on the dev machine, and test plates on hand by M0. Add 20% if the spline stability thresholds need a learned point tracker (CoTracker3) instead of DIS flow.

## 16. Risks and open decisions

The two risks most likely to move the schedule are spline stability on real footage and the SAM 3.1 install on Windows; both are attacked first (M0 and early M5).

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Splines still swim on real footage (motion blur, low texture) | Medium | High | Synthetic gates first; inside/outside flow weighting; re-key frames; CoTracker3 upgrade path |
| SAM 3.1 Windows install breaks (CUDA, Triton, upstream changes) | Medium | High | Pin commit and wheels; adapter layer; M0 spike before any UI work |
| VRAM too small for long or 4K shots | Medium | Medium | Long-edge cap, chunking, OOM retry, fewer objects per job |
| Mask edges too hard for final comp | High | Medium | v1 positioned for hard-surface and garbage roto + editable splines; v2 matting refine |
| SAM API differs from README examples | Medium | Low | All calls behind `SamAdapter`; documented in M0 |
| Silhouette scripting coordinate or version quirks | Medium | Medium | MIT reference importer; MCP round-trip tests; `.fxs` fallback |
| Plates not truly linear sRGB | Low | Medium | Shot info shows stats; v2 OCIO input transforms |
| Inno payload too large for a single file | Medium | Low | DiskSpanning (the weights are never in the installer) |
| Gated weights unavailable to an artist (Meta approves each request by hand) | Medium | High | Weights setup installs any copy of the file (Choose file), so a copy from a colleague or a studio share works too (decision 0014) |
| License misuse (GPL code copied, NC models) | Low | High | Rules in CLAUDE.md; dependency license check in CI (`pip-licenses`) |
| 3D stack does not build on Windows for the RTX 5090 | High | High (3D mode only) | C0 spike first; WSL2 worker fallback (PRD_3D 15); Roto unaffected |
| Artists pick settings that run out of VRAM | Medium | Medium | VRAM estimator gate, presets, OOM fallback policy (PERFORMANCE) |

**Open decisions (needed by the milestone shown)**

- [x] Lowest GPU and VRAM on artist workstations (M0): RTX 5090, 32 GB (2026-10-12). Enables the LTX matte pass, decision 0004
- [ ] Three real test plates with permission to use internally (M0)
- [ ] Nuke version in use (M6)
- [ ] Silhouette version in use, and whether 2026 with MCP is available on the dev machine (M6)
- [ ] Are any plates ACEScg labelled as sRGB? (M0)
- [ ] How are overscan plates handled: crop to display window or keep data window? (M4)
- [ ] Does RotoBridge's `.rbj` spec already exist? If so, reconcile with section 10.3 (M6)
- [ ] Internal share path for installers (M7; weights: decision 0014)
- [ ] Internal code-signing certificate available? (M7)
- [ ] Per-machine (admin) or per-user installs as the studio default (M7)
- [ ] Pilot artist(s) and dates (M8)
- [x] Sign off decision 0005: two modes, separate 3D runtime, performance schema, license exclusions (C0): accepted 2026-10-13
- [ ] 3D open decisions in PRD_3D 15 (C0 to C5)

## 17. Appendix

### 17.1 Repo layout

```
sam3roto/
  CLAUDE.md
  docs/                  PRD.md (this file), PRD_3D.md, PERFORMANCE.md, sam3_api_notes.md, sam3d_api_notes.md, pilot.md, decisions/
  schemas/               rbj_v1.schema.json, project_v1.schema.json
  src/sam3roto/
    core/ store/ io/ rpc/ engine/ splines/ export/ ui/ perf/ recon/ engine3d/
  third_party/patches/   vendored patches for MV-SAM3D / sam3d_objects (PRD_3D 7)
  hosts/
    silhouette/sam3roto_sfx/
  tools/                 make_synthetic.py, build_installer.ps1, build_runtime3d.ps1, decode_crypto.py
  installer/             sam3roto.iss, assets/
  tests/                 unit/, golden/, gpu/, hosts/, thresholds.toml
  pyproject.toml  uv.lock  CHANGELOG.md
```

### 17.2 Claude Code working agreement

1. Work one milestone at a time on a branch named `m<N>-<topic>`; do not start the next until its exit criteria pass.
2. This PRD is the source of truth. If something here is wrong or impossible, write a short note in `docs/decisions/` and ask before deviating.
3. Write tests first for `splines`, `export`, `io.model_input`, and `store`. Every FR and NFR touched gets a test that names its ID.
4. Never change a file format without bumping its version and adding a migration and a fixture.
5. Ask before adding a dependency; record its license. No GPL code copied into `src/`; no non-commercial models without written approval.
6. Keep the UI thread free: anything over 50 ms goes to a worker.
7. Keep `CHANGELOG.md` and `docs/sam3_api_notes.md` current.
8. Run `ruff`, `pyright`, and the non-GPU test suite before every commit; run `-m gpu` before merging a milestone.
9. No em dashes in user-facing strings or docs.

### 17.3 Glossary

| Term | Meaning |
| --- | --- |
| Anchor | A frame where the artist prompted an object; propagation never overwrites it |
| Concept prompt | A text phrase that makes SAM 3.1 find every matching instance |
| Partition | Splitting a shot into one tracked layer per instance |
| Model frames | The 8-bit sRGB frames SAM receives, built by section 6 |
| Key frame (topology) | Frame where a shape's points are fitted; tracked from there |
| Re-key frame | Artist-marked frame where topology is refitted and aligned |
| Tangential slide | Point movement along the outline, the measure of "rotating" splines |
| `.rbj` | The JSON spline interchange file shared with RotoBridge |

### 17.4 Sources

- [facebookresearch/sam3 README](https://github.com/facebookresearch/sam3)
- [SAM 3.1 release notes](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)
- [sam3 CUDA-only issue #164](https://github.com/facebookresearch/sam3/issues/164)
- [ROAM paper, covering Agarwala et al. and Roto++](https://arxiv.org/pdf/1612.01495)
- [Cryptomatte channel layout (cryptomatte-api)](https://cryptomatte-api.readthedocs.io/en/latest/code-ref/cryptomatte.html)
- [Cryptomatte metadata (cryptomatte-api)](https://cryptomatte-api.readthedocs.io/en/latest/code-ref/metadata.html)
- [Blender Cycles Cryptomatte metadata commit](https://projects.blender.org/archive/blender-archive/commit/47c77cd89c37595c5deeb00a9235d88c460ce356)
- [Psyop Cryptomatte spec and Nuke plugin](https://github.com/devernay/Cryptomatte)
- [rotobot-nuke (MIT)](https://pypi.org/project/rotobot-nuke/)
- [Silhouette Scripting Guide](https://documentation.borisfx.com/wiki/sfx/index.php?title=Scripting_Guide)
- [Silhouette 2026 MCP preferences](https://borisfx.com/documentation/silhouette-2026.0/Silhouette-2026/Preferences-MCP.html)
- [NukeFXSExporter](https://www.nukepedia.com/tools/python/import-export/nukefxsexporter/)
- [Sammie-Roto 2](https://github.com/Zarxrax/Sammie-Roto-2)
- [CoTracker3](https://github.com/facebookresearch/co-tracker)
