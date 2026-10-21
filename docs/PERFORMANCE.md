# SAM 3 Roto: Performance Controls Spec v1.0

Oct 13, 2026 · @Shannon

Companion to `docs/PRD.md` (Roto mode) and `docs/PRD_3D.md` (3D Object mode). It specifies every control an artist or TD can use to trade speed, VRAM, disk and quality in both modes, how those controls are stored and applied, and how the app keeps an artist from walking into an out-of-memory crash. Where this document and the PRD disagree on a performance setting, this document wins.

Requirement IDs: `FR-PRF-*` for behavior, `PRF-*` for individual controls. Tests name the ID they cover.

## 1. Principles

1. **Presets first, knobs second.** Artists pick Quality, Balanced, Fast or Low VRAM per mode. Every knob is still reachable under Advanced, and editing one turns the preset into "Custom".
2. **One schema, generated UI.** Every control is declared once in `sam3roto.perf` (label, help text, type, range, default per preset, apply scope, storage level, which worker reads it). The Performance panel, CLI flags, RPC payloads and docs table are generated from that schema. Adding a control is one edit.
3. **Never let a setting crash the GPU process.** Before any GPU job, the VRAM estimator checks the effective settings against the card. Over budget, the app proposes the nearest preset that fits instead of starting the job.
4. **Output-affecting vs speed-only.** A setting that can change the result (thresholds, steps, seed, view count) is stored in the project and recorded with every job. A setting that only changes speed or memory (compile, cache size, threads) is stored per machine. This keeps NFR-09 determinism meaningful: same inputs, same output-affecting settings, same model, same GPU.
5. **Measured, not guessed.** Defaults and preset values are provisional until the M0 spike (roto) and the C0 spike (3D) measure them on the RTX 5090. Measurements live in `src/sam3roto/perf/profiles/` and only change with a changelog note.
6. **Unsupported means disabled with a reason.** Each worker reports its capabilities (GPU architecture, VRAM, installed kernels). Controls the hardware or install cannot use are greyed out with a one-line reason (for example "FlashAttention 3 needs a Hopper GPU").

## 2. Where controls live

| Level | File | Holds | Example |
| --- | --- | --- | --- |
| Machine | `%LOCALAPPDATA%\SAM3Roto\settings.toml` | Speed-only settings, preset choice per mode, GPU profile, cache locations | `torch.compile`, proxy cache size, GPU residency |
| Project | the project file's `performance` block (`<name>.s3r`) | Output-affecting settings for that shot | concept score threshold, chunk length, 3D steps, seed |
| Job | `masks.sqlite` `jobs.params` and `recon/.../recon_manifest.json` | Full effective snapshot (machine + project) at job start | everything, plus app, model and driver versions |

Rules:

- A job snapshot is written before the job starts and never edited. Undo, export manifests and bug reports read it.
- Machine settings carry a schema version and migrate like project files (working agreement 3).
- A project opened on a different machine keeps its output-affecting settings; speed-only settings come from the new machine.
- Unknown keys from a newer app version are preserved on save, never dropped.

## 3. Apply scopes

| Tag | Meaning | UI behavior |
| --- | --- | --- |
| `live` | Takes effect immediately | No prompt |
| `next_job` | Read at the start of the next GPU or CPU job | Small "applies to next run" note |
| `restart` | Needs the GPU worker restarted (model rebuilt) | Banner "Restart engine to apply" with a button; restart is safe because crash recovery (FR-APP-02) already reloads state. Never restarts during a running job |

## 4. Functional requirements

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-PRF-01 | Per-mode preset selector: Quality, Balanced (default), Fast, Low VRAM, Custom | Selecting a preset sets every control to the preset value; editing any control shows Custom | Must |
| FR-PRF-02 | Performance panel generated from the `sam3roto.perf` schema | Every schema field appears once, grouped, with label, help tooltip, range, apply tag; offscreen Qt test enumerates fields | Must |
| FR-PRF-03 | Capability gating | Worker `engine.capabilities` result disables unsupported controls with a reason string | Must |
| FR-PRF-04 | VRAM budget bar and preflight check | Bar shows estimated peak vs card VRAM minus reserve; a job predicted over budget is blocked with "Switch to <preset>" and "Run anyway" | Must |
| FR-PRF-05 | Apply scopes | `restart` controls queue a restart banner; `next_job` controls never affect a running job | Must |
| FR-PRF-06 | Job settings snapshot | Every GPU and CPU job stores the full effective settings; export manifests include the snapshot hash | Must |
| FR-PRF-07 | Performance HUD in the status bar | fps (or steps/s), VRAM used and peak, CPU %, ETA, cache disk use; updates at most 4 times per second | Must |
| FR-PRF-08 | Benchmark this machine | Runs the synthetic roto benchmark and the 3D example benchmark, writes a machine profile, refits the VRAM estimator, and offers to update Balanced; cancellable; under 5 minutes | Should |
| FR-PRF-09 | Reset to preset, per group and global | One click restores preset values; Custom flag clears | Must |
| FR-PRF-10 | Perf log | `logs/perf.jsonl` per project: one line per job with settings hash, wall time, fps or steps/s, peak VRAM, peak RAM | Must |
| FR-PRF-11 | CLI parity | `sam3roto-cli` accepts `--preset` and `--set key=value` for every schema field | Should |
| FR-PRF-12 | OOM recovery policy | On CUDA OOM the worker applies the control's documented fallback (section 6, 7, 8) once, logs it, and reports `E_OOM` if it still fails | Must |

## 5. Shared controls (both modes)

| ID | Control | Balanced default | Range | Apply | Level | Effect and notes |
| --- | --- | --- | --- | --- | --- | --- |
| PRF-G01 | GPU device | First CUDA device | Any CUDA device | `restart` | Machine | For workstations with two cards; pins the worker with `CUDA_VISIBLE_DEVICES` |
| PRF-G02 | GPU residency | Exclusive | Exclusive, Keep loaded, Unload when idle | `live` | Machine | Exclusive: only one GPU worker (roto engine, matte pass, 3D worker) holds weights at a time; the arbiter asks the idle one to release before the next job. Keep loaded: no swap delay, needs about 48 GB. Unload when idle: release after PRF-G03 |
| PRF-G03 | Idle unload timeout | 10 min | 1 to 120 min | `live` | Machine | Used by "Unload when idle" |
| PRF-G04 | VRAM reserve | 1.5 GB | 0.5 to 6 GB | `live` | Machine | Headroom the estimator keeps free for the desktop, viewer and driver. Enforced (decision 0006 item 6): at start the GPU worker caps PyTorch at the free memory minus the reserve, so running out is a clean out-of-memory error, never a spill into system RAM (Windows driver, measured in M0). A change applies at the next engine start |
| PRF-G05 | Allocator expandable segments | On | On, Off | `restart` | Machine | Sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; reduces fragmentation OOMs on long jobs |
| PRF-G06 | torch.compile | Off until M0/C0 measure a gain on Windows | On, Off | `restart` | Machine | Needs `triton-windows`. SAM 3.1 documents about 2x from compile. First run per setting pays a compile cost |
| PRF-G07 | Compile warm-up at engine start | Off | On, Off | `restart` | Machine | Pays the compile cost at startup instead of on the first prompt |
| PRF-G08 | Compile cache folder | `%LOCALAPPDATA%\SAM3Roto\compile_cache` | Any local path | `restart` | Machine | `TORCHINDUCTOR_CACHE_DIR`; keeps compiled kernels across sessions |
| PRF-G09 | Cache root | Project folder `cache/` | Any local path | `next_job` | Machine | Point model frames, flow and proxies at a fast NVMe drive |
| PRF-G10 | Cache size limit | 50 GB | 5 to 2000 GB | `live` | Machine | LRU eviction of model frames, flow and proxies only; never masks, prompts, splines or reconstructions (NFR-11) |
| PRF-G11 | CPU worker processes | cores minus 2, max 8 | 1 to cores | `next_job` | Machine | Process pool for spline solves, view scoring and exports; BLAS stays at 1 thread per process (see HANDOFF, BLAS threading) |
| PRF-G12 | Frame loader threads | 4 | 1 to 16 | `live` | Machine | EXR and image decode for the viewer |
| PRF-G13 | Viewer proxy RAM | 4 GB | 1 to 64 GB | `live` | Machine | NFR-02 playback cache |
| PRF-G14 | Viewer proxy resolution | Half | Full, Half, Quarter | `live` | Machine | Half quadruples how many frames fit in the proxy cache; the plate cache pass writes proxies at this size to `cache/viewer/` (decision 0015) |
| PRF-G15 | Overlay redraw rate | 30 Hz | 5 to 60 Hz | `live` | Machine | Throttles mask and spline overlay repaints while masks stream in |

## 6. Roto mode controls

### 6.1 Tracking engine (SAM 3.1)

Verified against upstream `sam3/model_builder.py` at the pinned commit `0570b3a`: `build_sam3_multiplex_video_predictor(checkpoint_path, compile, warm_up, max_num_objects=16, multiplex_count=16, use_fa3=True, async_loading_frames=True)`; the tracker runs at a fixed internal `image_size=1008`. The builder hardcodes the detector settings (PRF-R10 to R13, R16); the engine sets them as model attributes after build (verified in B3). Exact names and measurements: `docs/sam3_api_notes.md`.

| ID | Control | Balanced default | Range | Apply | Level | Effect and notes |
| --- | --- | --- | --- | --- | --- | --- |
| PRF-R01 | Model-frame long edge | 2048 px | 1024 to plate size | `next_job` | Project | PRD 6 step 5. The model itself works at 1008 px internally, so this mostly changes decode time, disk use and mask resolution before cleanup, not GPU compute. Set when the project is created and fixed after it (decision 0013 item 5) |
| PRF-R02 | Chunk length | 200 frames | 40 to 500 | `next_job` | Project | PRD 7 chunking. The artist's ceiling: the engine uses the longest window up to it that the VRAM estimator says fits (decision 0006 item 4). Longer chunks keep memory context longer and use more VRAM (about 10 MB per frame per object on top of the model, measured in M0). OOM fallback: halve once |
| PRF-R03 | Chunk overlap | 10 frames | 4 to 32 | `next_job` | Project | Seeding overlap between chunks |
| PRF-R04 | Max objects per session | 16 | 1 to 128 | `restart` | Project | `max_num_objects`. VRAM grows with tracked objects. With more objects than this, the engine runs objects in groups (each group is its own pass over the range) |
| PRF-R05 | Multiplex bucket size | 16 | 4 to 32 | `restart` | Machine | `multiplex_count`, SAM 3.1 Object Multiplex. Objects are processed jointly per bucket; tune only with the benchmark |
| PRF-R06 | Async frame loading | On | On, Off | `restart` | Machine | `async_loading_frames`; off only for debugging |
| PRF-R07 | FlashAttention 3 | Off (forced) | On, Off | `restart` | Machine | `use_fa3`. FA3 kernels target Hopper (sm_90); the RTX 5090 is Blackwell (sm_120), so this is disabled with a reason unless capabilities report support |
| PRF-R08 | Store logits | On | On, Off | `next_job` | Project | PRD 8: float16 at SAM 3.1's own 288x288, zstd (decision 0007), about 100 KB per object and frame (B3, ELOT0191). Off saves disk and write time but loses soft coverage (PRD 10.1 option a) and PRF-R09 |
| PRF-R09 | Output mask threshold | 0.5 | 0.3 to 0.7 | `next_job` | Project | SAM 3.1 ignores `default_output_prob_thresh`, so the engine applies the threshold to the logits it stores (decision 0006 item 7). Lower grows masks, higher shrinks them. Needs PRF-R08 On |
| PRF-R10 | Concept score threshold | 0.4 | 0.1 to 0.9 | `next_job` | Project | `score_threshold_detection` for concept prompts (FR-SEG-03), set on the model after build. Higher finds fewer, surer instances |
| PRF-R11 | New-object threshold | 0.65 | 0.3 to 0.95 | `next_job` | Project | `new_det_thresh` for instances entering mid-shot (FR-SEG-08), set on the model after build |
| PRF-R12 | Recondition interval | 16 frames | 0 (off) to 64 | `next_job` | Project | `recondition_every_nth_frame`, set on the model after build: how often the detector re-anchors tracks; lower is more robust on fast motion and slower |
| PRF-R13 | Hotstart delay | 15 frames | 0 to 30 | `next_job` | Project | `hotstart_delay`, set on the model after build: frames a new detection must survive before it becomes an object; reduces flicker objects in partition mode. Text propagation shows its first frame after about this many frames |
| PRF-R14 | OOM policy | Halve chunk, retry once | Halve chunk; halve chunk then split objects; fail fast | `next_job` | Machine | FR-PRF-12 |
| PRF-R15 | Mask preview streaming | Every frame | Every frame, every 2nd, every 4th | `live` | Machine | How often `mask_ready` repaints the viewer during propagation; all frames are still written |
| PRF-R16 | Detector frame batch | 4 | 1 to 16 | `next_job` | Project | `batched_grounding_batch_size`, set on the model after build: frames the concept detector processes at once (decision 0006 item 5). Upstream's 16 does not fit 20 GB; on the A4500 4 runs text propagation at 4.4 fps and 12.5 GB peak, 1 at 4.0 fps and 9.4 GB. Masks differ slightly between values (worst IoU 0.988 at 1 vs 4, B3), so it is a Project setting. Provisional until the 5090 profile |

Thresholds PRF-R09 to PRF-R13 and PRF-R16 are behavior settings, not speed settings. They sit under "Tracking behavior (advanced)" in the panel because they also change runtime (fewer objects, fewer reconditions).

### 6.2 Splines and flow (CPU)

| ID | Control | Balanced default | Range | Apply | Level | Effect and notes |
| --- | --- | --- | --- | --- | --- | --- |
| PRF-S01 | Flow quality | DIS MEDIUM | ULTRAFAST, FAST, MEDIUM | `next_job` | Project | PRD 9 stage 4.1. Affects spline stability; the stability report shows the effect. Thresholds in `tests/thresholds.toml` are gated at MEDIUM only |
| PRF-S02 | Flow cache | On | On, Off | `next_job` | Machine | PRD 8 `cache/flow/`. Flow is about 0.12 to 0.17 s per 2K frame pair; caching makes re-solves after re-key cheap |
| PRF-S03 | Precompute flow during propagation | On | On, Off | `live` | Machine | Uses idle CPU while the GPU propagates |
| PRF-S04 | Parallel shapes | PRF-G11 | 1 to PRF-G11 | `next_job` | Machine | Shapes solve in parallel processes |
| PRF-S05 | Solver max evaluations | Unlimited (scipy default, current behavior) | Unlimited, or 10 to 500 | `next_job` | Project | `least_squares(max_nfev)` in `splines/track.py`; a cap is faster with more drift-guard flags. Stability thresholds are gated at Unlimited only |
| PRF-S06 | Solve resolution | Plate | Plate, model frames | `next_job` | Project | Model frames is faster for previews; final export always solves at plate resolution |

Spline quality settings (max points, fit tolerance, key tolerance, smoothing, energy weights) stay in FR-SPL-06 and the Object tab. They are not duplicated here.

### 6.3 Matte pass (LTX-2.5 Alpha Gen, decision 0004, gated on B3a)

Built only if the B3a spike passes. Listed now so the schema has room for it.

| ID | Control | Balanced default | Range | Apply | Level | Effect and notes |
| --- | --- | --- | --- | --- | --- | --- |
| PRF-M01 | Transformer precision | Spike decides (INT8 or NVFP4) | INT8, NVFP4 | `restart` | Machine | NVFP4 is faster with about 3 GB more headroom |
| PRF-M02 | Matte chunk frames | 121 | 8n+1, 25 to 121 | `next_job` | Project | OOM fallback: next smaller 8n+1 |
| PRF-M03 | Matte max resolution | 1280x704 | multiples of 32, up to 1920x1088 | `next_job` | Project | Crops above this are downscaled then guided-upscaled |
| PRF-M04 | Seam crossfade | 8 frames | 4 to 24 | `next_job` | Project | Overlap blend between matte chunks |

## 7. 3D Object mode controls

Verified against `sam3d_objects/pipeline/inference_pipeline.py` (`run(seed, stage1_only, with_mesh_postprocess, with_texture_baking, use_vertex_color, stage1_inference_steps, stage2_inference_steps, use_stage1_distillation, use_stage2_distillation, decode_formats)`, constructor defaults `ss_inference_steps=25`, `ss_cfg_strength=7`, `slat_inference_steps=25`, `slat_cfg_strength=5`, `dtype="bfloat16"`, `rendering_engine`), `postprocessing_utils.to_glb(simplify=0.95, texture_size=1024)`, MV-SAM3D `run_inference_weighted.py` arguments, and DA3 `inference(process_res=504, ref_view_strategy="saddle_balanced", infer_gs=False)`. C0 confirms every one on Windows and records them in `docs/sam3d_api_notes.md`.

### 7.1 Views

| ID | Control | Balanced default | Range | Apply | Level | Effect and notes |
| --- | --- | --- | --- | --- | --- | --- |
| PRF-3V01 | View count | 8 | 1 to 32 | `next_job` | Project | 1 means single-view SAM 3D Objects; 2 or more uses MV-SAM3D fusion. Time and VRAM grow with views |
| PRF-3V02 | Selection method | Spread + sharpness | Even spacing; spread + sharpness; pose-aware (needs geometry) | `next_job` | Project | PRD_3D section 6 |
| PRF-3V03 | Minimum sharpness percentile | 30 | 0 to 90 | `next_job` | Project | Frames below this percentile of masked-region Laplacian variance are never picked |
| PRF-3V04 | Exclude truncated views | On | On, Off | `next_job` | Project | Skips frames whose mask touches the frame edge |
| PRF-3V05 | View image long edge | 1024 px | 512 to 2048 | `next_job` | Project | Size of the RGBA views written for reconstruction |
| PRF-3V06 | Mask edge erode | 1 px | 0 to 8 | `next_job` | Project | Removes background bleed at the silhouette, which otherwise bakes into texture |

### 7.2 Geometry (Depth Anything 3, optional)

| ID | Control | Balanced default | Range | Apply | Level | Effect and notes |
| --- | --- | --- | --- | --- | --- | --- |
| PRF-3G01 | Geometry model | DA3-BASE | Off, DA3-SMALL, DA3-BASE, DA3-LARGE, DA3-GIANT, DA3NESTED-GIANT-LARGE | `next_job` | Project | Needed for visibility weighting, pose optimization, scene merge and camera export. **LARGE, GIANT and NESTED are CC BY-NC 4.0**: hidden unless the license approval flag is set (decision 0005). SMALL and BASE are Apache 2.0 |
| PRF-3G02 | Processing resolution | 504 | 336 to 1008 (multiples of 14) | `next_job` | Project | DA3 `process_res`; MV-SAM3D examples use 756 for quality |
| PRF-3G03 | Reference view strategy | saddle_balanced | DA3's documented options | `next_job` | Project | DA3 `ref_view_strategy` |
| PRF-3G04 | Unload geometry model before reconstruction | On | On, Off | `next_job` | Machine | Always on under Exclusive residency or below 40 GB |

### 7.3 Reconstruction (SAM 3D Objects and MV-SAM3D)

| ID | Control | Balanced default | Range | Apply | Level | Effect and notes |
| --- | --- | --- | --- | --- | --- | --- |
| PRF-3R01 | Stage 1 (shape) steps | 25 | 4 to 100 | `next_job` | Project | MV-SAM3D defaults to 50 and SAM 3D Objects to 25; time is roughly linear in steps |
| PRF-3R02 | Stage 2 (texture latent) steps | 25 | 4 to 100 | `next_job` | Project | |
| PRF-3R03 | Distilled sampling | Off until C0 verifies checkpoints | Off, Stage 1, Stage 2, Both | `next_job` | Project | `use_stage1_distillation`, `use_stage2_distillation`; much faster if the shipped checkpoints include the distilled heads |
| PRF-3R04 | Shape guidance strength | 7.0 | 1 to 15 | `next_job` | Project | `ss_cfg_strength` (advanced) |
| PRF-3R05 | Texture guidance strength | 5.0 | 1 to 15 | `next_job` | Project | `slat_cfg_strength` (advanced) |
| PRF-3R06 | Seed | 42 | any int, or Random | `next_job` | Project | Recorded in the manifest so results reproduce |
| PRF-3R07 | Precision | bfloat16 | bfloat16, float16, float32 | `restart` | Machine | Pipeline `dtype`; float32 roughly doubles VRAM |
| PRF-3R08 | Attention backend | sdpa | sdpa, xformers (if installed) | `restart` | Machine | `ATTN_BACKEND`. sdpa is built into PyTorch, so flash-attn and xformers are not required |
| PRF-3R09 | Decode formats | Gaussian + mesh | Gaussian, mesh, both | `next_job` | Project | Skipping one saves decode time |
| PRF-3R10 | Draft (shape only) | Off | On, Off | `next_job` | Project | `stage1_only`: coarse shape in a fraction of the time, for checking view choice before a full run |

### 7.4 Multi-view fusion (MV-SAM3D)

| ID | Control | Balanced default | Range | Apply | Level | Effect and notes |
| --- | --- | --- | --- | --- | --- | --- |
| PRF-3F01 | Stage 1 weighting | On | On, Off | `next_job` | Project | Entropy-weighted fusion for shape (`--no_stage1_weighting` when off) |
| PRF-3F02 | Stage 1 weighting temperature | 30 | 1 to 100 | `next_job` | Project | `stage1_entropy_alpha` |
| PRF-3F03 | Stage 2 weight source | Entropy | Entropy, Visibility, Mixed | `next_job` | Project | Visibility and Mixed need geometry (PRF-3G01 not Off) |
| PRF-3F04 | Stage 2 temperatures | 30 / 30 | 1 to 100 | `next_job` | Project | `stage2_entropy_alpha`, `stage2_visibility_alpha` |
| PRF-3F05 | Mixed mode | Average, ratio 0.5 | Average or Multiply; ratio 0 to 1 | `next_job` | Project | `stage2_weight_combine_mode`, `stage2_visibility_weight_ratio` |
| PRF-3F06 | Minimum view weight | 0.001 | 0 to 0.1 | `next_job` | Project | `stage2_min_weight` |
| PRF-3F07 | Self-occlusion tolerance | 4.0 voxels | 0 to 16 | `next_job` | Project | `self_occlusion_tolerance` |
| PRF-3F08 | Pose optimization | Off | On, Off | `next_job` | Project | Aligns the object to the geometry cameras; needed for camera-aligned export. Needs geometry |
| PRF-3F09 | Pose optimization iterations / learning rate / mask erosion / optimize scale | 300 / 0.01 / 3 / Off | 50 to 2000 / 0.001 to 0.1 / 0 to 15 / On, Off | `next_job` | Project | `pose_opt_*` |

### 7.5 Mesh and texture output

| ID | Control | Balanced default | Range | Apply | Level | Effect and notes |
| --- | --- | --- | --- | --- | --- | --- |
| PRF-3M01 | Mesh postprocess | On | On, Off | `next_job` | Project | Simplify and clean. Hole filling is not available (it needs nvdiffrast and MeshFix, both excluded by decision 0005) |
| PRF-3M02 | Triangles removed by simplify | 0.95 | 0 to 0.99 | `next_job` | Project | `to_glb(simplify)`; 0.95 keeps 5 percent of faces |
| PRF-3M03 | Color output | Vertex color | Vertex color, Baked UV texture | `next_job` | Project | Baked UV texture is available only after the C0 nvdiffrast-free baker passes (decision 0005); until then the option is disabled with that reason |
| PRF-3M04 | Texture size | 1024 | 512, 1024, 2048, 4096 | `next_job` | Project | Baked texture only |
| PRF-3M05 | Bake views / iterations | 100 / upstream default | 24 to 200 / spike decides | `next_job` | Project | Render count used to bake; dominant cost of texturing |
| PRF-3M06 | Turntable preview frames | 36 at 512 px | 0 to 120, 256 to 1024 px | `next_job` | Machine | Rendered by the worker for the review panel; 0 disables |

## 8. Presets

Preset values live in `src/sam3roto/perf/presets.toml`, one table per mode. Values below are the v1.0 starting point; M0 and C0 replace the provisional ones (marked *) with measured values.

**Roto**

| Control | Quality | Balanced | Fast | Low VRAM |
| --- | --- | --- | --- | --- |
| PRF-R01 long edge | plate, max 4096 | 2048 | 1536 | 1536 |
| PRF-R02 chunk length | 300* | 200 | 200 | 80* |
| PRF-R04 max objects | 32* | 16 | 16 | 8 |
| PRF-G06 compile | On* | M0 decides | On* | Off |
| PRF-R08 store logits | On | On | Off | On |
| PRF-S01 flow | MEDIUM | MEDIUM | FAST | MEDIUM |
| PRF-S05 solver evals | Unlimited | Unlimited | 25* | Unlimited |
| PRF-G14 proxy resolution | Full | Half | Half | Half |

**3D Object**

| Control | Quality | Balanced | Fast | Low VRAM |
| --- | --- | --- | --- | --- |
| PRF-3V01 views | 12 | 8 | 4 | 4 |
| PRF-3V05 view long edge | 1536* | 1024 | 768 | 768 |
| PRF-3G01 geometry | DA3-BASE | DA3-BASE | Off | DA3-SMALL |
| PRF-3G02 process res | 756 | 504 | n/a | 336 |
| PRF-3R01 / 3R02 steps | 50 / 25 | 25 / 25 | 12 / 12 | 25 / 25 |
| PRF-3F03 stage 2 weights | Mixed | Entropy | Entropy | Entropy |
| PRF-3F08 pose optimization | On | Off | Off | Off |
| PRF-3M02 simplify | 0.9 | 0.95 | 0.97 | 0.95 |
| PRF-3M03 color | Baked UV 2048 if available, else vertex | Vertex | Vertex | Vertex |

Low VRAM always forces PRF-G02 Exclusive and PRF-3G04 On.

## 9. VRAM estimator

`sam3roto.perf.estimate` is a pure function (no torch) so it is unit-tested on CPU:

```
peak_gb = base[model, precision, compile] + sum(coeff[k] * load[k]) + reserve
```

- `load` terms. Roto: objects tracked, model-frame pixels, chunk length. 3D: views, view pixels, steps (small), geometry process_res, texture size.
- `base` and `coeff` come from `perf/profiles/<gpu_name>.toml`, written by M0, C0 and FR-PRF-08. The repo ships the RTX 5090 profile measured in the spikes.
- Without a profile for the current GPU, the bar shows "unmeasured" in grey and only hard limits apply (card VRAM minus reserve against the closest known profile scaled by VRAM).
- The estimate is checked against reality: every job logs predicted vs actual peak (`torch.cuda.max_memory_allocated` plus reserved) in `perf.jsonl`. A test fails if a profile underpredicts any recorded benchmark by more than 10 percent.

## 10. Worker RPC additions

Both GPU workers (roto `engine`, `engine3d`) implement:

| Method | Params | Result |
| --- | --- | --- |
| `engine.capabilities` | none | GPU name, compute capability, VRAM total, driver, CUDA, torch, kernels present (triton, fa3, xformers, spconv), precisions supported, compile available |
| `engine.configure` | settings dict (schema keys) | `applied`, `needs_restart`, `rejected` with reasons |
| `engine.release_gpu` | none | Frees weights and CUDA cache; used by the arbiter (PRF-G02) |

Notification `progress` gains optional fields `stage`, `step`, `steps`, `vram_gb`, `vram_peak_gb` (backward compatible; RPC schema test covers both forms).

## 11. UI

- **Performance tab** in the right dock, present in both modes. Top: mode preset dropdown, VRAM bar (estimate vs budget, green/amber/red), "Benchmark this machine", "Reset to preset". Below: generated groups (Shared, Tracking, Tracking behavior (advanced), Splines and flow, Matte pass, Views, Geometry, Reconstruction, Fusion, Mesh and texture), showing only the groups for the current mode plus Shared. Each control shows its apply tag as a small icon with tooltip.
- **Restart banner** above the viewer when `restart` settings are pending.
- **Status bar HUD** (FR-PRF-07): `12.4 fps · VRAM 18.2/31.8 GB (peak 22.0) · CPU 63% · ETA 0:42 · cache 14 GB`.
- **Preflight dialog** when a job is predicted over budget: lists the three settings contributing most to the estimate and a one-click "Use Low VRAM for this job".
- Preferences dialog keeps machine-level paths (cache root, compile cache) and links to the Performance tab for everything else.

## 12. Code layout

```
src/sam3roto/perf/
  schema.py        pydantic models + field metadata (label, help, range, apply, level, worker, preset values)
  presets.toml     preset tables per mode
  profiles/        <gpu>.toml measured coefficients (rtx_5090.toml after M0/C0)
  estimate.py      VRAM estimator (pure)
  store.py         machine settings.toml load/save/migrate; project block merge
  snapshot.py      effective settings + hash for jobs and manifests
```

`sam3roto.perf` imports only `core` (import-rules test). The UI builds widgets from `schema.py`; workers receive plain dicts through `engine.configure` and validate them with the same models.

## 13. Tests

| Test | Covers |
| --- | --- |
| Every schema field has label, help, range, apply, level, and a value in every preset | FR-PRF-01, FR-PRF-02 |
| Preset round-trip: select preset, edit, reset, equals preset | FR-PRF-09 |
| Machine settings migrate v1 to vN and preserve unknown keys | section 2 |
| Snapshot hash is stable for equal settings and changes for any output-affecting field | FR-PRF-06 |
| Estimator monotonic in each load term; within 10 percent of the shipped profile's benchmark points | FR-PRF-04, section 9 |
| Offscreen Qt: panel shows exactly the schema fields for the mode; capability gating disables FA3 on a fake sm_120 report | FR-PRF-02, FR-PRF-03 |
| Fake engine: `restart` setting queues banner, does not touch a running job | FR-PRF-05 |
| Fake engine: simulated OOM applies the policy once, then `E_OOM` | FR-PRF-12 |
| CLI `--set` parses every field type | FR-PRF-11 |
| `gpu` marker: benchmark completes in under 5 minutes on the 5090 and writes a profile | FR-PRF-08 |
