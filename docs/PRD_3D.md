# SAM 3 Roto: 3D Object Mode PRD v1.0

Oct 13, 2026 · @Shannon

Build specification for the second mode of the app: turn an image sequence or a video into a textured 3D object with SAM 3D Objects, using several frames as views through MV-SAM3D. It reuses the Roto mode's project, sequence I/O, viewer, timeline, SAM 3.1 masking engine, job system and installer. `docs/PRD.md` stays the source of truth for everything shared; this document adds the 3D mode and wins on anything 3D-specific. Performance controls for both modes are in `docs/PERFORMANCE.md`.

Requirement IDs: `FR-3D-*`, `NFR-3D-*`. Milestones: C0 to C5 (section 14).

## 1. Overview

**Problem.** Artists need quick 3D stand-ins of props, set pieces and characters from plates or reference video: for layout, shadow and reflection catchers, set extension blocking, and asset reference. Photogrammetry needs dozens of clean, overlapping photos and a static subject; most plates offer neither.

**Product.** In the same app, an artist:

1. Opens an image sequence or a video (or switches an existing Roto project to 3D Object mode).
2. Selects the object with the same click, box or concept tools as Roto mode, and propagates the mask.
3. Lets the app pick the best views (sharp, unclipped, spread around the object), or picks them by hand on the timeline.
4. Reconstructs: one view runs SAM 3D Objects; two or more views run MV-SAM3D fusion for more stable shape and texture.
5. Reviews the result in a 3D viewer and exports GLB, OBJ, a Gaussian splat PLY, and optionally the solved cameras for Nuke.

**Users.** The same compositors and roto artists, plus layout and environment artists. No Python, no terminal.

**Success criteria**

| Criterion | Target | How it is measured |
| --- | --- | --- |
| Video to textured GLB, no terminal | One artist, under 10 minutes of interaction on a pilot clip | Pilot session, 3 clips |
| Multi-view beats single view | MV-SAM3D result preferred over the best single view on at least 2 of 3 pilot objects | Side-by-side artist review, notes in `docs/pilot.md` |
| Runs on artist hardware | Balanced preset completes on the RTX 5090 (32 GB) without OOM for 8 views | C0 measurements, `gpu` test |
| Opens in hosts | GLB and OBJ open in Nuke 15+ (ReadGeo) and Blender with correct up axis and texture or vertex colors | Manual check + golden file test |
| Install | 3D component installs and runs from the same Inno Setup installer | C5 exit |

## 2. Scope

**In v1 (3D mode)**

- Inputs: EXR sequences (linear sRGB, reusing PRD 6), PNG, JPEG and TIFF sequences (display-referred sRGB), and MOV or MP4 files (decoded once to a frame cache; decoder dependency pending approval, decision 0005).
- Masking with the existing SAM 3.1 engine (all PRD 7 prompts and propagation).
- Automatic and manual view selection (section 6).
- Single-view reconstruction (SAM 3D Objects) and multi-view fusion (MV-SAM3D), single object per reconstruction, several reconstructions per project.
- Optional geometry pass with Depth Anything 3 (Apache-licensed SMALL or BASE by default) for visibility weighting, pose optimization and camera export.
- Draft (shape-only) runs for fast checks.
- Review: in-app 3D viewer plus a worker-rendered turntable.
- Exports: GLB, OBJ + MTL (+ PNG texture when baked), Gaussian splat PLY, cameras JSON and Nuke `.chan` (when geometry ran), manifest.
- Versioned reconstructions: every run is a new version; nothing is overwritten.

**Out of v1**

- Moving or deforming subjects in multi-view (fusion assumes a rigid, static subject; single view still works on one frame).
- Multi-object scene reconstruction in one run (MV-SAM3D supports it; v1 runs objects one at a time and can place several in one export).
- Hole filling (needs nvdiffrast and MeshFix, excluded for licensing, decision 0005).
- Retopology, UV layout control, PBR maps beyond base color.
- Rigging, animation, per-frame mesh sequences.
- Roto exports (Cryptomatte, splines) from non-EXR sources: Roto mode stays EXR-only in v1 (PRD 2).

**v2 backlog (ordered)**

1. Watch-folder add-on: a background service that runs `sam3roto-cli recon` on job folders (for render servers reachable only through a shared drive). The CLI from C2 is designed for this.
2. Multi-object scene runs with layout (MV-SAM3D multi-object + pose optimization) exported as one scene.
3. SAM 3D Body for people: posed body mesh to pair with clothed SAM 3D Objects results.
4. USD export with cameras and object in one stage.
5. Per-frame reconstruction of deforming subjects.
6. Photogrammetry or splat-training fallback when more than 32 sharp, static views exist.

## 3. Constraints, dependencies and licenses

All PRD 3 constraints apply (Windows 10/11 x64, NVIDIA, CUDA only, offline at runtime, no telemetry, weights never in the app installer). 3D-specific:

| Area | Constraint | Notes |
| --- | --- | --- |
| GPU | RTX 5090, 32 GB | SAM 3D Objects' setup guide asks for at least 32 GB of VRAM, so the 5090 is exactly at the minimum. GPU residency defaults to Exclusive (PERFORMANCE PRF-G02) |
| Upstream OS support | Linux only upstream | SAM 3D Objects documents linux-64 only and pins torch 2.5.1 + cu121, which has no Blackwell (sm_120) kernels. C0 must build a cu128 stack on Windows |
| Runtime | Separate bundled Python 3.12 runtime for the 3D worker | Its torch and CUDA extensions (pytorch3d, kaolin, spconv, gsplat) must not disturb the Roto engine pin (torch 2.10.0 + cu128). Same python-build-standalone base, own site-packages |
| Attention | PyTorch SDPA | SAM 3D Objects defaults to `sdpa` (`ATTN_BACKEND`); flash-attn and xformers are not required |
| Sparse conv | spconv (or torchsparse) | Required by the shape decoder; needs a cu128 Windows build |
| Rasterization | pytorch3d only | `rendering_engine="pytorch3d"`, as Meta's own `notebook/inference.py` does. nvdiffrast is excluded |
| Weights | `facebook/sam-3d-objects` (gated, SAM License); DA3-BASE / DA3-SMALL (Apache 2.0); any auxiliary weights the pipeline loads (C0 lists them, for example MoGe) | Separate internal weights package, SHA-256 verified, same as PRD 13 |

**Pinned upstream code (as of 2026-10-13, C0 confirms or re-pins)**

| Repo | Commit | License | Use |
| --- | --- | --- | --- |
| `devinli123/MV-SAM3D` | `abb04b5` | SAM License | Multi-view fusion; ships its own patched `sam3d_objects` package, which the worker uses |
| `facebookresearch/sam-3d-objects` | `f91db41` | SAM License | Reference for the base package and checkpoints layout |
| `ByteDance-Seed/Depth-Anything-3` | `3d835ec` | Apache 2.0 (code) | Geometry pass |

**License rules for this mode (decision 0005, accepted 2026-10-13)**

| Item | License | Decision |
| --- | --- | --- |
| SAM 3D Objects code and weights, MV-SAM3D code | SAM License | Allowed (same terms as SAM 3.1, already accepted). Ship license text and Meta attribution |
| DA3-SMALL, DA3-BASE, DA3METRIC-LARGE, DA3MONO-LARGE weights | Apache 2.0 | Allowed |
| DA3-LARGE, DA3-GIANT, DA3NESTED-GIANT-LARGE weights (MV-SAM3D's default) | CC BY-NC 4.0 | **Not allowed** without written approval (working agreement 4). Hidden in the UI unless an approval flag is set in machine settings |
| nvdiffrast | NVIDIA source code license, non-commercial terms | Excluded. Not installed, not imported |
| pymeshfix / MeshFix | GPL-3.0 | Excluded. Not installed; the module-level import in `postprocessing_utils.py` becomes lazy via a vendored patch |
| bpy | GPL | Excluded (listed in upstream requirements, not needed for inference) |
| pytorch3d (BSD), kaolin (Apache), gsplat (Apache), spconv (Apache), xatlas (MIT), utils3d (MIT), trimesh (MIT), open3d (MIT) | Permissive | Allowed after C0 confirms each is actually needed |

Consequence: hole filling is unavailable, and UV texture baking needs a small port (the upstream baker rasterizes UVs through `utils3d`'s nvdiffrast context even when `rendering_engine="pytorch3d"`). Until C0 delivers a pytorch3d-only UV rasterizer, color output is vertex color (no baking, no nvdiffrast).

## 4. Architecture

Three kinds of process share one project folder. The UI never imports torch.

| Process | Runtime | Owns |
| --- | --- | --- |
| UI (`sam3roto.ui`) | App runtime (torch-free) | Widgets, viewers, job runner, GPU arbiter |
| Roto engine (`sam3roto.engine`) | App runtime + torch 2.10 cu128 + sam3 | SAM 3.1 masks (unchanged, PRD 7). In 3D mode it supplies the masks for the views |
| 3D worker (`sam3roto.engine3d`) | 3D runtime (own torch + extensions + sam3d_objects + MV-SAM3D + DA3) | Geometry pass, reconstruction, mesh postprocess, turntable render |

**GPU arbiter (UI process).** Starts workers on demand and enforces PERFORMANCE PRF-G02. Under Exclusive, before a 3D job it sends `engine.release_gpu` to the Roto engine (or stops it), and vice versa. Session state survives because masks are on disk.

**Same transport.** `engine3d` uses `sam3roto.rpc` (JSON-RPC over `AF_PIPE`, authkey) and the shared `engine.status / capabilities / configure / release_gpu / shutdown` methods. Large data (images, masks, meshes) moves through files in the project folder, never over the pipe.

**Modules (new)**

| Package | Owns | May import |
| --- | --- | --- |
| `sam3roto.io.media` | Image-sequence and movie ingest, frame cache, source colorspace handling | core |
| `sam3roto.recon` | Reconstruction model (versions, settings, manifest), view scoring and selection, view folder writer, coordinate conversions, cameras export, GLB/OBJ/PLY writing helpers (trimesh) | core, store, io, splines (for mask cleanup) |
| `sam3roto.engine3d` | 3D worker process, `ReconAdapter`, `FakeReconAdapter`, `MvSam3dAdapter`, `Da3Adapter` | core, rpc, recon, torch, sam3d_objects, depth_anything_3 |
| `sam3roto.perf` | Performance schema, presets, estimator (PERFORMANCE 12) | core |

Import rules (enforced by `tests/unit/test_import_rules.py`, extended): `recon`, `perf` and `io.media` never import Qt or torch. Only `engine` may import `sam3`; only `engine3d` may import `sam3d_objects`, `depth_anything_3`, `pytorch3d`, `kaolin`, `spconv`, `gsplat`. `ui` imports neither engine. `engine` and `engine3d` never import each other.

**Data flow (3D)**

```
source (EXR | PNG/JPG/TIFF | MOV/MP4)
  -> io.media: source frames cache + model frames (PRD 6 for EXR; resize only for display-referred)
  -> engine (SAM 3.1): prompts + propagation -> masks.sqlite
  -> recon.select: score frames, pick views (CPU)
  -> recon.views: write views/images/N.png + views/<obj>/N.png RGBA (CPU, mask cleanup + erode)
  -> engine3d: [geometry: DA3 -> da3_output.npz] -> reconstruct (SAM 3D / MV-SAM3D)
               -> postprocess -> model.glb, splat.ply, turntable
  -> recon.export: GLB/OBJ/PLY/cameras + recon_manifest.json (CPU)
```

## 5. Functional requirements

**Input**

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-3D-IN-01 | Open PNG, JPEG or TIFF sequences (8 or 16 bit) | Pattern detection and gap handling as FR-PRJ-01; treated as display-referred sRGB | Must |
| FR-3D-IN-02 | Open MOV or MP4 | Decoded once to `cache/source_frames/<source_hash>/`; frame numbers start at a configurable first frame (default 1001); variable frame rate files are refused with a clear message | Must |
| FR-3D-IN-03 | Open EXR sequences | Same as Roto mode, PRD 6 transform | Must |
| FR-3D-IN-04 | Switch an existing Roto project to 3D mode | Same objects and masks available; no re-masking needed | Must |
| FR-3D-IN-05 | Open a single still image (PNG, JPEG, TIFF or EXR) | Becomes a one-frame shot at the configurable first frame; view selection is skipped and the view mode is fixed to Single view (FR-3D-RC-08) | Must |

**Views**

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-3D-VW-01 | Auto-select N views for an object (section 6) | Deterministic for the same masks and settings; shows per-view scores | Must |
| FR-3D-VW-02 | Manual add or remove a view at the current frame (`V`) | Timeline shows view markers | Must |
| FR-3D-VW-03 | Warn on unusable views | Missing mask, truncated mask, low sharpness, tiny mask (below 0.5 percent of frame) are flagged and excluded unless forced | Must |
| FR-3D-VW-04 | Views contact sheet | Grid of selected views with masks and scores; click jumps to the frame | Should |
| FR-3D-VW-05 | Rigidity warning | If mask area or shape changes more than a threshold between views in a way that suggests deformation, warn that multi-view assumes a static subject and suggest single view | Should |

**Reconstruction**

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-3D-RC-01 | Single-view run (1 view) | SAM 3D Objects pipeline; outputs mesh and splat | Must |
| FR-3D-RC-02 | Multi-view run (2 to 32 views) | MV-SAM3D weighted fusion with PERFORMANCE 7.4 controls | Must |
| FR-3D-RC-03 | Optional geometry pass | DA3 model from PRF-3G01; enables visibility weighting, pose optimization, camera export; Off disables those controls with a reason | Must |
| FR-3D-RC-04 | Draft run | Shape only (`stage1_only`), shown as a grey mesh, under a third of the Balanced run time | Should |
| FR-3D-RC-05 | Progress and cancel | Per-stage progress (geometry, stage 1 steps, stage 2 steps, decode, postprocess, bake, preview); cancel takes effect at the next step boundary; partial outputs discarded, version marked cancelled | Must |
| FR-3D-RC-06 | Versioned results | Each run writes `recon/<rec_id>/v<NNN>/`; versions listed with settings diff; delete is explicit | Must |
| FR-3D-RC-07 | Reproducibility | Same views, masks, settings, seed and GPU produce a mesh with Chamfer distance below 1e-3 of the bounding box diagonal | Should |
| FR-3D-RC-08 | View mode switch on the Reconstruct tab: Single view or Multi-view | Single view runs SAM 3D Objects on one frame (the current frame, or the best-scored view) whatever PRF-3V01 says; Multi-view runs the selected views (FR-3D-RC-02). Stored per reconstruction and in its manifest; a one-frame shot (FR-3D-IN-05) offers Single view only. Requested by the project owner 2026-10-13 | Must |

**Review and export**

| ID | Requirement | Acceptance | Priority |
| --- | --- | --- | --- |
| FR-3D-RV-01 | In-app 3D viewer | Orbit, pan, zoom, frame, wireframe, vertex color or texture, splat as points; loads GLB | Must |
| FR-3D-RV-02 | Turntable preview | Worker-rendered frames (PRF-3M06) shown when the 3D viewer cannot load the result | Must |
| FR-3D-RV-03 | Overlay on source | Project the mesh onto a source view using geometry cameras (when present) to check alignment | Should |
| FR-3D-EX-01 | Export GLB | Y-up, right-handed, meters (relative scale unless set, FR-3D-EX-05), embedded texture or vertex colors | Must |
| FR-3D-EX-02 | Export OBJ + MTL (+ PNG texture) | Opens in Nuke ReadGeo and Blender with the same orientation as the GLB | Must |
| FR-3D-EX-03 | Export Gaussian splat PLY | Standard 3DGS PLY attributes as written by the pipeline's `save_ply` | Must |
| FR-3D-EX-04 | Export cameras (geometry runs only) | `cameras.json` (OpenCV convention, documented) and one Nuke `.chan` per view (y-up, film back from intrinsics) | Should |
| FR-3D-EX-05 | Scale and pivot | Artist sets a known dimension (height, width or depth in cm) and pivot (bottom center, center, origin); applied at export, not in the stored result | Must |
| FR-3D-EX-06 | Export manifest | `recon_manifest.json`: app and model versions, upstream commits, views (frames and source hash), mask versions, settings snapshot hash, seed, timings, peak VRAM | Must |

## 6. View selection spec

Implemented in `sam3roto.recon.select` as pure numpy and OpenCV on CPU (testable on synthetic shots).

**Candidates.** Every frame in the object's in/out range that has a current mask.

**Per-frame features**

| Feature | Definition |
| --- | --- |
| Sharpness | Variance of the Laplacian of the grayscale model frame inside the mask bounding box (dilated 5 percent), normalized to the shot's percentile |
| Coverage | Mask area / frame area |
| Truncation | Mask pixels on the outer 2 px border of the frame |
| Appearance | Small descriptor: Hu moments of the mask + a 16-bin hue histogram inside the mask |
| Pose (optional) | Camera viewing direction from a quick DA3-SMALL pass on a subsample (pose-aware method only) |

**Methods (PRF-3V02)**

1. *Even spacing*: N frames evenly spaced over the range, each nudged to the sharpest frame within plus or minus 3 frames.
2. *Spread + sharpness* (default): filter (sharpness percentile, truncation, coverage), then greedy max-min selection on a distance combining time (normalized), appearance descriptor distance, and a sharpness bonus. First pick = sharpest frame.
3. *Pose-aware*: same filters, then greedy max-min on the angle between camera viewing directions toward the object centroid.

Output: ordered list of frames, with features, written to the reconstruction's `views.json`.

**View folder (MV-SAM3D format).** For each view i: `views/images/i.png` (RGB at PRF-3V05 long edge) and `views/<obj_name>/i.png` (RGBA, alpha = cleaned mask after PRD 9 stage 1 cleanup and PRF-3V06 erosion). For EXR sources, RGB comes from the PRD 6 model-input transform at view resolution (lossless PNG, not JPEG).

## 7. 3D worker spec

**Adapter.** All upstream calls go through `ReconAdapter` in `sam3roto.engine3d.adapter`, mirroring `SamAdapter`:

```python
class ReconAdapter(Protocol):
    def load(self, what: set[Literal["geometry", "reconstruct"]], settings: dict) -> None: ...
    def geometry(self, images_dir: Path, out_dir: Path, settings: dict,
                 cancel: Callable[[], bool]) -> GeometryResult: ...      # da3_output.npz, scene.glb
    def reconstruct(self, views_dir: Path, obj_name: str, geometry: GeometryResult | None,
                    settings: dict, out_dir: Path,
                    progress: Callable[[str, int, int], None],
                    cancel: Callable[[], bool]) -> ReconResult: ...      # glb, splat ply, pose
    def turntable(self, result: ReconResult, frames: int, size: int, out_dir: Path) -> list[Path]: ...
    def unload(self) -> None: ...
```

- `MvSam3dAdapter` imports MV-SAM3D's functions in-process (not by shelling out to `run_inference_weighted.py`) so progress, cancel and memory are controlled. One view routes to the base SAM 3D pipeline, two or more to the weighted multi-view path. C0 documents the exact entry points in `docs/sam3d_api_notes.md`.
- `Da3Adapter` wraps `DepthAnything3.from_pretrained(...).inference(...)` and writes the same `da3_output.npz` layout MV-SAM3D reads.
- `FakeReconAdapter` (CPU, Linux dev box) returns an extruded mask silhouette mesh and a fake splat so UI, storage, export and tests run without a GPU.
- Cancel is checked between diffusion steps and between stages (needs a small step callback hook; C0 decides between upstream callback support and a vendored patch).

**Vendored patches** (in `third_party/patches/`, applied by the build script, each with a test or a note):

1. Lazy `pymeshfix` import in `postprocessing_utils.py` (module must import without MeshFix installed).
2. Force `rendering_engine="pytorch3d"` and `fill_holes=False`.
3. Step callback for progress and cancel.
4. (If C0 succeeds) pytorch3d UV rasterizer replacing `utils3d.torch.RastContext` in `bake_texture`, enabling Baked UV texture (PRF-3M03).

**RPC methods (engine3d)**

| Method | Params | Result |
| --- | --- | --- |
| shared | `engine.status`, `engine.capabilities`, `engine.configure`, `engine.release_gpu`, `engine.shutdown` | PERFORMANCE 10 |
| `recon.load` | what, settings | ack; `progress` while loading |
| `recon.geometry` | rec_id, version, settings | job id |
| `recon.run` | rec_id, version, obj, settings | job id |
| `recon.turntable` | rec_id, version, frames, size | job id |
| `cancel` | job id | ack |

Notifications: `progress` (with `stage`, `step`, `steps`, VRAM fields), `job_done`, `log`. New error codes: `E_LICENSE` (requested model not approved or not installed), `E_VRAM_BUDGET` (estimator refused; UI offers "Run anyway"). `E_OOM` handling: free everything, apply one fallback (fewer views by dropping the lowest-scored, else lower view resolution), retry once.

**Coordinate conventions.** Upstream rotates meshes from z-up to y-up in `to_glb`. Stored results keep the pipeline's output frame; `recon.export` converts to the export convention (Y-up, right-handed, meters, -Z forward for cameras in Nuke). Every conversion is a named function with a round-trip test on an asymmetric test mesh.

## 8. Project storage

Project format `schema_version` 2 (migration from 1, fixture, working agreement 3). Additions to `project.json`:

```json
{
  "schema_version": 2,
  "mode": "roto",
  "plate": {"kind": "exr_sequence", "source_colorspace": "lin_srgb", "...": "unchanged fields"},
  "performance": {"roto": {"preset": "balanced", "overrides": {}}, "3d": {"preset": "balanced", "overrides": {}}},
  "reconstructions": [
    {"id": "rec_0001", "name": "statue_1", "obj": "obj_0002", "views": [1012, 1040, 1077],
     "view_mode": "multi", "active_version": 3, "export": {"scale_cm": {"axis": "height", "value": 180.0}, "pivot": "bottom_center"}}
  ]
}
```

- `mode`: last workspace used (`roto` or `3d`), UI state only.
- `plate.kind`: `exr_sequence`, `image_sequence`, `movie`. `source_colorspace`: `lin_srgb` (PRD 6 path) or `srgb_display` (resize only).
- `view_mode`: `multi` or `single` per reconstruction (FR-3D-RC-08). `export` holds FR-3D-EX-05: `scale_cm` is null until the artist sets a known dimension (axis `height`, `width` or `depth`); `pivot` is `bottom_center`, `center` or `origin`.
- Migration 1 to 2 sets `kind` = `exr_sequence`, `source_colorspace` = `lin_srgb`, empty `reconstructions`, default `performance`.

Folder additions:

```
shot_name.s3r/
  cache/source_frames/<source_hash>/%05d.jpg     movie and image-sequence decode cache (q95 4:4:4)
  recon/<rec_id>/v<NNN>/
    views.json  views/images/N.png  views/<obj>/N.png
    geometry/da3_output.npz  geometry/scene.glb          when geometry ran
    result/model.glb  result/splat.ply  result/pose.json
    preview/turntable.%03d.png
    recon_manifest.json  perf.json  status               queued | running | done | failed | cancelled
  exports/3d/<rec_id>_v<NNN>/  model.glb  model.obj  model.mtl  texture.png  splat.ply  cameras.json  cam_<frame>.chan
```

A version folder is written to `v<NNN>.tmp/` and renamed when complete, so a crash never leaves a half version marked done (NFR-08 applied to 3D).

## 9. Exports

| Output | Content | Convention |
| --- | --- | --- |
| `model.glb` | Mesh + base color texture or vertex colors | Y-up, right-handed, meters, pivot per FR-3D-EX-05 |
| `model.obj/.mtl/texture.png` | Same mesh; vertex colors written as OBJ `v x y z r g b` when not baked | Same as GLB |
| `splat.ply` | Gaussian splat from the pipeline | Pipeline frame converted to the same Y-up frame |
| `cameras.json` | Per view: frame, 4x4 world-to-camera, 3x3 intrinsics, image size | OpenCV (x right, y down, z forward), stated in the file |
| `cam_<frame>.chan` | Nuke Camera import per view: translate, rotate (ZXY), focal from intrinsics with a 36 mm film back | Nuke y-up, -z forward |
| `recon_manifest.json` | FR-3D-EX-06 | |

Scale: SAM 3D outputs are normalized; DA3-BASE geometry is relative scale. Metric scale only comes from the artist's known dimension (FR-3D-EX-05) unless a metric DA3 model is approved.

## 10. UI spec (3D mode)

**Mode switcher.** Segmented control "Roto | 3D Object" at the left of the top toolbar (`Ctrl+1`, `Ctrl+2`). Shared across modes: viewer, timeline, object list, status bar HUD, Performance tab. Switching mode never discards state.

| Region | 3D mode contents |
| --- | --- |
| Top toolbar | Mode switcher, prompt tools (same as Roto), Propagate, Auto-select views, Reconstruct (with Draft in its menu), Export 3D |
| Left dock | Objects (shared), Reconstructions list (name, object, version, status, thumbnail) |
| Center | Split: 2D viewer (frames, masks, view markers, projected mesh overlay) and 3D viewer (Qt Quick 3D, loads GLB; turntable fallback) |
| Right dock tabs | Views (method, count, filters, contact sheet, include/exclude), Reconstruct (view mode switch Single view or Multi-view (FR-3D-RC-08), preset, steps, seed, fusion, geometry), Output (color, texture size, simplify, scale, pivot, formats), Performance (shared, PERFORMANCE 11), Shot info |
| Bottom | Timeline: view markers (diamonds), sharpness strip, mask coverage strip |
| Status bar | HUD (PERFORMANCE FR-PRF-07) and job progress per stage |

| Action | Input | Result |
| --- | --- | --- |
| Toggle view at current frame | `V` | Adds or removes a view marker |
| Auto-select views | `Shift+V` | Runs FR-3D-VW-01 for the selected object |
| Reconstruct | `R` | Runs with current settings, new version |
| Draft | `Shift+R` | Shape-only run |
| Export 3D | `Ctrl+E` | Export dialog for the active version |
| Frame object in 3D viewer | `F` (3D viewer focused) | |

**3D viewer.** `QQuickWidget` hosting a Qt Quick 3D scene with `RuntimeLoader` for GLB (part of PySide6, no new dependency). Splats display as colored points. C3 verifies `RuntimeLoader` on the GLBs the pipeline writes; if it fails, the turntable becomes the only preview in v1 and the 3D viewer moves to v1.1.

## 11. Non-functional requirements

| ID | Requirement | Target | Status |
| --- | --- | --- | --- |
| NFR-3D-01 | UI never blocks | Same as NFR-01 | Fixed |
| NFR-3D-02 | Balanced run time, 8 views at 1024 px on the 5090 | Measured in C0; provisional goal under 5 minutes including geometry | Provisional |
| NFR-3D-03 | Peak VRAM, Balanced, 8 views | Below 32 GB minus PRF-G04 reserve; measured in C0 | Provisional |
| NFR-3D-04 | Worker cold start | Under 60 s to first step (weights load); shown with progress | Provisional |
| NFR-3D-05 | Crash safety | Killing the 3D worker or the app never corrupts a done version; in-flight version marked failed on reopen | Fixed, tested |
| NFR-3D-06 | Offline | No network calls at runtime in the 3D worker (socket-blocking test, including Hugging Face hub calls) | Fixed, tested |
| NFR-3D-07 | Installer size | 3D component is optional; its size is reported in C5 | Reported |

## 12. Packaging

Extends PRD 13.

- New optional Inno component **"3D Object mode"**: lays down `{app}\runtime3d\` (python-build-standalone 3.12 + 3D worker site-packages, built by `tools/build_runtime3d.ps1` from `requirements3d.lock` with locally built wheels for pytorch3d, kaolin, spconv and gsplat stored in an internal wheelhouse). Unticked components cost nothing at runtime: the 3D mode shows "3D component not installed".
- New internal weights package `SAM3Roto-Weights-sam3d.exe`: SAM 3D Objects checkpoints, DA3-BASE and DA3-SMALL, any auxiliary weights C0 lists, licenses, SHA-256 manifest. Installs to `%LOCALAPPDATA%\SAM3Roto\models\sam3d\`.
- Preflight (FR-APP-01) adds: 3D runtime present, CUDA extensions import, weights hashed, VRAM at least 32 GB (warning, not block).
- `DiskSpanning` likely needed; C5 measures.

## 13. Tests

| Marker | Test | Covers |
| --- | --- | --- |
| (none) | View selection on synthetic orbit shots (new `make_synthetic.py --motion orbit`): deterministic, excludes truncated and blurred frames, spread beats even spacing on angular coverage | FR-3D-VW-01, VW-03 |
| (none) | View folder writer produces MV-SAM3D's layout; RGBA alpha equals cleaned, eroded mask | section 6 |
| (none) | Movie ingest on a generated MP4 (if the decoder is approved): frame count, numbering, VFR refusal | FR-3D-IN-02 |
| (none) | Coordinate conversions round-trip; `.chan` export matches a hand-computed camera | FR-3D-EX-02, EX-04, section 7 |
| (none) | GLB and OBJ golden files from the fake adapter: up axis, scale, pivot, vertex colors | FR-3D-EX-01, EX-02, EX-05 |
| (none) | Project migration 1 to 2 with fixture | section 8 |
| (none) | Fake worker: progress, cancel, crash mid-version leaves no done folder | FR-3D-RC-05, NFR-3D-05 |
| (none) | Import rules for `recon`, `perf`, `io.media`, `engine3d` | section 4 |
| (none) | License guard: requesting a CC BY-NC DA3 model without the approval flag returns `E_LICENSE` | section 3 |
| `gpu` | Single view and 4-view runs on the bundled example scene complete; peak VRAM and time logged | FR-3D-RC-01, RC-02, NFR-3D-02/03 |
| `gpu` | Reproducibility with fixed seed | FR-3D-RC-07 |
| `gpu` | Offline: worker runs with sockets blocked | NFR-3D-06 |
| `slow` | Pilot clips end to end | success criteria |

## 14. Milestones (Phase C)

Run on the RTX 5090. C0 is a hard gate: no 3D UI work until it passes. Phase C does not block Roto Phase B; it runs in its own runtime and touches only new packages, the project schema bump and shared UI.

| Milestone | Deliverables | Exit criteria | Effort (days) |
| --- | --- | --- | --- |
| C0 Windows spike | cu128 torch for the 3D runtime; build pytorch3d, kaolin, spconv, gsplat for sm_120 on Windows into a wheelhouse; MV-SAM3D + DA3-BASE run on the example scene; license-clean install (no nvdiffrast, MeshFix, bpy); vendored patches 1 to 3; attempt patch 4; `docs/sam3d_api_notes.md`; RTX 5090 profile in `perf/profiles/` | Example scene (single view and 8 views) reconstructs on Windows; peak VRAM and times recorded; dependency list approved | 4 to 8 |
| C1 Ingest and selection (CPU, can start before C0 finishes) | `io.media` (image sequences, movie if approved), project schema 2 + migration, `recon.select`, view folder writer, synthetic orbit shots, `FakeReconAdapter`, `engine3d` process skeleton | CPU tests pass on Linux and Windows CI | 4 to 6 |
| C2 Worker and CLI | `MvSam3dAdapter`, `Da3Adapter`, RPC methods, progress, cancel, OOM fallback, versioned outputs, `sam3roto-cli recon` | CLI reconstructs a real clip end to end on the 5090; crash-safety test passes | 5 to 8 |
| C3 3D mode UI | Mode switcher, Views, Reconstruct and Output tabs, timeline view markers, 3D viewer (or turntable fallback), reconstructions list | An artist goes from clip to reviewed result without the terminal | 6 to 9 |
| C4 Exports | GLB, OBJ, PLY, cameras, `.chan`, scale and pivot, manifest | Golden tests; opens correctly in Nuke and Blender | 3 to 5 |
| C5 Packaging and pilot | `build_runtime3d.ps1`, Inno component, weights package, preflight additions, 3 pilot clips | Clean install with and without the 3D component; pilot notes closed | 4 to 6 |

## 15. Risks and open decisions

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| CUDA extensions do not build for sm_120 on Windows (spconv, kaolin, pytorch3d, gsplat) | High | High | C0 first; community Windows builds; torchsparse as spconv fallback; if blocked, run the 3D worker under WSL2 on the same box as a documented fallback (UI unchanged, transport over a localhost socket); last resort: Linux GPU server behind the v2 watch-folder add-on |
| 32 GB is the documented minimum and multi-view needs more | Medium | High | Exclusive residency, view cap, bfloat16, DA3 unloaded before reconstruction, estimator gate, OOM fallback |
| MV-SAM3D is young research code (few commits, open issues) | High | Medium | Pin commit, adapter layer, our own tests on the example scene, keep single-view path working independently |
| Best DA3 models are non-commercial | Certain | Medium | Default to DA3-BASE (Apache); measure the quality gap in C0; owner decides on approval |
| Texture quality without baking | Medium | Medium | Vertex colors at high face counts first; pytorch3d baker in C0/C2 |
| Subjects move in the source footage | High | Medium | Rigidity warning, single-view path, v2 per-frame reconstruction |
| Hugging Face hub calls at runtime from upstream code | Medium | Low | All `from_pretrained` paths point at local folders; offline socket test |

**Open decisions**

- [x] Sign off decision 0005 (two-mode app, separate 3D runtime, license exclusions) (C0): accepted 2026-10-13
- [ ] Approve the 3D runtime dependency list produced by C0 (C0)
- [ ] Movie decoder dependency (PyAV or alternative) and its FFmpeg license (C1)
- [ ] `trimesh` for export helpers in `recon` (C1)
- [ ] Any CC BY-NC DA3 weights for internal use? Default answer is no (C0)
- [ ] App name now that it has two modes (keep "SAM 3 Roto"?) (C5)
- [ ] Pilot clips and artists for 3D (C5)

## 16. Sources

- [SAM 3D Objects repo and setup guide](https://github.com/facebookresearch/sam-3d-objects)
- [MV-SAM3D repo](https://github.com/devinli123/MV-SAM3D) and [paper](https://arxiv.org/abs/2603.11633)
- [Depth Anything 3 repo (model table with licenses)](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [SAM 3.1 release notes](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)
- [pymeshfix (GPL-3.0)](https://github.com/pyvista/pymeshfix)
- [nvdiffrast commercial-use question in TRELLIS](https://github.com/microsoft/TRELLIS/issues/298)
