# Dependencies and licenses

Runtime dependencies named in the PRD (sections 3, 4, 13). Any addition needs approval and a row here.

| Package | Used by | License | Source |
| --- | --- | --- | --- |
| numpy | all | BSD-3 | PRD 4 |
| pydantic | rpc | MIT | PRD 4 |
| pycocotools | store (RLE) | BSD-2 | PRD 4 |
| OpenImageIO | io (EXR) | Apache-2.0 | PRD 4, 13 |
| opencolorio | io (display) | BSD-3 | PRD 4, 13 |
| opencv-python-headless | splines (DIS flow, morphology) | Apache-2.0 | PRD 4, 13 |
| scipy | splines (least_squares, savgol) | BSD-3 | PRD 4, 9 |
| scikit-image | splines (find_contours) | BSD-3 | PRD 9 |
| PySide6 | ui | LGPL-3.0 (dynamic linking, unmodified) | PRD 11 |
| torch 2.10.0+cu128 | engine (Windows only) | BSD-3 | PRD 3 |
| torchvision 0.25.0+cu128 | engine (Windows only; sam3 calls `torchvision.ops.roi_align` on CUDA, arrives via timm) | BSD-3 | Already a transitive dependency; listed directly in B2 (2026-10-13) only to force the cu128 build instead of PyPI's CPU wheel |
| triton-windows | engine (Windows only) | MIT | PRD 3 |
| sam3 (pinned commit) | engine (Windows only) | SAM License | PRD 3 |
| zstandard | store (mask logits, PRD 8) | BSD-3 | PRD 8; approved by the user 2026-10-12; added in B3 (`zstandard>=0.23`, locked 0.25.0) |
| einops | engine (Windows only; sam3 imports it, upstream does not declare it) | MIT | approved by the user 2026-10-12 (B1) |
| psutil | engine (Windows only; sam3 imports it, upstream does not declare it) | BSD-3 | approved by the user 2026-10-12 (B1) |
| jsonschema | export (`.rbj` validation, A10) | MIT | PRD 10.3; approved by the user 2026-10-12; added in A10 (`jsonschema>=4.23`, locked 4.26.0). Brings `referencing` (MIT), `jsonschema-specifications` (MIT) and `rpds-py` (MIT) |
| LTX-2.5 22B distilled + IC-LoRA Alpha Gen (weights) | engine matte pass (decision 0004) | LTX-2.x Community License (free under 10M USD ARR) | Decision 0004; approved by the user 2026-10-12. Weights gated, never in the app installer; ship the license text |

Transitive dependencies of `sam3` (pinned commit, see `docs/sam3_api_notes.md`). Not used directly by our code, but they ship in the installer. Licenses to re-check against the installed wheels in B7:

| Package | License |
| --- | --- |
| timm | Apache-2.0 |
| ftfy | Apache-2.0 |
| regex | Apache-2.0 |
| iopath | MIT |
| tqdm | MPL-2.0 and MIT |
| huggingface_hub | Apache-2.0 (imported by `sam3.model_builder`; never called at runtime, the adapter always passes a local checkpoint) |

sam3 declares `numpy<2`; we override it to numpy 2 (`[tool.uv] override-dependencies` in `pyproject.toml`), confirmed by the B2 spike.

Dev only: pytest (MIT), ruff (MIT), pyright (MIT).

## Pending approval: 3D Object mode (decision 0005, PRD_3D section 3)

Decision 0005 was accepted on 2026-10-13, but these rows are still not approved one by one: C0 confirms which are really needed, then the project owner approves the final list. Do not add any of them before that. The 3D worker rows go into the separate 3D runtime (`requirements3d.lock`), never into the app runtime or `pyproject.toml` main dependencies. C0 also fills in exact versions.

| Package | Used by | License | Status |
| --- | --- | --- | --- |
| MV-SAM3D (incl. its patched `sam3d_objects`), commit `abb04b5` | engine3d | SAM License | Pending (same terms as sam3) |
| SAM 3D Objects weights (`facebook/sam-3d-objects`, gated) | engine3d | SAM License | Pending; never in the app installer |
| Depth Anything 3 code, commit `3d835ec` | engine3d | Apache-2.0 | Pending |
| DA3-SMALL, DA3-BASE weights | engine3d | Apache-2.0 | Pending |
| torch + torchvision (cu128 build for the 3D runtime) | engine3d | BSD-3 | Pending; version chosen in C0 |
| pytorch3d (built for sm_120) | engine3d | BSD-3 | Pending |
| kaolin | engine3d | Apache-2.0 | Pending |
| spconv (or torchsparse) | engine3d | Apache-2.0 (spconv) / MIT (torchsparse) | Pending |
| gsplat | engine3d | Apache-2.0 | Pending |
| utils3d, xatlas, open3d, trimesh | engine3d | MIT | Pending; C0 confirms each is needed |
| Auxiliary weights the pipeline loads (for example MoGe) | engine3d | To verify in C0 | Pending |
| trimesh | recon (GLB/OBJ/PLY export, app runtime) | MIT | Pending (C1) |
| Movie decoder (PyAV or alternative) | io.media | PyAV BSD-3; bundled FFmpeg build license to confirm (must be LGPL) | Pending (C1) |

## Excluded (decision 0005)

| Package | License | Why excluded |
| --- | --- | --- |
| nvdiffrast | NVIDIA source code license, non-commercial terms | Commercial studio use. Use `rendering_engine="pytorch3d"` |
| pymeshfix / MeshFix | GPL-3.0 | No GPL. Hole filling disabled; import made lazy by a vendored patch |
| bpy | GPL | Not needed for inference |
| DA3-LARGE, DA3-GIANT, DA3NESTED-GIANT-LARGE weights | CC BY-NC 4.0 | Non-commercial model; needs written approval (working agreement 4) |
| flash-attn, xformers | BSD | Not excluded for license; simply not needed (SDPA default). Optional later if C0 shows a gain |
