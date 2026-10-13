# 0005: Two-mode app (Roto + 3D Object), separate 3D runtime, performance controls

Date: 2026-10-13. Status: **accepted** by the project owner on 2026-10-13 (approvals 1 and 2 below granted as written; approval 3, the 3D dependency rows, stays pending until C0 confirms the list). Adds `docs/PRD_3D.md` and `docs/PERFORMANCE.md`; amends PRD 1, 2, 4, 7, 8, 11, 13, 15, 16 (PRD v1.1).

## Problem

The studio also wants 3D objects from image sequences and video, built on Meta's SAM 3D Objects and the multi-view extension MV-SAM3D. Most of what that needs (sequence I/O, viewer, timeline, SAM 3.1 masking, job system, installer) already exists in SAM 3 Roto. A separate app would duplicate it. Separately, artists need controls to trade speed, VRAM and quality in both modes without crashing a 32 GB card.

## Decision

1. **One app, two modes.** "Roto" and "3D Object" share the project, viewer, timeline, object list, SAM 3.1 engine and installer. A Roto project can switch to 3D mode and reuse its masks.
2. **Separate 3D worker process with its own runtime.** `sam3roto.engine3d` runs in `{app}\runtime3d\`, a second bundled Python with its own torch and CUDA extensions. The Roto engine's torch 2.10.0 + cu128 pin is untouched. Both workers speak the existing JSON-RPC transport.
3. **GPU arbiter, Exclusive by default.** Only one GPU worker holds weights at a time on the 5090; the UI swaps them. SAM 3D Objects alone documents 32 GB as its minimum.
4. **Performance controls as a schema.** One `sam3roto.perf` schema drives the Performance panel, CLI flags and worker configuration, with presets (Quality, Balanced, Fast, Low VRAM), a VRAM estimator that blocks over-budget jobs, and a per-job settings snapshot. Spec: `docs/PERFORMANCE.md`.
5. **Windows spike first (C0).** No 3D UI work until MV-SAM3D and DA3 run on Windows with a cu128 build on the 5090.

## What we found (2026-10-13, upstream code read at the pinned commits)

| Finding | Consequence |
| --- | --- |
| SAM 3D Objects is documented for linux-64 only, at least 32 GB VRAM, torch 2.5.1 + cu121 | cu121 has no RTX 5090 (sm_120) kernels. C0 rebuilds the stack on cu128: pytorch3d, kaolin, spconv, gsplat |
| Attention defaults to PyTorch SDPA | flash-attn and xformers not needed |
| MV-SAM3D ships a patched copy of `sam3d_objects`; code is under the SAM License | Same license terms as SAM 3.1 (already accepted). Use its package |
| MV-SAM3D defaults to DA3NESTED-GIANT-LARGE | DA3 LARGE, GIANT and NESTED weights are **CC BY-NC 4.0**. DA3-SMALL and DA3-BASE are Apache 2.0. Default to DA3-BASE |
| DA3 is optional in MV-SAM3D | Entropy weighting works without it; visibility weighting, pose optimization and scene merge need it |
| Upstream `to_glb` hole filling uses nvdiffrast and MeshFix | nvdiffrast has non-commercial license terms; pymeshfix/MeshFix is GPL-3.0. Both excluded; hole filling unavailable |
| Meta's own `notebook/inference.py` forces `rendering_engine="pytorch3d"` and skips baking | Vertex-color meshes need no nvdiffrast |
| UV texture baking still rasterizes UVs through `utils3d` (nvdiffrast) even in pytorch3d mode | Baked textures need a small pytorch3d port (vendored patch 4, attempted in C0) |
| Upstream requirements include bpy (GPL), gradio, wandb, sagemaker | Not needed for inference; C0 produces a minimal lock |

## Approvals requested

1. This decision (two modes, separate runtime, arbiter, performance schema).
2. License exclusions: no nvdiffrast, no pymeshfix/MeshFix, no bpy, no CC BY-NC DA3 weights unless approved in writing.
3. Pending dependency rows in `docs/decisions/dependencies.md` (3D runtime list confirmed in C0; `trimesh`; a movie decoder).

## Artist-facing impact

- A "Roto | 3D Object" switch in the toolbar. Same tools for selecting objects; new Views, Reconstruct and Output tabs; a 3D viewer.
- A Performance tab in both modes with presets and a VRAM bar. Jobs that would run out of memory are stopped before they start, with a one-click lower setting.
- 3D results come with vertex colors at first; baked textures arrive if the C0 port succeeds.
- Roto work and its schedule are unchanged. Phase C runs in parallel and does not touch the Roto engine.
