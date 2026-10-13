# SAM 3 Roto

Internal Windows desktop app with two modes. Roto: linear sRGB EXR plates in; SAM 3.1 object mattes, Cryptomatte EXRs, and temporally stable Nuke and Silhouette roto splines out. 3D Object: image sequences or video in; SAM 3D Objects / MV-SAM3D meshes, splats and cameras out.

- Spec: [docs/PRD.md](docs/PRD.md), 3D mode [docs/PRD_3D.md](docs/PRD_3D.md), performance controls [docs/PERFORMANCE.md](docs/PERFORMANCE.md)
- Build plan and status: [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md)

## Dev setup

```
uv sync                  # Linux or Windows, CPU-only parts
uv sync --extra engine   # Windows + NVIDIA: torch cu128, triton-windows
uv run pytest
```
