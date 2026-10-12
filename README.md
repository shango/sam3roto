# SAM 3 Roto

Linear sRGB EXR plates in; SAM 3.1 object mattes, Cryptomatte EXRs, and temporally stable Nuke and Silhouette roto splines out. Internal Windows desktop app.

- Spec: [docs/PRD.md](docs/PRD.md)
- Build plan and status: [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md)

## Dev setup

```
uv sync                  # Linux or Windows, CPU-only parts
uv sync --extra engine   # Windows + NVIDIA: torch cu128, triton-windows
uv run pytest
```
