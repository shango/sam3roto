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
| triton-windows | engine (Windows only) | MIT | PRD 3 |
| sam3 (pinned commit) | engine (Windows only) | SAM License | PRD 3 |
| zstandard | store (mask logits, PRD 8) | BSD-3 | PRD 8; approved by the user 2026-10-12, add with `uv add zstandard` in B3 |
| einops | engine (Windows only; sam3 imports it, upstream does not declare it) | MIT | approved by the user 2026-10-12 (B1) |
| psutil | engine (Windows only; sam3 imports it, upstream does not declare it) | BSD-3 | approved by the user 2026-10-12 (B1) |
| jsonschema | export (`.rbj` validation, A10) | MIT | PRD 10.3; approved by the user 2026-10-12, add with `uv add` when A10 starts |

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
