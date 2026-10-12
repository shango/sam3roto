# Handoff: SAM 3 Roto build

Last updated: 2026-10-12, session 2. Read this first, then `docs/BUILD_PLAN.md` (status table + handoff log), then the PRD sections for the work you pick up.

## Where things are

| Item | Value |
| --- | --- |
| Repo | `/home/sgold/dev/repos/pproto` (local folder name), remote `github.com/shango/sam3roto` (private) |
| Branches | `main` has M0 + M1 CPU subsets merged. `m5-splines` merged to `main` (CPU subset; real-shot exit criteria wait for Phase B). `m4-export` active (A8 done, not merged) |
| CI | GitHub Actions on `windows-latest`: ruff, pyright, pytest. Green on `main` |
| Tests | 187 passed + 2 strict xfails (known gaps), about 2 min locally; `-m slow` adds the NFR-05 2K throughput test |
| Machine now | Linux/WSL2, no GPU (Phase A). Windows GPU box later (Phase B) |
| Test plate | `plates/ELOT0191_pl01_raw_4K_v01/` (git-ignored): UHD 3840x2160, half, DWAA, frames 1001-1240, linear sRGB (confirmed by user), person in a car. Project at `plates/ELOT0191.s3r` |

## Done

- **A1 scaffold:** pyproject (uv, Python 3.12), CI, CLAUDE.md (user content + build notes), import-rules test, CHANGELOG.
- **A2 color transform** (`io/model_input.py`): reference implementation + exact half-float LUT fast path. Model frames for the real plate: 13 s for 240 frames at 4K.
- **A3 synthetic generator** (`tools/make_synthetic.py`): 3 shapes, 7 motions, GT masks, GT material points, dense GT outline, SAM-like noise.
- **A4/A5 core + store:** project.json model, prompts.jsonl, masks.sqlite (WAL, versioned, job undo).
- **A6 EXR I/O + sequences** (OIIO), multi-part RGB source selection.
- **A7 engine:** JSON-RPC over `multiprocessing.connection` (AF_PIPE on Windows, AF_UNIX on Linux), `SamAdapter` protocol, `FakeSamAdapter`, anchors, in/out, cancel, chunking with overlap, OOM retry, `sam3roto-cli`. NFR-08 kill test passes on Linux and Windows CI.
- **A8 export** (`src/sam3roto/export/`, branch `m4-export`): `murmur.py`, `cryptomatte.py` (holdouts, layer order, rank packing, metadata, frame writer), `alpha.py`, `shot.py` (`export_shot` + `export_manifest.json`), `sam3roto-cli export`, `tools/decode_crypto.py`. Open choices recorded in `docs/decisions/0003-export-semantics.md`. Remaining for M4 exit: Nuke gizmo pick check (B6), export dialog (A11), coverage source (a) logits (B3), name freezing (A11).
- **A9 splines, done** (`src/sam3roto/splines/`, branch `m5-splines`):
  - `cleanup.py`: stage 1
  - `contours.py`: stage 2, contour tracks
  - `fit.py`: stage 3, Schneider fit + corners
  - `flow.py`, `track.py`: stage 4
  - `rekey.py`: stage 5
  - `smooth.py`: stage 6, savgol + RDP
  - `metrics.py`, `pipeline.py` (`solve_object`), `storage.py` (`splines/<obj>.json`)
  - Bench: `uv run python tools/spline_bench.py`. Gates: `tests/thresholds.toml` (provisional, from a 3-shape x 3-seed sweep).

## Decisions needing the user's sign-off

- `docs/decisions/0002-spline-flow-prediction.md`: **signed off 2026-10-12, M5 merged.** The user considers spline stability critical: revisit every item in 0002 on the GPU box with real SAM masks (Phase B4) before freezing thresholds.
- `docs/decisions/0001-engine-shutdown.md`: added `engine.shutdown` RPC (not in PRD 7).
- Not yet asked: adding `zstandard` (BSD) to compress mask logits (PRD 8). Logits are currently not stored; the fake adapter has none.

## Known gaps and open issues

- **Spline known gaps** (strict xfail tests in `tests/unit/test_spline_stability.py`):
  - thin sharp tips plus 2 px jitter plus non-rigid motion
  - occluder-cut edges; the drift guard flags these as "needs key", which is tested
- **Drift:** chained-flow drift is about 2.5-3.5 px p95 over 40 frames of rotation. Next lever: key-frame-anchored flow refinement, then CoTracker3 (PRD 15 budgets +20%).
- **2K performance: done.** Distance fields (`track.DistanceField`, bbox + 32 px), contour extraction and drift-guard IoU are cropped to the shape, exact vs full frame (tested). 2048x1080: 13-21 fps per 32-point shape on the WSL box, flow excluded (it is per shot, cached). DIS flow itself is about 0.12-0.17 s per 2K frame pair; the flow cache (PRD 8) is not built yet. Re-check NFR-05 on the artists' 8-core CPU in Phase B.
- **Overscan:** `read_rgb` returns the data window, and model frames assume data window = display window. Open decision for M4 (PRD 16).
- **Warnings:** `pycocotools` warns under numpy 2 (DeprecationWarning in `mask.decode`). Harmless now; left visible on purpose.
- **BLAS threading:** OpenBLAS is pinned to 1 thread in `sam3roto/__init__.py` and `tests/conftest.py`; small solves were 4x slower when multithreaded. Anything importing numpy before `sam3roto` must set `OPENBLAS_NUM_THREADS=1` itself, as `tools/spline_bench.py` does.

## Next steps (suggested order)

1. **Merge `m4-export`** once the user has reviewed decision 0003.
2. **A10:** `.rbj` writer + `schemas/rbj_v1.schema.json` (adding `jsonschema` needs user approval), Nuke and Silhouette importers (untestable on Linux, test in B6).
3. **A11:** PySide6 UI shell against the fake engine (offscreen Qt tests).
4. **A12:** installer drafts.
5. **Phase B on Windows:**
   - run `solve_object` on real SAM masks from the ELOT0191 plate (user chose to wait for the GPU box rather than hand-made masks), then revisit decision 0002
   - `uv sync --extra engine` (verify triton-windows 3.6 pairs with torch 2.10)
   - the user requests gated access to `facebook/sam3.1` on Hugging Face now; download on the Windows box
   - M0 spike + `docs/sam3_api_notes.md`, real `Sam31Adapter` (currently a stub raising NotImplementedError), GPU tests, then freeze thresholds on real shots

## Working conventions learned this session

- Run checks with exit codes enforced: `set -o pipefail; uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pyright --pythonplatform Windows && uv run pytest`. Piping pyright into `tail` once hid an error.
- Do not use `# fmt: skip` inside expressions (ruff RUF028).
- Measure with `tools/spline_bench.py` across shapes and seeds before changing tracker defaults; a single-case result misled thresholds once.
- No em dashes anywhere. Commit trailer: `Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>`.
