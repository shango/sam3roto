# SAM 3 Roto

Internal Windows desktop app: linear sRGB EXR plates -> SAM 3.1 mattes -> Cryptomatte EXRs and stable Nuke/Silhouette splines.

- Spec: `docs/PRD.md` (source of truth). Execution plan and handoff log: `docs/BUILD_PLAN.md`.
- Deviations from the PRD: write a note in `docs/decisions/` and ask first.

## Working agreement (PRD 17.2, abridged)

1. One milestone per branch `m<N>-<topic>`.
2. Tests first for `splines`, `export`, `io.model_input`, `store`. Tests name the FR/NFR IDs they cover.
3. Never change a file format without bumping its version, adding a migration and a fixture.
4. Ask before adding a dependency; record its license in `docs/decisions/dependencies.md`. No GPL code in `src/`. No non-commercial models.
5. Keep the UI thread free: anything over 50 ms goes to a worker.
6. Before every commit: `uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest`. Before merging a milestone on the GPU box: `uv run pytest -m gpu`.
7. No em dashes anywhere. Use " - ".

## Layering (enforced by `tests/unit/test_import_rules.py`)

`core` (stdlib, numpy) <- `store`, `io`, `rpc` <- `splines` <- `export` <- `ui`. Only `engine` may import `torch`/`sam3`; `ui` never imports `engine`.

## Commands

- `uv sync` (Linux/CPU) or `uv sync --extra engine` (Windows/GPU)
- `uv run pytest` (CPU suite; markers `gpu`, `nuke`, `silhouette`, `slow` are opt-in with `-m`)
- `uv run python tools/make_synthetic.py --help`
