"""PRD section 4: module import rules."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "sam3roto"

# Internal sam3roto packages each package may import (PRD 4, Modules table).
# `engine` also needs `rpc` for its server transport.
ALLOWED_INTERNAL = {
    "core": set(),
    "store": {"core"},
    "io": {"core"},
    "rpc": {"core"},
    "engine": {"core", "store", "io", "rpc", "perf"},
    "splines": {"core", "store", "io"},
    "export": {"core", "store", "io", "splines"},
    "perf": {"core"},  # PERFORMANCE 12; workers validate settings with its schema
    "ui": {"core", "store", "io", "rpc", "splines", "export", "perf"},
}
GPU_ONLY = {"torch", "sam3", "triton"}
UI_ONLY = {"PySide6"}


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


@pytest.mark.parametrize("pkg", sorted(ALLOWED_INTERNAL))
def test_import_rules(pkg: str) -> None:
    violations = []
    for py in (SRC / pkg).rglob("*.py"):
        for name in _imports(py):
            top = name.split(".")[0]
            if top == "sam3roto":
                parts = name.split(".")
                sub = parts[1] if len(parts) > 1 else ""
                if sub and sub != pkg and sub not in ALLOWED_INTERNAL[pkg]:
                    violations.append(f"{py.name}: {name}")
            elif top in GPU_ONLY and pkg != "engine":
                violations.append(f"{py.name}: {name}")
            elif top in UI_ONLY and pkg != "ui":
                violations.append(f"{py.name}: {name}")
    assert not violations, f"{pkg} breaks PRD 4 import rules: {violations}"
