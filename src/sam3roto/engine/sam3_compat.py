"""Import shims for the pinned sam3 commit (docs/sam3_api_notes.md).

`sam3.model_builder` does `import pkg_resources` at module level and uses only
`pkg_resources.resource_filename` to find its bundled BPE vocabulary. setuptools 81+
no longer ships `pkg_resources`, so when it is missing we register a minimal stand-in
backed by `importlib.resources`. Import sam3 only through `load_model_builder`, so the
shim is always in place first (`import sam3` alone pulls in `model_builder`).
"""

import importlib
import importlib.resources
import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def resource_filename(package: str, resource: str) -> str:
    """`pkg_resources.resource_filename` for a package installed as a plain directory."""
    target = importlib.resources.files(package).joinpath(*resource.split("/"))
    if not isinstance(target, Path):
        raise NotImplementedError(
            f"{package} is not installed as a directory; cannot resolve {resource!r}"
        )
    return str(target)


def _has_real_pkg_resources() -> bool:
    return importlib.util.find_spec("pkg_resources") is not None


def ensure_pkg_resources() -> None:
    """Register the stand-in unless `pkg_resources` is loaded or importable. Idempotent."""
    if "pkg_resources" in sys.modules or _has_real_pkg_resources():
        return
    shim = ModuleType("pkg_resources", "sam3roto stand-in: resource_filename only.")
    vars(shim)["resource_filename"] = resource_filename
    sys.modules["pkg_resources"] = shim


def load_model_builder() -> ModuleType:
    """Import `sam3.model_builder` with the shims in place."""
    ensure_pkg_resources()
    return importlib.import_module("sam3.model_builder")
