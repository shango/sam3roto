"""PRD 3 (pinned sam3): the pkg_resources stand-in lets sam3 import on setuptools 81+."""

import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

import sam3roto
from sam3roto.engine import sam3_compat


@pytest.fixture
def no_pkg_resources(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = sys.modules.pop("pkg_resources", None)
    monkeypatch.setattr(sam3_compat, "_has_real_pkg_resources", lambda: False)
    yield
    sys.modules.pop("pkg_resources", None)
    if saved is not None:
        sys.modules["pkg_resources"] = saved


def test_resource_filename_resolves_package_files() -> None:
    expected = Path(sam3roto.__file__).parent / "engine" / "adapter.py"
    got = sam3_compat.resource_filename("sam3roto", "engine/adapter.py")
    assert Path(got) == expected
    assert Path(got).is_file()


def test_shim_registered_when_pkg_resources_missing(no_pkg_resources: None) -> None:
    sam3_compat.ensure_pkg_resources()
    import pkg_resources  # pyright: ignore[reportMissingImports]

    path = pkg_resources.resource_filename("sam3roto", "engine/adapter.py")
    assert Path(path).is_file()


def test_shim_is_idempotent(no_pkg_resources: None) -> None:
    sam3_compat.ensure_pkg_resources()
    first = sys.modules["pkg_resources"]
    sam3_compat.ensure_pkg_resources()
    assert sys.modules["pkg_resources"] is first


def test_existing_pkg_resources_left_alone(no_pkg_resources: None) -> None:
    real = ModuleType("pkg_resources")
    sys.modules["pkg_resources"] = real
    sam3_compat.ensure_pkg_resources()
    assert sys.modules["pkg_resources"] is real
