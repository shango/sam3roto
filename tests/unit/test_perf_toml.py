"""PERFORMANCE 2: the in-repo TOML writer for `settings.toml` and GPU profiles reads back
unchanged through `tomllib` (project owner chose it over tomli-w, 2026-10-13)."""

import math
import tomllib
from typing import Any

import numpy as np
import pytest

from sam3roto.perf.toml_write import dumps

CASES: list[dict[str, Any]] = [
    {},
    {"schema_version": 1, "name": "balanced", "on": True, "off": False},
    {"floats": [0.1, 1.0, -2.5, 1e-9, 1.5e300, 123456789.0], "ints": [0, -1, 2**63 - 1]},
    {"empty_list": [], "empty_table": {}, "nested": {"a": {"b": {"c": 1}}}},
    {"presets": {"roto": "balanced", "3d": "low_vram"}},
    {
        "quotes": 'a "b" \\c',
        "lines": "one\ntwo\tthree\r",
        "ctrl": "\x00\x1f\x7f",
        "uni": "caf\u00e9 \u2713",
    },
    {"odd keys": {"with.dot": 1, "": 2, "sp ace": 3, "caf\u00e9": 4}},
    {"mixed": [1, "two", 3.0, True, [4, [5]], {"inline": "table"}]},
    {"roto": {"benchmarks": [{"objects": 1, "peak_gb": 11.6}, {"objects": 4, "peak_gb": 15.7}]}},
    {"aot": [{"x": 1, "sub": {"y": 2}, "deeper": [{"z": 3}]}, {"x": 4}]},
    {"path": "C:\\Users\\Shadow\\AppData\\Local\\SAM3Roto\\compile_cache"},
]


@pytest.mark.parametrize("data", CASES)
def test_roundtrip(data: dict[str, Any]) -> None:
    assert tomllib.loads(dumps(data)) == data


def test_special_floats() -> None:
    back = tomllib.loads(dumps({"a": math.inf, "b": -math.inf, "c": math.nan}))
    assert back["a"] == math.inf and back["b"] == -math.inf and math.isnan(back["c"])


def _random_value(rng: np.random.Generator, depth: int) -> Any:
    kind = rng.integers(0, 7 if depth < 3 else 4)
    if kind == 0:
        return int(rng.integers(-(2**62), 2**62))
    if kind == 1:
        return float(rng.normal() * 10.0 ** rng.integers(-12, 12))
    if kind == 2:
        return bool(rng.integers(0, 2))
    if kind == 3:
        return "".join(chr(int(c)) for c in rng.integers(0, 0x2FF, rng.integers(0, 12)))
    if kind == 4:
        return [_random_value(rng, depth + 1) for _ in range(rng.integers(0, 4))]
    if kind == 5:
        return _random_table(rng, depth + 1)
    return [_random_table(rng, depth + 1) for _ in range(rng.integers(1, 3))]


def _random_table(rng: np.random.Generator, depth: int) -> dict[str, Any]:
    keys = ["k", "3d", "a b", "x.y", "", "\u00e9t\u00e9", 'q"uote']
    return {
        f"{keys[int(rng.integers(0, len(keys)))]}{i}": _random_value(rng, depth)
        for i in range(rng.integers(0, 5))
    }


@pytest.mark.parametrize("seed", range(200))
def test_random_documents_roundtrip(seed: int) -> None:
    data = _random_table(np.random.default_rng(seed), 0)
    assert tomllib.loads(dumps(data)) == data


@pytest.mark.parametrize("bad", [{"a": None}, {"a": object()}, {"a": 2**63}, {1: "x"}])
def test_unwritable_values_refused(bad: dict[Any, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        dumps(bad)
