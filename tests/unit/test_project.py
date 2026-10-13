"""FR-PRJ-04 (save/reopen), PRD 8 project.json (schema 2, PRD_3D 8) and prompts.jsonl."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from sam3roto.core.atomic import write_json_atomic
from sam3roto.core.migrations import migrate
from sam3roto.core.project import SCHEMA_VERSION, PlateInfo, Project, ReconScale
from sam3roto.core.prompts import PromptLog


def _project() -> Project:
    return Project(PlateInfo("D:/sh010/plate.####.exr", 1001, 1120, 2048, 1152))


def test_roundtrip(tmp_path: Path) -> None:
    p = _project()
    car = p.add_object("car_1")
    tree = p.add_object("tree_1")
    car.holdouts.append(tree.id)
    car.spline.max_points = 24
    p.color.gain = 1.73
    p.save(tmp_path)
    q = Project.load(tmp_path)
    assert q.to_dict() == p.to_dict()
    assert q.object("obj_0001").spline.max_points == 24
    assert q.layer_order == ["obj_0002", "obj_0001"]  # newest in front


def test_ids_and_unique_names() -> None:
    p = _project()
    a, b = p.add_object(), p.add_object()
    assert (a.id, b.id) == ("obj_0001", "obj_0002") and a.color != b.color
    p.remove_object(a.id)
    assert p.add_object().id == "obj_0003"
    with pytest.raises(ValueError):
        p.add_object(b.name)


def test_remove_object_clears_holdouts() -> None:
    p = _project()
    a, b = p.add_object(), p.add_object()
    a.holdouts.append(b.id)
    p.remove_object(b.id)
    assert a.holdouts == [] and p.layer_order == [a.id]


def test_newer_schema_refused(tmp_path: Path) -> None:
    d = _project().to_dict()
    d["schema_version"] = 99
    (tmp_path / "project.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="newer"):
        Project.load(tmp_path)


def test_atomic_write_leaves_no_tmp(tmp_path: Path) -> None:
    write_json_atomic(tmp_path / "x.json", {"a": 1})
    assert [f.name for f in tmp_path.iterdir()] == ["x.json"]


def test_prompt_log_append_remove_replay(tmp_path: Path) -> None:
    log = PromptLog(tmp_path / "prompts.jsonl")
    a = log.append(1040, "obj_0001", "pos_click", {"x": 812.5, "y": 433.0}, "9f1c")
    b = log.append(1060, "obj_0001", "neg_click", {"x": 10.0, "y": 20.0})
    log.append(1001, "obj_0002", "box", {"box": [0, 0, 10, 10]})
    log.remove(b.seq)
    again = PromptLog(tmp_path / "prompts.jsonl")
    assert [p.seq for p in again.entries] == [1, 2, 3, 4]
    assert [p.seq for p in again.active()] == [a.seq, 3]
    assert again.anchors("obj_0001") == [1040]
    with pytest.raises(KeyError):
        again.remove(4)
    with pytest.raises(ValueError):
        again.append(1, "obj_0001", "lasso")  # type: ignore[arg-type]


def test_prompt_log_concept_group(tmp_path: Path) -> None:
    """Decision 0007: concept objects stay in their text's group until clicked or boxed."""
    log = PromptLog(tmp_path / "prompts.jsonl")
    log.append(1001, "obj_0001", "concept", {"text": "headrest"})
    log.append(1001, "obj_0002", "concept", {"text": "headrest"})
    log.append(1001, "obj_0003", "pos_click", {"x": 1.0, "y": 2.0})
    assert log.concept("obj_0001") == "headrest"
    assert log.concept("obj_0003") is None
    assert log.concept("obj_0009") is None
    click = log.append(1010, "obj_0002", "neg_click", {"x": 5.0, "y": 5.0})
    assert log.concept("obj_0002") is None
    log.remove(click.seq)  # undoing the click puts it back in the concept group
    assert PromptLog(tmp_path / "prompts.jsonl").concept("obj_0002") == "headrest"


FIXTURES = Path(__file__).parents[1] / "fixtures"


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name / "project.json").read_text(encoding="utf-8"))


def test_migrate_v1_fixture_to_v2_golden() -> None:
    """PRD 8 versioning rules, PRD_3D 8: migration 1 to 2 against fixed files."""
    v1 = _fixture("project_v1")
    v2 = migrate(copy.deepcopy(v1))
    assert v2 == _fixture("project_v2")
    assert v1 == _fixture("project_v1")  # the input is not modified


def test_v1_project_opens_and_saves_as_v2(tmp_path: Path) -> None:
    """FR-PRJ-04: a schema 1 project opens in this app and is saved as schema 2."""
    p = Project.load(FIXTURES / "project_v1")
    assert p.schema_version == SCHEMA_VERSION == 2
    assert (p.mode, p.plate.kind, p.plate.source_colorspace) == ("roto", "exr_sequence", "lin_srgb")
    assert p.performance["roto"].preset == "balanced" and p.reconstructions == []
    assert p.object("obj_0001").rekey_frames == [1060]
    p.save(tmp_path)
    saved = json.loads((tmp_path / "project.json").read_text(encoding="utf-8"))
    golden = _fixture("project_v2")
    assert saved == golden
    assert list(saved) == list(golden) and list(saved["plate"]) == list(golden["plate"])
    assert "colorspace" not in saved["plate"]


def test_v2_fixture_loads_unchanged() -> None:
    assert Project.load(FIXTURES / "project_v2").to_dict() == _fixture("project_v2")


def test_roundtrip_mode_performance_reconstructions(tmp_path: Path) -> None:
    """PRD_3D 8 and PERFORMANCE 2: the v1.1 blocks survive save and reopen."""
    p = _project()
    statue = p.add_object("statue_1")
    p.mode = "3d"
    p.plate.kind = "image_sequence"
    p.plate.source_colorspace = "srgb_display"
    p.performance["3d"].preset = "quality"
    p.performance["roto"].overrides["chunk_len"] = 120
    rec = p.add_reconstruction(statue.id)
    rec.views = [1012, 1040, 1077]
    rec.active_version = 3
    rec.export.scale_cm = ReconScale("height", 180.0)
    p.save(tmp_path)
    q = Project.load(tmp_path)
    assert q.to_dict() == p.to_dict()
    r = q.reconstructions[0]
    assert (r.id, r.name, r.obj, r.view_mode) == ("rec_0001", "statue_1", statue.id, "multi")
    assert r.export.scale_cm == ReconScale("height", 180.0) and r.export.pivot == "bottom_center"
    assert q.performance["roto"].overrides == {"chunk_len": 120}


def test_reconstruction_ids_and_names() -> None:
    p = _project()
    a = p.add_object("statue_1")
    r1, r2 = p.add_reconstruction(a.id), p.add_reconstruction(a.id)
    assert (r1.id, r2.id) == ("rec_0001", "rec_0002")
    assert (r1.name, r2.name) == ("statue_1", "statue_1_2")
    with pytest.raises(KeyError):
        p.add_reconstruction("obj_0099")
    with pytest.raises(ValueError):
        p.add_reconstruction(a.id, name="statue_1")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("mode",), "paint"),
        (("plate", "kind"), "dpx_sequence"),
        (("plate", "source_colorspace"), "acescg"),
        (
            ("reconstructions",),
            [{"id": "rec_0001", "name": "a", "obj": "obj_0001", "view_mode": "all"}],
        ),
    ],
)
def test_invalid_v2_values_refused(tmp_path: Path, path: tuple[str, ...], value: Any) -> None:
    d = _fixture("project_v2")
    target = d
    for k in path[:-1]:
        target = target[k]
    target[path[-1]] = value
    (tmp_path / "project.json").write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError):
        Project.load(tmp_path)
