"""FR-PRJ-04 (save/reopen), PRD 8 project.json (schema 2, PRD_3D 8) and prompts.jsonl."""

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from sam3roto.core.atomic import write_json_atomic
from sam3roto.core.migrations import MIGRATIONS, migrate
from sam3roto.core.project import (
    SCHEMA_VERSION,
    PlateInfo,
    Project,
    ReconScale,
    convert_layout,
    is_project,
    project_file,
    project_folder,
)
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
    assert MIGRATIONS[1](copy.deepcopy(v1)) == _fixture("project_v2")
    assert migrate(copy.deepcopy(v1)) == _v3()  # on through every later step
    assert v1 == _fixture("project_v1")  # the input is not modified


def test_v1_project_opens_and_saves_as_v3(tmp_path: Path) -> None:
    """FR-PRJ-04: a schema 1 project opens in this app and is saved as schema 3, in its
    `.s3r` file (decision 0016)."""
    p = Project.load(FIXTURES / "project_v1")
    assert p.schema_version == SCHEMA_VERSION == 3
    assert (p.mode, p.plate.kind, p.plate.source_colorspace) == ("roto", "exr_sequence", "lin_srgb")
    assert p.performance["roto"].preset == "balanced" and p.reconstructions == []
    assert p.object("obj_0001").rekey_frames == [1060]
    p.save(tmp_path / "sh")
    saved = json.loads((tmp_path / "sh" / "sh.s3r").read_text(encoding="utf-8"))
    golden = _v3()
    assert saved == golden
    assert list(saved) == list(golden) and list(saved["plate"]) == list(golden["plate"])
    assert "colorspace" not in saved["plate"]


def test_v2_fixture_loads_as_v3_and_v3_unchanged() -> None:
    assert Project.load(FIXTURES / "project_v2").to_dict() == _v3()
    assert Project.load(FIXTURES / "project_v3").to_dict() == _v3()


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


def _v3() -> dict[str, Any]:
    return json.loads((FIXTURES / "project_v3" / "project_v3.s3r").read_text(encoding="utf-8"))


def test_migrate_v2_fixture_to_v3_golden() -> None:
    """Decision 0016: schema 3 moves the project file to `<name>.s3r`; its content is the
    same."""
    v2 = _fixture("project_v2")
    assert migrate(copy.deepcopy(v2)) == _v3()
    assert v2 == _fixture("project_v2")


def test_a_project_is_a_folder_holding_its_s3r_file(tmp_path: Path) -> None:
    """Decision 0016: `sh010/sh010.s3r`; the folder or the file opens it."""
    p = _project()
    folder = tmp_path / "sh010"
    p.save(folder)
    assert [x.name for x in folder.iterdir()] == ["sh010.s3r"]
    assert project_file(folder) == folder / "sh010.s3r"
    assert project_folder(folder / "sh010.s3r") == folder and project_folder(folder) == folder
    assert Project.load(folder / "sh010.s3r").to_dict() == Project.load(folder).to_dict()
    saved = json.loads((folder / "sh010.s3r").read_text(encoding="utf-8"))
    assert saved["schema_version"] == SCHEMA_VERSION == 3
    named = tmp_path / "x.s3r"  # a folder named like a project file keeps the name inside
    p.save(named)
    assert (named / "x.s3r").is_file()
    moved = folder.rename(tmp_path / "shot")  # the artist renamed the folder
    assert project_file(moved) == moved / "sh010.s3r"
    p.save(moved)
    assert [x.name for x in moved.iterdir()] == ["sh010.s3r"]


def test_a_project_from_before_converts_in_place(tmp_path: Path) -> None:
    """Decision 0016: `project.json` becomes `<folder name>.s3r` in the same folder, which
    keeps its name; written before `project.json` is removed."""
    folder = tmp_path / "ELOT0191.s3r"
    shutil.copytree(FIXTURES / "project_v2", folder)
    assert is_project(folder) and Project.load(folder).schema_version == 3
    assert convert_layout(folder)
    assert [x.name for x in folder.iterdir()] == ["ELOT0191.s3r"]
    assert json.loads((folder / "ELOT0191.s3r").read_text(encoding="utf-8")) == _v3()
    assert not convert_layout(folder)  # nothing left to do
    assert project_folder(FIXTURES / "project_v1" / "project.json") == FIXTURES / "project_v1"


def test_a_folder_that_is_not_one_project(tmp_path: Path) -> None:
    assert not is_project(tmp_path)
    with pytest.raises(FileNotFoundError, match="not a SAM 3 Roto project"):
        Project.load(tmp_path)
    _project().save(tmp_path)
    (tmp_path / "copy.s3r").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="several project files"):
        Project.load(tmp_path)
