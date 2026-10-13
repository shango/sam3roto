"""FR-PRJ-04 (save/reopen), PRD 8 project.json and prompts.jsonl."""

import json
from pathlib import Path

import pytest

from sam3roto.core.atomic import write_json_atomic
from sam3roto.core.project import PlateInfo, Project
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
