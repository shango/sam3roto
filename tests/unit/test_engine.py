"""M1 engine: FR-SEG-01/02/03/04/05/06/07, FR-LAY-01 lock, PRD 7 chunking and OOM, NFR-08."""

import itertools
import json
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from make_synthetic import ShotSpec, _pose, make_shot, write_shot

from sam3roto.cli import create_project, prompt_groups
from sam3roto.cli import main as cli_main
from sam3roto.core.project import Project
from sam3roto.core.prompts import PromptLog
from sam3roto.engine.chunking import plan_windows
from sam3roto.engine.fake import FakeSamAdapter
from sam3roto.engine.server import Engine, dispatch
from sam3roto.rpc import protocol as P
from sam3roto.rpc.protocol import RpcError
from sam3roto.store.masks import MaskStore

SPEC = ShotSpec(shape="star", motion="translate", frames=30, width=320, height=200, radius=40)
FIRST, LAST = SPEC.first, SPEC.first + SPEC.frames - 1


# Chunk planning ---------------------------------------------------------------


def test_plan_windows_single() -> None:
    assert plan_windows(1001, 1100, 200) == [(1001, 1100)]
    assert plan_windows(1100, 1001, 200) == [(1100, 1001)]


def test_plan_windows_overlap_fwd_and_bwd() -> None:
    w = plan_windows(0, 99, 40)
    assert w == [(0, 39), (30, 69), (60, 99)]
    assert all(a[1] - b[0] + 1 == 10 for a, b in itertools.pairwise(w))
    assert plan_windows(99, 0, 40) == [(99, 60), (69, 30), (39, 0)]


def test_plan_windows_rejects_tiny_chunks() -> None:
    with pytest.raises(ValueError):
        plan_windows(0, 99, 10)


# In-process engine -------------------------------------------------------------


@pytest.fixture(scope="module")
def shot_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("shot")
    write_shot(make_shot(SPEC), d)
    return d


@pytest.fixture
def project(shot_dir: Path, tmp_path: Path) -> Path:
    folder = tmp_path / "sh.s3r"
    proj = create_project(str(shot_dir / "plate" / "plate.####.exr"), folder)
    proj.add_object("star")
    proj.add_object("other")
    proj.save(folder)
    return folder


class Recorder:
    def __init__(self) -> None:
        self.msgs: list[dict[str, Any]] = []

    def __call__(self, msg: dict[str, Any]) -> None:
        self.msgs.append(msg)

    def of(self, method: str) -> list[dict[str, Any]]:
        return [m["params"] for m in self.msgs if m.get("method") == method]


def _engine(shot_dir: Path, chunk_len: int = 200, **kw: Any) -> tuple[Engine, Recorder]:
    rec = Recorder()
    return Engine(FakeSamAdapter(shot_dir / "gt.npz", **kw), rec, chunk_len), rec


def _center(frame: int) -> tuple[float, float]:
    cx, cy, _, _ = _pose(SPEC, frame - FIRST)
    return float(cx), float(cy)


def _click(eng: Engine, frame: int, obj: str = "obj_0001") -> dict[str, Any]:
    x, y = _center(frame)
    PromptLog(eng.folder / "prompts.jsonl").append(frame, obj, "pos_click", {"x": x, "y": y})  # type: ignore[operator]
    p = P.PromptPoints(frame=frame, obj=obj, points=[(x, y)], labels=[1])
    return eng.prompt_points(p)


def _propagate(eng: Engine, **kw: Any) -> dict[str, Any]:
    replies: list[Any] = []
    eng.propagate(P.Propagate(**kw), replies.append)
    return replies[0]


def _gt_iou(shot_dir: Path, store: MaskStore, obj: str, frame: int) -> float:
    rec = store.get(obj, frame)
    assert rec is not None, frame
    gt = np.load(shot_dir / "gt.npz")["masks"][frame - FIRST].astype(np.uint8)
    gt = cv2.resize(gt, rec.mask.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
    return float((gt & rec.mask).sum() / (gt | rec.mask).sum())


def test_session_open_builds_model_frames(shot_dir: Path, project: Path) -> None:
    eng, rec = _engine(shot_dir)
    r = eng.session_open(P.SessionOpen(project=str(project), wait=True))
    assert r["frame_count"] == 30 and r["model_size"] == [320, 200] and r["scale"] == 1.0
    assert len(list((project / "cache" / "model_frames").glob("*/*.jpg"))) == 30
    assert rec.of("progress")[-1]["done"] == 30


def _built(rec: Recorder) -> list[int]:
    return [p["frame"] for p in rec.of("progress") if p["job"] == "build_frames"]


def test_prompts_work_while_the_model_frames_are_made(shot_dir: Path, project: Path) -> None:
    """Decision 0015 item 6: `session.open` replies once the frame on screen exists; a click
    there gets its mask from a session of the frames made so far, a click ahead of the pass
    has its frame made next, and a propagation waits for every frame, then runs in the full
    window with the prompts replayed (decision 0010 item 2), not restarted from the masks."""
    rec = Recorder()
    adapter = FakeSamAdapter(shot_dir / "gt.npz")
    eng = Engine(adapter, rec, frame_delay=0.1)  # 30 frames, one at a time: about 3 s
    r = eng.session_open(P.SessionOpen(project=str(project), frame=1005))
    assert r["frame_count"] == 30 and r["model_size"] == [320, 200]
    assert eng.frames is not None and not eng.frames.ready()
    assert _click(eng, 1005)["version"] == 1
    assert eng.partial and eng.session is not None and eng.session[1] < LAST
    assert eng.session[0] < eng.session[1]  # never one frame: SAM 3.1 needs two (0017)
    _click(eng, 1028, "obj_0002")  # ahead of the pass
    assert _built(rec).index(1028) < 10, _built(rec)  # in order it is the 28th
    _propagate(eng, start=1005, direction="both", objs=["obj_0001"])
    assert rec.of("job_done")[-1]["status"] == "ok"
    assert eng.frames.ready() and not eng.partial
    assert adapter.opened[-1] == (0, 30)
    assert not [r for r in adapter.restarts if r[1] == "obj_0001"]  # its click replayed
    assert eng.store is not None
    assert eng.store.frames("obj_0001") == list(range(FIRST, LAST + 1))
    assert min(_gt_iou(shot_dir, eng.store, "obj_0001", f) for f in range(FIRST, LAST + 1)) > 0.99


def test_a_propagation_waiting_for_the_frames_can_be_cancelled(
    shot_dir: Path, project: Path
) -> None:
    """Decision 0015 item 6, FR-SEG-05: Esc while tracking waits for the frames."""
    rec = Recorder()
    eng = Engine(FakeSamAdapter(shot_dir / "gt.npz"), rec, frame_delay=0.1)
    eng.session_open(P.SessionOpen(project=str(project), frame=1001))
    _click(eng, 1001)
    eng.propagate(P.Propagate(start=1001, direction="fwd"), lambda r: eng.cancelled.add(r["job"]))
    assert rec.of("job_done")[-1]["status"] == "cancelled"
    assert eng.frames is not None and not eng.frames.ready()
    assert eng.store is not None and eng.store.frames("obj_0001") == [1001]
    eng.session_close()


def test_click_then_propagate_both(shot_dir: Path, project: Path) -> None:
    eng, rec = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    r = _click(eng, 1010)
    assert r["version"] == 1
    assert _propagate(eng, start=1010, direction="both")["job"]
    assert rec.of("job_done")[-1]["status"] == "ok"
    assert eng.store is not None
    assert eng.store.frames("obj_0001") == list(range(FIRST, LAST + 1))
    assert min(_gt_iou(shot_dir, eng.store, "obj_0001", f) for f in range(FIRST, LAST + 1)) > 0.99
    # Anchor frame keeps its prompt mask.
    anchor = eng.store.get("obj_0001", 1010)
    assert anchor is not None and anchor.source == "prompt"


def test_anchor_stops_propagation(shot_dir: Path, project: Path) -> None:
    """FR-SEG-06: correction re-propagation stops before the next anchor."""
    eng, _ = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1005)
    _click(eng, 1020)
    _propagate(eng, start=1005, direction="fwd")
    assert eng.store is not None
    frames = eng.store.frames("obj_0001")
    assert frames == list(range(1005, 1021))
    rec = eng.store.get("obj_0001", 1020)
    assert rec is not None and rec.source == "prompt" and rec.version == 1


def test_in_out_range(shot_dir: Path, project: Path) -> None:
    """FR-SEG-07: frames outside in/out are untouched."""
    eng, _ = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1010)
    _propagate(eng, start=1010, direction="both", in_frame=1008, out_frame=1012)
    assert eng.store is not None
    assert eng.store.frames("obj_0001") == list(range(1008, 1013))


def test_locked_object_rejected_and_skipped(shot_dir: Path, project: Path) -> None:
    """FR-LAY-01: lock prevents prompts and propagation from changing that object."""
    eng, _ = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1010)
    proj = Project.load(project)
    proj.object("obj_0001").locked = True
    proj.save(project)
    with pytest.raises(RpcError) as e:
        _click(eng, 1011)
    assert e.value.name == "E_PARAMS"
    _propagate(eng, start=1010, direction="fwd")
    assert eng.store is not None and eng.store.frames("obj_0001") == [1010]


def test_box_and_concept(shot_dir: Path, project: Path) -> None:
    """FR-SEG-02, FR-SEG-03."""
    eng, rec = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    cx, cy = _center(1001)
    eng.prompt_box(
        P.PromptBox(frame=1001, obj="obj_0002", box=(cx - 60, cy - 60, cx + 60, cy + 60))
    )
    assert eng.store is not None and _gt_iou(shot_dir, eng.store, "obj_0002", 1001) > 0.99
    r = eng.prompt_concept(P.PromptConcept(frame=1001, text="star"))
    assert r["objs"] == [{"id": "obj_0003", "name": "star_1"}]
    assert rec.of("objects_added")[0]["objs"] == r["objs"]
    assert eng.store.get("obj_0003", 1001) is not None


def test_chunked_equals_unchunked(shot_dir: Path, project: Path, tmp_path: Path) -> None:
    eng, _ = _engine(shot_dir, chunk_len=12)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1001)
    _propagate(eng, start=1001, direction="fwd")
    assert eng.store is not None
    assert eng.store.frames("obj_0001") == list(range(FIRST, LAST + 1))
    assert min(_gt_iou(shot_dir, eng.store, "obj_0001", f) for f in range(FIRST, LAST + 1)) > 0.98
    assert len(list((eng.mf.folder).glob("win_*"))) >= 2  # type: ignore[union-attr]


def test_first_windows_continue_the_prompt_session(shot_dir: Path, project: Path) -> None:
    """Decision 0010 item 2: both legs start inside the session the click was made in, so
    the clicked object never restarts from its stored mask on the prompt frame; later
    windows restart as before, seeded `overlap` frames back."""
    eng, rec = _engine(shot_dir, chunk_len=24)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1015)
    fake: FakeSamAdapter = eng.adapter  # type: ignore[assignment]
    assert fake.opened == [(2, 24)]  # the prompt session covers 1003-1026
    _propagate(eng, start=1015, direction="both")
    assert rec.of("job_done")[-1]["status"] == "ok"
    # fwd 1015-1026 and bwd 1015-1003 in the prompt session, then 1017-1030 and 1012-1001.
    assert fake.opened == [(2, 24), (16, 14), (0, 12)]
    assert [(f + FIRST, o) for f, o, _ in fake.restarts] == [
        (1017, "obj_0001"),
        (1012, "obj_0001"),
    ]
    assert eng.store is not None
    assert eng.store.frames("obj_0001") == list(range(FIRST, LAST + 1))
    assert min(_gt_iou(shot_dir, eng.store, "obj_0001", f) for f in range(FIRST, LAST + 1)) > 0.98
    anchor = eng.store.get("obj_0001", 1015)
    assert anchor is not None and anchor.source == "prompt"
    last = rec.of("progress")[-1]
    assert last["done"] == last["total"] == LAST - FIRST


def test_restarts_get_every_other_objects_mask(shot_dir: Path, project: Path) -> None:
    """Decision 0010 item 1: a restarting object gets the other objects' masks on the
    restart frame as neighbours, including objects outside this propagation."""
    eng, _ = _engine(shot_dir, chunk_len=24)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1015)
    cx, cy = _center(1015)
    box = (cx - 60, cy - 60, cx + 60, cy + 60)
    eng.prompt_box(P.PromptBox(frame=1015, obj="obj_0002", box=box))
    _propagate(eng, start=1015, direction="both")
    fake: FakeSamAdapter = eng.adapter  # type: ignore[assignment]
    got = sorted((f + FIRST, o, n) for f, o, n in fake.restarts)
    assert got == [
        (1012, "obj_0001", 1),
        (1012, "obj_0002", 1),
        (1017, "obj_0001", 1),
        (1017, "obj_0002", 1),
    ]
    # Only obj_0001 propagates now; obj_0002's stored masks still count as a neighbour.
    fake.restarts.clear()
    _click(eng, 1015)
    _propagate(eng, start=1015, direction="fwd", objs=["obj_0001"])
    assert [(f + FIRST, o, n) for f, o, n in fake.restarts] == [(1017, "obj_0001", 1)]


def test_oom_retry_then_e_oom(shot_dir: Path, project: Path) -> None:
    eng, rec = _engine(shot_dir, chunk_len=40, oom_over=25)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    with pytest.raises(Exception, match="OOM"):
        _click(eng, 1001)  # interactive session of 30 frames is over the limit
    eng.chunk_len = 24
    _click(eng, 1001)
    eng.adapter.oom_over = 15  # type: ignore[attr-defined]
    _propagate(eng, start=1001, direction="fwd")
    assert rec.of("job_done")[-1]["status"] == "ok" and eng.chunk_len == 12
    _click(eng, 1001)
    eng.adapter.oom_over = 5  # type: ignore[attr-defined]
    _propagate(eng, start=1001, direction="fwd")
    done = rec.of("job_done")[-1]
    assert done["status"] == "failed" and done["error"]["data"]["name"] == "E_OOM"


def test_cancel_keeps_finished_frames(shot_dir: Path, project: Path) -> None:
    """FR-SEG-05: cancel stops within 2 frames; finished frames kept."""
    eng, rec = _engine(shot_dir, delay=0.02)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1001)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            _propagate(eng, start=1001, direction="fwd")
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()

    def job_progress() -> list[dict[str, Any]]:
        return [p for p in rec.of("progress") if p["job"] != "build_frames"]

    deadline = time.monotonic() + 10
    while len(job_progress()) < 5:
        assert t.is_alive() and not errors, errors
        assert time.monotonic() < deadline
        time.sleep(0.005)
    job = job_progress()[-1]["job"]
    eng.cancelled.add(job)
    at_cancel = job_progress()[-1]["done"]
    t.join()
    assert rec.of("job_done")[-1]["status"] == "cancelled"
    assert eng.store is not None
    written = len(eng.store.frames("obj_0001")) - 1
    assert at_cancel <= written <= at_cancel + 2


# Out-of-process: CLI drives the engine over the pipe ------------------------------


def _cli_project(shot_dir: Path, tmp_path: Path) -> Path:
    folder = tmp_path / "cli.s3r"
    assert cli_main(["new", str(shot_dir / "plate" / "plate.####.exr"), str(folder)]) == 0
    return folder


def test_cli_end_to_end(shot_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = _cli_project(shot_dir, tmp_path)
    x, y = _center(1015)
    rc = cli_main(
        [
            "segment",
            str(folder),
            "--click",
            "1015",
            str(x),
            str(y),
            "--propagate",
            "both",
            "--start",
            "1015",
            "--adapter",
            "fake",
            "--fake-gt",
            str(shot_dir / "gt.npz"),
            "--chunk-len",
            "16",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "job ok" in out
    store = MaskStore(folder / "masks.sqlite")
    assert store.frames("obj_0001") == list(range(FIRST, LAST + 1))
    store.close()
    assert [p["kind"] for p in map(json.loads, open(folder / "prompts.jsonl"))] == ["pos_click"]


def test_prompt_groups_follow_command_line_order() -> None:
    """Decision 0010 item 2: each prompt goes to the `--obj` before it."""
    seq = [
        ("click", [1001.0, 5.0, 6.0]),
        ("obj", "obj_0002"),
        ("click", [1001.0, 1.0, 2.0]),
        ("neg", [1001.0, 3.0, 4.0]),
        ("click", [1003.0, 7.0, 8.0]),
        ("obj", "obj_0005"),
        ("box", [1001.0, 0.0, 0.0, 9.0, 9.0]),
        ("obj", "obj_0006"),
    ]
    assert prompt_groups(seq) == [
        (None, {1001: [(5.0, 6.0, 1)]}, None),
        ("obj_0002", {1001: [(1.0, 2.0, 1), (3.0, 4.0, 0)], 1003: [(7.0, 8.0, 1)]}, None),
        ("obj_0005", {}, [1001.0, 0.0, 0.0, 9.0, 9.0]),
        ("obj_0006", {}, None),
    ]


def test_cli_prompts_several_objects_then_propagates_in_one_run(
    shot_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Decision 0010 item 2: several objects prompted and propagated by one engine."""
    folder = _cli_project(shot_dir, tmp_path)
    proj = Project.load(folder)
    proj.add_object("a")
    proj.add_object("b")
    proj.save(folder)
    x, y = _center(1015)
    rc = cli_main(
        [
            "segment",
            str(folder),
            "--obj",
            "obj_0001",
            "--click",
            "1015",
            str(x),
            str(y),
            "--obj",
            "obj_0002",
            "--box",
            "1015",
            str(x - 60),
            str(y - 60),
            str(x + 60),
            str(y + 60),
            "--propagate",
            "both",
            "--start",
            "1015",
            "--adapter",
            "fake",
            "--fake-gt",
            str(shot_dir / "gt.npz"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "prompt obj_0001 @ 1015" in out and "box obj_0002 @ 1015" in out
    store = MaskStore(folder / "masks.sqlite")
    for o in ("obj_0001", "obj_0002"):
        assert store.frames(o) == list(range(FIRST, LAST + 1))
    store.close()
    log = [(p["obj"], p["kind"]) for p in map(json.loads, open(folder / "prompts.jsonl"))]
    assert log == [("obj_0001", "pos_click"), ("obj_0002", "box")]
    assert len(Project.load(folder).objects) == 2  # no new object


def test_cli_cancel(shot_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = _cli_project(shot_dir, tmp_path)
    x, y = _center(1001)
    rc = cli_main(
        [
            "segment",
            str(folder),
            "--click",
            "1001",
            str(x),
            str(y),
            "--propagate",
            "fwd",
            "--adapter",
            "fake",
            "--fake-gt",
            str(shot_dir / "gt.npz"),
            "--fake-delay",
            "0.03",
            "--cancel-after",
            "4",
        ]
    )
    assert rc == 0
    assert "job cancelled" in capsys.readouterr().out


def test_engine_busy_and_status(shot_dir: Path, project: Path) -> None:
    from sam3roto.rpc.client import spawn_engine

    eng = spawn_engine(
        engine_args=[
            "--adapter",
            "fake",
            "--fake-gt",
            str(shot_dir / "gt.npz"),
            "--fake-delay",
            "0.05",
        ]
    )
    try:
        eng.client.call("session.open", {"project": str(project)})
        x, y = _center(1001)
        eng.client.call(
            "prompt.points", {"frame": 1001, "obj": "obj_0001", "points": [[x, y]], "labels": [1]}
        )
        job = eng.client.call("propagate", {"start": 1001, "direction": "fwd"})["job"]
        assert eng.client.call("engine.status")["busy"] is True
        with pytest.raises(RpcError) as e:
            eng.client.call(
                "prompt.points",
                {"frame": 1002, "obj": "obj_0001", "points": [[x, y]], "labels": [1]},
            )
        assert e.value.name == "E_BUSY"
        eng.client.call("cancel", {"job": job})
        with pytest.raises(RpcError) as e2:
            eng.client.call("nope")
        assert e2.value.name == "E_METHOD"
    finally:
        eng.stop()


def test_kill_engine_mid_propagation_keeps_masks(shot_dir: Path, project: Path) -> None:
    """NFR-08: kill the engine at any moment; reopen loses at most the in-flight frame."""
    from sam3roto.rpc.client import spawn_engine

    seen: list[int] = []
    eng = spawn_engine(
        lambda m, p: seen.append(p["frame"]) if m == "mask_ready" else None,
        ["--adapter", "fake", "--fake-gt", str(shot_dir / "gt.npz"), "--fake-delay", "0.03"],
    )
    eng.client.call("session.open", {"project": str(project)})
    x, y = _center(1001)
    eng.client.call(
        "prompt.points", {"frame": 1001, "obj": "obj_0001", "points": [[x, y]], "labels": [1]}
    )
    eng.client.call("propagate", {"start": 1001, "direction": "fwd"})
    while len(seen) < 8:
        time.sleep(0.01)
    eng.proc.kill()  # SIGKILL on Unix, TerminateProcess on Windows
    eng.proc.wait()
    store = MaskStore(project / "masks.sqlite")
    frames = store.frames("obj_0001")
    assert set(seen) <= set(frames) and len(frames) <= len(seen) + 1
    for f in frames:
        assert store.get("obj_0001", f) is not None
    assert store.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    store.close()


# Decision 0007: object groups, logits, PRF-R09 ------------------------------------


def test_text_and_click_groups_run_separate_passes(shot_dir: Path, project: Path) -> None:
    """A text group and the click group propagate in separate passes in every window, and
    the text object is carried into each new window with its text."""
    eng, rec = _engine(shot_dir, chunk_len=12)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    fake = eng.adapter
    assert isinstance(fake, FakeSamAdapter)
    _click(eng, 1001)
    r = eng.prompt_concept(P.PromptConcept(frame=1001, text="star"))
    (new,) = r["objs"]
    log = PromptLog(project / "prompts.jsonl")
    log.append(1001, new["id"], "concept", {"text": "star"})
    proj = Project.load(project)
    proj.add_object(new["name"])
    proj.save(project)
    _propagate(eng, start=1001, direction="fwd")
    assert rec.of("job_done")[-1]["status"] == "ok"
    assert eng.store is not None
    for obj in ("obj_0001", new["id"]):
        assert eng.store.frames(obj) == list(range(FIRST, LAST + 1))
    windows = len(plan_windows(FIRST, LAST, 12))
    assert len(fake.passes_run) == 2 * windows
    assert all(len(p) == 1 for p in fake.passes_run)
    assert fake.group == {"obj_0001": None, new["id"]: "star"}  # last window's seeds
    done = rec.of("progress")[-1]
    assert done["done"] == done["total"]


def test_logits_stored_with_masks(shot_dir: Path, project: Path) -> None:
    """PRD 8 / PRF-R08: logits are stored with every prompt and propagated mask."""
    eng, _ = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1010)
    _propagate(eng, start=1010, direction="fwd")
    assert eng.store is not None
    for f in (1010, 1020):
        r = eng.store.get("obj_0001", f, logits=True)
        assert r is not None and r.logits is not None and r.logits.shape == (64, 64)
    eng.store_logits = False
    _click(eng, 1015)
    r = eng.store.get("obj_0001", 1015, logits=True)
    assert r is not None and r.logits is None


@pytest.mark.parametrize("thr", [0.3, 0.7])
def test_mask_threshold_applies_to_logits(shot_dir: Path, project: Path, thr: float) -> None:
    """PRF-R09: the output threshold grows or shrinks masks through the stored logits."""
    eng, _ = _engine(shot_dir)
    eng.mask_threshold = thr
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1010)
    assert eng.store is not None
    r = eng.store.get("obj_0001", 1010, logits=True)
    assert r is not None and r.logits is not None
    gt = np.load(shot_dir / "gt.npz")["masks"][1010 - FIRST]
    area, gt_area = r.mask.sum(), gt.sum()
    assert (area > gt_area) if thr < 0.5 else (area < gt_area)


# Performance settings (A13, PERFORMANCE 10) -------------------------------------------


@pytest.fixture(autouse=True)
def _no_machine_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI reads settings.toml under LOCALAPPDATA; never the real one in tests."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))


def _job_settings(store: MaskStore, kind: str) -> dict[str, Any]:
    rows = store.db.execute("SELECT params FROM jobs WHERE kind = ? ORDER BY rowid", (kind,))
    return json.loads(rows.fetchall()[-1][0])["settings"]


def test_capabilities_report_disabled_settings(shot_dir: Path) -> None:
    """FR-PRF-03: unusable settings come back with the reason."""
    eng, _ = _engine(shot_dir)
    caps = eng.capabilities()
    assert caps["gpu"] == "fake" and "Hopper" in caps["unavailable"]["use_fa3"]


def test_configure_next_job_waits_for_the_next_request(shot_dir: Path, project: Path) -> None:
    """FR-PRF-05: `next_job` values never change a running job; they apply at the next one."""
    eng, _ = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1010)
    r = eng.configure(P.Configure(settings={"chunk_len": 48, "PRF-R10": 0.55}))
    assert r == {"applied": ["chunk_len", "concept_threshold"], "needs_restart": [], "rejected": {}}
    assert eng.chunk_len == 200 and eng.adapter.settings == {}  # type: ignore[attr-defined]
    _propagate(eng, start=1010, direction="fwd")
    assert eng.chunk_len == 48
    assert eng.adapter.settings == {"concept_threshold": 0.55}  # type: ignore[attr-defined]
    assert eng.store is not None
    assert _job_settings(eng.store, "propagate")["settings"]["chunk_len"] == 48


def test_configure_restart_and_rejections(shot_dir: Path) -> None:
    """FR-PRF-05: `restart` values are reported back for the app to restart the engine."""
    eng, _ = _engine(shot_dir)
    r = eng.configure(
        P.Configure(
            settings={
                "max_objects": 8,
                "multiplex_count": 16,  # unchanged: no restart needed
                "use_fa3": True,
                "views": 4,
                "turbo": 1,
                "chunk_len": 9999,
                "long_edge": 1536,
                "vram_reserve_gb": 2.0,
            }
        )
    )
    assert r["needs_restart"] == ["max_objects"] and r["applied"] == ["vram_reserve_gb"]
    assert set(r["rejected"]) == {"use_fa3", "views", "turbo", "chunk_len", "long_edge"}
    assert "Hopper" in r["rejected"]["use_fa3"] and "unknown" in r["rejected"]["turbo"]
    assert eng.settings["vram_reserve_gb"] == 2.0  # live
    assert eng.settings["max_objects"] == 16 and eng.pending == {}


def test_every_job_stores_a_settings_snapshot(shot_dir: Path, project: Path) -> None:
    """FR-PRF-06: prompt and propagate jobs record the full effective settings and hash."""
    eng, _ = _engine(shot_dir, chunk_len=12)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1010)
    _propagate(eng, start=1010, direction="fwd")
    assert eng.store is not None
    for kind in ("prompt.points", "propagate"):
        snap = _job_settings(eng.store, kind)
        assert snap["mode"] == "roto" and len(snap["settings_hash"]) == 16
        assert snap["settings"]["chunk_len"] == 12 and snap["versions"]["model"] == "fake"
        assert snap["settings"]["long_edge"] == 2048  # the project's model frames, not a preset


def test_oom_fail_fast_policy(shot_dir: Path, project: Path) -> None:
    """FR-PRF-12, PRF-R14: fail fast reports E_OOM without halving the window."""
    rec = Recorder()
    adapter = FakeSamAdapter(shot_dir / "gt.npz", oom_over=25)
    eng = Engine(adapter, rec, settings={"oom_policy": "fail_fast", "chunk_len": 40})
    eng.chunk_len = 24  # under the fake's limit for the click itself
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, 1001)
    adapter.oom_over = 15
    _propagate(eng, start=1001, direction="fwd")
    done = rec.of("job_done")[-1]
    assert done["status"] == "failed" and done["error"]["data"]["name"] == "E_OOM"
    assert eng.chunk_len == 24


def test_release_gpu(shot_dir: Path, project: Path) -> None:
    eng, _ = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    assert eng.release_gpu() == {"released": True}
    assert eng.adapter.released == 1 and eng.store is None  # type: ignore[attr-defined]


def test_configure_and_capabilities_answer_during_a_job(shot_dir: Path, project: Path) -> None:
    """PERFORMANCE 10 over the pipe: both are answered at once while inference runs."""
    from sam3roto.rpc.client import spawn_engine

    args = ["--adapter", "fake", "--fake-gt", str(shot_dir / "gt.npz"), "--fake-delay", "0.05"]
    eng = spawn_engine(engine_args=args)
    try:
        eng.client.call("session.open", {"project": str(project)})
        x, y = _center(1001)
        eng.client.call(
            "prompt.points", {"frame": 1001, "obj": "obj_0001", "points": [[x, y]], "labels": [1]}
        )
        job = eng.client.call("propagate", {"start": 1001, "direction": "fwd"})["job"]
        r = eng.client.call("engine.configure", {"settings": {"mask_threshold": 0.6}})
        assert r["applied"] == ["mask_threshold"]
        assert eng.client.call("engine.capabilities")["gpu"] == "fake"
        with pytest.raises(RpcError) as e:
            eng.client.call("engine.release_gpu")
        assert e.value.name == "E_BUSY"
        eng.client.call("cancel", {"job": job})
    finally:
        eng.stop()


def test_cli_preset_and_set(
    shot_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """FR-PRF-11: `--preset` and `--set` reach the engine and the job snapshot."""
    folder = _cli_project(shot_dir, tmp_path)
    x, y = _center(1015)
    base = ["segment", str(folder), "--click", "1015", str(x), str(y), "--adapter", "fake"]
    base += ["--fake-gt", str(shot_dir / "gt.npz")]
    rc = cli_main([*base, "--preset", "fast", "--set", "mask_threshold=0.6", "--set", "PRF-R12=4"])
    assert rc == 0, capsys.readouterr().out
    store = MaskStore(folder / "masks.sqlite")
    s = _job_settings(store, "prompt.points")["settings"]
    store.close()
    assert (s["mask_threshold"], s["recondition_every"], s["store_logits"]) == (0.6, 4, False)
    for bad in (["--set", "chunk_len=9999"], ["--set", "long_edge=1536"], ["--set", "turbo=1"]):
        assert cli_main([*base, *bad]) == 2
        assert "error:" in capsys.readouterr().err


def test_cli_warns_above_500_frames(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """NFR-06, decision 0006 item 1: longer shots are outside the verified range."""
    spec = ShotSpec(shape="star", motion="static", frames=501, width=64, height=48, radius=10)
    write_shot(make_shot(spec), tmp_path / "long")
    assert (
        cli_main(
            ["new", str(tmp_path / "long" / "plate" / "plate.####.exr"), str(tmp_path / "l.s3r")]
        )
        == 0
    )
    assert "outside the verified range" in capsys.readouterr().err


# Undo, redo and corrections (FR-APP-03, decision 0012) ------------------------------


def _ui_click(
    eng: Engine, frame: int, xy: tuple[float, float], label: int = 1, obj: str = "obj_0001"
) -> dict[str, Any]:
    """As the UI does it: log the click, then send every active click of that object on
    that frame (`prompt.points` replaces the frame's points)."""
    log = PromptLog(eng.folder / "prompts.jsonl")  # type: ignore[operator]
    kind = "pos_click" if label else "neg_click"
    seq = log.append(frame, obj, kind, {"x": xy[0], "y": xy[1]}).seq
    mine = [
        p
        for p in log.active()
        if p.obj == obj and p.frame == frame and p.kind in ("pos_click", "neg_click")
    ]
    points = [(float(p.data["x"]), float(p.data["y"])) for p in mine]
    labels = [1 if p.kind == "pos_click" else 0 for p in mine]
    r = eng.prompt_points(P.PromptPoints(frame=frame, obj=obj, points=points, labels=labels))
    return {**r, "seq": seq}


def _fake(eng: Engine) -> FakeSamAdapter:
    assert isinstance(eng.adapter, FakeSamAdapter)
    return eng.adapter


def _area(store: MaskStore, frame: int, obj: str = "obj_0001") -> int:
    rec = store.get(obj, frame)
    return 0 if rec is None else int(rec.mask.sum())


def test_undo_and_redo_a_correction_and_a_propagation(shot_dir: Path, project: Path) -> None:
    """Decision 0012 items 1 and 2: undo shows the version before the job again and SAM
    forgets the object; redo gives back exactly the same masks."""
    eng, rec = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    store = eng.store
    assert store is not None
    _ui_click(eng, 1010, _center(1010))
    prop = _propagate(eng, start=1010, direction="fwd")["job"]
    shown = store.get("obj_0001", 1015)
    assert shown is not None and shown.source == "propagate"
    fix = _ui_click(eng, 1015, _center(1015), label=0)  # a correction on a propagated frame
    fixed = store.get("obj_0001", 1015)
    assert fixed is not None and fixed.version == shown.version + 1
    assert 0 < fixed.mask.sum() < shown.mask.sum()  # the propagated mask minus a disc
    log = PromptLog(project / "prompts.jsonl")
    log.remove(fix["seq"])  # the UI logs the undo first
    rec.msgs.clear()
    r = eng.job_undo(P.JobRef(job=fix["job"]))
    assert r["objs"] == {"obj_0001": [1015]}
    back = store.get("obj_0001", 1015)
    assert back is not None and back.version == shown.version
    np.testing.assert_array_equal(back.mask, shown.mask)
    assert [(m["frame"], m["objs"]) for m in rec.of("mask_ready")] == [(1015, ["obj_0001"])]
    assert "obj_0001" not in eng.seeded and "obj_0001" not in _fake(eng).held
    log.append(1015, "obj_0001", "neg_click", {"x": _center(1015)[0], "y": _center(1015)[1]})
    eng.job_redo(P.JobRef(job=fix["job"]))
    again = store.get("obj_0001", 1015)
    assert again is not None and again.version == fixed.version
    np.testing.assert_array_equal(again.mask, fixed.mask)
    # Back through the stack: the correction, then the propagation.
    eng.job_undo(P.JobRef(job=fix["job"]))
    rec.msgs.clear()
    r = eng.job_undo(P.JobRef(job=prop))
    assert r["objs"] == {"obj_0001": list(range(1011, LAST + 1))}
    assert store.frames("obj_0001") == [1010]
    assert [m["frame"] for m in rec.of("mask_ready")] == list(range(1011, LAST + 1))
    assert all(m["version"] == 0 for m in rec.of("mask_ready"))  # nothing left there
    done = eng.job_discard(P.JobDiscard(all_undone=True))
    assert sorted(done["discarded"]) == sorted([fix["job"], prop])
    assert store.db.execute("SELECT COUNT(*) FROM masks").fetchone()[0] == 1


def test_correction_after_reopen_starts_from_the_mask_on_screen(
    shot_dir: Path, project: Path
) -> None:
    """Decision 0012 item 3: a new engine has forgotten the shot. The object's prompts are
    replayed from the log (nothing written), and a lone negative click on a propagated
    frame starts from the mask the artist sees instead of from nothing."""
    eng, _ = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _ui_click(eng, 1010, _center(1010))
    _propagate(eng, start=1010, direction="fwd")
    eng.session_close()
    eng2, _ = _engine(shot_dir)
    eng2.session_open(P.SessionOpen(project=str(project), wait=True))
    store, fake = eng2.store, _fake(eng2)
    assert store is not None
    shown = _area(store, 1020)
    cx, cy = _center(1020)
    _ui_click(eng2, 1020, (cx, cy), label=0)
    assert fake.bases == [(1020 - FIRST, "obj_0001", 0)]  # the other object has no mask
    got = store.get("obj_0001", 1020)
    assert got is not None and 0.8 * shown < got.mask.sum() < shown
    assert not got.mask[round(cy), round(cx)]
    assert sorted(fake.held["obj_0001"]) == [1010 - FIRST, 1020 - FIRST]  # 1010 replayed
    first = store.get("obj_0001", 1010)
    assert first is not None and first.version == 1  # the replay writes nothing
    _ui_click(eng2, 1020, (cx + 8, cy), label=0)  # a second click keeps the same start
    assert len(fake.bases) == 1
    assert _area(store, 1020) < got.mask.sum()


def test_a_box_starts_fresh_and_replays_keep_both_kinds(shot_dir: Path, project: Path) -> None:
    """Decision 0012 item 3: a box says where the object is, so it never starts from the
    stored mask; replaying a frame with a box and clicks restores both."""
    eng, _ = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _ui_click(eng, 1010, _center(1010))
    _propagate(eng, start=1010, direction="fwd")
    eng.session_close()
    eng2, _ = _engine(shot_dir)
    eng2.session_open(P.SessionOpen(project=str(project), wait=True))
    cx, cy = _center(1020)
    box = (cx - 50, cy - 50, cx + 50, cy + 50)
    PromptLog(project / "prompts.jsonl").append(1020, "obj_0001", "box", {"box": list(box)})
    eng2.prompt_box(P.PromptBox(frame=1020, obj="obj_0001", box=box))
    assert _fake(eng2).bases == []
    eng2.session_close()
    eng3, _ = _engine(shot_dir)
    eng3.session_open(P.SessionOpen(project=str(project), wait=True))
    _ui_click(eng3, 1020, (cx, cy), label=0)
    held = _fake(eng3).held["obj_0001"][1020 - FIRST]
    assert held["box"] == box and held["labels"] == [0] and held["base"] is None


def test_job_requests_refuse_unknown_and_live_jobs(shot_dir: Path, project: Path) -> None:
    from sam3roto.engine.server import dispatch

    eng, _ = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    job = _ui_click(eng, 1010, _center(1010))["job"]
    for method, params in (
        ("job.undo", P.JobRef(job="nope")),
        ("job.redo", P.JobRef(job=job)),  # not undone
        ("job.discard", P.JobDiscard(jobs=[job])),  # live masks are never discarded
        ("job.discard", P.JobDiscard(jobs=["nope"])),
    ):
        with pytest.raises(RpcError) as e:
            dispatch(eng, method, params)
        assert e.value.name == "E_PARAMS", method
    assert dispatch(eng, "job.undo", P.JobRef(job=job))["objs"] == {"obj_0001": [1010]}
    assert dispatch(eng, "job.discard", P.JobDiscard(jobs=[job])) == {"discarded": [job]}


def test_mark_stale_flags_the_masks_of_the_open_session(shot_dir: Path, project: Path) -> None:
    """FR-COL-02, decision 0013 item 1: the Color tab asks the engine (the only writer of
    masks.sqlite) to flag every mask before it saves the new settings."""
    eng, _ = _engine(shot_dir)
    with pytest.raises(RpcError, match="E_SESSION"):
        eng.session_mark_stale()
    eng.session_open(P.SessionOpen(project=str(project), wait=True))
    _click(eng, FIRST)
    assert eng.session_mark_stale() == {"marked": 1}
    assert eng.store is not None
    rec = eng.store.get("obj_0001", FIRST)
    assert rec is not None and rec.stale
    assert dispatch(eng, "session.mark_stale", P.Empty()) == {"marked": 0}
    assert P.PARAMS["session.mark_stale"] is P.Empty
    assert "session.mark_stale" not in P.IMMEDIATE  # inference worker: E_BUSY during a job
