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

from sam3roto.cli import create_project
from sam3roto.cli import main as cli_main
from sam3roto.core.project import Project
from sam3roto.core.prompts import PromptLog
from sam3roto.engine.chunking import plan_windows
from sam3roto.engine.fake import FakeSamAdapter
from sam3roto.engine.server import Engine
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
    PromptLog(eng.folder / "prompts.jsonl").append(frame, obj, "pos_click")  # type: ignore[operator]
    p = P.PromptPoints(frame=frame, obj=obj, points=[_center(frame)], labels=[1])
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
    r = eng.session_open(P.SessionOpen(project=str(project)))
    assert r["frame_count"] == 30 and r["model_size"] == [320, 200] and r["scale"] == 1.0
    assert len(list((project / "cache" / "model_frames").glob("*/*.jpg"))) == 30
    assert rec.of("progress")[-1]["done"] == 30


def test_click_then_propagate_both(shot_dir: Path, project: Path) -> None:
    eng, rec = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project)))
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
    eng.session_open(P.SessionOpen(project=str(project)))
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
    eng.session_open(P.SessionOpen(project=str(project)))
    _click(eng, 1010)
    _propagate(eng, start=1010, direction="both", in_frame=1008, out_frame=1012)
    assert eng.store is not None
    assert eng.store.frames("obj_0001") == list(range(1008, 1013))


def test_locked_object_rejected_and_skipped(shot_dir: Path, project: Path) -> None:
    """FR-LAY-01: lock prevents prompts and propagation from changing that object."""
    eng, _ = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project)))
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
    eng.session_open(P.SessionOpen(project=str(project)))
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
    eng.session_open(P.SessionOpen(project=str(project)))
    _click(eng, 1001)
    _propagate(eng, start=1001, direction="fwd")
    assert eng.store is not None
    assert eng.store.frames("obj_0001") == list(range(FIRST, LAST + 1))
    assert min(_gt_iou(shot_dir, eng.store, "obj_0001", f) for f in range(FIRST, LAST + 1)) > 0.98
    assert len(list((eng.mf.folder).glob("win_*"))) >= 2  # type: ignore[union-attr]


def test_oom_retry_then_e_oom(shot_dir: Path, project: Path) -> None:
    eng, rec = _engine(shot_dir, chunk_len=40, oom_over=25)
    eng.session_open(P.SessionOpen(project=str(project)))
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
    eng.session_open(P.SessionOpen(project=str(project)))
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
    eng.session_open(P.SessionOpen(project=str(project)))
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
    eng.session_open(P.SessionOpen(project=str(project)))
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
    eng.session_open(P.SessionOpen(project=str(project)))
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
    eng.session_open(P.SessionOpen(project=str(project)))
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
    eng.session_open(P.SessionOpen(project=str(project)))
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
    eng.session_open(P.SessionOpen(project=str(project)))
    _click(eng, 1001)
    adapter.oom_over = 15
    _propagate(eng, start=1001, direction="fwd")
    done = rec.of("job_done")[-1]
    assert done["status"] == "failed" and done["error"]["data"]["name"] == "E_OOM"
    assert eng.chunk_len == 24


def test_release_gpu(shot_dir: Path, project: Path) -> None:
    eng, _ = _engine(shot_dir)
    eng.session_open(P.SessionOpen(project=str(project)))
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
