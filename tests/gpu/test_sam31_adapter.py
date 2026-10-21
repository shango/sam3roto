"""B3: `Sam31Adapter` on a real plate (PRD 7, FR-SEG-01..04, NFR-03, decisions 0006, 0007).

Needs the ELOT0191 plate and project (`plates/`, not in git) and the SAM 3.1 weights. One
adapter is loaded for the module (about 35 s with the weights hash check).
"""

import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from sam3roto.engine.adapter import AdapterOOM, MaskResult
from sam3roto.engine.seeding import NEIGHBOUR_MARGIN, mask_iou, neighbour_clicks, seed_points
from sam3roto.io import model_frames
from sam3roto.io.model_frames import ModelFrames
from sam3roto.store import logits as lg

pytestmark = pytest.mark.gpu

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "plates" / "ELOT0191.s3r"
# Model-frame pixels on plate frame 1001 (from the B2 spike).
PERSON = [(1034.0, 276.0), (1004.0, 676.0), (580.0, 840.0)]
SPEAKER = [(1720.0, 880.0)]
PERSON_BOX = (389.0, 102.0, 1413.0, 1147.0)
HEADREST_BOX = (0.0, 361.0, 243.0, 498.0)  # left headrest, touches the frame edge
# The owner's clicks on 1001 (session 21): head, chest, a negative on the seat, the jacket,
# then a negative in each gap between arm and body (the gaps seen on 1002).
OWNER = [(1027.8, 207.2), (1016.0, 738.6), (649.2, 449.4), (839.7, 656.3)]
OWNER += [(1111.0, 992.0), (662.0, 909.0)]
OWNER_LABELS = [1, 1, 0, 1, 0, 0]
N = 60  # frames per test session


@pytest.fixture(scope="module")
def mf() -> ModelFrames:
    if not PROJECT.exists():
        pytest.skip("ELOT0191 project not found (plates/ is not in git)")
    from sam3_spike import build_frames

    return build_frames(PROJECT)


@pytest.fixture(scope="module")
def adapter() -> Iterator[object]:
    from sam3roto.engine.sam3_adapter import Sam31Adapter

    a = Sam31Adapter()
    a._ready()
    yield a
    a.close()


def _folder(mf: ModelFrames, lo: int, n: int = N) -> Path:
    return model_frames.window(mf, mf.first + lo, mf.first + lo + n - 1)


def _run(a, start: int, end: int, objs: list[str]) -> dict[int, dict[str, MaskResult]]:
    out: dict[int, dict[str, MaskResult]] = {}
    for group in a.passes(objs):
        direction = "fwd" if end >= start else "bwd"
        for fm in a.propagate(start, end, direction, group):
            out.setdefault(fm.frame, {}).update({r.obj: r for r in fm.masks})
    return out


def _logits_agree(r: MaskResult) -> float:
    assert r.logits is not None
    return mask_iou(lg.to_mask(r.logits, *r.mask.shape), r.mask)


def test_loaded_with_vram_cap_and_warm_up(adapter) -> None:
    """PRF-G04 cap, decision 0006 item 8 warm-up, offline weights (hash verified)."""
    import torch

    info = adapter.info()
    assert info["state"] == "ready" and info["model"] == "sam3.1"
    assert 0 < info["vram_used"] < info["vram_total"]  # type: ignore[operator]
    total = torch.cuda.mem_get_info()[1]
    # The cap leaves the reserve free: allocations past it raise a clean OutOfMemoryError.
    assert torch.cuda.memory_reserved() < total - adapter.s.vram_reserve_gb * 2**30


def test_click_box_and_logits(adapter, mf: ModelFrames) -> None:
    """FR-SEG-01/02, NFR-03; decision 0007 item 2 (box as tracker corners), logits 288."""
    adapter.open(_folder(mf, 0), N)
    t0 = time.perf_counter()
    click = adapter.add_points(0, "person", PERSON, [1, 1, 1])
    assert time.perf_counter() - t0 < 1.0  # warm-up done: about 0.7 s on the A4500
    assert click.mask.shape == (mf.height, mf.width) and click.mask.sum() > 100_000
    assert click.logits is not None and click.logits.shape == (288, 288)
    assert _logits_agree(click) > 0.97
    # A box on another object does not reset the session (upstream's box prompt would).
    head = adapter.add_box(0, "headrest", HEADREST_BOX)
    assert head.mask.sum() > 5_000 and mask_iou(head.mask, click.mask) < 0.01
    frames = _run(adapter, 0, 5, ["person", "headrest"])
    for f in range(1, 6):
        assert frames[f]["person"].mask.sum() > 100_000 and frames[f]["headrest"].mask.any()
    adapter.close()
    # A box around the person alone gives the person (B3 probe: IoU 0.988).
    adapter.open(_folder(mf, 0, 10), 10)
    box = adapter.add_box(0, "person", PERSON_BOX)
    assert mask_iou(box.mask, click.mask) > 0.95 and _logits_agree(box) > 0.97
    adapter.close()


def test_propagate_both_directions(adapter, mf: ModelFrames) -> None:
    """FR-SEG-04: forward and backward from a mid-window click; logits on every frame."""
    adapter.open(_folder(mf, 0), N)
    adapter.add_points(30, "person", PERSON, [1, 1, 1])
    fwd = _run(adapter, 30, N - 1, ["person"])
    bwd = _run(adapter, 30, 0, ["person"])
    assert sorted(fwd) == list(range(30, N)) and sorted(bwd) == list(range(30))
    for f, objs in {**fwd, **bwd}.items():
        r = objs["person"]
        assert r.mask.sum() > 50_000, f
        if f % 10 == 0:
            assert _logits_agree(r) > 0.97, f
    adapter.close()


def test_text_group_and_click_group(adapter, mf: ModelFrames) -> None:
    """Decision 0007 item 1: a text prompt then a click, no propagation in between, used to
    lose the text objects; now each group gets its own pass and all are tracked."""
    adapter.open(_folder(mf, 0), N)
    found = adapter.add_concept(0, "headrest", 0.5)
    assert len(found) == 3
    names = []
    for k, r in enumerate(found):
        assert r.logits is not None and r.score is not None and r.score > 0.5
        adapter.rename_object(r.obj, f"headrest_{k}")
        names.append(f"headrest_{k}")
    adapter.add_points(0, "speaker", SPEAKER, [1])
    passes = adapter.passes([*names, "speaker"])
    assert passes == [names, ["speaker"]]
    frames = _run(adapter, 0, N - 1, [*names, "speaker"])
    assert sorted(frames) == list(range(N))
    for o in [*names, "speaker"]:
        visible = sum(frames[f][o].mask.any() for f in frames)
        assert visible >= N - 2, (o, visible)
    adapter.close()


def _unbroken(adapter, mf: ModelFrames, setup, n: int) -> dict[int, dict[str, MaskResult]]:
    adapter.open(_folder(mf, 0, n), n)
    objs = setup()
    frames = _run(adapter, 0, n - 1, objs)
    adapter.close()
    return frames


def _restart(
    adapter, mf, ref, lo: int, n: int, concept: str | None, neighbours: bool = False
) -> dict[str, float]:
    adapter.open(_folder(mf, lo, n - lo), n - lo)
    objs = sorted(ref[lo])
    for o in objs:
        nbs = [ref[lo][other].mask for other in objs if other != o] if neighbours else []
        adapter.add_mask(0, o, ref[lo][o].mask, concept, nbs)
    frames = _run(adapter, 0, n - lo - 1, objs)
    adapter.close()
    return {
        o: float(
            np.mean([mask_iou(frames[i][o].mask, ref[lo + i][o].mask) for i in range(1, n - lo)])
        )
        for o in objs
    }


def test_window_restart_text_group(adapter, mf: ModelFrames) -> None:
    """Decision 0007 item 3: re-run the text and match; B3 probe gave IoU 0.995+."""

    def setup() -> list[str]:
        names = []
        for k, r in enumerate(adapter.add_concept(0, "headrest", 0.5)):
            adapter.rename_object(r.obj, f"h{k}")
            names.append(f"h{k}")
        return names

    ref = _unbroken(adapter, mf, setup, 90)
    ious = _restart(adapter, mf, ref, 50, 90, "headrest")
    assert len(ious) == 3 and min(ious.values()) > 0.98, ious


def test_window_restart_click_group(adapter, mf: ModelFrames) -> None:
    """Decisions 0006 item 2 and 0007 item 3: interior plus correction clicks; B2 0.9993."""

    def setup() -> list[str]:
        adapter.add_points(0, "person", PERSON, [1, 1, 1])
        return ["person"]

    ref = _unbroken(adapter, mf, setup, 90)
    ious = _restart(adapter, mf, ref, 50, 90, None)
    assert ious["person"] > 0.99, ious


def test_window_restart_with_neighbours(adapter, mf: ModelFrames, monkeypatch) -> None:
    """Decision 0010 item 1: each click object restarts with a negative click inside every
    nearby neighbour, placed before the corrections, and still follows an unbroken run."""

    def setup() -> list[str]:
        adapter.add_points(0, "person", PERSON, [1, 1, 1])
        adapter.add_box(0, "headrest", HEADREST_BOX)
        adapter.add_points(0, "speaker", SPEAKER, [1])
        return ["headrest", "person", "speaker"]

    ref = _unbroken(adapter, mf, setup, 90)
    # Record each restart's prompt before the session closes.
    sent: dict[str, tuple[list[tuple[float, float]], list[int]]] = {}
    seed = adapter._seed

    def recording_seed(obj, s) -> None:
        seed(obj, s)
        p = adapter._clicks[obj].prompts.get(s.frame)
        if p is not None:  # a restart's clicks are seed clicks (decision 0012 item 3)
            sent[obj] = (list(p.seed_points), list(p.seed_labels))

    monkeypatch.setattr(adapter, "_seed", recording_seed)
    ious = _restart(adapter, mf, ref, 50, 90, None, neighbours=True)
    assert len(ious) == 3 and min(ious.values()) > 0.98, ious
    margin = NEIGHBOUR_MARGIN * max(mf.width, mf.height)
    for o, (pts, labels) in sent.items():
        mask = ref[50][o].mask
        n_pos = len(seed_points(mask))
        others = [ref[50][x].mask for x in sorted(ref[50]) if x != o]
        neg = neighbour_clicks(mask, others, margin)
        assert labels[:n_pos] == [1] * n_pos and labels[n_pos : n_pos + len(neg)] == [0] * len(neg)
        assert pts[n_pos : n_pos + len(neg)] == neg, o


def test_engine_first_windows_continue_the_prompt_session(
    adapter, mf: ModelFrames, tmp_path: Path
) -> None:
    """Decision 0010 item 2 on the real engine: a click propagated both ways in the
    session it was made in gives the same masks as one unbroken session, up to the first
    window restart (which reopens the session as before)."""
    import shutil

    from sam3roto.core.project import Project
    from sam3roto.core.prompts import PromptLog
    from sam3roto.engine.server import Engine
    from sam3roto.rpc import protocol as P

    folder = tmp_path / "e191.s3r"
    folder.mkdir()
    Project.load(PROJECT).save(folder)  # either layout (decision 0016)
    (folder / "prompts.jsonl").touch()
    shutil.copytree(
        PROJECT / "cache" / "model_frames" / mf.folder.name,
        mf_copy := (folder / "cache" / "model_frames" / mf.folder.name),
        ignore=shutil.ignore_patterns("win_*"),
    )
    assert mf_copy.exists()
    proj = Project.load(folder)
    assert proj.add_object("person").id == "obj_0001"
    proj.save(folder)
    eng = Engine(adapter, lambda m: None, chunk_len=40)
    eng.session_open(P.SessionOpen(project=str(folder), wait=True))
    f0 = mf.first + 30
    plate_pts = [(x / mf.scale, y / mf.scale) for x, y in PERSON]
    for x, y in plate_pts:
        PromptLog(folder / "prompts.jsonl").append(f0, "obj_0001", "pos_click", {"x": x, "y": y})
    eng.prompt_points(P.PromptPoints(frame=f0, obj="obj_0001", points=plate_pts, labels=[1, 1, 1]))
    assert eng.session == (f0 - 20, f0 + 19)
    replies: list = []
    eng.propagate(
        P.Propagate(start=f0, direction="both", in_frame=mf.first, out_frame=mf.first + 59),
        replies.append,
    )
    assert eng.store is not None
    store = eng.store
    # The same click in one session over the same 60 frames.
    adapter.open(_folder(mf, 0), N)
    adapter.add_points(30, "person", PERSON, [1, 1, 1])
    ref = {**_run(adapter, 30, N - 1, ["person"]), **_run(adapter, 30, 0, ["person"])}
    adapter.close()
    # Kept from the prompt session: up to the seed frames of the next windows (1041, 1020);
    # frames past them are rewritten by those windows.
    in_session = [f for f in range(f0 - 11, f0 + 11) if f != f0]
    ious = []
    for f in in_session:
        rec = store.get("obj_0001", f)
        assert rec is not None, f
        ious.append(mask_iou(rec.mask, ref[f - mf.first]["person"].mask))
    eng.session_close()
    assert min(ious) > 0.995, min(ious)


def test_correction_starts_from_the_mask_on_screen(adapter, mf: ModelFrames) -> None:
    """Decision 0012 item 3: in a session that never tracked the frame (a reopened
    project), a lone negative click has nothing to cut from. Started from the stored mask,
    here the person plus a leaked piece of background, a negative click on the leak
    removes it and keeps the person (the leak's own seed click is dropped)."""

    def setup() -> list[str]:
        adapter.add_points(0, "person", PERSON, [1, 1, 1])
        return ["person"]

    person = _unbroken(adapter, mf, setup, 30)[20]["person"].mask
    xs = np.nonzero(person.any(axis=0))[0]
    ys = np.nonzero(person.any(axis=1))[0]
    x0 = xs.max() + 40 if xs.max() + 140 < mf.width else xs.min() - 140
    y0 = (ys.min() + ys.max()) // 2 - 50
    leak = np.zeros_like(person)
    leak[y0 : y0 + 100, x0 : x0 + 100] = True
    shown = person | leak
    x, y = float(x0 + 50), float(y0 + 50)
    adapter.open(_folder(mf, 0, 30), 30)
    lone = adapter.add_points(20, "a", [(x, y)], [0]).mask
    adapter.close()
    adapter.open(_folder(mf, 0, 30), 30)
    based = adapter.add_points(20, "b", [(x, y)], [0], base=shown).mask
    again = adapter.add_points(20, "b", [(x, y)], [0], base=shown).mask  # same start kept
    adapter.close()
    kept, left = mask_iou(based, person), (based & leak).sum() / leak.sum()
    print(f"lone negative: {lone.sum()} px; from the stored mask: person IoU {kept:.3f}, ")
    print(f"leak left {left:.3f}")
    assert lone.sum() < 0.1 * person.sum()
    assert kept > 0.9 and left < 0.2, (kept, left)
    assert mask_iou(again, based) > 0.98


def _specks_and_holes(m: np.ndarray) -> tuple[int, int]:
    """Islands besides the largest, and background pieces that do not touch the edge."""
    import cv2

    n = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0]
    st = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)[2]
    h, w = m.shape
    holes = sum(1 for x, y, bw, bh, _ in st[1:] if x > 0 and y > 0 and x + bw < w and y + bh < h)
    return max(n - 2, 0), holes


def test_prompt_mask_is_tracked_from_its_own_memory(adapter, mf: ModelFrames, monkeypatch) -> None:
    """Decision 0017 (FR-SEG-01): SAM 3.1 decodes a clicked frame from the bare image
    features and gets unsure with more clicks, so a prompt's mask is that frame tracked from
    its own memory. The owner's six clicks on 1001: the click output has 71 specks and 242
    holes with the gaps between arm and body half filled; tracked from its own memory, no
    specks, the two gaps cut out, every click honoured. A correction keeps the click output."""
    adapter.open(_folder(mf, 0, 8), 8)
    r = adapter.add_points(0, "person", OWNER, OWNER_LABELS)
    raw = lg.to_mask(adapter.tap.frames[0][adapter._up["person"]], *r.mask.shape)
    assert r.logits is not None
    unsure = float((np.abs(lg.upsample(r.logits, *r.mask.shape)) < 1).mean())
    (raw_specks, raw_holes), (specks, holes) = _specks_and_holes(raw), _specks_and_holes(r.mask)
    print(f"click output {raw_specks} specks, {raw_holes} holes; own memory {specks} specks,")
    print(f"{holes} holes, {unsure:.2%} unsure")
    assert not r.seeded and _logits_agree(r) > 0.999
    assert raw_specks > 20 and raw_holes > 100  # measured 71 and 242
    assert specks <= 2 and holes <= 6 and unsure < 0.015  # measured 0, 3, 0.76%
    for (x, y), label in zip(OWNER, OWNER_LABELS, strict=True):
        assert r.mask[int(y), int(x)] == bool(label), (x, y)
    tracked = _run(adapter, 0, 7, ["person"])
    assert mask_iou(r.mask, tracked[1]["person"].mask) > 0.98  # measured 0.99
    steps: list[object] = []
    step = adapter._own_memory
    monkeypatch.setattr(adapter, "_own_memory", lambda *a: steps.append(a) or step(*a))
    fix = adapter.add_points(5, "person", [OWNER[0]], [1], base=tracked[5]["person"].mask)
    adapter.close()
    assert fix.seeded and not steps


def test_a_one_frame_session_keeps_the_click_output(adapter, mf: ModelFrames) -> None:
    """Decision 0017: in a one-frame session the own-memory step reports no object (logits
    all -1024, measured in session 21), so the click output stays."""
    adapter.open(_folder(mf, 0, 1), 1)
    r = adapter.add_points(0, "person", PERSON, [1, 1, 1])
    adapter.close()
    assert r.mask.sum() > 100_000 and _logits_agree(r) > 0.97


def test_occluder_split_seed_covers_both_pieces(adapter, mf: ModelFrames) -> None:
    """Decision 0006 item 2: a mask cut in two by an occluder seeds both pieces."""
    adapter.open(_folder(mf, 0, 10), 10)
    person = adapter.add_points(0, "person", PERSON, [1, 1, 1]).mask
    adapter.close()
    split = person.copy()
    xs = np.nonzero(person.any(axis=0))[0]
    mid = (xs.min() + xs.max()) // 2
    split[:, mid - 60 : mid + 60] = False  # a 120 px vertical occluder
    adapter.open(_folder(mf, 0, 10), 10)
    adapter.add_mask(0, "split", split)
    frames = _run(adapter, 0, 1, ["split"])
    adapter.close()
    got = frames[1]["split"].mask
    assert got.any()
    left, right = split.copy(), split.copy()
    left[:, mid:] = False
    right[:, :mid] = False
    for piece in (left, right):
        assert (got & piece).sum() > 0.8 * piece.sum()


def test_detector_settings_take_effect(adapter, mf: ModelFrames) -> None:
    """PRF-R10 to R13 are set on the model after build (decision 0006 item 7)."""
    model = adapter.predictor.model
    keep = {
        k: getattr(model, k)
        for k in ("score_threshold_detection", "new_det_thresh", "hotstart_delay")
    }
    keep["recondition_every_nth_frame"] = model.recondition_every_nth_frame
    try:
        adapter.open(_folder(mf, 0, 40), 40)
        base = len(adapter.add_concept(0, "headrest", 0.0))
        model.score_threshold_detection = 0.99  # PRF-R10
        assert len(adapter.add_concept(0, "headrest", 0.0)) < base
        model.score_threshold_detection = keep["score_threshold_detection"]
        model.new_det_thresh = 0.999  # PRF-R11
        assert len(adapter.add_concept(0, "headrest", 0.0)) < base
        model.new_det_thresh = keep["new_det_thresh"]

        def first_yield_s() -> float:
            (key, *_) = [r.obj for r in adapter.add_concept(0, "headrest", 0.0)]
            t0 = time.perf_counter()
            for _ in adapter.propagate(0, 39, "fwd", [key]):
                return time.perf_counter() - t0
            raise AssertionError("no frames")

        slow = first_yield_s()
        model.hotstart_delay = 0  # PRF-R13
        assert first_yield_s() < 0.6 * slow
        model.hotstart_delay = keep["hotstart_delay"]

        def masks(interval: int) -> list[np.ndarray]:
            model.recondition_every_nth_frame = interval  # PRF-R12
            (r, *_) = adapter.add_concept(0, "headrest", 0.0)
            return [fm.masks[0].mask for fm in adapter.propagate(0, 39, "fwd", [r.obj])]

        assert any(not np.array_equal(a, b) for a, b in zip(masks(0), masks(4), strict=True))
        adapter.close()
    finally:
        for k, v in keep.items():
            setattr(model, k, v)


def test_out_of_memory_is_adapter_oom(adapter, mf: ModelFrames) -> None:
    """PRD 7 OOM path: a CUDA out-of-memory surfaces as AdapterOOM, and the adapter works
    again after the engine closes the session."""
    import torch

    total = torch.cuda.mem_get_info()[1]
    adapter.open(_folder(mf, 0, 30), 30)
    adapter.add_points(0, "person", PERSON, [1, 1, 1])
    # The cap limits memory the allocator reserves: drop its cache first, so the pass
    # has to ask for more.
    torch.cuda.empty_cache()
    tight = (torch.cuda.memory_reserved() + 64 * 2**20) / total
    torch.cuda.set_per_process_memory_fraction(tight)
    try:
        with pytest.raises(AdapterOOM):
            _run(adapter, 0, 29, ["person"])
    finally:
        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()
        cap = free - adapter.s.vram_reserve_gb * 2**30
        torch.cuda.set_per_process_memory_fraction(cap / total)
    adapter.close()
    torch.cuda.empty_cache()
    adapter.open(_folder(mf, 0, 10), 10)
    assert adapter.add_points(0, "person", PERSON, [1, 1, 1]).mask.any()
    adapter.close()
