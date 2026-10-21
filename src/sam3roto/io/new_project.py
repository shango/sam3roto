"""Create a project from a plate (FR-PRJ-01 to 03): the CLI's `new` and the app's New project
dialog both use this."""

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sam3roto.core.project import PlateInfo, Project
from sam3roto.io.exr import data_size, probe, read_rgb
from sam3roto.io.model_input import GainMeter, sample_frame_indices
from sam3roto.io.sequence import scan

MAX_VERIFIED_FRAMES = 500  # NFR-06, decision 0006 item 1
GAIN_WORKERS = 6  # 24 UHD frames: 8.7 s one at a time, 3.2 s on 4 threads, 2.7 s on 8

Progress = Callable[[int, int], None]


def create_project(
    pattern: str,
    folder: Path,
    rgb_source: str = "R,G,B",
    hold_missing: bool = False,
    long_edge: int = 2048,
    progress: Progress | None = None,
) -> Project:
    """FR-PRJ-01/02: scan the plate, read metadata, compute the shot-wide gain.
    `progress(done, total)` follows the exposure frames, from a reading thread."""
    seq = scan(pattern, allow_gaps=hold_missing)
    info = probe(seq.path(seq.first)).first
    x0, y0, x1, y1 = info.display_window
    plate = PlateInfo(
        pattern=pattern,
        first=seq.first,
        last=seq.last,
        width=x1 - x0 + 1,
        height=y1 - y0 + 1,
        pixel_aspect=info.pixel_aspect,
        data_window=list(info.data_window),
        display_window=list(info.display_window),
        rgb_source=rgb_source,
        hold_missing=hold_missing,
    )
    proj = Project(plate)
    proj.color.long_edge = long_edge
    proj.color.gain = shot_gain(plate, proj.color.w, proj.color.ev, progress)
    proj.save(folder)
    (folder / "prompts.jsonl").touch()
    return proj


def shot_gain(
    plate: PlateInfo,
    w: float,
    ev: float,
    progress: Progress | None = None,
    workers: int = GAIN_WORKERS,
) -> float:
    """PRD 6 step 2 from frames sampled across the plate: at creation, and when the artist
    recomputes the exposure in the Color tab (FR-COL-02). Reads up to 24 frames, several at
    a time; the gain does not depend on their order (decision 0015 item 1)."""
    seq = scan(plate.pattern, allow_gaps=plate.hold_missing)
    frames = list(range(plate.first, plate.last + 1))
    paths = [seq.resolve(frames[i], plate.hold_missing) for i in sample_frame_indices(len(frames))]
    sizes = [data_size(p, plate.rgb_source) for p in paths]
    meter = GainMeter(sum(width * height for width, height in sizes))
    lock = threading.Lock()
    done = 0

    def one(path: Path) -> None:
        nonlocal done
        meter.add(read_rgb(path, plate.rgb_source))
        with lock:
            done += 1
            if progress is not None:
                progress(done, len(paths))

    with ThreadPoolExecutor(max(1, workers)) as pool:
        list(pool.map(one, paths))  # re-raises a failed read
    return meter.gain(w, ev)
