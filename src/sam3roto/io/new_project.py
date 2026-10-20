"""Create a project from a plate (FR-PRJ-01 to 03): the CLI's `new` and the app's New project
dialog both use this."""

from pathlib import Path

from sam3roto.core.project import PlateInfo, Project
from sam3roto.io.exr import probe, read_rgb
from sam3roto.io.model_input import compute_gain, sample_frame_indices
from sam3roto.io.sequence import scan

MAX_VERIFIED_FRAMES = 500  # NFR-06, decision 0006 item 1


def create_project(
    pattern: str,
    folder: Path,
    rgb_source: str = "R,G,B",
    hold_missing: bool = False,
    long_edge: int = 2048,
) -> Project:
    """FR-PRJ-01/02: scan the plate, read metadata, compute the shot-wide gain."""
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
    frames = list(range(seq.first, seq.last + 1))
    samples = [
        read_rgb(seq.resolve(frames[i], hold_missing), rgb_source)
        for i in sample_frame_indices(len(frames))
    ]
    proj.color.gain = compute_gain(samples, proj.color.w, proj.color.ev)
    proj.save(folder)
    (folder / "prompts.jsonl").touch()
    return proj
