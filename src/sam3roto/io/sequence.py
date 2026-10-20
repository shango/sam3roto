"""Image sequence patterns and frame-range detection (FR-PRJ-01).

Accepts `plate.####.exr` (padding = number of #) or printf style `plate.%04d.exr`.
"""

import re
from dataclasses import dataclass
from pathlib import Path

_HASHES = re.compile(r"#+")
_PRINTF = re.compile(r"%0?(\d*)d")


@dataclass(frozen=True)
class Sequence:
    pattern: str  # as given by the user
    prefix: str  # path text before the frame number
    suffix: str
    padding: int
    frames: tuple[int, ...]

    @property
    def first(self) -> int:
        return self.frames[0]

    @property
    def last(self) -> int:
        return self.frames[-1]

    @property
    def gaps(self) -> list[int]:
        present = set(self.frames)
        return [f for f in range(self.first, self.last + 1) if f not in present]

    def path(self, frame: int) -> Path:
        return Path(f"{self.prefix}{frame:0{self.padding}d}{self.suffix}")

    def resolve(self, frame: int, hold_missing: bool = False) -> Path:
        """Path for `frame`; with `hold_missing`, a gap uses the nearest earlier frame."""
        if frame in self.frames or not hold_missing:
            return self.path(frame)
        earlier = [f for f in self.frames if f < frame]
        return self.path(earlier[-1] if earlier else self.first)


class SequenceError(ValueError):
    pass


def split_pattern(pattern: str) -> tuple[str, str, int]:
    """Return (prefix, suffix, padding) for a `####` or `%04d` pattern."""
    matches = list(_HASHES.finditer(pattern))
    if matches:
        m = matches[-1]
        return pattern[: m.start()], pattern[m.end() :], len(m.group())
    matches = list(_PRINTF.finditer(pattern))
    if matches:
        m = matches[-1]
        return pattern[: m.start()], pattern[m.end() :], int(m.group(1) or 1)
    raise SequenceError(f"no frame token (#### or %04d) in {pattern!r}")


_LAST_NUMBER = re.compile(r"(\d+)(?!.*\d)")


def pattern_from_file(path: Path) -> str:
    """`plate.1001.exr` -> `plate.####.exr`: the last number in the file name is the frame,
    its digits the padding (a frame picked in the New project dialog)."""
    m = _LAST_NUMBER.search(path.name)
    if m is None:
        raise SequenceError(f"no frame number in {path.name!r}")
    name = path.name[: m.start()] + "#" * len(m.group(1)) + path.name[m.end() :]
    return str(path.with_name(name))


def shot_name(pattern: str) -> str:
    """A default project name: the file name before the frame token, without trailing
    separators; the folder's name when the file name is only the frame."""
    prefix, _, _ = split_pattern(pattern)
    name = Path(prefix).name.rstrip("._- ")
    return name or Path(prefix).parent.name


def scan(pattern: str, allow_gaps: bool = False) -> Sequence:
    """Find the frames on disk for `pattern`.

    Raises SequenceError if nothing matches, or if frames are missing and `allow_gaps`
    ("hold missing frames") is off.
    """
    prefix, suffix, padding = split_pattern(pattern)
    folder = Path(prefix).parent
    stem = Path(prefix).name
    rx = re.compile(re.escape(stem) + r"(-?\d+)" + re.escape(suffix) + r"$")
    frames = []
    if folder.is_dir():
        for p in folder.iterdir():
            m = rx.match(p.name)
            if m and len(m.group(1).lstrip("-")) >= padding:
                frames.append(int(m.group(1)))
    if not frames:
        raise SequenceError(f"no frames found for {pattern!r}")
    seq = Sequence(pattern, prefix, suffix, padding, tuple(sorted(frames)))
    if seq.gaps and not allow_gaps:
        shown = ", ".join(map(str, seq.gaps[:10]))
        more = "" if len(seq.gaps) <= 10 else f" and {len(seq.gaps) - 10} more"
        raise SequenceError(
            f"{len(seq.gaps)} missing frame(s) in {seq.first}-{seq.last}: {shown}{more}. "
            "Tick 'hold missing frames' to continue."
        )
    return seq
