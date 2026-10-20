"""`masks.sqlite`: per-object, per-frame, versioned masks (PRD 8).

The engine is the only writer. Readers (UI) open their own connection; WAL mode lets them
read while the engine writes. Every write belongs to a job. Undoing a job hides exactly the
versions it wrote (every read skips them, so the version before is current again) and
redoing it shows them again; they are deleted once the job can no longer be redone
(`discard_job`, decision 0012 item 1).
"""

import json
import sqlite3
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from sam3roto.store import logits as logits_blob
from sam3roto.store import rle

SCHEMA = """
CREATE TABLE IF NOT EXISTS masks (
  obj TEXT NOT NULL,
  frame INTEGER NOT NULL,
  version INTEGER NOT NULL,
  rle BLOB NOT NULL,
  logits BLOB,
  h INTEGER NOT NULL, w INTEGER NOT NULL,
  area INTEGER NOT NULL, score REAL,
  source TEXT NOT NULL,
  job TEXT, stale INTEGER DEFAULT 0,
  PRIMARY KEY (obj, frame, version)
);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, kind TEXT, started TEXT, finished TEXT, status TEXT, params TEXT
);
CREATE INDEX IF NOT EXISTS masks_job ON masks(job);
"""
SOURCES = ("prompt", "propagate", "merge", "split")
# Job kinds of the artist's clicks and boxes: a correction starts from the mask that was
# on screen before the frame's first one (`base`, decision 0012 item 3).
CLICK_KINDS = ("prompt.points", "prompt.box")
# The versions every read sees: those of jobs that are not undone.
LIVE = "(job IS NULL OR job NOT IN (SELECT id FROM jobs WHERE status = 'undone'))"


@dataclass(frozen=True)
class MaskRecord:
    obj: str
    frame: int
    version: int
    mask: np.ndarray
    score: float | None
    source: str
    job: str | None
    stale: bool
    logits: np.ndarray | None = None  # only when read with `logits=True` and stored


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class MaskStore:
    def __init__(self, path: Path, readonly: bool = False) -> None:
        self.path = path
        if readonly:  # the UI's connection: SQLite refuses every write on it
            uri = path.resolve().as_uri() + "?mode=ro"
            self.db = sqlite3.connect(
                uri, uri=True, timeout=30.0, isolation_level=None, check_same_thread=False
            )
            return
        # One thread at a time (engine worker, then main thread on close); sqlite is serialized.
        self.db = sqlite3.connect(path, timeout=30.0, isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)

    @classmethod
    def reader(cls, path: Path) -> "MaskStore | None":
        """A read-only connection (the UI), or None until the engine has created the file."""
        return cls(path, readonly=True) if path.exists() else None

    def close(self) -> None:
        self.db.close()

    # Jobs -----------------------------------------------------------------

    def start_job(self, kind: str, params: Mapping[str, Any] | None = None) -> str:
        job = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO jobs VALUES (?, ?, ?, NULL, 'running', ?)",
            (job, kind, _now(), json.dumps(params or {})),
        )
        return job

    def finish_job(self, job: str, status: str) -> None:
        self.db.execute(
            "UPDATE jobs SET finished = ?, status = ? WHERE id = ?", (_now(), status, job)
        )

    def job_status(self, job: str) -> str | None:
        row = self.db.execute("SELECT status FROM jobs WHERE id = ?", (job,)).fetchone()
        return row[0] if row else None

    def job_kind(self, job: str) -> str | None:
        row = self.db.execute("SELECT kind FROM jobs WHERE id = ?", (job,)).fetchone()
        return row[0] if row else None

    def job_frames(self, job: str) -> dict[str, list[int]]:
        """{obj: frames} of every version `job` wrote, hidden or not."""
        out: dict[str, list[int]] = {}
        for obj, frame in self.db.execute(
            "SELECT obj, frame FROM masks WHERE job = ? ORDER BY obj, frame", (job,)
        ):
            out.setdefault(obj, []).append(frame)
        return out

    def _job_row(self, job: str) -> tuple[str, dict[str, Any]]:
        row = self.db.execute("SELECT status, params FROM jobs WHERE id = ?", (job,)).fetchone()
        if row is None:
            raise KeyError(f"no job {job}")
        return row[0], json.loads(row[1] or "{}")

    def undo_job(self, job: str) -> dict[str, list[int]]:
        """Hide every version `job` wrote; returns {obj: frames} touched. The status it had
        is kept for `redo_job`. A job still marked running was cut off by a crash (the
        engine runs one request at a time); its frames are undone like any other."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            status, params = self._job_row(job)
            if status in ("undone", "discarded"):
                raise ValueError(f"job {job} is {status}")
            params["undone_from"] = status
            self.db.execute(
                "UPDATE jobs SET status = 'undone', params = ? WHERE id = ?",
                (json.dumps(params), job),
            )
        return self.job_frames(job)

    def redo_job(self, job: str) -> dict[str, list[int]]:
        """Show an undone job's versions again; returns {obj: frames} touched."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            status, params = self._job_row(job)
            if status != "undone":
                raise ValueError(f"job {job} is {status}, not undone")
            before = params.pop("undone_from", "ok")
            self.db.execute(
                "UPDATE jobs SET status = ?, params = ? WHERE id = ?",
                (before, json.dumps(params), job),
            )
        return self.job_frames(job)

    def discard_job(self, job: str) -> int:
        """Delete an undone job's versions for good (it can no longer be redone). Returns
        the number of rows removed; 0 if it was discarded already."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            status, _ = self._job_row(job)
            if status == "discarded":
                return 0
            if status != "undone":
                raise ValueError(f"job {job} is {status}: only undone jobs are discarded")
            n = self.db.execute("DELETE FROM masks WHERE job = ?", (job,)).rowcount
            self.db.execute("UPDATE jobs SET status = 'discarded' WHERE id = ?", (job,))
        return n

    def discard_undone(self) -> list[str]:
        """Discard every undone job (left by a crash, or the project was closed)."""
        jobs = [r[0] for r in self.db.execute("SELECT id FROM jobs WHERE status = 'undone'")]
        for job in jobs:
            self.discard_job(job)
        return jobs

    # Writes ---------------------------------------------------------------

    def put_frame(
        self,
        frame: int,
        masks: Mapping[str, np.ndarray],
        source: str,
        job: str,
        scores: Mapping[str, float] | None = None,
        logits: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, int]:
        """Write every object's mask (and logits, if given) for one frame in one
        transaction. Returns versions."""
        if source not in SOURCES:
            raise ValueError(f"unknown source {source!r}")
        # Compress outside the write lock; UI readers keep reading meanwhile.
        blobs = {o: logits_blob.encode(a) for o, a in (logits or {}).items() if o in masks}
        versions: dict[str, int] = {}
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            for obj, m in masks.items():
                (cur,) = self.db.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM masks WHERE obj = ? AND frame = ?",
                    (obj, frame),
                ).fetchone()
                h, w = m.shape
                self.db.execute(
                    "INSERT INTO masks"
                    " (obj, frame, version, rle, logits, h, w, area, score, source, job)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        obj,
                        frame,
                        cur + 1,
                        rle.encode(m),
                        blobs.get(obj),
                        h,
                        w,
                        int(np.count_nonzero(m)),
                        (scores or {}).get(obj),
                        source,
                        job,
                    ),
                )
                versions[obj] = cur + 1
        return versions

    def mark_stale(self) -> int:
        """Flag every mask version stale after a model-input change (FR-COL-02, decision
        0013), undone ones too (a redo brings them back stale). Returns how many current
        masks were fresh."""
        fresh = sum(not s for f in self.frame_states().values() for _, s in f.values())
        self.db.execute("UPDATE masks SET stale = 1 WHERE stale = 0")
        return fresh

    def cleanup(self, keep: int = 3) -> int:
        """Keep only the last `keep` versions per (obj, frame)."""
        # Live versions only: hidden ones are redone or discarded.
        return self.db.execute(
            f"DELETE FROM masks WHERE {LIVE} AND version <= "
            "(SELECT MAX(version) FROM masks m2 WHERE m2.obj = masks.obj"
            f" AND m2.frame = masks.frame AND {LIVE}) - ?",
            (keep,),
        ).rowcount

    def rename_object(self, old: str, new: str) -> None:
        self.db.execute("UPDATE masks SET obj = ? WHERE obj = ?", (new, old))

    def delete_object(self, obj: str) -> None:
        self.db.execute("DELETE FROM masks WHERE obj = ?", (obj,))

    # Reads ----------------------------------------------------------------

    def get(
        self, obj: str, frame: int, logits: bool = False, version: int | None = None
    ) -> MaskRecord | None:
        """Current (highest live) version for (obj, frame), or exactly `version`;
        `logits=True` also decodes logits."""
        col = "logits" if logits else "NULL"
        which, args = (
            (LIVE, (obj, frame)) if version is None else ("version = ?", (obj, frame, version))
        )
        row = self.db.execute(
            f"SELECT version, rle, h, w, score, source, job, stale, {col}"
            f" FROM masks WHERE obj = ? AND frame = ? AND {which}"
            " ORDER BY version DESC LIMIT 1",
            args,
        ).fetchone()
        if row is None:
            return None
        v, counts, h, w, score, source, job, stale, blob = row
        return MaskRecord(
            obj,
            frame,
            v,
            rle.decode(counts, h, w),
            score,
            source,
            job,
            bool(stale),
            logits_blob.decode(blob) if blob is not None else None,
        )

    def base(
        self, obj: str, frame: int, click_kinds: Iterable[str] = CLICK_KINDS
    ) -> MaskRecord | None:
        """The mask a correction on (obj, frame) starts from (decision 0012 item 3): the
        latest live version no click or box made (a propagation, a concept prompt),
        written before the frame's first live click or box. None if there is none."""
        clicks = set(click_kinds)
        rows = self.db.execute(
            "SELECT m.version, j.kind FROM masks m LEFT JOIN jobs j ON m.job = j.id"
            f" WHERE m.obj = ? AND m.frame = ? AND {LIVE} ORDER BY m.version",
            (obj, frame),
        ).fetchall()
        first = min((v for v, kind in rows if kind in clicks), default=None)
        below = [v for v, kind in rows if kind not in clicks and (first is None or v < first)]
        return self.get(obj, frame, version=max(below)) if below else None

    def frame_states(
        self, objs: Iterable[str] | None = None
    ) -> dict[str, dict[int, tuple[int, bool]]]:
        """{obj: {frame: (area, stale)}} of the current versions (timeline strips)."""
        keep = None if objs is None else set(objs)
        out: dict[str, dict[int, tuple[int, bool]]] = {}
        for obj, frame, area, stale in self.db.execute(
            "SELECT m.obj, m.frame, m.area, m.stale FROM masks m JOIN"
            f" (SELECT obj, frame, MAX(version) AS v FROM masks WHERE {LIVE}"
            " GROUP BY obj, frame) c"
            " ON m.obj = c.obj AND m.frame = c.frame AND m.version = c.v"
        ):
            if keep is None or obj in keep:
                out.setdefault(obj, {})[frame] = (area, bool(stale))
        return out

    def frame_masks(self, frame: int, objs: Iterable[str]) -> dict[str, np.ndarray]:
        """Current masks on `frame` of those of `objs` that have one, in `objs` order."""
        out: dict[str, np.ndarray] = {}
        for obj in objs:
            rec = self.get(obj, frame)
            if rec is not None:
                out[obj] = rec.mask
        return out

    def frames(self, obj: str) -> list[int]:
        rows = self.db.execute(
            f"SELECT DISTINCT frame FROM masks WHERE obj = ? AND {LIVE} ORDER BY frame", (obj,)
        )
        return [r[0] for r in rows]

    def objects(self) -> list[str]:
        rows = self.db.execute(f"SELECT DISTINCT obj FROM masks WHERE {LIVE} ORDER BY obj")
        return [r[0] for r in rows]

    def current_versions(self, objs: Iterable[str] | None = None) -> dict[str, dict[int, int]]:
        """{obj: {frame: version}} for the export manifest."""
        out: dict[str, dict[int, int]] = {}
        for obj, frame, v in self.db.execute(
            f"SELECT obj, frame, MAX(version) FROM masks WHERE {LIVE} GROUP BY obj, frame"
        ):
            out.setdefault(obj, {})[frame] = v
        if objs is not None:
            keep = set(objs)
            out = {k: v for k, v in out.items() if k in keep}
        return out
