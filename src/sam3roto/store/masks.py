"""`masks.sqlite`: per-object, per-frame, versioned masks (PRD 8).

The engine is the only writer. Readers (UI) open their own connection; WAL mode lets them
read while the engine writes. Every write belongs to a job, so undoing a prompt or a
propagation deletes exactly the versions that job wrote.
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

    def undo_job(self, job: str) -> int:
        """Delete every mask version `job` wrote. Returns the number of rows removed."""
        with self.db:
            self.db.execute("BEGIN")
            n = self.db.execute("DELETE FROM masks WHERE job = ?", (job,)).rowcount
            self.db.execute("UPDATE jobs SET status = 'undone' WHERE id = ?", (job,))
        return n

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

    def mark_stale(self) -> None:
        """Flag all masks stale after a model-input transform change (FR-COL-02)."""
        self.db.execute("UPDATE masks SET stale = 1")

    def cleanup(self, keep: int = 3) -> int:
        """Keep only the last `keep` versions per (obj, frame)."""
        return self.db.execute(
            "DELETE FROM masks WHERE version <= "
            "(SELECT MAX(version) FROM masks m2 WHERE m2.obj = masks.obj"
            " AND m2.frame = masks.frame) - ?",
            (keep,),
        ).rowcount

    def rename_object(self, old: str, new: str) -> None:
        self.db.execute("UPDATE masks SET obj = ? WHERE obj = ?", (new, old))

    def delete_object(self, obj: str) -> None:
        self.db.execute("DELETE FROM masks WHERE obj = ?", (obj,))

    # Reads ----------------------------------------------------------------

    def get(self, obj: str, frame: int, logits: bool = False) -> MaskRecord | None:
        """Current (highest) version for (obj, frame); `logits=True` also decodes logits."""
        col = "logits" if logits else "NULL"
        row = self.db.execute(
            f"SELECT version, rle, h, w, score, source, job, stale, {col}"
            " FROM masks WHERE obj = ? AND frame = ? ORDER BY version DESC LIMIT 1",
            (obj, frame),
        ).fetchone()
        if row is None:
            return None
        version, counts, h, w, score, source, job, stale, blob = row
        return MaskRecord(
            obj,
            frame,
            version,
            rle.decode(counts, h, w),
            score,
            source,
            job,
            bool(stale),
            logits_blob.decode(blob) if blob is not None else None,
        )

    def frame_states(
        self, objs: Iterable[str] | None = None
    ) -> dict[str, dict[int, tuple[int, bool]]]:
        """{obj: {frame: (area, stale)}} of the current versions (timeline strips)."""
        keep = None if objs is None else set(objs)
        out: dict[str, dict[int, tuple[int, bool]]] = {}
        for obj, frame, area, stale in self.db.execute(
            "SELECT m.obj, m.frame, m.area, m.stale FROM masks m JOIN"
            " (SELECT obj, frame, MAX(version) AS v FROM masks GROUP BY obj, frame) c"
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
            "SELECT DISTINCT frame FROM masks WHERE obj = ? ORDER BY frame", (obj,)
        )
        return [r[0] for r in rows]

    def objects(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT obj FROM masks ORDER BY obj")]

    def current_versions(self, objs: Iterable[str] | None = None) -> dict[str, dict[int, int]]:
        """{obj: {frame: version}} for the export manifest."""
        out: dict[str, dict[int, int]] = {}
        for obj, frame, v in self.db.execute(
            "SELECT obj, frame, MAX(version) FROM masks GROUP BY obj, frame"
        ):
            out.setdefault(obj, {})[frame] = v
        if objs is not None:
            keep = set(objs)
            out = {k: v for k, v in out.items() if k in keep}
        return out
