"""Persistent source names and AssemblyAI job IDs, scoped to one output directory."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

STATE_FILE = ".transcrib-state.sqlite3"


@dataclass(frozen=True)
class Entry:
    source: str
    target: str
    status: str
    job_id: str | None
    speakers: bool
    rate: float
    revision: int


class StateChanged(RuntimeError):
    """Another process changed the entry after this run read it."""


class StateStore:
    def __init__(self, output_dir: Path):
        self.path = output_dir.resolve() / STATE_FILE

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=10, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS entries (
                    source TEXT PRIMARY KEY,
                    target TEXT NOT NULL,
                    target_key TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL CHECK (status IN ('new', 'submitting', 'submitted', 'done', 'failed')),
                    job_id TEXT UNIQUE,
                    speakers INTEGER NOT NULL DEFAULT 0,
                    rate REAL NOT NULL DEFAULT 0,
                    revision INTEGER NOT NULL DEFAULT 0
                )
            """)
            yield db
            db.commit()

    def read(self) -> dict[str, Entry]:
        if not self.path.exists():
            return {}
        with closing(sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True, timeout=10)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'entries'").fetchone() is None:
                return {}
            return self.entries(db)

    @staticmethod
    def entries(db: sqlite3.Connection) -> dict[str, Entry]:
        rows = db.execute("SELECT source, target, status, job_id, speakers, rate, revision FROM entries")
        return {row[0]: Entry(*row) for row in rows}

    @staticmethod
    def add(db: sqlite3.Connection, entry: Entry) -> None:
        db.execute("INSERT INTO entries (source, target, target_key, status) VALUES (?, ?, ?, ?)",
                   (entry.source, entry.target, entry.target.casefold(), entry.status))

    @staticmethod
    def _require_update(cursor: sqlite3.Cursor) -> None:
        if cursor.rowcount != 1:
            raise StateChanged("Состояние задания изменилось в другом процессе. Запустите команду снова.")

    def begin_submit(self, entry: Entry, speakers: bool, rate: float) -> int:
        with self.write() as db:
            cursor = db.execute("""
                UPDATE entries SET status = 'submitting', job_id = NULL, speakers = ?, rate = ?, revision = revision + 1
                WHERE source = ? AND revision = ? AND status = ?
            """, (speakers, rate, entry.source, entry.revision, entry.status))
            self._require_update(cursor)
        return entry.revision + 1

    def save_job(self, source: str, revision: int, job_id: str) -> None:
        with self.write() as db:
            cursor = db.execute("""
                UPDATE entries SET status = 'submitted', job_id = ?
                WHERE source = ? AND revision = ? AND status = 'submitting'
            """, (job_id, source, revision))
            self._require_update(cursor)

    @contextmanager
    def finish(self, entry: Entry, status: str) -> Iterator[None]:
        with self.write() as db:
            cursor = db.execute("""
                UPDATE entries SET status = ? WHERE source = ? AND revision = ? AND status = ? AND job_id = ?
            """, (status, entry.source, entry.revision, entry.status, entry.job_id))
            self._require_update(cursor)
            yield

    def recover(self, source: str, job_id: str | None) -> None:
        if not self.path.is_file():
            raise RuntimeError("В этом каталоге ещё нет сохранённых заданий.")
        with self.write() as db:
            cursor = db.execute("""
                UPDATE entries SET status = ?, job_id = ?, revision = revision + 1
                WHERE source = ? AND status = 'submitting'
            """, ("submitted" if job_id else "new", job_id, source))
            if cursor.rowcount != 1:
                raise RuntimeError("У источника нет задания с неизвестным исходом отправки в этом каталоге.")
