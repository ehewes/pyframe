from __future__ import annotations

import json
import os
import sqlite3
import stat
import time
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import asdict
from itertools import islice
from pathlib import Path

from ._queue_limits import MAX_TIMESTAMP, NANOSECONDS, AttemptLimiter, next_attempt_at
from .config import Config, PrescreenConfig
from .errors import (
    BackendUnavailableError,
    MediaDecodeError,
    QueuePausedError,
    UnsupportedMediaError,
    _QueueJobError,
)
from .pipe import Pipe
from .results import Severity
from .scanner import Scanner

_SCHEMA = (
    """CREATE TABLE settings (
        config TEXT NOT NULL,
        per_minute INTEGER NOT NULL,
        per_day INTEGER NOT NULL,
        cooldown_until INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE TABLE jobs (
        id INTEGER PRIMARY KEY,
        path TEXT NOT NULL,
        fingerprint TEXT,
        state TEXT NOT NULL CHECK (state IN ('pending', 'running', 'completed', 'failed')),
        error TEXT,
        result TEXT
    )""",
    "CREATE INDEX jobs_by_state ON jobs (state, id)",
    "CREATE TABLE attempts (started_at INTEGER NOT NULL)",
    "CREATE INDEX attempts_by_time ON attempts (started_at)",
    "PRAGMA user_version = 1",
)


def _fingerprint(path: str) -> str:
    try:
        info = os.stat(path)
    except OSError as exc:
        raise _QueueJobError("The source file is missing or inaccessible.") from exc
    if not stat.S_ISREG(info.st_mode):
        raise _QueueJobError("The source path must be a regular file.")
    return json.dumps((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))


def _job_record(path: str | os.PathLike) -> tuple:
    absolute_path = os.path.abspath(path)
    try:
        fingerprint = _fingerprint(absolute_path)
    except _QueueJobError as exc:
        return absolute_path, None, "failed", str(exc)
    return absolute_path, fingerprint, "pending", None


def _validate_config(config: Config) -> None:
    if config.backend not in ("local", "aws", "openai"):
        raise ValueError("Choose local, aws, or openai when creating a queue.")
    sizes = {"max_frames": config.max_frames, "frames_per_batch": config.frames_per_batch}
    if config.prescreen.enabled:
        sizes["max_escalations"] = config.prescreen.max_escalations
    for name, value in sizes.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if config.sampler not in ("motion", "dense"):
        raise ValueError("Choose the motion or dense sampler.")
    if config.prescreen.enabled:
        if config.screen_backend != "local":
            raise ValueError("Queue prescreening uses a local backend.")
        if config.backend == "local" and config.screen_model not in (None, config.model):
            raise ValueError("Use the queue's configured model for local prescreening.")


class ModerationQueue:
    """A local SQLite backlog of file paths for one configured moderation backend."""

    def __init__(self, db_path: str | os.PathLike):
        self.path = Path(db_path).resolve()
        with closing(self._connect()) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] != 1 or not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'settings'"
            ).fetchone():
                raise ValueError(f"Initialize the moderation queue at {self.path} before using it.")

    @classmethod
    def create(
        cls, db_path: str | os.PathLike, *, backend: str = "local",
        per_minute: int | None = None, per_day: int | None = None, **scan_options,
    ) -> "ModerationQueue":
        """Initialize a queue with fixed Pipe options. Zero disables the corresponding rate limit."""
        if not isinstance(backend, str):
            raise ValueError("Choose a built-in moderation backend for the queue.")
        if backend.startswith("local:"):
            scan_options["model"] = scan_options.get("model") or backend.split(":", 1)[1]
            backend = "local"
        config = Pipe(None, backend=backend, **scan_options).config
        if config.backend == "local" or config.prescreen.enabled:
            from .backends.local import DEFAULT_MODEL

            if config.backend == "local":
                config.model = config.model or DEFAULT_MODEL
            elif config.screen_backend == "local":
                config.screen_model = config.screen_model or DEFAULT_MODEL
        _validate_config(config)
        minute_default, day_default = (250, 5000) if backend == "openai" else (0, 0)
        per_minute = minute_default if per_minute is None else per_minute
        per_day = day_default if per_day is None else per_day
        for name, value in (("per_minute", per_minute), ("per_day", per_day)):
            if type(value) is not int or not 0 <= value <= MAX_TIMESTAMP:
                raise ValueError(f"{name} must be a nonnegative integer that fits in SQLite.")
        settings = json.dumps(asdict(config), allow_nan=False), per_minute, per_day

        path = Path(db_path).resolve()
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                raise ValueError(f"A database already exists at {path}.")
            for statement in _SCHEMA:
                db.execute(statement)
            db.execute("INSERT INTO settings (config, per_minute, per_day) VALUES (?, ?, ?)", settings)
        return cls(path)

    def _connect(self) -> sqlite3.Connection:
        if not self.path.is_file():
            raise ValueError(f"No queue exists at {self.path}. Initialize it first.")
        db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def add(self, path: str | os.PathLike) -> int:
        """Submit a file path and return its job ID."""
        (job_id,) = self.add_many((path,))
        return job_id

    def add_many(self, paths: Iterable[str | os.PathLike]) -> Iterator[int]:
        """Consume and commit a path iterable in batches, yielding committed job IDs."""
        records = (_job_record(path) for path in paths)
        with closing(self._connect()) as db:
            while batch := list(islice(records, 256)):
                with db:
                    job_ids = []
                    for record in batch:
                        cursor = db.execute(
                            "INSERT INTO jobs (path, fingerprint, state, error) VALUES (?, ?, ?, ?)", record,
                        )
                        job_ids.append(cursor.lastrowid)
                yield from job_ids

    def status(self, job_id: int | None = None) -> dict:
        """Return queue counts and timing, or the state and saved result of one job."""
        with closing(self._connect()) as db:
            if job_id is not None:
                row = db.execute(
                    "SELECT id, path, state, error, result FROM jobs WHERE id = ?", (job_id,),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Unknown queue job {job_id}.")
                job = dict(row)
                if job["result"] is not None:
                    job["result"] = json.loads(job["result"])
                return job

            settings, per_minute, per_day = db.execute("SELECT config, per_minute, per_day FROM settings").fetchone()
            counts = dict.fromkeys(("pending", "running", "completed", "failed"), 0)
            now = time.time_ns()
            counts.update(db.execute("SELECT state, COUNT(*) FROM jobs GROUP BY state").fetchall())
            active = db.execute("SELECT id, path FROM jobs WHERE state = 'running'").fetchone()
            ready = next_attempt_at(db, now, per_minute, per_day)
        return {
            "backend": json.loads(settings)["backend"],
            "counts": counts,
            "active_job": dict(active) if active else None,
            "per_minute": per_minute,
            "per_day": per_day,
            "next_attempt_at": ready / NANOSECONDS if ready > now else None,
        }

    def retry(self, job_id: int) -> int:
        """Submit the current file again at the end of the queue and return its new job ID."""
        job = self.status(job_id)
        if job["state"] != "failed":
            raise ValueError("Only failed jobs can be retried.")
        return self.add(job["path"])

    def run(self, *, watch: bool = False) -> int:
        """Process jobs with one reusable scanner and return the number completed or failed."""
        lock_path = self.path.with_name(self.path.name + ".worker-lock")
        with closing(sqlite3.connect(lock_path, timeout=0)) as lock:
            try:
                lock.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc):
                    raise
                raise QueuePausedError("A worker is already running for this queue.") from exc
            with closing(self._connect()) as db:
                return self._run(db, watch)

    def _run(self, db: sqlite3.Connection, watch: bool) -> int:
        settings, per_minute, per_day = db.execute("SELECT config, per_minute, per_day FROM settings").fetchone()
        options = json.loads(settings)
        options["prescreen"] = PrescreenConfig(**options["prescreen"])
        config = Config(**options)
        limiter = AttemptLimiter(db, config.backend, per_minute, per_day)
        scanner = None
        finished = 0
        with db:
            db.execute("UPDATE jobs SET state = 'pending', error = 'Worker was interrupted.' WHERE state = 'running'")

        while True:
            with db:
                db.execute("BEGIN IMMEDIATE")
                job = db.execute(
                    "SELECT id, path, fingerprint FROM jobs WHERE state = 'pending' ORDER BY id LIMIT 1",
                ).fetchone()
                if job is not None:
                    db.execute("UPDATE jobs SET state = 'running', error = NULL WHERE id = ?", (job["id"],))
            if job is None:
                if not watch:
                    return finished
                time.sleep(1)
                continue

            try:
                if _fingerprint(job["path"]) != job["fingerprint"]:
                    raise _QueueJobError("The source file changed after it was queued.")
                if scanner is None:
                    try:
                        scanner = Scanner.from_config(config, _attempt=limiter)
                    except BackendUnavailableError as exc:
                        raise QueuePausedError(str(exc)) from exc
                    except Exception as exc:
                        raise QueuePausedError(
                            f"Could not initialize {config.backend} ({type(exc).__name__}). "
                            "Check the model, backend dependencies, or credentials."
                        ) from exc
                result = scanner.scan(job["path"])
                if _fingerprint(job["path"]) != job["fingerprint"]:
                    raise _QueueJobError("The source file changed during scanning.")
                if result.verdict is Severity.ERROR or any(frame.error is not None for frame in result.frames):
                    raise _QueueJobError("One or more selected frames or grids could not be scored.")
                data = json.dumps(result.to_dict(), separators=(",", ":"), allow_nan=False)
                del result
            except (_QueueJobError, MediaDecodeError, UnsupportedMediaError, FileNotFoundError) as exc:
                with db:
                    db.execute("UPDATE jobs SET state = 'failed', error = ? WHERE id = ?", (str(exc), job["id"]))
            except BaseException as exc:
                reason = str(exc) if isinstance(exc, QueuePausedError) else "Worker was interrupted."
                with db:
                    db.execute("UPDATE jobs SET state = 'pending', error = ? WHERE id = ?", (reason, job["id"]))
                raise
            else:
                with db:
                    db.execute("UPDATE jobs SET state = 'completed', result = ? WHERE id = ?", (data, job["id"]))
                del data
            finished += 1
