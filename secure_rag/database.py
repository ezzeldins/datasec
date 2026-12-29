import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from secure_rag import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    name TEXT PRIMARY KEY,
    role TEXT NOT NULL CHECK (role IN ('STUDENT', 'PROFESSOR', 'ADMIN')),
    salt BLOB NOT NULL,
    password BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    uploaded_by TEXT NOT NULL REFERENCES users(name),
    uploaded_at TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    trust TEXT NOT NULL CHECK (trust IN ('TRUSTED', 'UNTRUSTED')),
    status TEXT NOT NULL
        CHECK (status IN ('APPROVED', 'PENDING_REVIEW', 'QUARANTINED', 'REJECTED')),
    level TEXT NOT NULL CHECK (level IN ('PUBLIC', 'STUDENT', 'PROFESSOR', 'ADMIN')),
    text TEXT NOT NULL,
    reasons TEXT NOT NULL,
    fingerprint TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    user TEXT NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    config.DATABASE.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(config.DATABASE, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        db.executescript(SCHEMA)
        with db:
            yield db
    finally:
        db.close()


def log(user: str, kind: str, detail: str) -> None:
    with connect() as db:
        db.execute(
            "INSERT INTO events (at, user, kind, detail) VALUES (?, ?, ?, ?)",
            (now(), user, kind, detail),
        )


def count_events(kind: str) -> int:
    with connect() as db:
        found = db.execute("SELECT COUNT(*) FROM events WHERE kind = ?", (kind,))
        return found.fetchone()[0]


def recent_events(limit: int = 200) -> list[dict]:
    with connect() as db:
        rows = db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(row) for row in rows]
