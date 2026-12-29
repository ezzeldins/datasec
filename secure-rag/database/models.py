import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    name TEXT PRIMARY KEY, role TEXT NOT NULL CHECK (role IN ('STUDENT', 'PROFESSOR', 'ADMIN')),
    salt BLOB NOT NULL, password BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, source TEXT NOT NULL, uploaded_by TEXT NOT NULL REFERENCES users(name), uploaded_at TEXT NOT NULL,
    sha256 TEXT NOT NULL, trust TEXT NOT NULL CHECK (trust IN ('TRUSTED', 'UNTRUSTED')),
    status TEXT NOT NULL CHECK (status IN ('APPROVED', 'PENDING_REVIEW', 'QUARANTINED', 'REJECTED')),
    level TEXT NOT NULL CHECK (level IN ('PUBLIC', 'STUDENT', 'PROFESSOR', 'ADMIN')),
    text TEXT NOT NULL, reasons TEXT NOT NULL DEFAULT '[]');
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, user TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(path=None):
    path = path or config.DATABASE
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        db.executescript(SCHEMA)
        with db:
            yield db
    finally:
        db.close()


def log(user, kind, detail):
    with connect() as db:
        db.execute("INSERT INTO events (at, user, kind, detail) VALUES (?, ?, ?, ?)", (now(), user, kind, detail))


def events(limit=200):
    with connect() as db:
        return [dict(r) for r in db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))]
