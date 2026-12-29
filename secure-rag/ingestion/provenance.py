import hashlib
import json
import uuid

from database.models import connect, now

FIELDS = "id, source, uploaded_by, uploaded_at, sha256, trust, status, level, text, reasons"


def save(source, user, raw, trust, status, level, text, reasons):
    doc = f"doc_{uuid.uuid4().hex[:12]}"
    with connect() as db:
        db.execute(f"INSERT INTO documents ({FIELDS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (doc, source, user, now(), hashlib.sha256(raw).hexdigest(), trust, status, level, text, json.dumps(reasons)))
    return doc


def _row(r):
    return dict(r, reasons=json.loads(r["reasons"]))


def get(doc):
    with connect() as db:
        r = db.execute(f"SELECT {FIELDS} FROM documents WHERE id = ?", (doc,)).fetchone()
    return _row(r) if r else None


def find(status=None):
    where, args = ("WHERE status = ?", (status,)) if status else ("", ())
    with connect() as db:
        return [_row(r) for r in db.execute(f"SELECT {FIELDS} FROM documents {where} ORDER BY uploaded_at DESC, id", args)]


def update(doc, status=None, level=None):
    with connect() as db:
        for column, value in (("status", status), ("level", level)):
            if value and not db.execute(f"UPDATE documents SET {column} = ? WHERE id = ?", (value, doc)).rowcount:
                raise KeyError(doc)


def uploads_today(user):
    with connect() as db:
        return db.execute("SELECT COUNT(*) FROM documents WHERE uploaded_by = ? AND uploaded_at >= ?",
                          (user, now()[:10])).fetchone()[0]
