import hashlib
import json
import uuid

from secure_rag.database import connect, now


def save(
    source: str,
    user: str,
    raw: bytes,
    trust: str,
    status: str,
    level: str,
    text: str,
    reasons: list[str],
    fingerprint: list[frozenset[str]],
) -> str:
    record = {
        "id": f"doc_{uuid.uuid4().hex[:12]}",
        "source": source,
        "uploaded_by": user,
        "uploaded_at": now(),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "trust": trust,
        "status": status,
        "level": level,
        "text": text,
        "reasons": json.dumps(reasons),
        "fingerprint": json.dumps([sorted(words) for words in fingerprint]),
    }
    columns = ", ".join(record)
    places = ", ".join(f":{column}" for column in record)
    with connect() as db:
        db.execute(f"INSERT INTO documents ({columns}) VALUES ({places})", record)
    return record["id"]


def from_row(row) -> dict:
    return dict(row) | {"reasons": json.loads(row["reasons"])}


def get(document_id: str) -> dict | None:
    with connect() as db:
        row = db.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
    return from_row(row) if row else None


def find(status: str | None = None) -> list[dict]:
    with connect() as db:
        rows = db.execute(
            "SELECT * FROM documents WHERE status = coalesce(?, status) "
            "ORDER BY uploaded_at DESC, id",
            (status,),
        )
        return [from_row(row) for row in rows]


def fingerprints() -> list[dict]:
    with connect() as db:
        rows = db.execute(
            "SELECT source, uploaded_by, fingerprint FROM documents ORDER BY uploaded_at DESC, id"
        ).fetchall()
    return [
        dict(row) | {"fingerprint": [frozenset(words) for words in json.loads(row["fingerprint"])]}
        for row in rows
    ]


def update(document_id: str, status: str, level: str, reasons: list[str]) -> None:
    with connect() as db:
        db.execute(
            "UPDATE documents SET status = ?, level = ?, reasons = ? WHERE id = ?",
            (status, level, json.dumps(reasons), document_id),
        )


def uploads_today(user: str) -> int:
    with connect() as db:
        return db.execute(
            "SELECT COUNT(*) FROM documents WHERE uploaded_by = ? AND uploaded_at >= ?",
            (user, now()[:10]),
        ).fetchone()[0]
