import hashlib
import hmac
import os
import sqlite3

from secure_rag.config import ROLES
from secure_rag.database import connect

SHORTEST_PASSWORD = 8


def hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def add_user(name: str, password: str, role: str) -> None:
    name = name.strip()
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    if not name or len(password) < SHORTEST_PASSWORD:
        raise ValueError(f"A name and a password of {SHORTEST_PASSWORD} characters are needed.")
    salt = os.urandom(16)
    try:
        with connect() as db:
            db.execute(
                "INSERT INTO users (name, role, salt, password) VALUES (?, ?, ?, ?)",
                (name, role, salt, hash_password(password, salt)),
            )
    except sqlite3.IntegrityError:
        raise ValueError("That name is taken.") from None


def sign_in(name: str, password: str) -> str | None:
    with connect() as db:
        row = db.execute("SELECT * FROM users WHERE name = ?", (name.strip(),)).fetchone()
    salt, stored = (row["salt"], row["password"]) if row else (bytes(16), bytes(64))
    matches = hmac.compare_digest(hash_password(password, salt), stored)
    return row["name"] if row and matches else None


def role_of(name: str) -> str | None:
    with connect() as db:
        row = db.execute("SELECT role FROM users WHERE name = ?", (name,)).fetchone()
    return row["role"] if row else None


def all_users() -> list[dict]:
    with connect() as db:
        return [dict(row) for row in db.execute("SELECT name, role FROM users ORDER BY name")]
