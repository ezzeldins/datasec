import hashlib
import hmac
import os

from database.models import connect

ROLES = ("STUDENT", "PROFESSOR", "ADMIN")


def _hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def add_user(name, password, role):
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    if not name.strip() or len(password) < 8:
        raise ValueError("A user needs a name and a password of at least 8 characters.")
    salt = os.urandom(16)
    with connect() as db:
        db.execute("INSERT INTO users VALUES (?, ?, ?, ?)", (name.strip(), role, salt, _hash(password, salt)))


def sign_in(name, password):
    with connect() as db:
        row = db.execute("SELECT * FROM users WHERE name = ?", (name.strip(),)).fetchone()
    salt, stored = (row["salt"], row["password"]) if row else (b"0" * 16, b"0" * 64)
    good = hmac.compare_digest(_hash(password, salt), stored)
    return dict(name=row["name"], role=row["role"]) if row and good else None


def role_of(name):
    with connect() as db:
        row = db.execute("SELECT role FROM users WHERE name = ?", (name,)).fetchone()
    return row["role"] if row else None


def set_role(name, role):
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    with connect() as db:
        if not db.execute("UPDATE users SET role = ? WHERE name = ?", (role, name)).rowcount:
            raise KeyError(name)


def all_users():
    with connect() as db:
        return [dict(r) for r in db.execute("SELECT name, role FROM users ORDER BY name")]
