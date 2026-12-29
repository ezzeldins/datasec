from secure_rag import users
from secure_rag.config import LEVELS


class NotAllowed(Exception):
    pass


def readable_levels(role: str) -> tuple[str, ...]:
    return LEVELS[: LEVELS.index(role) + 1]


def role_of(user: str) -> str:
    role = users.role_of(user)
    if role is None:
        raise NotAllowed("Unknown user.")
    return role


def require_admin(user: str) -> None:
    if role_of(user) != "ADMIN":
        raise NotAllowed("Only an admin can do this.")


def check_level(role: str, level: str) -> None:
    if level not in readable_levels(role):
        raise NotAllowed(f"A {role.lower()} cannot upload a file as {level}.")


def trust_of(role: str) -> str:
    return "UNTRUSTED" if role == "STUDENT" else "TRUSTED"
