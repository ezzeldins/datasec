from config import LEVELS
from security.access_control import NotAllowed, may_read


def check_level(role, level):
    if level not in LEVELS or not may_read(role, level):
        raise NotAllowed(f"A {role.lower()} cannot upload a file as {level}.")


def trust_of(role):
    return "TRUSTED" if role in ("PROFESSOR", "ADMIN") else "UNTRUSTED"
