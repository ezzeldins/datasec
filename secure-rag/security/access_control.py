from config import LEVELS
from database.users import role_of


class NotAllowed(Exception):
    pass


def readable_levels(role):
    return LEVELS[:LEVELS.index(role) + 1]


def may_read(role, level):
    return level in readable_levels(role)


def current_role(user):
    role = role_of(user)
    if role is None:
        raise NotAllowed("Unknown user.")
    return role


def require_admin(user):
    if current_role(user) != "ADMIN":
        raise NotAllowed("Only an admin can do this.")
