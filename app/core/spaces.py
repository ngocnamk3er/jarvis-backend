"""Whose files a user can reach: their own, and their departments'.

A department is a Keycloak group directly under settings.DEPARTMENTS_GROUP ("/departments/Kế toán"). Its members can
read its files; the members of its editors subgroup ("/departments/Kế toán/editors") can also change them, and the
members of its managers subgroup can do that and decide who is in the department. Membership comes from the token's
`groups` claim, so it is whatever Keycloak says at the user's last token refresh. A user whose role grants
departments.all (an admin, app/core/rbac.py) has every department, with every right.

The file service knows nothing of departments: it keeps every file under an owner id, and a department's files are
simply owned by "dept:<slug of its name>". Every check of who may do what is made here, in the backend, before the
file service is called with that owner id.
"""

import logging
import re
import unicodedata
from dataclasses import dataclass

from app.core import rbac
from app.core.config import settings

logger = logging.getLogger(__name__)

PERSONAL = "personal"
_DEPT_PREFIX = "dept:"


@dataclass(frozen=True)
class Space:
    id: str  # "personal" or "dept:<slug>"; what the API and the agent's citations carry
    name: str
    kind: str  # "personal" | "department"
    owner: str  # the file service's user_id for this space
    can_edit: bool
    can_manage: bool = False  # may decide who is in it (a department's managers, an admin)

    def public(self) -> dict:
        return {"id": self.id, "name": self.name, "kind": self.kind, "can_edit": self.can_edit,
                "can_manage": self.can_manage}


class SpaceError(Exception):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


def slug(name: str) -> str:
    """"Kế toán" -> "ke-toan": an owner id that stays plain ASCII whatever the group is called."""
    folded = unicodedata.normalize("NFKD", name.replace("đ", "d").replace("Đ", "D"))
    folded = "".join(c for c in folded if not unicodedata.combining(c)).lower()
    out = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")
    return out or "x" + name.encode().hex()[:24]


LEVELS = ("member", "editor", "manager")  # each includes the one before


def department_levels(groups: tuple[str, ...] | list[str]) -> list[tuple[str, str]]:
    """[(department name, level)] from the token's group paths, by name: "manager" for its managers subgroup,
    "editor" for its editors subgroup, "member" for the department itself or any other subgroup of it."""
    root = settings.DEPARTMENTS_GROUP.rstrip("/") + "/"
    found: dict[str, str] = {}
    for path in groups:
        if not path.startswith(root):
            continue
        parts = [p for p in path[len(root):].split("/") if p]
        if not parts:
            continue
        sub = parts[1] if len(parts) == 2 else None
        level = ("manager" if sub == settings.DEPARTMENT_MANAGERS_GROUP
                 else "editor" if sub == settings.DEPARTMENT_EDITORS_GROUP else "member")
        if LEVELS.index(level) >= LEVELS.index(found.get(parts[0], "member")):
            found[parts[0]] = level
    return sorted(found.items(), key=lambda kv: kv[0].casefold())


def departments(groups: tuple[str, ...] | list[str]) -> list[tuple[str, bool]]:
    """[(department name, can edit)], see department_levels."""
    return [(name, level != "member") for name, level in department_levels(groups)]


def department_spaces(groups, all_departments: list[str] | None = None) -> list[Space]:
    """The departments' spaces this user has: the ones their groups put them in, and with `all_departments` (the
    user is an admin) every one of those as well, with every right."""
    spaces: dict[str, Space] = {}
    for name, level in [*department_levels(groups), *((n, "admin") for n in all_departments or ())]:
        sid = _DEPT_PREFIX + slug(name)
        prior = spaces.get(sid)
        # Two groups whose names fold to the same slug are one space; the larger right of the two counts.
        spaces[sid] = Space(sid, prior.name if prior else name, "department", sid,
                            level != "member" or bool(prior and prior.can_edit),
                            level in ("manager", "admin") or bool(prior and prior.can_manage))
    return sorted(spaces.values(), key=lambda s: s.name.casefold())


def spaces_for(user_sub: str, groups, all_departments: list[str] | None = None) -> list[Space]:
    return [Space(PERSONAL, "My files", "personal", user_sub, True), *department_spaces(groups, all_departments)]


def resolve(user_sub: str, groups, space_id: str | None, *, write: bool = False,
            all_departments: list[str] | None = None) -> Space:
    """The space `space_id` names, if this user may use it that way. None or "" is the user's own."""
    if not space_id or space_id == PERSONAL:
        return spaces_for(user_sub, ())[0]
    for space in department_spaces(groups, all_departments):
        if space.id == space_id:
            if write and not space.can_edit:
                raise SpaceError(f"You can read {space.name}'s documents but not change them.", 403)
            return space
    # The same answer for a space that does not exist and one the user is not in: neither should be told apart.
    raise SpaceError("No such document space.", 404)


def for_agent(groups, all_departments: list[str] | None = None) -> list[dict]:
    """The department spaces as the agent's tools get them, through the run's configurable (key "file_spaces")."""
    return [{"id": s.id, "name": s.name, "owner": s.owner, "can_edit": s.can_edit}
            for s in department_spaces(groups, all_departments)]


async def all_departments_for(user) -> list[str] | None:
    """Every department's name if the user's role reaches all of them (departments.all), else None. When Keycloak
    cannot be asked, an admin still has the departments their own groups give them."""
    if not rbac.can(user, rbac.Perm.DEPARTMENTS_ALL):
        return None
    from app.clients import keycloak_admin

    if not keycloak_admin.configured():
        return []
    try:
        return await keycloak_admin.department_names()
    except Exception:
        logger.warning("could not list the departments for an admin", exc_info=True)
        return []


async def user_spaces(user) -> list[Space]:
    return spaces_for(user.sub, getattr(user, "groups", ()), await all_departments_for(user))


async def resolve_for(user, space_id: str | None, *, write: bool = False) -> Space:
    return resolve(user.sub, getattr(user, "groups", ()), space_id, write=write,
                   all_departments=await all_departments_for(user))


async def agent_spaces(user) -> list[dict]:
    return for_agent(getattr(user, "groups", ()), await all_departments_for(user))
