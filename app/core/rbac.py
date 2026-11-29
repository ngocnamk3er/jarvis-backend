"""Role-based access control: who may do what.

A user holds roles (Keycloak realm roles, the token's realm_access.roles); a role grants permissions; the code checks
permissions, never role names, so what a role may do is changed here and nowhere else. The roles are a hierarchy:
each includes everything the one below it may do.

    jarvis-user     chat with the agent, their own files, background research, the departments they are in
    jarvis-builder  + build flows, connect MCP servers, add their own models (things that reach outside, or cost)
    jarvis-admin    + every department's documents, users and their roles, departments and who is in them,
                      the audit log

Rights within one department (member reads, editor also changes, manager also decides who is in it) come from the
user's groups, not from roles: see spaces.py.

A user holding none of these roles (a realm whose default roles were never set up) gets DEFAULT_ROLE's permissions,
so nobody is locked out of the basics by a missing role mapping; nothing beyond them is ever assumed.
"""

from dataclasses import dataclass
from enum import StrEnum


class Perm(StrEnum):
    CHAT = "chat.use"
    FILES = "files.use"
    RESEARCH = "research.use"
    FLOWS = "flows.manage"
    MCP = "mcp.manage"
    MODELS = "models.manage"
    DEPARTMENTS_ALL = "departments.all"  # read and change every department's documents
    USERS = "users.manage"  # see every user and assign roles
    DEPARTMENTS = "departments.manage"  # create and delete departments, and say who is in any of them
    AUDIT = "audit.read"


@dataclass(frozen=True)
class Role:
    name: str
    title: str
    description: str
    grants: frozenset[str]  # what this role adds to the one it inherits
    inherits: str | None = None

    def public(self) -> dict:
        return {"name": self.name, "title": self.title, "description": self.description,
                "permissions": sorted(permissions_for([self.name]))}


ROLES: dict[str, Role] = {r.name: r for r in (
    Role("jarvis-user", "User",
         "Chats with the agent, keeps their own files, runs background research, and reads the departments they "
         "are in.",
         frozenset({Perm.CHAT, Perm.FILES, Perm.RESEARCH})),
    Role("jarvis-builder", "Builder",
         "Everything a user does, and builds flows, connects MCP servers and adds their own models.",
         frozenset({Perm.FLOWS, Perm.MCP, Perm.MODELS}), inherits="jarvis-user"),
    Role("jarvis-admin", "Admin",
         "Everything a builder does, and manages users, roles and departments, reads and changes every "
         "department's documents, and reads the audit log.",
         frozenset({Perm.DEPARTMENTS_ALL, Perm.USERS, Perm.DEPARTMENTS, Perm.AUDIT}), inherits="jarvis-builder"),
)}
ORDER = ["jarvis-user", "jarvis-builder", "jarvis-admin"]  # lowest first
DEFAULT_ROLE = "jarvis-user"


def _chain(name: str) -> list[Role]:
    out, seen = [], set()
    while name and name in ROLES and name not in seen:
        seen.add(name)
        out.append(ROLES[name])
        name = ROLES[name].inherits or ""
    return out


def permissions_for(roles) -> frozenset[str]:
    """Everything the given roles allow, inherited permissions included. Roles that are not Jarvis's are ignored."""
    ours = [r for r in roles if r in ROLES] or [DEFAULT_ROLE]
    return frozenset(p for r in ours for role in _chain(r) for p in role.grants)


def top_role(roles) -> str:
    """The highest Jarvis role among `roles` (what the admin page shows and sets)."""
    held = [r for r in ORDER if r in set(roles)]
    return held[-1] if held else DEFAULT_ROLE


def permissions_of(user) -> list[str]:
    """`user`'s permissions as plain strings, sorted (for a run's configurable and the /me answer)."""
    return sorted(str(p) for p in permissions_for(getattr(user, "roles", ()) or ()))


def can(user, perm: str) -> bool:
    """Whether `user` (anything with `roles`) may do `perm`."""
    return perm in permissions_for(getattr(user, "roles", ()) or ())


def allowed_in_run(configurable: dict, perm: str) -> bool:
    """Whether the user a run is for may do `perm`: the request that started it put their permissions into the
    run's configurable. A run that carries none is held to the default role."""
    perms = configurable.get("permissions")
    return perm in (permissions_for(()) if perms is None else set(perms))
