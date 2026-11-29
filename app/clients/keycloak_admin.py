"""Keycloak's admin API, for the admin page: users and their Jarvis roles, departments and who is in them.

Signs in as its own confidential client (client credentials, settings.KEYCLOAK_ADMIN_CLIENT_*), whose service account
may manage users and groups. That is far more than Jarvis needs, so this module only ever touches the three Jarvis
roles (app/core/rbac.py) and the groups under settings.DEPARTMENTS_GROUP; who is allowed to call it is decided in
app/api/v1/endpoints/admin.py.

A department is the group "/departments/<name>" with two subgroups, "editors" and "managers". A user is in at most
one of the three: being an editor or a manager implies membership (spaces.departments reads it that way).
"""

import time
from urllib.parse import quote

import httpx

from app.core import rbac, spaces
from app.core.config import settings

LEVELS = ("none", "member", "editor", "manager")


class KeycloakAdminError(Exception):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def _base() -> tuple[str, str]:
    """(server URL, realm), from the settings or else from OIDC_JWKS_URL (".../realms/<realm>/protocol/...")."""
    url, realm = settings.KEYCLOAK_ADMIN_URL.rstrip("/"), settings.KEYCLOAK_REALM
    if not url or not realm:
        head, _, tail = settings.OIDC_JWKS_URL.partition("/realms/")
        url = url or head.rstrip("/")
        realm = realm or tail.split("/", 1)[0]
    return url, realm


def configured() -> bool:
    return bool(settings.KEYCLOAK_ADMIN_CLIENT_SECRET)


_client: httpx.AsyncClient | None = None
_token: tuple[str, float] | None = None  # (access token, monotonic time it stops being used)
_cache: dict[str, tuple[float, object]] = {}
_CACHE_SECONDS = 30.0


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=15.0)
    return _client


async def close() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


async def _access_token() -> str:
    global _token
    if _token and _token[1] > time.monotonic():
        return _token[0]
    if not configured():
        raise KeycloakAdminError("The admin page is not set up: KEYCLOAK_ADMIN_CLIENT_SECRET is empty.", 503)
    url, realm = _base()
    try:
        resp = await _http().post(f"{url}/realms/{realm}/protocol/openid-connect/token", data={
            "grant_type": "client_credentials", "client_id": settings.KEYCLOAK_ADMIN_CLIENT_ID,
            "client_secret": settings.KEYCLOAK_ADMIN_CLIENT_SECRET})
        resp.raise_for_status()
    except httpx.HTTPError as e:
        raise KeycloakAdminError(f"Could not sign in to Keycloak's admin API: {e}") from None
    body = resp.json()
    _token = (body["access_token"], time.monotonic() + max(10, body.get("expires_in", 60) - 30))
    return _token[0]


async def _call(method: str, path: str, **kw):
    url, realm = _base()
    try:
        resp = await _http().request(method, f"{url}/admin/realms/{realm}{path}",
                                     headers={"Authorization": f"Bearer {await _access_token()}"}, **kw)
    except httpx.HTTPError as e:
        raise KeycloakAdminError(f"Keycloak is not reachable: {e}") from None
    if resp.status_code == 404:
        raise KeycloakAdminError("Not found in Keycloak.", 404)
    if resp.status_code == 409:
        raise KeycloakAdminError("It already exists.", 409)
    if resp.status_code >= 400:
        raise KeycloakAdminError(f"Keycloak refused it ({resp.status_code}).")
    return resp.json() if resp.content and "json" in resp.headers.get("content-type", "") else None


def forget() -> None:
    """Drop what was cached, after a change."""
    _cache.clear()


async def _cached(key: str, load):
    hit = _cache.get(key)
    if hit and hit[0] > time.monotonic():
        return hit[1]
    value = await load()
    _cache[key] = (time.monotonic() + _CACHE_SECONDS, value)
    return value


# --- departments ------------------------------------------------------------------------------------------------


async def _root() -> dict | None:
    try:
        return await _call("GET", "/group-by-path/" + quote(settings.DEPARTMENTS_GROUP.strip("/")))
    except KeycloakAdminError as e:
        if e.status == 404:
            return None
        raise


async def _children(group_id: str) -> list[dict]:
    return await _call("GET", f"/groups/{group_id}/children", params={"briefRepresentation": "true", "max": 1000}) or []


async def _members(group_id: str) -> list[dict]:
    return await _call("GET", f"/groups/{group_id}/members", params={"briefRepresentation": "true", "max": 1000}) or []


async def _department_groups() -> list[dict]:
    """[{name, id, editors, managers}] (group ids), by name."""
    root = await _root()
    if root is None:
        return []
    out = []
    for dept in await _children(root["id"]):
        subs = {g["name"]: g["id"] for g in await _children(dept["id"])}
        out.append({"name": dept["name"], "id": dept["id"],
                    "editors": subs.get(settings.DEPARTMENT_EDITORS_GROUP),
                    "managers": subs.get(settings.DEPARTMENT_MANAGERS_GROUP)})
    return sorted(out, key=lambda d: d["name"].casefold())


async def department_names() -> list[str]:
    return await _cached("department_names", lambda: _names())


async def _names() -> list[str]:
    return [d["name"] for d in await _department_groups()]


def _person(u: dict) -> dict:
    name = " ".join(p for p in (u.get("firstName"), u.get("lastName")) if p)
    return {"id": u["id"], "username": u.get("username", ""), "email": u.get("email") or "", "name": name}


async def departments() -> list[dict]:
    """[{id (slug), name, members: [{id, username, email, name, level}]}]."""
    out = []
    for d in await _department_groups():
        level: dict[str, tuple[str, dict]] = {}
        for gid, lvl in ((d["id"], "member"), (d["editors"], "editor"), (d["managers"], "manager")):
            if not gid:
                continue
            for u in await _members(gid):
                if LEVELS.index(lvl) > LEVELS.index(level.get(u["id"], ("none", u))[0]):
                    level[u["id"]] = (lvl, u)
        members = sorted(({**_person(u), "level": lvl} for lvl, u in level.values()),
                         key=lambda m: m["username"].casefold())
        out.append({"id": spaces.slug(d["name"]), "name": d["name"], "members": members})
    return out


async def _department(dept_id: str) -> dict:
    for d in await _department_groups():
        if spaces.slug(d["name"]) == dept_id:
            return d
    raise KeycloakAdminError("No such department.", 404)


def _check_name(name: str) -> str:
    name = " ".join(name.split())
    if not name or len(name) > 60 or "/" in name:
        raise KeycloakAdminError("A department's name is 1 to 60 characters, with no '/'.", 400)
    return name


async def create_department(name: str) -> dict:
    name = _check_name(name)
    if spaces.slug(name) in {spaces.slug(n) for n in await _names()}:
        raise KeycloakAdminError(f"There is already a department called {name} (or one that reads the same).", 409)
    root = await _root()
    if root is None:
        await _call("POST", "/groups", json={"name": settings.DEPARTMENTS_GROUP.strip("/")})
        root = await _root()
    await _call("POST", f"/groups/{root['id']}/children", json={"name": name})
    dept = next(g for g in await _children(root["id"]) if g["name"] == name)
    for sub in (settings.DEPARTMENT_EDITORS_GROUP, settings.DEPARTMENT_MANAGERS_GROUP):
        await _call("POST", f"/groups/{dept['id']}/children", json={"name": sub})
    forget()
    return {"id": spaces.slug(name), "name": name, "members": []}


async def delete_department(dept_id: str) -> str:
    dept = await _department(dept_id)
    await _call("DELETE", f"/groups/{dept['id']}")  # its subgroups go with it
    forget()
    return dept["name"]


async def level_of(user_id: str, dept_id: str) -> str:
    for d in await departments():
        if d["id"] == dept_id:
            return next((m["level"] for m in d["members"] if m["id"] == user_id), "none")
    raise KeycloakAdminError("No such department.", 404)


async def set_level(user_id: str, dept_id: str, level: str) -> tuple[str, str]:
    """Put the user at `level` in the department; (department name, the level they had)."""
    if level not in LEVELS:
        raise KeycloakAdminError(f"The level is one of {', '.join(LEVELS)}.", 400)
    dept = await _department(dept_id)
    before = await level_of(user_id, dept_id)
    targets = {"member": dept["id"], "editor": dept["editors"], "manager": dept["managers"]}
    if level != "none" and not targets[level]:
        raise KeycloakAdminError(f"The department has no {level}s subgroup.", 409)
    for lvl, gid in targets.items():
        if gid and lvl != level:
            await _call("DELETE", f"/users/{user_id}/groups/{gid}")
    if level != "none":
        await _call("PUT", f"/users/{user_id}/groups/{targets[level]}")
    forget()
    return dept["name"], before


# --- users and roles --------------------------------------------------------------------------------------------


async def users() -> list[dict]:
    """Every user, with their Jarvis role: [{id, username, email, name, enabled, role}]."""
    people = await _call("GET", "/users", params={"max": 1000, "briefRepresentation": "true"}) or []
    holders: dict[str, set[str]] = {}
    for role in rbac.ORDER:
        try:
            for u in await _call("GET", f"/roles/{role}/users", params={"max": 1000}) or []:
                holders.setdefault(u["id"], set()).add(role)
        except KeycloakAdminError as e:
            if e.status != 404:  # a role the realm does not have yet holds no one
                raise
    out = [{**_person(u), "enabled": u.get("enabled", True), "role": rbac.top_role(holders.get(u["id"], ()))}
           for u in people if not u.get("username", "").startswith("service-account-")]
    return sorted(out, key=lambda u: u["username"].casefold())


async def user(user_id: str) -> dict:
    return _person(await _call("GET", f"/users/{user_id}"))


async def role_of(user_id: str) -> str:
    mapped = await _call("GET", f"/users/{user_id}/role-mappings/realm/composite") or []
    return rbac.top_role([r["name"] for r in mapped])


async def set_role(user_id: str, role: str) -> str:
    """Give the user exactly this Jarvis role (the others are taken away); the role they had."""
    if role not in rbac.ROLES:
        raise KeycloakAdminError(f"The role is one of {', '.join(rbac.ORDER)}.", 400)
    before = await role_of(user_id)
    direct = await _call("GET", f"/users/{user_id}/role-mappings/realm") or []
    drop = [r for r in direct if r["name"] in rbac.ROLES and r["name"] != role]
    if drop:
        await _call("DELETE", f"/users/{user_id}/role-mappings/realm", json=drop)
    if not any(r["name"] == role for r in direct):
        await _call("POST", f"/users/{user_id}/role-mappings/realm", json=[await _call("GET", f"/roles/{role}")])
    forget()
    return before
