"""The admin page: users and their roles, departments and who is in them, the audit log.

Who may do what here:
- an admin (users.manage) gives users roles; nobody changes their own, and the last admin cannot be demoted;
- an admin (departments.manage) makes and removes departments, and puts anyone at any level in any of them; a
  department that still has documents cannot be removed;
- a department's manager puts users in or out of that department as members or editors; managers are an admin's to
  appoint, so a manager cannot make or unmake one, nor change their own place;
- an admin (audit.read) reads the audit log.
Every change is written to the audit log.
"""

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from app.api.deps import CurrentUser, get_current_user, require
from app.clients import file_client, keycloak_admin
from app.clients.keycloak_admin import KeycloakAdminError
from app.core import rbac, spaces
from app.core.rbac import Perm
from app.services import audit

router = APIRouter()


class RoleBody(BaseModel):
    role: str


class DepartmentBody(BaseModel):
    name: str


class LevelBody(BaseModel):
    level: str


def _managed(user: CurrentUser) -> set[str]:
    """The departments (ids) this user manages through their groups."""
    return {spaces.slug(n) for n, lvl in spaces.department_levels(getattr(user, "groups", ())) if lvl == "manager"}


async def _staff(request: Request, user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """An admin of users or departments, or a department's manager: the people the admin page is for."""
    if rbac.can(user, Perm.USERS) or rbac.can(user, Perm.DEPARTMENTS) or _managed(user):
        return user
    await audit.record(user, "access.denied", "admin", path=request.url.path, method=request.method)
    raise HTTPException(status_code=403, detail="Only admins and department managers use the admin page.")


async def _kc(coro):
    try:
        return await coro
    except KeycloakAdminError as e:
        raise HTTPException(status_code=e.status, detail=str(e)) from None


@router.get("/roles")
async def roles(user: CurrentUser = Depends(_staff)):
    return [rbac.ROLES[name].public() for name in rbac.ORDER]


@router.get("/users")
async def users(user: CurrentUser = Depends(_staff)):
    people = await _kc(keycloak_admin.users())
    if rbac.can(user, Perm.USERS):
        return people
    # A manager picks people to add to their department; whose role is what is not theirs to see.
    return [{k: p[k] for k in ("id", "username", "email", "name")} for p in people]


@router.put("/users/{user_id}/role")
async def set_role(user_id: str, body: RoleBody, user: CurrentUser = Depends(require(Perm.USERS))):
    if body.role not in rbac.ROLES:
        raise HTTPException(status_code=400, detail=f"The role is one of {', '.join(rbac.ORDER)}.")
    if user_id == user.sub:
        raise HTTPException(status_code=400, detail="You cannot change your own role.")
    people = await _kc(keycloak_admin.users())
    target = next((p for p in people if p["id"] == user_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="No such user.")
    admins = [p for p in people if p["role"] == "jarvis-admin"]
    if target["role"] == "jarvis-admin" and body.role != "jarvis-admin" and len(admins) <= 1:
        raise HTTPException(status_code=409, detail="This is the last admin; make someone else an admin first.")
    before = await _kc(keycloak_admin.set_role(user_id, body.role))
    await audit.record(user, "role.change", target["username"], user_id=user_id, before=before, after=body.role)
    return {"id": user_id, "role": body.role}


@router.get("/departments")
async def departments(user: CurrentUser = Depends(_staff)):
    found = await _kc(keycloak_admin.departments())
    if rbac.can(user, Perm.DEPARTMENTS):
        return found
    managed = _managed(user)
    return [d for d in found if d["id"] in managed]


@router.post("/departments", status_code=201)
async def create_department(body: DepartmentBody, user: CurrentUser = Depends(require(Perm.DEPARTMENTS))):
    made = await _kc(keycloak_admin.create_department(body.name))
    await audit.record(user, "department.create", made["name"], id=made["id"])
    return made


@router.delete("/departments/{dept_id}", status_code=204)
async def delete_department(dept_id: str, user: CurrentUser = Depends(require(Perm.DEPARTMENTS))):
    # Its documents would be left with no one able to reach them: they go first, by someone who can see them.
    try:
        left = await file_client.list_tree("dept:" + dept_id, "/")
    except Exception:
        raise HTTPException(status_code=502, detail="Could not check the department's documents.") from None
    if left:
        raise HTTPException(status_code=409, detail=f"The department still has {len(left)} documents or folders; "
                                                    "move or delete them first.")
    name = await _kc(keycloak_admin.delete_department(dept_id))
    await audit.record(user, "department.delete", name, id=dept_id)


@router.put("/departments/{dept_id}/members/{user_id}")
async def set_member(dept_id: str, user_id: str, body: LevelBody, user: CurrentUser = Depends(_staff)):
    if body.level not in keycloak_admin.LEVELS:
        raise HTTPException(status_code=400, detail=f"The level is one of {', '.join(keycloak_admin.LEVELS)}.")
    if not rbac.can(user, Perm.DEPARTMENTS):
        if dept_id not in _managed(user):
            raise HTTPException(status_code=403, detail="You manage no such department.")
        if user_id == user.sub:
            raise HTTPException(status_code=400, detail="You cannot change your own place in the department.")
        if body.level == "manager" or await _kc(keycloak_admin.level_of(user_id, dept_id)) == "manager":
            raise HTTPException(status_code=403, detail="Only an admin appoints or removes a department's managers.")
    target = await _kc(keycloak_admin.user(user_id))
    name, before = await _kc(keycloak_admin.set_level(user_id, dept_id, body.level))
    await audit.record(user, "department.member", name, user_id=user_id, username=target["username"],
                       before=before, after=body.level)
    return {"department": dept_id, "user": user_id, "level": body.level}


@router.get("/audit")
async def audit_log(limit: int = 200, action: str | None = None, user: CurrentUser = Depends(require(Perm.AUDIT))):
    return await audit.recent(max(1, min(limit, 1000)), action)
