"""Who the signed-in user is to Jarvis: their role, what it allows, and their departments. The frontend shows and
hides by this; the backend checks every request on its own regardless."""

from fastapi import APIRouter, Depends

from app.api.deps import CurrentUser, get_current_user
from app.clients import keycloak_admin
from app.core import rbac, spaces

router = APIRouter()


@router.get("")
async def me(user: CurrentUser = Depends(get_current_user)):
    role = rbac.ROLES[rbac.top_role(user.roles)]
    levels = spaces.department_levels(user.groups)
    return {
        "id": user.sub,
        "username": user.name or "",
        "email": user.email or "",
        "role": role.name,
        "role_title": role.title,
        "permissions": rbac.permissions_of(user),
        "departments": [{"id": spaces.slug(n), "name": n, "level": lvl} for n, lvl in levels],
        # The departments whose members this user decides on, beyond what their role gives (managers).
        "manages": [spaces.slug(n) for n, lvl in levels if lvl == "manager"],
        "admin_configured": keycloak_admin.configured(),
    }
