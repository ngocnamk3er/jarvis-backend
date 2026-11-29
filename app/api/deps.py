from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core import rbac
from app.core.security import TokenError, verify_token

bearer_scheme = HTTPBearer(auto_error=True)


@dataclass
class CurrentUser:
    sub: str
    email: str | None = None
    # Keycloak group paths from the token, e.g. "/departments/Kế toán/editors" (see app/core/spaces.py).
    groups: tuple[str, ...] = ()
    # Keycloak realm roles from the token (realm_access.roles), composites already expanded (see app/core/rbac.py).
    roles: tuple[str, ...] = ()
    name: str | None = None  # preferred_username, for the audit log and the admin page

    @property
    def permissions(self) -> frozenset[str]:
        return rbac.permissions_for(self.roles)


async def get_current_user(
    creds: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> CurrentUser:
    try:
        payload = verify_token(creds.credentials)
    except TokenError:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from None
    groups = payload.get("groups") or []
    roles = (payload.get("realm_access") or {}).get("roles") or []
    return CurrentUser(
        sub=payload["sub"],
        email=payload.get("email"),
        groups=tuple(g for g in groups if isinstance(g, str)) if isinstance(groups, list) else (),
        roles=tuple(r for r in roles if isinstance(r, str)) if isinstance(roles, list) else (),
        name=payload.get("preferred_username"),
    )


def require(perm: str):
    """A dependency that lets the request through only if the user's roles allow `perm` (403 otherwise, and the
    refusal goes into the audit log)."""

    async def check(request: Request, user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
        if not rbac.can(user, perm):
            from app.services import audit

            await audit.record(user, "access.denied", perm, path=request.url.path, method=request.method)
            raise HTTPException(status_code=403, detail=f"Your role does not allow this ({perm}).")
        return user

    return check
