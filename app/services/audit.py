"""The audit log: who did what, for the things that decide or use access.

    role.change               an admin gave a user another role
    department.create/delete  an admin made or removed a department
    department.member         someone changed a user's place in a department (none/member/editor/manager)
    department.file.*         a change to a department's documents (upload, folder, rename, delete)
    access.denied             a request the user's role does not allow

Recording never fails the request it describes: an entry that cannot be written is logged and dropped.
"""

import logging

from app.db import audit_repository

logger = logging.getLogger(__name__)


async def record(user, action: str, target: str = "", **details) -> None:
    actor_id = getattr(user, "sub", "") or ""
    actor_name = getattr(user, "name", None) or getattr(user, "email", None) or ""
    try:
        await audit_repository.add(actor_id, actor_name, action, target, details)
    except Exception:
        logger.warning("could not write the audit entry %s %s by %s", action, target, actor_id, exc_info=True)


async def recent(limit: int = 200, action_prefix: str | None = None) -> list[dict]:
    return await audit_repository.recent(limit, action_prefix)
