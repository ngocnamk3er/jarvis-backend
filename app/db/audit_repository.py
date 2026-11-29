"""The audit log (see app/services/audit.py). Append and read; nothing here changes or removes an entry."""

from psycopg.types.json import Jsonb

from app.db import connection

_COLS = ("id", "at", "actor_id", "actor_name", "action", "target", "details")


def _pool():
    if connection.pool is None:
        raise RuntimeError("Database not initialised")
    return connection.pool


async def add(actor_id: str, actor_name: str, action: str, target: str, details: dict) -> None:
    async with _pool().connection() as conn:
        await conn.execute(
            f"INSERT INTO {connection.SCHEMA}.audit_log (actor_id, actor_name, action, target, details) "
            "VALUES (%s, %s, %s, %s, %s)",
            (actor_id, actor_name, action, target, Jsonb(details)),
        )


async def recent(limit: int = 200, action_prefix: str | None = None) -> list[dict]:
    where, args = "", []
    if action_prefix:
        where, args = "WHERE action LIKE %s", [action_prefix.replace("%", r"\%").replace("_", r"\_") + "%"]
    async with _pool().connection() as conn:
        cur = await conn.execute(
            f"SELECT {', '.join(_COLS)} FROM {connection.SCHEMA}.audit_log {where} ORDER BY at DESC, id DESC LIMIT %s",
            (*args, limit),
        )
        return [dict(zip(_COLS, r, strict=True)) for r in await cur.fetchall()]
