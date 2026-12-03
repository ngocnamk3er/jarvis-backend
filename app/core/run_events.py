"""The events of each chat run, kept so that a browser can watch a run it did not start, or watch it again.

A chat run used to stream straight into the HTTP response that started it. When the browser went away (F5, a closed
tab, a dropped connection) the run went on, but its words were only in that response: the reloaded page had nothing to
attach to and showed the last checkpoint, without the answer being written.

Now the run is decoupled from any response (ChatService.start): it writes every SSE event it produces here, and a
response only reads from here. Any number of readers can follow a run, from its first event or from where they
stopped, while it runs and for RUN_LOG_TTL_SECONDS after it ends.

Where the events are kept:

* In the memory of the process that runs it, always. Readers on that process (the response that started the run, a
  reload that lands on the same replica) read from there and do not depend on Redis at all.
* In Redis too, when REDIS_URL is set, so a reader that lands on another replica can follow it:

  | Key | Type | What |
  |---|---|---|
  | `jarvis:run:{run_id}` | Stream | The run's events (field `d`), entry id `<n>-0` for event n; the last entry has field `end` |
  | `jarvis:run:{run_id}:alive` | String | The instance running it; expires ALIVE_TTL_S after the last renewal |
  | `jarvis:run:{run_id}:turn` | String | JSON: the user message the run's turn started with (see below) |
  | `jarvis:run:thread:{thread_id}` | String | The id of the conversation's newest run |

  The owner renews `alive` and the expiries every BEAT_S while the run goes, so a crashed owner's run is seen as gone
  within ALIVE_TTL_S and its keys lapse by themselves. Redis failing mid-run stops the copy to Redis for that run (a
  hung Redis must not slow the run down) and leaves the in-process copy as it was.

Each event has an id, `<run_id>:<n>` with n counting from 1, sent as the SSE `id:` field. A reader that lost its
connection asks again with the last id it saw and gets what came after it; an id of another run means "from the start
of this one".

A reloaded page draws a running turn from its events alone, so a run's log holds its whole turn:

* The run records the turn's user message (`turn`: its message id and its text). The page shows the conversation
  without that turn (conversation_service.get_messages cuts the history there), then the user message, then the answer
  replayed from the log.
* A turn can take several runs: one per bash approval or clarifying answer. A resumed run's log starts with the events
  of the run it continues (without the request that paused it, and with a `resumed` event in its place), so it too
  holds the turn from its first word. The client that sent the resume already shows that part and reads from after it
  (`open` returns how many events were copied).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from app.core.config import settings
from app.core.run_control import INSTANCE

logger = logging.getLogger(__name__)

ALIVE_TTL_S = 30
BEAT_S = 10.0
_BLOCK_MS = 5_000  # how long a Redis reader waits for new events before it checks that the run is still alive
_WARN_EVERY_S = 30.0

DONE = json.dumps({"type": "done"})


def events_key(run_id: str) -> str:
    return f"jarvis:run:{run_id}"


def alive_key(run_id: str) -> str:
    return f"jarvis:run:{run_id}:alive"


def turn_key(run_id: str) -> str:
    return f"jarvis:run:{run_id}:turn"


def thread_key(thread_id: str) -> str:
    return f"jarvis:run:thread:{thread_id}"


# What ends a run that paused for the user (an approval or a clarifying question): left out when a resumed run copies it.
_PAUSE_END = {"done", "hitl_request", "clarify_request"}
RESUMED = json.dumps({"type": "resumed"})


def continuation(events: list[str]) -> list[str]:
    """The events a resumed run starts with: those of the run it continues, without what ended it (the request to the
    user, `done`), and a `resumed` event marking where the new run takes over. Empty when there is nothing to copy."""
    kept = list(events)
    while kept and _type_of(kept[-1]) in _PAUSE_END:
        kept.pop()
    return [*kept, RESUMED] if kept else []


def _type_of(payload: str) -> str | None:
    try:
        return json.loads(payload).get("type")
    except (ValueError, AttributeError):
        return None


def event_id(run_id: str, n: int) -> str:
    return f"{run_id}:{n}"


def position(last_event_id: str | None, run_id: str) -> int:
    """How many events of `run_id` the reader already has, from the last event id it saw (0: none)."""
    if not last_event_id:
        return 0
    rid, _, n = last_event_id.rpartition(":")
    if rid != run_id:
        return 0
    try:
        return max(int(n), 0)
    except ValueError:
        return 0


def payload_of(line: str) -> str:
    """The JSON of one SSE line as chat_service yields it ("data: {...}\\n\\n")."""
    line = line.rstrip("\n")
    return line[len("data: "):] if line.startswith("data: ") else line


def _frame(run_id: str, n: int | None, payload: str, with_id: bool) -> str:
    if with_id and n is not None:
        return f"id: {event_id(run_id, n)}\ndata: {payload}\n\n"
    return f"data: {payload}\n\n"


GONE = "The run stopped unexpectedly: the server running it went away."
UNREACHABLE = "Lost the connection to this run's events. Reload the page to see where it is."


def _lost(run_id: str, with_id: bool, message: str = GONE) -> list[str]:
    """What a reader is told when it cannot follow the run to its end: an error, then the usual end of a turn."""
    error = json.dumps({"type": "error", "message": message})
    return [_frame(run_id, None, error, with_id), _frame(run_id, None, DONE, with_id)]


@dataclass
class _Run:
    run_id: str
    thread_id: str
    events: list[str] = field(default_factory=list)
    dropped: int = 0  # events cut from the front (RUN_LOG_MAX_EVENTS); events[i] is event dropped + i + 1
    done: bool = False
    ended_at: float = 0.0
    mirror: bool = False  # still copied to Redis
    turn: dict | None = None  # {"message_id", "content"}: the user message the turn started with
    beat: asyncio.Task | None = None
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)

    @property
    def count(self) -> int:
        return self.dropped + len(self.events)


class RunLog:
    def __init__(self) -> None:
        self._runs: dict[str, _Run] = {}
        self._newest: dict[str, str] = {}  # thread_id -> its newest run started in this process
        self._r = None  # short timeouts: writes and lookups
        self._reader = None  # longer read timeout: blocking reads
        self._url: str | None = None
        self._last_warn = 0.0

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _clients(self):
        """(client, blocking-read client), or (None, None) without REDIS_URL."""
        url = settings.REDIS_URL
        if not url:
            return None, None
        if self._r is None or self._url != url:
            import redis.asyncio as aioredis  # imported here: one replica without Redis does not need the package

            self._r = aioredis.from_url(url, socket_timeout=2, socket_connect_timeout=2, decode_responses=True)
            self._reader = aioredis.from_url(
                url, socket_timeout=_BLOCK_MS / 1000 + 5, socket_connect_timeout=2, decode_responses=True
            )
            self._url = url
        return self._r, self._reader

    def _warn(self, what: str) -> None:
        now = time.monotonic()
        if now - self._last_warn >= _WARN_EVERY_S:
            self._last_warn = now
            logger.warning("Redis unavailable for %s", what, exc_info=True)

    def _ttl_running(self) -> int:
        return ALIVE_TTL_S + settings.RUN_LOG_TTL_SECONDS

    def _forget_old(self) -> None:
        cutoff = time.monotonic() - settings.RUN_LOG_TTL_SECONDS
        for run_id, run in list(self._runs.items()):
            if run.done and run.ended_at < cutoff:
                del self._runs[run_id]
                if self._newest.get(run.thread_id) == run_id:
                    del self._newest[run.thread_id]

    async def close(self) -> None:
        for run in self._runs.values():
            if run.beat is not None:
                run.beat.cancel()
        for client in (self._r, self._reader):
            if client is not None:
                with contextlib.suppress(Exception):
                    await client.aclose()
        self._r = self._reader = None

    # ---- the run's side ----------------------------------------------------------------------------------------------

    async def open(self, thread_id: str, turn: dict | None = None, resume: bool = False) -> tuple[str, int]:
        """A new run of `thread_id` is starting in this process; it becomes the conversation's newest run.

        `turn` is the user message a new turn starts with ({"message_id", "content"}). With `resume`, the run continues
        the turn of the conversation's previous run: it takes that run's turn and starts with its events (see
        `continuation`). Returns (run id, how many events were copied that way)."""
        self._forget_old()
        prefix: list[str] = []
        if resume:
            previous = await self.status(thread_id)
            if previous and not previous["running"]:
                turn = turn or previous.get("turn")
                prefix = continuation(await self._events(previous["run_id"]) or [])
        run = _Run(run_id=uuid.uuid4().hex, thread_id=thread_id, turn=turn)
        self._runs[run.run_id] = run
        self._newest[thread_id] = run.run_id
        r, _ = self._clients()
        if r is not None:
            try:
                ttl = self._ttl_running()
                async with r.pipeline(transaction=False) as p:
                    p.set(alive_key(run.run_id), INSTANCE, ex=ALIVE_TTL_S)
                    if turn:
                        p.set(turn_key(run.run_id), json.dumps(turn), ex=ttl)
                    p.set(thread_key(thread_id), run.run_id, ex=ttl)
                    await p.execute()
                run.mirror = True
                run.beat = asyncio.ensure_future(self._beat(run))
            except Exception:  # noqa: BLE001 — the run is still followed from this process
                self._warn("the run log")
        for payload in prefix:
            await self.append(run.run_id, payload)
        return run.run_id, len(prefix)

    async def _events(self, run_id: str) -> list[str] | None:
        """Every event of a run, from this process or Redis; None when they are not all there any more."""
        local = self._runs.get(run_id)
        if local is not None:
            return list(local.events) if not local.dropped else None
        r, _ = self._clients()
        if r is None:
            return None
        try:
            entries = await r.xrange(events_key(run_id))
        except Exception:  # noqa: BLE001
            self._warn("the run log")
            return None
        if not entries or entries[0][0] != "1-0":  # lapsed, or its oldest events were cut
            return None
        return [fields["d"] for _, fields in entries if "d" in fields]

    async def append(self, run_id: str, payload: str) -> None:
        """Add one event (its JSON) to the run."""
        run = self._runs[run_id]
        run.events.append(payload)
        overflow = len(run.events) - settings.RUN_LOG_MAX_EVENTS
        if overflow > 0:
            del run.events[:overflow]
            run.dropped += overflow
        async with run.changed:
            run.changed.notify_all()
        if run.mirror:
            try:
                await self._r.xadd(
                    events_key(run_id), {"d": payload}, id=f"{run.count}-0",
                    maxlen=settings.RUN_LOG_MAX_EVENTS, approximate=True,
                )
            except Exception:  # noqa: BLE001 — stop copying this run rather than wait on Redis for every event
                run.mirror = False
                self._warn("the run log")

    async def finish(self, run_id: str, last: str | None = None) -> None:
        """The run has ended, with `last` as its final event if given. Its events stay readable for
        RUN_LOG_TTL_SECONDS.

        `last` is added in the same step that marks the run ended, here and in Redis: a reader that has seen it (the
        `done` a client waits for) never finds the run still listed as running, so a page reloaded at that moment does
        not start following a turn that is over."""
        run = self._runs[run_id]
        if last is not None:
            run.events.append(last)
        run.done, run.ended_at = True, time.monotonic()
        async with run.changed:
            run.changed.notify_all()
        if run.beat is not None:
            run.beat.cancel()
        if run.mirror:
            try:
                ttl = settings.RUN_LOG_TTL_SECONDS
                async with self._r.pipeline(transaction=True) as p:
                    if last is not None:
                        p.xadd(events_key(run_id), {"d": last}, id=f"{run.count}-0")
                    p.xadd(events_key(run_id), {"end": "1"}, id=f"{run.count + 1}-0")
                    p.delete(alive_key(run_id))
                    p.expire(events_key(run_id), ttl)
                    p.expire(turn_key(run_id), ttl)
                    p.expire(thread_key(run.thread_id), ttl)
                    await p.execute()
            except Exception:  # noqa: BLE001 — readers elsewhere see the run gone once `alive` lapses
                self._warn("the run log")

    async def _beat(self, run: _Run) -> None:
        while True:
            await asyncio.sleep(BEAT_S)
            if not run.mirror:
                return
            try:
                ttl = self._ttl_running()
                async with self._r.pipeline(transaction=False) as p:
                    p.set(alive_key(run.run_id), INSTANCE, ex=ALIVE_TTL_S)
                    p.expire(events_key(run.run_id), ttl)
                    p.expire(turn_key(run.run_id), ttl)
                    p.expire(thread_key(run.thread_id), ttl)
                    await p.execute()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — retried on the next beat
                self._warn("renewing the run log")

    # ---- the reader's side -------------------------------------------------------------------------------------------

    async def status(self, thread_id: str) -> dict | None:
        """The conversation's newest run, from any process: {"run_id", "running", "turn"}, or None when there is none
        (none ever, or it ended more than RUN_LOG_TTL_SECONDS ago)."""
        self._forget_old()
        r, _ = self._clients()
        if r is not None:
            try:
                run_id = await r.get(thread_key(thread_id))
                if run_id:
                    local = self._runs.get(run_id)
                    if local is not None:
                        return {"run_id": run_id, "running": not local.done, "turn": local.turn}
                    async with r.pipeline(transaction=False) as p:
                        p.exists(alive_key(run_id))
                        p.get(turn_key(run_id))
                        alive, turn = await p.execute()
                    return {"run_id": run_id, "running": bool(alive), "turn": json.loads(turn) if turn else None}
            except Exception:  # noqa: BLE001 — what this process knows is still right for its own runs
                self._warn("the run log")
        run_id = self._newest.get(thread_id)
        if run_id is None:
            return None
        run = self._runs[run_id]
        return {"run_id": run_id, "running": not run.done, "turn": run.turn}

    async def read(self, run_id: str, after: int = 0, with_id: bool = True) -> AsyncIterator[str]:
        """SSE frames of the run's events after the first `after`, then each new one as it comes, until the run ends.
        `with_id=False` leaves the `id:` field out (the endpoints that stream as they always did)."""
        local = self._runs.get(run_id)
        if local is not None:
            async for frame in self._read_local(local, after, with_id):
                yield frame
            return
        async for frame in self._read_redis(run_id, after, with_id):
            yield frame

    async def _read_local(self, run: _Run, after: int, with_id: bool) -> AsyncIterator[str]:
        n = after
        while True:
            async with run.changed:
                await run.changed.wait_for(lambda: n < run.count or run.done)
            while n < run.count:
                # Re-checked on every event: more may have been appended, and the oldest cut, while this one was sent.
                n = max(n, run.dropped) + 1
                yield _frame(run.run_id, n, run.events[n - run.dropped - 1], with_id)
            if run.done and n >= run.count:
                return

    async def _read_redis(self, run_id: str, after: int, with_id: bool) -> AsyncIterator[str]:
        r, reader = self._clients()
        if reader is None:  # not in this process, and no Redis to find it in
            for frame in _lost(run_id, with_id, UNREACHABLE):
                yield frame
            return
        last = f"{after}-0"
        key = events_key(run_id)
        try:
            while True:
                batch = await reader.xread({key: last}, count=500, block=_BLOCK_MS)
                if not batch:
                    if await r.exists(alive_key(run_id)):
                        continue
                    # The owner stopped renewing: it ended (its last entries may have landed since) or it died.
                    batch = await reader.xread({key: last}, count=500)
                    if not batch:
                        for frame in _lost(run_id, with_id):
                            yield frame
                        return
                for entry_id, fields in batch[0][1]:
                    if "end" in fields:
                        return
                    last = entry_id
                    yield _frame(run_id, int(entry_id.split("-", 1)[0]), fields.get("d", "{}"), with_id)
        except Exception:  # noqa: BLE001
            self._warn("reading the run log")
            for frame in _lost(run_id, with_id, UNREACHABLE):
                yield frame


run_log = RunLog()
