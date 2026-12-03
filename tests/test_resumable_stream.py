"""A turn goes on, and can be watched again, after the browser that started it goes away (F5, a closed tab, a dropped
connection).

The cross-replica tests need a real Redis and run when REDIS_TEST_URL is set (`docker run --rm -d -p 6390:6379
redis:7-alpine`, REDIS_TEST_URL=redis://localhost:6390/0); the rest run without."""

import asyncio
import json
import os
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from app.api.deps import get_current_user
from app.core import run_events
from app.core.config import settings
from app.core.conversation_lock import ConversationLocks, MemoryBackend
from app.core.load_shed import backend_classifier
from app.core.run_events import RunLog, position
from app.services import chat_service as cs

REDIS_URL = os.environ.get("REDIS_TEST_URL", "")
needs_redis = pytest.mark.skipif(not REDIS_URL, reason="REDIS_TEST_URL not set")


def data(frame: str) -> dict:
    return json.loads(frame.split("data: ", 1)[1])


def ids(frames: list[str]) -> list[str]:
    return [f.split("\n", 1)[0].removeprefix("id: ") for f in frames if f.startswith("id: ")]


async def take(gen, n: int) -> list[str]:
    out = []
    async for frame in gen:
        out.append(frame)
        if len(out) == n:
            break
    return out


@pytest.fixture(autouse=True)
def no_redis(monkeypatch):
    monkeypatch.setattr(settings, "REDIS_URL", "")


@pytest.fixture
def log(monkeypatch):
    fresh = RunLog()
    monkeypatch.setattr(cs, "run_log", fresh)
    return fresh


# ---- the log --------------------------------------------------------------------------------------------------------


async def test_a_reader_gets_what_was_written_then_what_comes_next(log):
    run_id, _ = await log.open("t1")
    await log.append(run_id, '{"type": "token", "content": "Hel"}')
    reader = log.read(run_id)
    first = await take(reader, 1)
    assert data(first[0]) == {"type": "token", "content": "Hel"} and ids(first) == [f"{run_id}:1"]

    async def rest():
        return [f async for f in reader]

    pending = asyncio.create_task(rest())
    await log.append(run_id, '{"type": "token", "content": "lo"}')
    await log.append(run_id, run_events.DONE)
    await log.finish(run_id)
    frames = await asyncio.wait_for(pending, 2)
    assert [data(f) for f in frames] == [{"type": "token", "content": "lo"}, {"type": "done"}]
    assert ids(frames) == [f"{run_id}:2", f"{run_id}:3"]


async def test_a_reader_picks_up_after_the_last_id_it_saw(log):
    run_id, _ = await log.open("t1")
    for word in ("a", "b", "c"):
        await log.append(run_id, json.dumps({"type": "token", "content": word}))
    await log.finish(run_id)
    frames = [f async for f in log.read(run_id, position(f"{run_id}:2", run_id))]
    assert [data(f)["content"] for f in frames] == ["c"]


def test_an_id_of_another_run_or_none_means_from_the_start():
    assert position(None, "r2") == 0
    assert position("r1:5", "r2") == 0
    assert position("r2:5", "r2") == 5
    assert position("r2:x", "r2") == 0


async def test_the_streaming_endpoints_keep_their_old_frames(log):
    run_id, _ = await log.open("t1")
    await log.append(run_id, run_events.DONE)
    await log.finish(run_id)
    frames = [f async for f in log.read(run_id, with_id=False)]
    assert frames == ['data: {"type": "done"}\n\n']   # what the current frontend and jarvis-eval parse


async def test_status_says_whether_the_newest_run_still_goes(log):
    assert await log.status("t1") is None
    turn = {"message_id": "turn-1", "content": "hi"}
    run_id, _ = await log.open("t1", turn=turn)
    assert await log.status("t1") == {"run_id": run_id, "running": True, "turn": turn}
    await log.finish(run_id)
    assert await log.status("t1") == {"run_id": run_id, "running": False, "turn": turn}


# ---- a turn over several runs (bash approval, clarifying question) -------------------------------------------------


def test_a_resumed_run_starts_with_the_turn_so_far():
    events = ['{"type": "token", "content": "Let me check"}', '{"type": "tool_start", "name": "bash"}',
              '{"type": "hitl_request", "actions": []}', run_events.DONE]
    assert run_events.continuation(events) == [*events[:2], run_events.RESUMED]
    assert run_events.continuation([]) == []


async def test_resuming_copies_the_paused_run_and_says_where_the_new_one_takes_over(log):
    turn = {"message_id": "turn-1", "content": "list my files"}
    first, _ = await log.open("t1", turn=turn)
    for payload in ('{"type": "token", "content": "Let me check"}', '{"type": "hitl_request", "actions": []}',
                    run_events.DONE):
        await log.append(first, payload)
    await log.finish(first)

    second, copied = await log.open("t1", resume=True)
    assert copied == 2                                   # the words before the pause, and `resumed`
    assert (await log.status("t1"))["turn"] == turn      # still the same turn
    await log.append(second, '{"type": "token", "content": "Done."}')
    await log.append(second, run_events.DONE)
    await log.finish(second)
    replay = [data(f) async for f in log.read(second)]
    assert [e.get("content", e["type"]) for e in replay] == ["Let me check", "resumed", "Done.", "done"]
    live = [data(f) async for f in log.read(second, copied)]   # the tab that approved already shows the first part
    assert [e.get("content", e["type"]) for e in live] == ["Done.", "done"]


async def test_a_long_run_keeps_its_newest_events(log, monkeypatch):
    monkeypatch.setattr(settings, "RUN_LOG_MAX_EVENTS", 3)
    run_id, _ = await log.open("t1")
    for i in range(5):
        await log.append(run_id, json.dumps({"type": "token", "content": str(i)}))
    await log.finish(run_id)
    frames = [f async for f in log.read(run_id)]
    assert [data(f)["content"] for f in frames] == ["2", "3", "4"] and ids(frames)[0] == f"{run_id}:3"


# ---- the run outlives the browser -------------------------------------------------------------------------------------


class Lease:
    def __init__(self):
        self.released = asyncio.Event()

    def start_heartbeat(self):
        pass

    def release(self):
        self.released.set()

    async def wait_released(self):
        await self.released.wait()


async def test_a_run_goes_to_its_end_after_its_reader_leaves(log):
    went_on = asyncio.Event()
    ended = asyncio.Event()

    async def turn():
        yield 'data: {"type": "token", "content": "one"}\n\n'
        await went_on.wait()
        yield 'data: {"type": "token", "content": "two"}\n\n'
        ended.set()  # the end of a turn: trace, context size, pruning in the real one
        yield 'data: {"type": "done"}\n\n'

    service = cs.ChatService()
    run_id, _ = await service.start(Lease(), "t1", turn())
    browser = log.read(run_id)
    assert data((await take(browser, 1))[0])["content"] == "one"
    await browser.aclose()  # F5

    went_on.set()
    await asyncio.wait_for(ended.wait(), 2)
    frames = [f async for f in log.read(run_id)]  # the reloaded page
    assert [data(f).get("content") for f in frames] == ["one", "two", None]
    assert data(frames[-1]) == {"type": "done"}


class SlowRelease(MemoryBackend):
    """Giving the lock back takes a round trip, as it does in Redis."""

    async def release(self, key, token):
        await asyncio.sleep(0.05)
        await super().release(key, token)


async def test_done_comes_once_the_conversation_is_free_again(log, monkeypatch):
    locks = ConversationLocks()
    locks._memory = SlowRelease()
    lease = await locks.acquire("t1")

    async def turn():
        yield 'data: {"type": "done"}\n\n'

    run_id, _ = await cs.ChatService().start(lease, "t1", turn())
    frames = [f async for f in log.read(run_id)]
    assert data(frames[-1]) == {"type": "done"}
    assert await locks.acquire("t1") is not None      # the next message is not refused with 409


async def test_a_reader_that_saw_done_never_finds_the_run_still_running(log):
    async def turn():
        yield 'data: {"type": "done"}\n\n'

    run_id, _ = await cs.ChatService().start(Lease(), "t1", turn())
    async for frame in log.read(run_id):
        if data(frame)["type"] == "done":
            assert (await log.status("t1"))["running"] is False   # a reload at this moment does not follow it again


async def test_a_run_that_fails_still_ends_with_done(log):
    async def turn():
        yield 'data: {"type": "token", "content": "x"}\n\n'
        raise RuntimeError("boom")

    run_id, _ = await cs.ChatService().start(Lease(), "t1", turn())
    frames = [f async for f in log.read(run_id)]
    assert [data(f)["type"] for f in frames] == ["token", "error", "done"]


class FakeGraph:
    """A model that writes a word, then keeps writing (never finishes by itself)."""

    def __init__(self):
        self.streamed = asyncio.Event()
        self.updates = []

    async def astream_events(self, graph_input, config=None, version="v2", **kw):
        yield {"event": "on_chat_model_stream", "run_id": "r1", "parent_ids": [], "name": "model",
               "data": {"chunk": AIMessageChunk(content="Xin chào")}}
        self.streamed.set()
        await asyncio.sleep(60)

    async def aget_state(self, config):
        return SimpleNamespace(values={"messages": [HumanMessage(content="hi")]}, interrupts=(), next=("model",))

    async def aupdate_state(self, config, values, **kw):
        self.updates.append(values)


async def test_stop_still_reaches_a_run_after_a_reload(log, monkeypatch):
    async def no_reset(thread_id):
        pass

    monkeypatch.setattr(cs, "reset_sandbox", no_reset)
    service, graph = cs.ChatService(), FakeGraph()
    run_id, _ = await service.start(Lease(), "t1", service._run_graph({"messages": []}, {"configurable": {"thread_id": "t1"}}, graph))
    browser = log.read(run_id)
    await asyncio.wait_for(graph.streamed.wait(), 2)
    await take(browser, 2)          # trace_id, the first words
    await browser.aclose()          # F5

    assert "t1" in service.active_runs()
    assert await service.stop("t1") is True
    frames = [f async for f in log.read(run_id)]
    assert [data(f)["type"] for f in frames][-2:] == ["stopped", "done"]
    assert graph.updates      # the words already written were kept (save_interrupted)


async def test_shutdown_waits_for_a_run_nobody_watches(log):
    gate = asyncio.Event()

    async def turn():
        await gate.wait()
        yield 'data: {"type": "done"}\n\n'

    service = cs.ChatService()
    await service.start(Lease(), "t1", turn())
    asyncio.get_running_loop().call_later(0.05, gate.set)
    assert await service.drain(2) == 0


# ---- the endpoints --------------------------------------------------------------------------------------------------


@pytest.fixture
def api(monkeypatch, log):
    from app.api.v1.endpoints import chat as chat_endpoint

    async def owns(thread_id, user):
        return SimpleNamespace(user_id=user.sub, last_model=None, last_subagent_model=None)

    async def lock(thread_id):
        return Lease()

    async def touch(*a, **k):
        pass

    gate = asyncio.Event()

    seen = {}

    async def stream(thread_id, content, *args, **kw):
        seen["message_id"] = kw.get("message_id")
        yield f'data: {json.dumps({"type": "token", "content": content})}\n\n'
        await gate.wait()
        yield 'data: {"type": "token", "content": "!"}\n\n'
        yield 'data: {"type": "hitl_request", "actions": []}\n\n'
        yield 'data: {"type": "done"}\n\n'

    async def resume(thread_id, decision, *args, **kw):
        yield 'data: {"type": "token", "content": "ok"}\n\n'
        yield 'data: {"type": "done"}\n\n'

    monkeypatch.setattr(chat_endpoint, "_check_owns_thread", owns)
    monkeypatch.setattr(chat_endpoint, "_lock_conversation", lock)
    monkeypatch.setattr(chat_endpoint.conversation_client, "touch_conversation", touch)
    monkeypatch.setattr(chat_endpoint.chat_service, "stream", stream)
    monkeypatch.setattr(chat_endpoint.chat_service, "resume", resume)
    monkeypatch.setattr(chat_endpoint, "run_log", log)
    app = FastAPI()
    app.state.graph = object()
    app.include_router(chat_endpoint.router, prefix="/chat")
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(sub="u1", groups=(), roles=("jarvis-user",))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
    client.gate, client.seen = gate, seen
    return client


async def test_start_then_watch(api):
    assert (await api.get("/chat/stream/t1")).status_code == 204          # nothing ran yet
    r = await api.post("/chat/runs", json={"thread_id": "t1", "content": "hi"})
    assert r.status_code == 202 and r.json()["thread_id"] == "t1"
    run_id = r.json()["run_id"]
    assert r.json()["after"] == f"{run_id}:0"
    api.gate.set()
    r = await api.get("/chat/stream/t1")
    assert api.seen["message_id"].startswith("turn-")    # the user's message gets the turn's id
    frames = [f + "\n\n" for f in r.text.split("\n\n") if f]
    assert [data(f)["type"] for f in frames] == ["token", "token", "hitl_request", "done"]
    assert ids(frames) == [f"{run_id}:{n}" for n in (1, 2, 3, 4)]

    r = await api.get("/chat/stream/t1", params={"after": f"{run_id}:3"})
    assert [data(f + "\n\n") for f in r.text.split("\n\n") if f] == [{"type": "done"}]
    r = await api.get("/chat/stream/t1", headers={"Last-Event-ID": f"{run_id}:2"})
    assert len([f for f in r.text.split("\n\n") if f]) == 2


async def test_a_resume_is_read_from_where_the_tab_that_sent_it_is(api):
    api.gate.set()
    await api.post("/chat/stream", json={"thread_id": "t1", "content": "hi"})
    r = await api.post("/chat/runs/resume", json={"thread_id": "t1", "decision": "approve"})
    assert r.status_code == 202
    run_id, after = r.json()["run_id"], r.json()["after"]
    assert after == f"{run_id}:3"                                     # "hi", "!", resumed
    live = (await api.get("/chat/stream/t1", params={"after": after})).text
    assert [data(f + "\n\n").get("content") for f in live.split("\n\n") if f] == ["ok", None]
    reload = (await api.get("/chat/stream/t1")).text                  # a reload replays the whole turn
    assert [data(f + "\n\n")["type"] for f in reload.split("\n\n") if f] == ["token", "token", "resumed", "token", "done"]


async def test_a_resume_after_the_log_lapsed_still_knows_its_turn(api, log):
    paused = [HumanMessage(content="run ls", id="turn-9"), AIMessage(content="", id="m2")]

    async def aget_state(config):
        return SimpleNamespace(values={"messages": paused})

    api._transport.app.state.graph = SimpleNamespace(aget_state=aget_state)
    r = await api.post("/chat/runs/resume", json={"thread_id": "t1", "decision": "approve"})
    assert r.json()["after"].endswith(":0")                                  # nothing logged to copy
    assert (await log.status("t1"))["turn"] == {"message_id": "turn-9", "content": "run ls"}


async def test_the_old_resume_endpoint_streams_only_the_new_part(api):
    api.gate.set()
    await api.post("/chat/stream", json={"thread_id": "t1", "content": "hi"})
    r = await api.post("/chat/resume", json={"thread_id": "t1", "decision": "approve"})
    assert r.text == 'data: {"type": "token", "content": "ok"}\n\ndata: {"type": "done"}\n\n'


async def test_the_old_endpoint_still_streams_the_turn(api):
    api.gate.set()
    r = await api.post("/chat/stream", json={"thread_id": "t1", "content": "hi"})
    assert r.status_code == 200
    assert r.text == ('data: {"type": "token", "content": "hi"}\n\n'
                      'data: {"type": "token", "content": "!"}\n\n'
                      'data: {"type": "hitl_request", "actions": []}\n\n'
                      'data: {"type": "done"}\n\n')


async def test_the_page_after_a_reload_knows_the_turn_is_running(monkeypatch, log):
    from app.services import conversation_service

    async def owned(conversation_id, user_id):
        return SimpleNamespace(user_id=user_id)

    async def empty(*a, **k):
        return {}

    history = [HumanMessage(content="first", id="m1"), AIMessage(content="answer", id="m2"),
               HumanMessage(content="second", id="turn-2"), AIMessage(content="half of it", id="m4")]
    graph = SimpleNamespace(
        aget_state=lambda config: asyncio.sleep(0, SimpleNamespace(values={"messages": history}, next=("model",))))
    monkeypatch.setattr(conversation_service, "_get_owned_conversation", owned)
    monkeypatch.setattr(conversation_service.conversation_client, "get_subagent_traces", empty)
    monkeypatch.setattr(conversation_service.conversation_client, "get_message_traces", empty)
    monkeypatch.setattr(conversation_service.feedback_repository, "get_feedback_bulk", empty)
    monkeypatch.setattr(conversation_service, "run_log", log)

    out = await conversation_service.get_messages(graph, "t1", "u1")
    assert out["running"] is False and out["run_id"] is None and out["turn"] is None
    assert len(out["messages"]) == 4

    run_id, _ = await log.open("t1", turn={"message_id": "turn-2", "content": "second"})
    out = await conversation_service.get_messages(graph, "t1", "u1")
    assert out["running"] is True and out["run_id"] == run_id and out["is_pending"] is True
    # the history stops before the running turn, whose answer the page replays from the run's events
    assert [m["parts"][0]["content"] for m in out["messages"]] == ["first", "answer"]
    assert out["turn"] == {"role": "user", "parts": [{"type": "text", "content": "second"}]}


def test_watching_counts_with_the_chat_streams():
    cls = backend_classifier("/api/v1")
    scope = lambda method, path: {"method": method, "path": path}  # noqa: E731
    assert cls(scope("GET", "/api/v1/chat/stream/t1")) == "chat"
    assert cls(scope("POST", "/api/v1/chat/runs")) == "chat"
    assert cls(scope("POST", "/api/v1/chat/runs/resume")) == "chat"
    assert cls(scope("GET", "/api/v1/chat/models")) == "default"


# ---- across replicas (Redis) ----------------------------------------------------------------------------------------


@pytest.fixture
async def redis_logs(monkeypatch):
    monkeypatch.setattr(settings, "REDIS_URL", REDIS_URL)
    monkeypatch.setattr(run_events, "_BLOCK_MS", 200)
    a, b = RunLog(), RunLog()   # two replicas
    yield a, b
    await a.close()
    await b.close()


@needs_redis
async def test_another_replica_follows_the_run(redis_logs):
    a, b = redis_logs
    run_id, _ = await a.open("t-x")
    await a.append(run_id, '{"type": "token", "content": "one"}')
    assert await b.status("t-x") == {"run_id": run_id, "running": True, "turn": None}

    reader = b.read(run_id)
    first = await take(reader, 1)
    assert data(first[0])["content"] == "one" and ids(first) == [f"{run_id}:1"]

    async def rest():
        return [f async for f in reader]

    pending = asyncio.create_task(rest())
    await a.append(run_id, '{"type": "token", "content": "two"}')
    await a.append(run_id, run_events.DONE)
    await a.finish(run_id)
    frames = await asyncio.wait_for(pending, 3)
    assert [data(f).get("content") for f in frames] == ["two", None]
    assert await b.status("t-x") == {"run_id": run_id, "running": False, "turn": None}

    again = [f async for f in b.read(run_id, 1)]   # reconnect after the first event
    assert ids(again) == [f"{run_id}:2", f"{run_id}:3"]


@needs_redis
async def test_a_resume_on_another_replica_continues_the_turn(redis_logs):
    a, b = redis_logs
    turn = {"message_id": "turn-r", "content": "run ls"}
    first, _ = await a.open("t-resume", turn=turn)
    for payload in ('{"type": "token", "content": "Running"}', '{"type": "hitl_request", "actions": []}',
                    run_events.DONE):
        await a.append(first, payload)
    await a.finish(first)

    second, copied = await b.open("t-resume", resume=True)      # the approval lands on the other replica
    assert copied == 2 and (await a.status("t-resume"))["turn"] == turn
    await b.append(second, run_events.DONE)
    await b.finish(second)
    replay = [data(f) async for f in a.read(second)]
    assert [e.get("content", e["type"]) for e in replay] == ["Running", "resumed", "done"]


@needs_redis
async def test_a_reader_is_told_when_the_replica_running_the_turn_dies(redis_logs):
    a, b = redis_logs
    run_id, _ = await a.open("t-dead")
    await a.append(run_id, '{"type": "token", "content": "one"}')
    a._runs[run_id].beat.cancel()                       # the pod is gone: nobody renews, nobody ends the run
    await a._r.delete(run_events.alive_key(run_id))     # what ALIVE_TTL_S does after it
    frames = await asyncio.wait_for(asyncio.ensure_future(_all(b.read(run_id))), 3)
    assert [data(f)["type"] for f in frames] == ["token", "error", "done"]
    assert await b.status("t-dead") == {"run_id": run_id, "running": False, "turn": None}


async def _all(gen):
    return [f async for f in gen]
