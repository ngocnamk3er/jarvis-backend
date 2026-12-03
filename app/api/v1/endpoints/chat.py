import logging
import shlex
import uuid
from pathlib import PurePosixPath

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from k8s_agent_sandbox.exceptions import SandboxRequestError
from langchain_core.messages import HumanMessage

from app.agents.tools import sandbox_manager
from app.agents.tools.files import sandbox_name
from app.agents import user_models
from app.api.deps import CurrentUser, get_current_user, require
from app.clients import conversation_client
from app.core import observability, rbac, run_events, spaces
from app.core.config import settings
from app.core.conversation_lock import Lease, conversation_locks
from app.core.run_events import run_log
from app.core.sse import with_heartbeat
from app.db import attachment_repository, feedback_repository
from app.schemas.chat import (
    DEFAULT_MODEL,
    AVAILABLE_MODELS,
    ChatRequest,
    ClarifyResumeRequest,
    FeedbackOut,
    FeedbackRequest,
    ResumeRequest,
    StopRequest,
)
from app.services import sandbox_files
from app.services.chat_service import chat_service
from app.services.conversation_service import SUMMARY_PREFIX

logger = logging.getLogger(__name__)
router = APIRouter()


async def _check_owns_thread(thread_id: str, user: CurrentUser):
    """The conversation, if it exists and belongs to `user`; 404 otherwise."""
    conv = await conversation_client.get_conversation(thread_id)
    if conv is None or conv.user_id != user.sub:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


async def _lock_conversation(thread_id: str) -> Lease:
    """The conversation's run lock, or 409 if another request is running on it. Without this two runs on one thread
    each write their own checkpoint and one turn is lost (see app/core/conversation_lock.py)."""
    lease = await conversation_locks.acquire(thread_id)
    if lease is None:
        raise HTTPException(status_code=409, detail="This conversation is already running. Wait for it to finish.")
    return lease


def _check_models_allowed(user: CurrentUser, *models: str | None) -> None:
    """A model the user added themselves is a builder's (models.manage): without that, a run on one is refused."""
    if any(user_models.is_user_model(m) for m in models) and not rbac.can(user, rbac.Perm.MODELS):
        raise HTTPException(status_code=403, detail=f"Your role does not allow your own models ({rbac.Perm.MODELS}).")


async def _run_access(user: CurrentUser) -> dict:
    """What the run may reach, from the user's token: the departments' documents and the permissions."""
    return {"file_spaces": await spaces.agent_spaces(user), "permissions": rbac.permissions_of(user)}


def _resume_models(request, conv) -> tuple[str, str | None]:
    """(model, subagent model) a resume should run with.

    A resume that names no model carries on with the one the conversation was
    already using. It used to fall back to the default model, so a conversation
    started on a vision model carried on, after a bash approval, on DeepSeek Flash,
    which cannot see images. A model the request does name is always honoured."""
    model = request.model
    if not model:
        model = conv.last_model or DEFAULT_MODEL
        logger.warning("resume of %s named no model; continuing with %s", request.thread_id, model)
    subagent = request.subagent_model if request.subagent_model is not None else conv.last_subagent_model
    return model, subagent


@router.get("/models")
async def list_models():
    return AVAILABLE_MODELS


# ---- runs ------------------------------------------------------------------------------------------------------------
#
# A turn runs in the background (ChatService.start) and writes its events to the run log (app/core/run_events.py); a
# response only reads that log. So there are two ways to start a turn, which differ only in what they answer:
#
#   POST /stream, /resume, /resume_clarify            start it, and stream it in the same response (as they always did)
#   POST /runs, /runs/resume, /runs/resume_clarify    start it, and answer 202 {thread_id, run_id} at once
#
# and one way to watch a turn, whoever started it and however often: GET /stream/{thread_id}. A frontend that uses the
# second family reads every turn the same way: after sending, after a reload (F5) and after a dropped connection.


def _watch(run_id: str, after: int = 0, with_id: bool = True) -> StreamingResponse:
    """An SSE response that follows a run in the run log, from after its first `after` events to its end."""
    return StreamingResponse(
        with_heartbeat(run_log.read(run_id, after, with_id=with_id), settings.SSE_HEARTBEAT_SECONDS),
        media_type="text/event-stream",
    )


async def _locked(thread_id: str, model: str | None, subagent_model: str | None) -> Lease:
    """The conversation's lock, once the conversation is marked as used with these models."""
    lease = await _lock_conversation(thread_id)
    try:
        await conversation_client.touch_conversation(thread_id, model, subagent_model)
    except BaseException:
        lease.release()
        raise
    return lease


async def _start_message(request: ChatRequest, req: Request, user: CurrentUser) -> tuple[str, int]:
    await _check_owns_thread(request.thread_id, user)
    _check_models_allowed(user, request.model, request.subagent_model)
    access = await _run_access(user)
    graph = req.app.state.graph
    lease = await _locked(request.thread_id, request.model, request.subagent_model)
    message_id = f"turn-{uuid.uuid4().hex}"
    turn = {"message_id": message_id, "content": request.content}
    return await chat_service.start(lease, request.thread_id, chat_service.stream(
        request.thread_id,
        request.content,
        graph,
        user.sub,
        request.thinking_effort,
        request.model,
        request.subagent_model,
        request.web_search,
        request.unattended,
        **access,
        message_id=message_id,
    ), turn=turn)


async def _paused_turn(graph, thread_id: str) -> dict | None:
    """The user message the paused turn started with: the last one in the thread (a resume continues that turn). Read
    from the checkpoint rather than the previous run, whose log may have lapsed during a long pause."""
    try:
        state = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    except Exception:  # noqa: BLE001 — without it, the turn is taken from the previous run when it is still logged
        return None
    for message in reversed((state.values or {}).get("messages", [])):
        if isinstance(message, HumanMessage) and not str(message.content).startswith(SUMMARY_PREFIX):
            return {"message_id": message.id, "content": str(message.content)} if message.id else None
    return None


async def _start_resume(request: ResumeRequest, req: Request, user: CurrentUser) -> tuple[str, int]:
    conv = await _check_owns_thread(request.thread_id, user)
    model, subagent_model = _resume_models(request, conv)
    _check_models_allowed(user, model, subagent_model)
    access = await _run_access(user)
    graph = req.app.state.graph
    lease = await _locked(request.thread_id, model, subagent_model)
    turn = await _paused_turn(graph, request.thread_id)
    return await chat_service.start(lease, request.thread_id, chat_service.resume(
        request.thread_id,
        request.decision,
        graph,
        user.sub,
        model,
        subagent_model,
        request.web_search,
        **access,
    ), turn=turn, resume=True)


async def _start_resume_clarify(request: ClarifyResumeRequest, req: Request, user: CurrentUser) -> tuple[str, int]:
    conv = await _check_owns_thread(request.thread_id, user)
    model, subagent_model = _resume_models(request, conv)
    _check_models_allowed(user, model, subagent_model)
    access = await _run_access(user)
    graph = req.app.state.graph
    lease = await _locked(request.thread_id, model, subagent_model)
    turn = await _paused_turn(graph, request.thread_id)
    return await chat_service.start(lease, request.thread_id, chat_service.resume_clarify(
        request.thread_id,
        request.answer,
        graph,
        user.sub,
        model,
        subagent_model,
        request.web_search,
        **access,
    ), turn=turn, resume=True)


def _started(thread_id: str, run_id: str, copied: int) -> dict:
    """The answer of the POST /runs endpoints. `after` is what to pass to GET /stream/{thread_id}: a resumed run starts
    with the earlier part of its turn (run_events.continuation), which the client that resumed it already shows."""
    return {"thread_id": thread_id, "run_id": run_id, "after": run_events.event_id(run_id, copied)}


@router.post("/stream")
async def chat_stream(
    request: ChatRequest, req: Request, user: CurrentUser = Depends(require(rbac.Perm.CHAT))
):
    """Send a message and stream the turn in this response. The turn goes on if this response is cut; GET
    /stream/{thread_id} follows it again."""
    return _watch(*await _start_message(request, req, user), with_id=False)


@router.post("/resume")
async def chat_resume(
    request: ResumeRequest, req: Request, user: CurrentUser = Depends(require(rbac.Perm.CHAT))
):
    """Approve or reject the pending bash call(s) and stream the rest of the turn in this response."""
    return _watch(*await _start_resume(request, req, user), with_id=False)


@router.post("/runs", status_code=202)
async def chat_run(
    request: ChatRequest, req: Request, user: CurrentUser = Depends(require(rbac.Perm.CHAT))
):
    """Send a message. The turn runs in the background; follow it with GET /stream/{thread_id}."""
    return _started(request.thread_id, *await _start_message(request, req, user))


@router.post("/runs/resume", status_code=202)
async def chat_run_resume(
    request: ResumeRequest, req: Request, user: CurrentUser = Depends(require(rbac.Perm.CHAT))
):
    """Approve or reject the pending bash call(s); follow the rest of the turn with GET /stream/{thread_id}."""
    return _started(request.thread_id, *await _start_resume(request, req, user))


@router.post("/runs/resume_clarify", status_code=202)
async def chat_run_resume_clarify(
    request: ClarifyResumeRequest, req: Request, user: CurrentUser = Depends(require(rbac.Perm.CHAT))
):
    """Answer the agent's clarifying question; follow the rest of the turn with GET /stream/{thread_id}."""
    return _started(request.thread_id, *await _start_resume_clarify(request, req, user))


@router.get("/stream/{thread_id}")
async def chat_watch(
    thread_id: str,
    after: str | None = None,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    user: CurrentUser = Depends(require(rbac.Perm.CHAT)),
):
    """Follow the conversation's current (or last) turn: the events it already produced after `after`, then each new
    one as it comes, until the turn ends with `done`.

    `after` (or the Last-Event-ID header) is the `id:` of the last event the client has; leave it out to get the turn
    from its start (after a reload). An id from an earlier turn also means "from the start". 204 when the conversation
    has no turn in the log: none ran here, or the last one ended more than RUN_LOG_TTL_SECONDS ago (its result is in
    the messages by then). Works on any replica, with REDIS_URL set."""
    await _check_owns_thread(thread_id, user)
    run = await run_log.status(thread_id)
    if run is None:
        return Response(status_code=204)
    return _watch(run["run_id"], run_events.position(after or last_event_id, run["run_id"]))


@router.get("/attachments/{attachment_id}")
async def chat_attachment(attachment_id: str, user: CurrentUser = Depends(get_current_user)):
    """An image the agent looked at with `view_image`, for the chat to show under
    that step. Only its owner can fetch it; unlike /sandbox-file it does not
    depend on the sandbox still existing."""
    found = await attachment_repository.get(attachment_id, user.sub)
    if found is None:
        raise HTTPException(status_code=404, detail="Attachment not found")
    data, mime = found
    return Response(content=data, media_type=mime, headers={"Cache-Control": "private, max-age=3600"})


# What one chat attachment may weigh: the same cap fetch_file puts on a file it
# copies into the sandbox, so anything attached can also be opened there.
MAX_ATTACHMENT_BYTES = 50 << 20


async def _free_name(thread_id: str, name: str, folder: str = "") -> str:
    """`name`, or `name (2).ext`, `name (3).ext`... so an attachment never
    overwrites a file already in the sandbox (in `folder`, the working
    directory by default)."""
    listing = await sandbox_manager.exec_bash(thread_id, "ls -1A -- " + shlex.quote(folder) if folder else "ls -1A")
    taken = set((listing.get("stdout") or "").splitlines())
    if name not in taken:
        return name
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    n = 2
    while True:
        candidate = f"{stem} ({n}){'.' + ext if ext else ''}"
        if candidate not in taken:
            return candidate
        n += 1


@router.post("/sandbox-upload")
async def chat_sandbox_upload(
    thread_id: str = Form(...),
    file: UploadFile = File(...),
    folder: str = Form(""),
    user: CurrentUser = Depends(get_current_user),
):
    """A file attached to a chat message. It goes into this conversation's
    sandbox working directory and nowhere else — not the file workspace — so the
    agent can open it with its sandbox tools and it disappears with the
    conversation. Returns the name it was saved under."""
    await _check_owns_thread(thread_id, user)
    try:
        folder = sandbox_files.clean(folder, allow_root=True)    # the Sandbox panel uploads into the folder it shows
    except sandbox_files.SandboxPathError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    chunks, size = [], 0
    while chunk := await file.read(1 << 20):
        size += len(chunk)
        if size > MAX_ATTACHMENT_BYTES:
            raise HTTPException(status_code=413, detail=f"File is over the {MAX_ATTACHMENT_BYTES >> 20} MB limit")
        chunks.append(chunk)
    content = b"".join(chunks)
    try:
        name = await _free_name(thread_id, sandbox_name(file.filename or "file"), folder)
        if folder:
            name = f"{folder}/{name}"
        await sandbox_manager.write_file(thread_id, name, content)
    except SandboxRequestError as e:
        raise HTTPException(status_code=503, detail="Sandbox unavailable") from e
    import mimetypes

    mime = file.content_type if file.content_type not in (None, "", "application/octet-stream") \
        else (mimetypes.guess_type(name)[0] or "application/octet-stream")
    return {"name": name, "size": size, "mime": mime}


@router.get("/sandbox-file")
async def chat_sandbox_file(
    thread_id: str, name: str, user: CurrentUser = Depends(get_current_user)
):
    """Download a file the agent surfaced with `present_file` — proxied from
    the sandbox. Chat-scoped: it lives in the sandbox's ephemeral workspace,
    so a link stops working once that pod restarts."""
    await _check_owns_thread(thread_id, user)
    name = sandbox_manager.normalize_workspace_path(name)
    if name.startswith("/") or ".." in PurePosixPath(name).parts:
        raise HTTPException(status_code=400, detail="Invalid file name")
    try:
        content, mime, filename = await sandbox_manager.read_file(thread_id, name)
    except SandboxRequestError as e:
        if e.status_code is not None:
            raise HTTPException(status_code=e.status_code, detail="File no longer available") from e
        raise HTTPException(status_code=503, detail="Sandbox unavailable") from e
    return Response(
        content=content,
        media_type=mime,
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@router.post("/stop")
async def chat_stop(
    request: StopRequest, req: Request, user: CurrentUser = Depends(get_current_user)
):
    await _check_owns_thread(request.thread_id, user)
    stopped = await chat_service.stop(request.thread_id)
    return {"stopped": stopped}


@router.post("/resume_clarify")
async def chat_resume_clarify(
    request: ClarifyResumeRequest, req: Request, user: CurrentUser = Depends(require(rbac.Perm.CHAT))
):
    """Answer the agent's clarifying question and stream the rest of the turn in this response."""
    return _watch(*await _start_resume_clarify(request, req, user), with_id=False)


@router.post("/feedback")
async def submit_feedback(
    request: FeedbackRequest, user: CurrentUser = Depends(get_current_user)
):
    """Thumbs up/down (plus an optional comment) on one assistant message,
    identified by the trace recorded while generating it. thread_id is only
    here to check ownership, the same way every other endpoint on this
    router scopes a request to a conversation the caller actually owns.

    Postgres (feedback_repository) is the source of truth — read-your-own-
    write, no lag. The Langfuse mirror (observability.create_score) is
    best-effort and never raises; see its docstring for why."""
    await _check_owns_thread(request.thread_id, user)
    await feedback_repository.save_feedback(request.trace_id, request.rating, request.comment)
    observability.create_score(request.trace_id, request.rating, request.comment)
    return {"ok": True}


@router.get("/feedback", response_model=FeedbackOut)
async def get_feedback(thread_id: str, trace_id: str, user: CurrentUser = Depends(get_current_user)):
    await _check_owns_thread(thread_id, user)
    feedback = await feedback_repository.get_feedback(trace_id)
    return {"rating": feedback["rating"] if feedback else None, "comment": feedback["comment"] if feedback else None}
