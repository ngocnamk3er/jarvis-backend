"""Roles and permissions (app/core/rbac.py), where they are enforced, and the admin page's API.

Users hold roles, roles grant permissions, the code checks permissions. jarvis-user < jarvis-builder < jarvis-admin,
each with everything below it; a department's member < editor < manager come from groups."""

import re
import uuid
from types import SimpleNamespace

import httpx
import pytest
from app.api import deps
from app.api.deps import get_current_user
from app.api.v1.endpoints import admin as admin_endpoint
from app.api.v1.endpoints import files as files_endpoint
from app.api.v1.endpoints import flows as flows_endpoint
from app.api.v1.endpoints import mcp as mcp_endpoint
from app.api.v1.endpoints import me as me_endpoint
from app.api.v1.endpoints import user_models as user_models_endpoint
from app.clients import keycloak_admin
from app.core import rbac, spaces
from app.core.rbac import Perm
from app.services import audit
from fastapi import FastAPI

USER, BUILDER, ADMIN = ("jarvis-user",), ("jarvis-builder",), ("jarvis-admin",)


def who(sub="u1", roles=USER, groups=(), name=None):
    return SimpleNamespace(sub=sub, roles=roles, groups=groups, name=name or sub, email=None)


@pytest.fixture
def audited(monkeypatch):
    seen = []

    async def record(user, action, target="", **details):
        seen.append((getattr(user, "sub", ""), action, target, details))

    monkeypatch.setattr(audit, "record", record)
    return seen


def client(*routers, user):
    app = FastAPI()
    for prefix, router in routers:
        app.include_router(router, prefix=prefix)
    app.dependency_overrides[get_current_user] = lambda: user
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


# --- roles and permissions ----------------------------------------------------------------------------------------


def test_each_role_has_everything_of_the_one_below_it():
    user, builder, admin = (rbac.permissions_for(r) for r in (USER, BUILDER, ADMIN))
    assert user == {Perm.CHAT, Perm.FILES, Perm.RESEARCH}
    assert builder == user | {Perm.FLOWS, Perm.MCP, Perm.MODELS}
    assert admin == builder | {Perm.DEPARTMENTS_ALL, Perm.USERS, Perm.DEPARTMENTS, Perm.AUDIT}
    assert rbac.permissions_for(("jarvis-user", "jarvis-admin")) == admin          # roles add up


def test_no_jarvis_role_means_the_default_role_and_nothing_more():
    assert rbac.permissions_for(("offline_access", "uma_authorization")) == rbac.permissions_for(USER)
    assert rbac.permissions_for(()) == rbac.permissions_for(USER)
    assert rbac.top_role(("default-roles-jarvis", "jarvis-user", "jarvis-builder")) == "jarvis-builder"
    assert rbac.top_role(()) == "jarvis-user"
    assert not rbac.can(SimpleNamespace(sub="x"), Perm.FLOWS)                     # no roles at all: a user


def test_a_run_without_permissions_is_held_to_the_default_role():
    assert not rbac.allowed_in_run({}, Perm.MCP) and rbac.allowed_in_run({}, Perm.CHAT)
    assert rbac.allowed_in_run({"permissions": rbac.permissions_of(who(roles=BUILDER))}, Perm.MCP)
    assert not rbac.allowed_in_run({"permissions": []}, Perm.CHAT)


async def test_the_token_gives_the_roles_and_the_username(monkeypatch):
    monkeypatch.setattr(deps, "verify_token", lambda t: {
        "sub": "u1", "preferred_username": "dev", "realm_access": {"roles": ["jarvis-admin", "offline_access", 3]}})
    user = await deps.get_current_user(SimpleNamespace(credentials="t"))
    assert user.roles == ("jarvis-admin", "offline_access") and user.name == "dev"
    assert Perm.AUDIT in user.permissions


# --- enforcement on existing features ---------------------------------------------------------------------------


async def test_building_features_need_the_builder_role(monkeypatch, audited):
    async def nothing(*a, **k):
        return []

    monkeypatch.setattr(flows_endpoint.flow_service, "list_flows", nothing)
    routers = [("/flows", flows_endpoint.router), ("/mcp", mcp_endpoint.router),
               ("/user-models", user_models_endpoint.router)]
    async with client(*routers, user=who(roles=USER)) as c:
        for path in ("/flows", "/mcp/servers", "/user-models"):
            r = await c.get(path)
            assert r.status_code == 403 and "Your role does not allow" in r.json()["detail"], path
    assert [(a, t) for _, a, t, _ in audited] == [("access.denied", "flows.manage"), ("access.denied", "mcp.manage"),
                                                  ("access.denied", "models.manage")]
    async with client(*routers, user=who(roles=BUILDER)) as c:
        assert (await c.get("/flows")).status_code == 200


async def test_a_plain_user_cannot_chat_with_their_own_model(monkeypatch):
    from app.api.v1.endpoints import chat as chat_endpoint

    seen = {}

    async def stream(*args, file_spaces=None, permissions=None, **kw):
        seen["permissions"] = permissions
        yield "data: {}\n\n"

    async def owns(thread_id, user):
        return SimpleNamespace(user_id=user.sub)

    async def lock(thread_id):
        return SimpleNamespace(release=lambda: None)

    async def guarded(lease, gen):
        async for chunk in gen:
            yield chunk

    async def touch(*a, **k):
        pass

    monkeypatch.setattr(chat_endpoint, "_check_owns_thread", owns)
    monkeypatch.setattr(chat_endpoint, "_lock_conversation", lock)
    monkeypatch.setattr(chat_endpoint.conversation_client, "touch_conversation", touch)
    monkeypatch.setattr(chat_endpoint.chat_service, "stream", stream)
    monkeypatch.setattr(chat_endpoint.chat_service, "guarded", guarded)
    app_state = {"graph": object()}
    for roles, expect in ((USER, 403), (BUILDER, 200)):
        app = FastAPI()
        app.state.graph = app_state["graph"]
        app.include_router(chat_endpoint.router, prefix="/chat")
        app.dependency_overrides[get_current_user] = lambda roles=roles: who(roles=roles)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            r = await c.post("/chat/stream", json={"thread_id": "t", "content": "hi", "model": "user:" + str(uuid.uuid4())})
        assert r.status_code == expect
    assert "models.manage" in seen["permissions"]                         # the run knows what the user may do


def test_a_run_without_research_has_no_way_to_start_it():
    from app.services.chat_service import _make_config

    assert "start_research" in _make_config("t", "u1", permissions=["chat.use"])["configurable"]["disabled_tools"]
    assert "start_research" not in _make_config("t", "u1", permissions=rbac.permissions_of(who()))["configurable"][
        "disabled_tools"]


def test_mcp_servers_and_flows_are_offered_only_to_a_builder(monkeypatch):
    import langgraph.config
    from app.agents import user_flows, user_mcp

    cfg = {"configurable": {"user_id": "u1", "thread_id": "t1"}}
    monkeypatch.setattr(langgraph.config, "get_config", lambda: cfg)
    assert user_mcp._ids() == (None, None) and user_flows._user_id() is None          # no permissions: default role
    cfg["configurable"]["permissions"] = rbac.permissions_of(who(roles=USER))
    assert user_mcp._ids() == (None, None) and user_flows._user_id() is None
    cfg["configurable"]["permissions"] = rbac.permissions_of(who(roles=BUILDER))
    assert user_mcp._ids() == ("u1", "t1") and user_flows._user_id() == "u1"


def test_research_runs_carry_the_permissions():
    from app.agents.async_research import _INHERITED

    assert "permissions" in _INHERITED


# --- departments: managers, and admins over all of them ----------------------------------------------------------


def test_a_departments_managers_rank_above_its_editors():
    groups = ("/departments/Kế toán/managers", "/departments/Kế toán", "/departments/Nhân sự/editors")
    assert spaces.department_levels(groups) == [("Kế toán", "manager"), ("Nhân sự", "editor")]
    kt = spaces.spaces_for("u1", groups)[1]
    assert (kt.can_edit, kt.can_manage) == (True, True)


async def test_an_admin_has_every_department_with_every_right(monkeypatch):
    async def names():
        return ["Kế toán", "Pháp chế"]

    monkeypatch.setattr(keycloak_admin, "configured", lambda: True)
    monkeypatch.setattr(keycloak_admin, "department_names", names)
    got = await spaces.user_spaces(who(roles=ADMIN, groups=("/departments/Kế toán",)))
    assert [(s.id, s.can_edit, s.can_manage) for s in got] == [
        ("personal", True, False), ("dept:ke-toan", True, True), ("dept:phap-che", True, True)]
    assert (await spaces.resolve_for(who(roles=ADMIN), "dept:phap-che", write=True)).owner == "dept:phap-che"
    assert [s.id for s in await spaces.user_spaces(who(roles=BUILDER))] == ["personal"]   # not for anyone else


async def test_changes_to_a_departments_documents_are_audited(monkeypatch, audited):
    async def upload(owner, parent, filename, content, mime):
        return {"id": "n", "user_id": owner, "parent_id": None, "name": filename, "type": "file",
                "indexing_status": "pending", "created_at": "2026-11-30T00:00:00Z", "updated_at": "2026-11-30T00:00:00Z"}

    monkeypatch.setattr(files_endpoint.file_service, "upload_file", upload)
    user = who(groups=("/departments/Kế toán/editors",))
    async with client(("/files", files_endpoint.router), user=user) as c:
        assert (await c.post("/files/upload", params={"space": "dept:ke-toan"}, files={"file": ("a.txt", b"x")})).status_code == 200
        assert (await c.post("/files/upload", files={"file": ("mine.txt", b"x")})).status_code == 200
    assert [(a, t, d["name"]) for _, a, t, d in audited] == [("department.file.upload", "Kế toán", "a.txt")]


# --- the admin page -------------------------------------------------------------------------------------------------


class FakeKeycloak:
    """Groups, members and realm roles, behind the same admin REST paths keycloak_admin uses."""

    def __init__(self):
        self.groups = {}  # id -> {name, parent}
        self.members = {}  # group id -> set(user ids)
        self.roles = {r: {"id": "r-" + r, "name": r} for r in (*rbac.ORDER, "offline_access")}
        self.user_roles = {}  # user id -> set(role names), direct
        self.users = {}
        self.calls = []
        root = self.add_group("departments")
        for dept in ("Kế toán", "Nhân sự"):
            d = self.add_group(dept, root)
            self.add_group("editors", d)
            self.add_group("managers", d)

    def add_group(self, name, parent=None):
        gid = f"g{len(self.groups)}"
        self.groups[gid] = {"id": gid, "name": name, "parent": parent}
        self.members[gid] = set()
        return gid

    def add_user(self, uid, username, role=None):
        self.users[uid] = {"id": uid, "username": username, "email": f"{username}@x", "enabled": True}
        self.user_roles[uid] = {role} if role else set()

    def group(self, *path):
        parent = None
        for name in path:
            parent = next(g for g in self.groups.values() if g["name"] == name and g["parent"] == parent)["id"]
        return parent

    async def call(self, method, path, **kw):
        self.calls.append((method, path))
        body = kw.get("json")
        if m := re.fullmatch(r"/group-by-path/(.+)", path):
            gid = self.group(*m.group(1).split("/"))
            return self.groups[gid]
        if m := re.fullmatch(r"/groups/(\w+)/children", path):
            if method == "POST":
                self.add_group(body["name"], m.group(1))
                return None
            return [g for g in self.groups.values() if g["parent"] == m.group(1)]
        if m := re.fullmatch(r"/groups/(\w+)/members", path):
            return [self.users[u] for u in sorted(self.members[m.group(1)])]
        if m := re.fullmatch(r"/groups/(\w+)", path):
            assert method == "DELETE"
            doomed = {m.group(1)} | {g for g, v in self.groups.items() if v["parent"] == m.group(1)}
            for g in doomed:
                self.groups.pop(g)
            return None
        if m := re.fullmatch(r"/users/(\w+)/groups/(\w+)", path):
            (self.members[m.group(2)].add if method == "PUT" else self.members[m.group(2)].discard)(m.group(1))
            return None
        if m := re.fullmatch(r"/users/(\w+)/role-mappings/realm(/composite)?", path):
            uid = m.group(1)
            if method == "GET":
                held = set(self.user_roles[uid]) | ({"jarvis-user"} if m.group(2) else set())
                return [self.roles[r] for r in held]
            for r in body:
                (self.user_roles[uid].add if method == "POST" else self.user_roles[uid].discard)(r["name"])
            return None
        if m := re.fullmatch(r"/roles/([\w-]+)/users", path):
            return [self.users[u] for u, held in self.user_roles.items() if m.group(1) in held]
        if m := re.fullmatch(r"/roles/([\w-]+)", path):
            return self.roles[m.group(1)]
        if path == "/users":
            return list(self.users.values()) + [{"id": "svc", "username": "service-account-jarvis-backend-admin"}]
        if m := re.fullmatch(r"/users/(\w+)", path):
            return self.users[m.group(1)]
        raise AssertionError(f"unexpected {method} {path}")


@pytest.fixture
def kc(monkeypatch):
    fake = FakeKeycloak()
    fake.add_user("a1", "boss", "jarvis-admin")
    fake.add_user("m1", "lan", "jarvis-user")
    fake.add_user("u2", "minh", "jarvis-builder")
    fake.add_user("u3", "hoa")
    fake.members[fake.group("departments", "Kế toán", "managers")].add("m1")
    fake.members[fake.group("departments", "Kế toán")].add("u3")
    monkeypatch.setattr(keycloak_admin, "_call", fake.call)
    monkeypatch.setattr(keycloak_admin, "configured", lambda: True)
    keycloak_admin.forget()
    return fake


def admin_api(user):
    return client(("/admin", admin_endpoint.router), ("/me", me_endpoint.router), user=user)


BOSS = who("a1", ADMIN, name="boss")
LAN = who("m1", USER, groups=("/departments/Kế toán/managers",), name="lan")   # manages Kế toán


async def test_departments_and_members_as_keycloak_has_them(kc):
    got = await keycloak_admin.departments()
    assert [(d["id"], d["name"], [(m["username"], m["level"]) for m in d["members"]]) for d in got] == [
        ("ke-toan", "Kế toán", [("hoa", "member"), ("lan", "manager")]), ("nhan-su", "Nhân sự", [])]
    people = await keycloak_admin.users()
    assert [(p["username"], p["role"]) for p in people] == [
        ("boss", "jarvis-admin"), ("hoa", "jarvis-user"), ("lan", "jarvis-user"), ("minh", "jarvis-builder")]


async def test_someone_without_a_staff_role_is_kept_out(kc, audited):
    async with admin_api(who("u3", USER)) as c:
        for r in (await c.get("/admin/users"), await c.get("/admin/departments"), await c.get("/admin/audit")):
            assert r.status_code == 403
    assert {a for _, a, _, _ in audited} == {"access.denied"}


async def test_an_admin_sets_roles_but_never_their_own_nor_the_last_admins(kc, audited):
    async with admin_api(BOSS) as c:
        r = await c.put("/admin/users/u2/role", json={"role": "jarvis-admin"})
        assert r.status_code == 200 and kc.user_roles["u2"] == {"jarvis-admin"}            # builder role taken away
        assert (await c.put("/admin/users/a1/role", json={"role": "jarvis-user"})).status_code == 400   # own role
        assert (await c.put("/admin/users/u2/role", json={"role": "superuser"})).status_code == 400
        assert (await c.put("/admin/users/u2/role", json={"role": "jarvis-user"})).status_code == 200
    async with admin_api(who("zz", ADMIN)) as c:
        r = await c.put("/admin/users/a1/role", json={"role": "jarvis-user"})
        assert r.status_code == 409 and "last admin" in r.json()["detail"]
    assert [(a, t, d.get("before"), d.get("after")) for _, a, t, d in audited] == [
        ("role.change", "minh", "jarvis-builder", "jarvis-admin"), ("role.change", "minh", "jarvis-admin", "jarvis-user")]


async def test_a_manager_sees_only_their_department_and_no_ones_role(kc):
    async with admin_api(LAN) as c:
        assert [d["id"] for d in (await c.get("/admin/departments")).json()] == ["ke-toan"]
        assert "role" not in (await c.get("/admin/users")).json()[0]
        me = (await c.get("/me")).json()
        assert me["manages"] == ["ke-toan"] and me["role"] == "jarvis-user" and "users.manage" not in me["permissions"]


async def test_what_a_manager_may_change_in_their_department(kc, audited):
    kt = kc.group("departments", "Kế toán")
    async with admin_api(LAN) as c:
        r = await c.put("/admin/departments/ke-toan/members/u2", json={"level": "editor"})
        assert r.status_code == 200 and "u2" in kc.members[kc.group("departments", "Kế toán", "editors")]
        assert (await c.put("/admin/departments/ke-toan/members/u3", json={"level": "none"})).status_code == 200
        assert "u3" not in kc.members[kt]
        for target, level, status in (("u2", "manager", 403),          # managers are an admin's to appoint
                                      ("m1", "member", 400),           # not their own place
                                      ("a1", "member", 200)):
            assert (await c.put(f"/admin/departments/ke-toan/members/{target}", json={"level": level})).status_code == status
        kc.members[kc.group("departments", "Kế toán", "managers")].add("u2")
        keycloak_admin.forget()
        assert (await c.put("/admin/departments/ke-toan/members/u2", json={"level": "member"})).status_code == 403
        assert (await c.put("/admin/departments/nhan-su/members/u3", json={"level": "member"})).status_code == 403
        assert (await c.post("/admin/departments", json={"name": "Kho"})).status_code == 403
    assert [(a, t, d["username"], d["before"], d["after"]) for _, a, t, d in audited if a == "department.member"] == [
        ("department.member", "Kế toán", "minh", "none", "editor"), ("department.member", "Kế toán", "hoa", "member", "none"),
        ("department.member", "Kế toán", "boss", "none", "member")]


async def test_an_admin_makes_and_removes_departments_but_not_one_with_documents(kc, audited, monkeypatch):
    left = {"dept:nhan-su": [{"id": "n1"}]}

    async def list_tree(owner, path):
        return left.get(owner, [])

    monkeypatch.setattr(admin_endpoint.file_client, "list_tree", list_tree)
    async with admin_api(BOSS) as c:
        r = await c.post("/admin/departments", json={"name": "  Pháp   chế "})
        assert r.status_code == 201 and r.json()["id"] == "phap-che"
        pc = kc.group("departments", "Pháp chế")
        assert {g["name"] for g in kc.groups.values() if g["parent"] == pc} == {"editors", "managers"}
        assert (await c.post("/admin/departments", json={"name": "Phap che"})).status_code == 409   # reads the same
        assert (await c.post("/admin/departments", json={"name": "a/b"})).status_code == 400
        assert (await c.put("/admin/departments/phap-che/members/u3", json={"level": "manager"})).status_code == 200
        r = await c.delete("/admin/departments/nhan-su")
        assert r.status_code == 409 and "1 documents" in r.json()["detail"]
        assert (await c.delete("/admin/departments/phap-che")).status_code == 204
        assert [d["id"] for d in (await c.get("/admin/departments")).json()] == ["ke-toan", "nhan-su"]
    assert [a for _, a, _, _ in audited] == ["department.create", "department.member", "department.delete"]


async def test_only_an_admin_reads_the_audit_log(kc, monkeypatch):
    async def recent(limit, action):
        return [{"id": 1, "action": "role.change", "limit": limit, "prefix": action}]

    monkeypatch.setattr(admin_endpoint.audit, "recent", recent)
    async with admin_api(BOSS) as c:
        assert (await c.get("/admin/audit", params={"limit": 5000, "action": "role."})).json() == [
            {"id": 1, "action": "role.change", "limit": 1000, "prefix": "role."}]
    async with admin_api(LAN) as c:
        assert (await c.get("/admin/audit")).status_code == 403


async def test_the_admin_page_says_when_keycloak_is_not_set_up(monkeypatch):
    monkeypatch.setattr(keycloak_admin.settings, "KEYCLOAK_ADMIN_CLIENT_SECRET", "")
    monkeypatch.setattr(keycloak_admin, "_token", None)
    async with admin_api(BOSS) as c:
        r = await c.get("/admin/users")
        assert r.status_code == 503 and "not set up" in r.json()["detail"]
        assert (await c.get("/me")).json()["admin_configured"] is False


def test_the_admin_url_and_realm_come_from_the_jwks_url(monkeypatch):
    monkeypatch.setattr(keycloak_admin.settings, "KEYCLOAK_ADMIN_URL", "")
    monkeypatch.setattr(keycloak_admin.settings, "KEYCLOAK_REALM", "")
    monkeypatch.setattr(keycloak_admin.settings, "OIDC_JWKS_URL",
                        "http://keycloak.jarvis.svc.cluster.local:8080/realms/jarvis/protocol/openid-connect/certs")
    assert keycloak_admin._base() == ("http://keycloak.jarvis.svc.cluster.local:8080", "jarvis")
