"""Stage 1 of the pass-2 remediation: offline accounts, token echo, retention,
index backups and size limits, and the offline-by-default guarantee."""
import os
import socket
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from vet_ai_tutor import api, config
from vet_ai_tutor.accounts import maintenance
from vet_ai_tutor.accounts import routes as account_routes
from vet_ai_tutor.accounts.service import AccountService, AuthError, reset_account_services
from vet_ai_tutor.accounts.store import LocalStore
from vet_ai_tutor.ingestion import indexer

PASSWORD = "a sufficiently long password"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in [n for n in os.environ if n.startswith("VET_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def settings(tmp_path):
    return config.load_settings(env_file=None, local_state_db=str(tmp_path / "state.db"))


@pytest.fixture
def svc(settings):
    return AccountService(LocalStore(settings.local_state_db), settings)


def _admin(svc):
    svc.bootstrap_admin(email="admin@example.org", username="admin", password=PASSWORD)
    return svc.store.get_user_by_username("admin")


# --- offline verification ---------------------------------------------------

def test_offline_default_is_admin_verification(settings, svc):
    assert settings.email_delivery == "local"
    result = svc.register(email="student@example.org", password=PASSWORD)
    assert result["verification_by_admin"] is True
    assert "administrator" in result["message"]
    assert "verification_token" not in result


def test_disabled_delivery_also_uses_admin_verification(tmp_path):
    settings = config.load_settings(env_file=None, local_state_db=str(tmp_path / "s.db"),
                                    email_delivery="disabled")
    svc = AccountService(LocalStore(settings.local_state_db), settings)
    assert svc.register(email="amina@example.org", password=PASSWORD)["verification_by_admin"]


def test_auto_mode_offline_install_is_not_a_lockout(tmp_path):
    """The audit's lockout: auth_mode=auto + no email + no echo. Now an
    administrator verifies the account and the user can sign in."""
    settings = config.load_settings(env_file=None, local_state_db=str(tmp_path / "s.db"),
                                    auth_mode="auto")
    svc = AccountService(LocalStore(settings.local_state_db), settings)
    admin = _admin(svc)
    student = svc.register(email="student@example.org", password=PASSWORD)["user"]
    assert svc.auth_required()
    with pytest.raises(AuthError, match="administrator"):
        svc.login(identifier="student@example.org", password=PASSWORD)
    assert [u["id"] for u in svc.pending_accounts(admin)["unverified"]] == [student["id"]]
    svc.admin_verify_user(admin, student["id"])
    assert svc.login(identifier="student@example.org", password=PASSWORD)["token"]
    assert svc.pending_accounts(admin)["unverified"] == []
    actions = [e["action"] for e in svc.store.recent_audit()]
    assert "admin.verify_user" in actions


def test_only_admins_see_or_act_on_pending_accounts(svc):
    _admin(svc)
    svc.register(email="student@example.org", password=PASSWORD)
    student = svc.store.get_user_by_email("student@example.org")
    svc.store.update_user(student["id"], email_verified=1)
    student = svc.store.get_user(student["id"])
    for call in (lambda: svc.pending_accounts(student),
                 lambda: svc.admin_verify_user(student, student["id"]),
                 lambda: svc.admin_issue_reset_code(student, student["id"])):
        with pytest.raises(AuthError):
            call()


def test_reset_code_is_single_use_replaces_older_codes_and_skips_admins(svc):
    admin = _admin(svc)
    svc.register(email="student@example.org", password=PASSWORD)
    student = svc.store.get_user_by_email("student@example.org")
    svc.admin_verify_user(admin, student["id"])
    request = svc.request_recovery("student@example.org")
    assert request["recovery_by_admin"] and "recovery_token" not in request
    assert [u["id"] for u in svc.pending_accounts(admin)["recovery_requests"]] == [student["id"]]

    first = svc.admin_issue_reset_code(admin, student["id"])["reset_code"]
    second = svc.admin_issue_reset_code(admin, student["id"])["reset_code"]
    with pytest.raises(AuthError, match="invalid or has expired"):
        svc.confirm_recovery(first, "another long enough password")
    svc.confirm_recovery(second, "another long enough password")
    with pytest.raises(AuthError, match="invalid or has expired"):
        svc.confirm_recovery(second, "yet another long password")
    assert svc.pending_accounts(admin)["recovery_requests"] == []
    with pytest.raises(AuthError, match="create_admin.py"):
        svc.admin_issue_reset_code(admin, admin["id"])


def test_admin_routes_require_an_admin_session(tmp_path, monkeypatch):
    settings = config.load_settings(env_file=None, local_state_db=str(tmp_path / "s.db"),
                                    auth_mode="required", auth_cookie_secure="never")
    reset_account_services()
    monkeypatch.setattr(account_routes, "get_settings", lambda: settings)
    client = TestClient(api.app)
    try:
        assert client.get("/admin/pending").status_code == 401
        assert client.post("/admin/users/x/verify").status_code == 401
        assert client.post("/admin/users/x/reset-code").status_code == 401
    finally:
        reset_account_services()


def test_create_admin_script_creates_then_resets(settings, capsys):
    from scripts import create_admin

    answers = iter(["admin@example.org", "admin"])
    passwords = iter([PASSWORD, PASSWORD])
    code = create_admin.main(["--db", settings.local_state_db],
                             prompt_input=lambda _p: next(passwords),
                             text_input=lambda _p: next(answers))
    assert code == 0
    out = capsys.readouterr().out
    assert "created" in out and "Authenticator secret" in out
    # A second "first administrator" is refused.
    answers = iter(["other@example.org", "other"])
    passwords = iter([PASSWORD, PASSWORD])
    assert create_admin.main(["--db", settings.local_state_db],
                             prompt_input=lambda _p: next(passwords),
                             text_input=lambda _p: next(answers)) == 1

    new = "a brand new admin password"
    passwords = iter([new, new])
    assert create_admin.main(["--db", settings.local_state_db, "--reset", "admin", "--new-totp"],
                             prompt_input=lambda _p: next(passwords)) == 0
    svc = AccountService(LocalStore(settings.local_state_db), settings)
    user = svc.store.get_user_by_username("admin")
    from vet_ai_tutor.accounts import security
    assert security.verify_password(user["password_hash"], new)
    assert "Authenticator secret" in capsys.readouterr().out


def test_create_admin_rejects_mismatched_passwords(settings, capsys):
    from scripts import create_admin

    answers = iter(["admin@example.org", "admin"])
    passwords = iter([PASSWORD, "something else entirely"])
    assert create_admin.main(["--db", settings.local_state_db],
                             prompt_input=lambda _p: next(passwords),
                             text_input=lambda _p: next(answers)) == 1
    assert "do not match" in capsys.readouterr().err


# --- token echo ----------------------------------------------------------------

def test_token_echo_is_refused_in_every_profile():
    with pytest.raises(ValueError, match="Development token echo"):
        config.load_settings(env_file=None, dev_echo_tokens=True)


# --- cloud profile is labelled as online ------------------------------------------

def test_cloud_profile_is_labelled_online_and_off_by_default():
    field = config.Settings.model_fields["deployment_profile"]
    assert field.default == "desktop"
    assert "ONLINE MODE, not offline" in field.description


# --- retention ---------------------------------------------------------------------

def _iso(days_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat(timespec="seconds")


def test_maintenance_never_creates_a_database(settings):
    assert maintenance.run_maintenance(LocalStore(settings.local_state_db), settings) is None
    assert not os.path.exists(settings.local_state_db)


def test_retention_purges_only_old_and_finished_records(settings, svc):
    store = svc.store
    user = store.create_user(email="student@example.org", username="student", password_hash="x", role="student")
    old_chat = store.add_chat_message(user_id=user["id"], device_id=None, session_id="t1",
                                      role="user", content="old", sync=False)
    old_pending = store.add_chat_message(user_id=user["id"], device_id=None, session_id="t1",
                                         role="user", content="old but unsent", sync=True)
    store.add_chat_message(user_id=user["id"], device_id=None, session_id="t1",
                           role="user", content="recent", sync=False)
    synced = store.add_chat_message(user_id=user["id"], device_id=None, session_id="t1",
                                    role="user", content="synced", sync=True)
    store.mark_synced([synced["event_id"]])
    store.audit(user["id"], "old.action")
    store.audit(user["id"], "new.action")
    with store.transaction() as conn:
        conn.execute("UPDATE chat_messages SET created_at = ? WHERE id IN (?, ?)",
                     (_iso(200), old_chat["id"], old_pending["id"]))
        conn.execute("UPDATE events SET created_at = ? WHERE type = 'chat.message'"
                     " AND json_extract(payload, '$.content') IN ('old', 'old but unsent')", (_iso(200),))
        conn.execute("UPDATE audit_log SET at = ? WHERE action = 'old.action'", (_iso(400),))
        conn.execute("UPDATE outbox SET synced_at = ? WHERE event_id = ?",
                     (_iso(40), synced["event_id"]))
        conn.execute("INSERT INTO sessions (token_hash, user_id, created_at, expires_at)"
                     " VALUES ('h', ?, ?, ?)", (user["id"], _iso(10), time.time() - 3 * 86400))

    counts = maintenance.run_maintenance(store, settings)

    assert counts["chat_messages"] == 2
    assert counts["audit_log"] == 1 and counts["outbox"] == 1 and counts["sessions"] == 1
    remaining = [m["content"] for m in store.chat_history(user["id"], "t1")]
    assert sorted(remaining) == ["recent", "synced"]
    # An old chat event still waiting to be uploaded is kept until it is sent.
    assert [e["id"] for e in store.pending_events()] == [old_pending["event_id"]]
    actions = [e["action"] for e in store.recent_audit()]
    assert "new.action" in actions and "old.action" not in actions
    assert counts["size_bytes"] > 0


def test_maintenance_thread_runs_and_stops(settings, svc):
    svc.register(email="student@example.org", password=PASSWORD)
    calls = []
    original = maintenance.run_maintenance
    maintenance.run_maintenance = lambda store, s: calls.append(store.path)
    try:
        stop = maintenance.start_background(settings, first_delay=0.01)
        deadline = time.time() + 2
        while not calls and time.time() < deadline:
            time.sleep(0.01)
        stop.set()
    finally:
        maintenance.run_maintenance = original
    assert calls == [os.path.abspath(settings.local_state_db)]


# --- index backups and size limits ------------------------------------------------

def test_prune_backups_keeps_newest_and_ignores_other_folders(tmp_path):
    root = tmp_path / "backups"
    (root / "catalog").mkdir(parents=True)
    paths = []
    for i in range(5):
        path = root / f"backup_chroma_rebuild_2026010{i}"
        path.mkdir()
        os.utime(path, (1000 + i, 1000 + i))
        paths.append(path)
    removed = indexer.prune_backups(str(root), keep=3, backend="chroma")
    assert sorted(removed) == sorted(str(p) for p in paths[:2])
    assert sorted(os.listdir(root)) == sorted(["catalog"] + [p.name for p in paths[2:]])


def test_index_limits_refuse_oversized_indexes(tmp_path):
    with pytest.raises(indexer.IndexLimitError, match="VET_MAX_INDEX_CHUNKS"):
        indexer.check_index_limits(chunk_count=11, max_chunks=10)
    (tmp_path / "big.bin").write_bytes(b"0" * (2 * 1024**2))
    with pytest.raises(indexer.IndexLimitError, match="VET_MAX_INDEX_MB"):
        indexer.check_index_limits(path=str(tmp_path), max_mb=1)
    indexer.check_index_limits(chunk_count=10, path=str(tmp_path), max_chunks=10, max_mb=5)


def test_build_index_refuses_too_many_chunks_before_embedding(monkeypatch, tmp_path):
    monkeypatch.setattr(indexer, "MAX_INDEX_CHUNKS", 2)
    with pytest.raises(indexer.IndexLimitError):
        indexer.build_index([object()] * 3, embeddings=None, target=str(tmp_path / "idx"))
    assert not (tmp_path / "idx").exists()


# --- offline by default -----------------------------------------------------------

def test_default_settings_turn_on_no_network_feature():
    s = config.load_settings(env_file=None)
    assert s.deployment_profile == "desktop" and s.email_delivery == "local"
    assert not s.sync_url and not s.knowledge_sync_url and not s.knowledge_manifest_url
    assert s.offline_only and not s.chat_sync_opt_in
    from urllib.parse import urlparse
    # Empty means the Ollama client default, http://127.0.0.1:11434.
    assert not s.ollama_base_url or urlparse(s.ollama_base_url).hostname in {"localhost", "127.0.0.1"}
    assert os.environ.get("ANONYMIZED_TELEMETRY") == "False"


def test_default_runtime_makes_no_outbound_connection(monkeypatch, tmp_path):
    """Start the background services, register, sign in, ask and run maintenance
    with every non-loopback connection blocked."""
    attempts = []
    real_connect = socket.socket.connect

    def guarded_connect(sock, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in {"127.0.0.1", "::1", "localhost"} and not str(host).startswith("/"):
            attempts.append(address)
            raise OSError(f"blocked outbound connection to {address}")
        return real_connect(sock, address)

    def guarded_create_connection(address, *args, **kwargs):
        if address[0] not in {"127.0.0.1", "::1", "localhost"}:
            attempts.append(address)
            raise OSError(f"blocked outbound connection to {address}")
        raise OSError("no loopback server in this test")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)

    settings = config.load_settings(env_file=None, local_state_db=str(tmp_path / "s.db"),
                                    auth_cookie_secure="never")
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    monkeypatch.setattr(account_routes, "get_settings", lambda: settings)
    reset_account_services()

    from tests.test_core import FakeDB, FakeDoc, FakeLLM, _make_tutor
    tutor = _make_tutor(llm=FakeLLM("Milk fever is low calcium [S1]."),
                        db=FakeDB([FakeDoc("Milk fever is hypocalcaemia.", "dairy.pdf", 3)]))
    monkeypatch.setitem(api._state, "tutor", tutor)
    monkeypatch.setitem(api._state, "init_error", None)
    api._start_background_services()
    try:
        client = TestClient(api.app)
        assert client.post("/ask", json={"question": "What is milk fever?"}).status_code == 200
        assert client.post("/auth/register", json={
            "email": "student@example.org", "password": PASSWORD}).status_code == 200
        maintenance.run_maintenance(LocalStore(settings.local_state_db), settings)
    finally:
        for key in ("sync_stop", "knowledge_stop", "maintenance_stop"):
            stop = api._state.get(key)
            if stop is not None:
                stop.set()
        reset_account_services()
    assert attempts == []
