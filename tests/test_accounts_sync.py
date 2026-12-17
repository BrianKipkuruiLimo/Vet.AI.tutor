"""Offline-first accounts, per-user outbox scoping, sync CLI and knowledge sync."""
import json
import os
import stat

import pytest

from vet_ai_tutor import config, knowledge_sync
from vet_ai_tutor.accounts.security import hash_password
from vet_ai_tutor.accounts.service import AccountService
from vet_ai_tutor.accounts.store import LocalStore
from vet_ai_tutor.sync import cli, client, worker


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Ignore VET_* variables set on the machine running the tests."""
    for name in [n for n in os.environ if n.startswith("VET_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def settings(tmp_path):
    return config.load_settings(
        env_file=None,
        local_state_db=str(tmp_path / "state.db"),
        sync_device_token_file=str(tmp_path / "state" / "sync_token"),
        sync_url="https://sync.example.org",
    )


@pytest.fixture
def svc(settings):
    service = AccountService(LocalStore(settings.local_state_db), settings)
    yield service
    service.store.close()


def _user(svc, email, role="student"):
    return svc.store.create_user(
        email=email, username=email.split("@")[0],
        password_hash=hash_password("a sufficiently long password"),
        role=role, email_verified=True)


# -- per-user token files ---------------------------------------------------

def test_token_files_are_per_user_and_mode_0600(settings):
    client.save_token("token-a", settings, "user-a")
    client.save_token("token-b", settings, "user-b")

    assert client.load_token(settings, "user-a") == "token-a"
    assert client.load_token(settings, "user-b") == "token-b"
    assert client.load_token(settings, "user-c") is None
    assert client.load_token(settings) is None  # unscoped file was never written

    mode = stat.S_IMODE(os.stat(client.token_path(settings, "user-a")).st_mode)
    assert mode == 0o600

    assert client.clear_token(settings, "user-a") is True
    assert client.load_token(settings, "user-a") is None
    assert client.load_token(settings, "user-b") == "token-b"


def test_token_suffix_is_filesystem_safe(settings):
    path = client.token_path(settings, "../../evil/name")
    token_dir = os.path.dirname(os.path.abspath(settings.sync_device_token_file))
    assert os.path.dirname(path) == token_dir  # a user id can never escape the token directory
    assert os.path.basename(path).startswith(os.path.basename(settings.sync_device_token_file))


# -- local enrollment bookkeeping ------------------------------------------

def test_enrollment_is_recorded_per_local_user(svc):
    alice = _user(svc, "alice@example.org")
    bob = _user(svc, "bob@example.org")

    svc.record_enrollment(alice["id"], server_user_id="srv-a", device_id="dev-a",
                          device_name="Laptop", token_file="/tmp/a")
    assert svc.is_sync_enrolled(alice["id"])
    assert not svc.is_sync_enrolled(bob["id"])
    assert svc.sync_enrollment(alice["id"])["device_id"] == "dev-a"

    listed = {item["user_id"]: item for item in svc.store.list_enrollments()}
    assert set(listed) == {alice["id"]}
    assert listed[alice["id"]]["server_user_id"] == "srv-a"

    assert svc.clear_enrollment(alice["id"]) is True
    assert svc.store.list_enrollments() == []


# -- outbox scoping ---------------------------------------------------------

def test_outbox_queries_are_scoped_to_one_user(svc):
    alice = _user(svc, "alice@example.org")
    bob = _user(svc, "bob@example.org")

    svc.store.record_quiz_attempt(user_id=alice["id"], device_id=None,
                                  question_id="q-alice", choice=0, correct=True)
    svc.store.record_quiz_attempt(user_id=bob["id"], device_id=None,
                                  question_id="q-bob", choice=1, correct=False)

    alice_rows = svc.store.pending_events(user_id=alice["id"])
    assert [row["payload"]["question_id"] for row in alice_rows] == ["q-alice"]
    assert svc.store.pending_count(alice["id"]) == 1
    assert svc.store.pending_count(bob["id"]) == 1
    assert svc.store.pending_count() == 2


def test_account_export_includes_records_without_authentication_secrets(svc):
    user = _user(svc, "export@example.org")
    svc.store.record_quiz_attempt(user_id=user["id"], device_id=None,
                                  question_id="q1", choice=1, correct=True,
                                  enqueue=False)
    svc.store.add_bookmark(user_id=user["id"], device_id=None,
                           question_id="q2", note="review", enqueue=False)
    svc.store.add_chat_message(user_id=user["id"], device_id=None,
                               session_id="tab-12345678", role="user",
                               content="What is milk fever?", sync=False)
    svc.set_chat_sync(user["id"], True)

    exported = svc.store.export_user_data(user["id"])
    assert exported["account"]["email"] == "export@example.org"
    assert "password_hash" not in exported["account"]
    assert "totp_secret" not in exported["account"]
    assert exported["quiz_attempts"][0]["question_id"] == "q1"
    assert exported["bookmarks"][0]["note"] == "review"
    assert exported["chat_messages"][0]["content"] == "What is milk fever?"
    assert exported["chat_sync_opt_in"] is True
    assert exported["consent_records"][0]["detail"] == "on"
    assert any(entry["action"] == "user.chat_sync" and entry["detail"] == "on"
               for entry in svc.store.recent_audit())
    assert svc.store.export_user_data("missing-user") is None


# -- worker ----------------------------------------------------------------

def test_worker_uploads_only_enrolled_users_records(svc, settings, monkeypatch):
    alice = _user(svc, "alice@example.org")
    bob = _user(svc, "bob@example.org")
    svc.record_enrollment(alice["id"], server_user_id="srv-a", device_id="dev-a",
                          device_name="Laptop", token_file="/tmp/a")

    for user, qid in ((alice, "q-alice"), (bob, "q-bob")):
        svc.store.record_quiz_attempt(user_id=user["id"], device_id=None,
                                      question_id=qid, choice=0, correct=True)

    sent = []

    monkeypatch.setattr(client, "load_token", lambda settings=None, user_id=None: "token")
    def fake_post(events, *, settings=None, user_id=None):
        sent.append((user_id, [event["payload"]["question_id"] for event in events]))
        return {"errors": []}
    monkeypatch.setattr(client, "post_events", fake_post)

    result = worker.run_once(svc, settings)

    assert result["users"] == 1
    assert sent == [(alice["id"], ["q-alice"])]
    assert svc.store.pending_count(alice["id"]) == 0
    assert svc.store.pending_count(bob["id"]) == 1  # never uploaded under Alice's token


def test_worker_reports_server_errors_per_event(svc, settings, monkeypatch):
    alice = _user(svc, "alice@example.org")
    svc.record_enrollment(alice["id"], server_user_id="srv-a", device_id="dev-a",
                          device_name="Laptop", token_file="/tmp/a")
    first = svc.store.record_quiz_attempt(user_id=alice["id"], device_id=None,
                                          question_id="q1", choice=0, correct=True)
    second = svc.store.record_quiz_attempt(user_id=alice["id"], device_id=None,
                                           question_id="q2", choice=0, correct=True)

    monkeypatch.setattr(client, "load_token", lambda settings=None, user_id=None: "token")
    monkeypatch.setattr(client, "post_events",
                        lambda events, settings=None, user_id=None:
                        {"errors": [f"{first['event_id']}: duplicate"]})

    result = worker.run_once(svc, settings, user_id=alice["id"])

    assert result["synced"] == 1 and result["rejected"] == 1
    assert svc.store.pending_count(alice["id"]) == 1
    assert svc.store.failed_count(alice["id"]) == 1
    assert second["event_id"]  # the good event stayed independent


# -- sync CLI --------------------------------------------------------------

def test_cli_enroll_records_local_enrollment(svc, settings, monkeypatch, capsys):
    alice = _user(svc, "alice@example.org")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "get_account_service", lambda settings=None: svc)

    calls = {}
    def fake_enroll(**kwargs):
        calls.update(kwargs)
        return {"server_user_id": "srv-a",
                "device": {"id": "dev-a", "name": "CLI device"},
                "token_file": "/tmp/token"}
    monkeypatch.setattr(cli.client, "enroll", fake_enroll)

    code = cli.main(["enroll", "--identifier", "alice@example.org",
                     "--local-user", alice["id"], "--password", "secret",
                     "--device-name", "CLI device"])

    assert code == 0
    assert calls["user_id"] == alice["id"]
    assert calls["identifier"] == "alice@example.org"
    assert svc.sync_enrollment(alice["id"])["device_id"] == "dev-a"
    assert "Enrolled" in capsys.readouterr().out


def test_cli_status_and_unenroll(svc, settings, monkeypatch, capsys):
    alice = _user(svc, "alice@example.org")
    svc.record_enrollment(alice["id"], server_user_id="srv-a", device_id="dev-a",
                          device_name="Laptop", token_file="/tmp/a")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "get_account_service", lambda settings=None: svc)
    monkeypatch.setattr(cli.client, "clear_token", lambda settings=None, user_id=None: True)

    assert cli.main(["status", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["users"][0]["device_id"] == "dev-a"

    assert cli.main(["unenroll", "--local-user", alice["id"]]) == 0
    assert svc.store.list_enrollments() == []


def test_cli_requires_explicit_local_user_with_several_accounts(svc, settings, monkeypatch, capsys):
    _user(svc, "alice@example.org")
    _user(svc, "bob@example.org")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "get_account_service", lambda settings=None: svc)

    assert cli.main(["status"]) == 0  # status never guesses
    assert cli.main(["ping"]) == 1
    assert "choose one with --local-user" in capsys.readouterr().err


def test_cli_enroll_refuses_an_unknown_local_account(svc, settings, monkeypatch, capsys):
    _user(svc, "alice@example.org")
    _user(svc, "bob@example.org")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "get_account_service", lambda settings=None: svc)

    def fail(**kwargs):
        raise AssertionError("enroll must not contact the server without a local account")
    monkeypatch.setattr(cli.client, "enroll", fail)

    assert cli.main(["enroll", "--identifier", "someone@elsewhere.org",
                     "--password", "secret"]) == 1
    assert "No local account matches" in capsys.readouterr().err


def test_cli_local_user_accepts_id_email_or_username(svc):
    alice = _user(svc, "alice@example.org")

    for value in (alice["id"], "alice@example.org", "alice"):
        assert cli._resolve_local(svc, user_id=value)["id"] == alice["id"]


def test_cli_enroll_refuses_mismatched_local_user_and_identifier(svc, settings,
                                                                 monkeypatch, capsys):
    alice = _user(svc, "alice@example.org")
    _user(svc, "bob@example.org")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "get_account_service", lambda settings=None: svc)

    def fail(**kwargs):
        raise AssertionError("enroll must refuse before contacting the server")
    monkeypatch.setattr(cli.client, "enroll", fail)

    assert cli.main(["enroll", "--local-user", alice["id"],
                     "--identifier", "bob@example.org", "--password", "secret"]) == 1
    assert "different local accounts" in capsys.readouterr().err


# -- knowledge sync ---------------------------------------------------------

def _manifest(**overrides):
    base = {"channel": "stable", "version": "v1", "url": "vet_patch.zip",
            "sha256": "a" * 64, "size": 1234}
    base.update(overrides)
    return base


def test_manifest_validation_resolves_relative_url():
    result = knowledge_sync._validate_manifest(_manifest(), "https://example.org/releases/")
    assert result["url"] == "https://example.org/releases/vet_patch.zip"
    assert result["version"] == "v1"


def test_manifest_rejects_cross_origin_patch_url():
    with pytest.raises(knowledge_sync.KnowledgeSyncError, match="configured manifest origin"):
        knowledge_sync._validate_manifest(
            _manifest(url="https://attacker.example/payload.zip"),
            "https://example.org/releases/",
        )


def test_sync_client_rejects_non_http_schemes(settings):
    with pytest.raises(client.SyncError, match="require HTTPS"):
        client._request("file:///etc/passwd", settings=settings)


@pytest.mark.parametrize("overrides, message", [
    ({"version": ""}, "version"),
    ({"url": ""}, "patch URL"),
    ({"sha256": "short"}, "SHA-256"),
    ({"sha256": "z" * 64}, "hexadecimal"),
    ({"size": 0}, "size"),
    ({"size": "10"}, "size"),
    ({"channel": 5}, "channel"),
])
def test_manifest_rejects_invalid_fields(overrides, message):
    with pytest.raises(knowledge_sync.KnowledgeSyncError, match=message):
        knowledge_sync._validate_manifest(_manifest(**overrides), "https://example.org/")


def test_manifest_rejects_oversized_patch(monkeypatch):
    monkeypatch.setattr(knowledge_sync, "MAX_PATCH_BYTES", 100)
    with pytest.raises(knowledge_sync.KnowledgeSyncError, match="size limit"):
        knowledge_sync._validate_manifest(_manifest(size=101), "https://example.org/")


def test_current_version_reads_last_applied_patch(tmp_path, monkeypatch):
    log = tmp_path / "update_log.json"
    log.write_text(json.dumps([{"version": "v1"}, {"version": "v2"}]), encoding="utf-8")
    monkeypatch.setattr(knowledge_sync, "UPDATE_LOG", str(log))
    assert knowledge_sync.current_version() == "v2"


def test_check_reports_availability(monkeypatch):
    monkeypatch.setattr(knowledge_sync, "fetch_manifest", lambda settings=None: _manifest())
    monkeypatch.setattr(knowledge_sync, "current_version", lambda: "v0")
    assert knowledge_sync.check()["available"] is True

    monkeypatch.setattr(knowledge_sync, "current_version", lambda: "v1")
    assert knowledge_sync.check()["available"] is False


def test_import_bundle_requires_an_existing_file():
    with pytest.raises(knowledge_sync.KnowledgeSyncError, match="No such patch file"):
        knowledge_sync.import_bundle("/nonexistent/vet_patch.zip")


def test_knowledge_cli_check_prints_json(monkeypatch, capsys):
    monkeypatch.setattr(knowledge_sync, "check",
                        lambda settings=None: {"available": True, "version": "v2"})
    assert knowledge_sync._cli(["check"]) == 0
    assert json.loads(capsys.readouterr().out)["version"] == "v2"


def test_knowledge_cli_reports_errors(monkeypatch, capsys):
    def boom(settings=None):
        raise knowledge_sync.KnowledgeSyncError("no manifest URL")
    monkeypatch.setattr(knowledge_sync, "check", boom)
    assert knowledge_sync._cli(["check"]) == 1
    assert "no manifest URL" in capsys.readouterr().err
