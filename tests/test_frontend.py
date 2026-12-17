"""Contract tests for the account UI in static/chat.html.

The frontend is plain HTML with an inline script, so these tests check the
markup/script contract plus the real HTTP account flows it drives. They never
load a browser.
"""
import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vet_ai_tutor import api, config
from vet_ai_tutor.accounts import routes as account_routes
from vet_ai_tutor.accounts import security
from vet_ai_tutor.accounts.service import AccountService, reset_account_services
from vet_ai_tutor.accounts.store import LocalStore

CHAT_HTML = Path(__file__).resolve().parent.parent / "static" / "chat.html"

# The complete set of account endpoints the UI is allowed to call.
ALLOWED_AUTH_ROUTES = {
    "/auth/me",
    "/auth/register",
    "/auth/verify",
    "/auth/resend",
    "/auth/login",
    "/auth/logout",
    "/auth/recovery/request",
    "/auth/recovery/confirm",
}

PASSWORD = "a sufficiently long password"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in [n for n in os.environ if n.startswith("VET_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def settings(tmp_path):
    return config.load_settings(
        env_file=None,
        local_state_db=str(tmp_path / "state.db"),
        sync_device_token_file=str(tmp_path / "state" / "sync_token"),
        auth_mode="required",
        auth_cookie_secure="never",
    )


@pytest.fixture
def client(settings, monkeypatch):
    reset_account_services()
    monkeypatch.setattr(account_routes, "get_settings", lambda: settings)
    try:
        yield TestClient(api.app)
    finally:
        reset_account_services()


def _register(client, email="student@example.org", password=PASSWORD, **extra):
    payload = {"email": email, "password": password, **extra}
    return client.post("/auth/register", json=payload)


def _admin(settings):
    """The offline administrator (created once per test database)."""
    svc = AccountService(LocalStore(settings.local_state_db), settings)
    admin = svc.store.get_user_by_username("admin")
    if admin is None:
        svc.bootstrap_admin(email="admin@example.org", username="admin", password=PASSWORD)
        admin = svc.store.get_user_by_username("admin")
    return svc, admin


def _admin_verify(settings, email):
    """Verify an account the way an offline install does: an administrator vouches."""
    svc, admin = _admin(settings)
    user = svc.store.get_user_by_email(email)
    svc.admin_verify_user(admin, user["id"])


def _verified_account(client, email="student@example.org"):
    reg = _register(client, email=email)
    assert reg.status_code == 200, reg.text
    _admin_verify(account_routes.get_settings(), email)
    return reg.json()


# ---------------------------------------------------------------------------
# markup / script contract
# ---------------------------------------------------------------------------

def test_auth_markup_contains_all_required_forms_and_ids():
    html = CHAT_HTML.read_text()
    for form_id in (
        "form-login",
        "form-register",
        "form-verify",
        "form-recovery-request",
        "form-recovery-confirm",
    ):
        assert f'id="{form_id}"' in html
    for field_id in (
        "loginIdentifier",
        "loginPassword",
        "loginTotp",
        "registerEmail",
        "registerPassword",
        "registerInvite",
        "verifyToken",
        "verifyIdentifier",
        "recoveryIdentifier",
        "recoveryToken",
        "recoveryPassword",
        "authOverlay",
        "authBanner",
    ):
        assert f'id="{field_id}"' in html


def test_frontend_only_calls_the_documented_auth_routes():
    html = CHAT_HTML.read_text()
    used = set(re.findall(r"/auth/[a-z][a-z/-]*", html))
    assert used <= ALLOWED_AUTH_ROUTES, used - ALLOWED_AUTH_ROUTES
    # Every documented route the UI needs is actually present.
    assert {"/auth/me", "/auth/login", "/auth/register", "/auth/verify",
            "/auth/resend", "/auth/logout", "/auth/recovery/request",
            "/auth/recovery/confirm"} <= used


def test_auth_requests_send_same_origin_credentials():
    html = CHAT_HTML.read_text()
    assert "credentials: 'same-origin'" in html
    # The auth helper is the single place that adds credentials for JSON calls.
    assert "async function apiJson(" in html


def test_registration_cannot_choose_a_role():
    html = CHAT_HTML.read_text()
    assert 'name="role"' not in html
    script = re.findall(r"<script>(.*?)</script>", html, re.S)[-1]
    assert "body.role" not in script
    assert "role:" not in script  # never added to a request body


def test_tokens_are_not_written_to_browser_storage():
    html = CHAT_HTML.read_text()
    # sessionStorage is used only for the per-tab conversation id.
    storage_writes = re.findall(r"(?:local|session)Storage\.setItem\(([^\n]*)", html)
    assert storage_writes, "expected the tab session id write"
    for write in storage_writes:
        assert "vetSessionId" in write
        assert not re.search(r"password|token|secret|invite", write, re.I)
    assert not re.search(r"localStorage\s*[.\[]", html)


def test_ui_detects_totp_and_missing_email_delivery():
    html = CHAT_HTML.read_text()
    # Administrator TOTP is revealed from the API's error, not a client guess.
    assert "/authenticator code/i.test(detail)" in html
    # Registration must not claim an email was sent when none was.
    assert "no email delivery configured" in html
    # Offline installs: an administrator verifies accounts and issues reset codes.
    assert "verification_by_admin" in html and "recovery_by_admin" in html
    assert "/admin/pending" in html and "Pending accounts" in html
    # Tokens are never echoed by the server; email links still fill the forms.
    assert "data.verification_token" not in html and "data.recovery_token" not in html
    assert "get('verify_token')" in html and "get('recovery_token')" in html
    assert "history.replaceState(null" in html


def test_chat_restores_transcript_from_history_after_authentication():
    html = CHAT_HTML.read_text()
    script = re.findall(r"<script>(.*?)</script>", html, re.S)[-1]
    assert "async function restoreChatHistory()" in script
    assert "/history?session_id=${encodeURIComponent(SESSION_ID)}" in script
    assert "await restoreChatHistory();" in script


def test_user_supplied_values_are_rendered_as_text():
    html = CHAT_HTML.read_text()
    script = re.findall(r"<script>(.*?)</script>", html, re.S)[-1]
    # The account chip is built with textContent, never interpolated HTML.
    assert "name.textContent = user.display_name" in script
    assert "badge.textContent = role" in script


# ---------------------------------------------------------------------------
# HTTP account flows
# ---------------------------------------------------------------------------

def test_me_is_anonymous_when_not_signed_in(client):
    body = client.get("/auth/me").json()
    assert body["user"] is None
    assert body["auth_required"] is True


def test_authenticated_account_export_contains_records_but_no_secrets(client):
    assert client.get("/account/export").status_code == 401
    registration = _verified_account(client)
    login = client.post("/auth/login", json={
        "identifier": registration["user"]["email"], "password": PASSWORD,
    })
    assert login.status_code == 200
    user = login.json()["user"]
    store = account_routes.account_service().store
    store.record_quiz_attempt(user_id=user["id"], device_id=None,
                              question_id="q1", choice=0, correct=True,
                              enqueue=False)
    store.add_chat_message(user_id=user["id"], device_id=None,
                           session_id="tab-12345678", role="user",
                           content="Private question", sync=False)

    response = client.get("/account/export")
    assert response.status_code == 200
    export = response.json()
    assert export["account"]["email"] == user["email"]
    assert export["quiz_attempts"][0]["question_id"] == "q1"
    assert export["chat_messages"][0]["content"] == "Private question"
    assert "password_hash" not in response.text and "totp_secret" not in response.text


def test_register_verify_login_and_logout(client, settings):
    reg = _register(client)
    assert reg.status_code == 200
    data = reg.json()
    assert data["verification_required"] is True
    assert data["verification_by_admin"] is True
    assert "verification_token" not in data
    assert data["user"]["role"] == "student"
    assert data["user"]["email"] == "student@example.org"

    early = client.post("/auth/login",
                        json={"identifier": "student@example.org", "password": PASSWORD})
    assert early.status_code == 403
    assert early.json()["detail"] == "Your account is waiting for an administrator to verify it."

    # The administrator signs in (with an authenticator code) and verifies the
    # account from the pending list.
    svc, admin = _admin(settings)
    admin_login = client.post("/auth/login", json={
        "identifier": "admin", "password": PASSWORD,
        "totp_code": security.totp_at(admin["totp_secret"])})
    assert admin_login.status_code == 200, admin_login.text
    pending = client.get("/admin/pending").json()
    student_id = next(u["id"] for u in pending["unverified"] if u["email"] == "student@example.org")
    verified = client.post(f"/admin/users/{student_id}/verify")
    assert verified.status_code == 200
    assert verified.json()["user"]["email_verified"]
    assert client.get("/admin/pending").json()["unverified"] == []
    assert client.post("/auth/logout").status_code == 200

    login = client.post("/auth/login",
                        json={"identifier": "student@example.org", "password": PASSWORD})
    assert login.status_code == 200
    assert login.json()["user"]["role"] == "student"
    assert "httponly" in login.headers["set-cookie"].lower()

    me = client.get("/auth/me").json()
    assert me["user"]["email"] == "student@example.org"
    assert me["auth_required"] is True

    assert client.post("/auth/logout").status_code == 200
    assert client.get("/auth/me").json()["user"] is None


def test_login_failure_is_generic(client):
    _verified_account(client)
    res = client.post("/auth/login",
                      json={"identifier": "student@example.org", "password": "wrong but long"})
    assert res.status_code == 401
    assert res.json()["detail"] == "Invalid email, username, or password."


def test_registration_role_field_is_ignored(client):
    reg = _register(client, role="admin")
    assert reg.status_code == 200
    assert reg.json()["user"]["role"] == "student"


def test_user_cannot_revoke_another_users_device(client):
    _register(client, email="alice@example.org")
    _admin_verify(account_routes.get_settings(), "alice@example.org")
    client.post("/auth/login", json={"identifier": "alice@example.org", "password": PASSWORD})
    device = client.post("/account/devices", json={"name": "Alice's laptop"})
    assert device.status_code == 200
    device_id = device.json()["device"]["id"]
    client.post("/auth/logout")

    _register(client, email="bob@example.org")
    _admin_verify(account_routes.get_settings(), "bob@example.org")
    client.post("/auth/login", json={"identifier": "bob@example.org", "password": PASSWORD})
    response = client.post(f"/account/devices/{device_id}/revoke")

    assert response.status_code == 403


def test_invite_token_must_be_valid(client):
    res = _register(client, invite_token="not-a-real-invite")
    assert res.status_code == 400
    assert "invitation" in res.json()["detail"].lower()


def test_resend_points_offline_users_to_an_administrator(client):
    reg = _register(client)
    assert reg.status_code == 200
    res = client.post("/auth/resend", json={"identifier": "student@example.org"})
    assert res.status_code == 200
    # The server never claims to have emailed and never echoes a token.
    assert res.json()["verification_by_admin"] is True
    assert "verification_token" not in res.json()


def test_recovery_flow_with_admin_reset_code(client, settings):
    _verified_account(client)
    req = client.post("/auth/recovery/request", json={"identifier": "student@example.org"})
    assert req.status_code == 200
    assert req.json()["recovery_by_admin"] is True
    assert "recovery_token" not in req.json()

    # The request shows up for the administrator, who issues a one-time code.
    svc, admin = _admin(settings)
    pending = svc.pending_accounts(admin)["recovery_requests"]
    assert [u["email"] for u in pending] == ["student@example.org"]
    token = svc.admin_issue_reset_code(admin, pending[0]["id"])["reset_code"]

    new_password = "a completely different password"
    confirm = client.post("/auth/recovery/confirm",
                          json={"token": token, "new_password": new_password})
    assert confirm.status_code == 200

    old = client.post("/auth/login",
                      json={"identifier": "student@example.org", "password": PASSWORD})
    assert old.status_code == 401
    new = client.post("/auth/login",
                      json={"identifier": "student@example.org", "password": new_password})
    assert new.status_code == 200


def test_admin_login_reports_totp_requirement(client, settings):
    svc = AccountService(LocalStore(settings.local_state_db), settings)
    secret = security.new_totp_secret()
    try:
        svc.store.create_user(
            email="admin@example.org",
            username="admin",
            password_hash=security.hash_password(PASSWORD),
            role="admin",
            email_verified=True,
            totp_secret=secret,
        )
    finally:
        svc.store.close()

    missing = client.post("/auth/login",
                          json={"identifier": "admin@example.org", "password": PASSWORD})
    assert missing.status_code == 401
    assert missing.json()["detail"] == "Enter a valid authenticator code."

    with_code = client.post(
        "/auth/login",
        json={
            "identifier": "admin@example.org",
            "password": PASSWORD,
            "totp_code": security.totp_at(secret),
        },
    )
    assert with_code.status_code == 200
    assert with_code.json()["user"]["role"] == "admin"
