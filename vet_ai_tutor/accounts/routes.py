"""HTTP routes for local accounts, study records, classes and sync status.

The routes are deliberately thin: all authorisation, policy and audit rules live
in :mod:`vet_ai_tutor.accounts.service`.  The browser only ever receives the
opaque session token in an HTTP-only cookie; it never sees password hashes,
TOTP secrets, peppers or sync tokens.
"""
from __future__ import annotations

import time
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

from vet_ai_tutor.accounts.service import (
    AccountService,
    AuthError,
    get_account_service,
    public_user,
)
from vet_ai_tutor.config import Settings, get_settings

router = APIRouter(tags=["accounts"])

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


# ---------------------------------------------------------------------------
# dependencies
# ---------------------------------------------------------------------------
def account_service() -> AccountService:
    return get_account_service(get_settings())


def _cookie_name(settings: Settings) -> str:
    return settings.auth_cookie_name


def session_token(request: Request) -> Optional[str]:
    return request.cookies.get(_cookie_name(get_settings()))


def optional_user(request: Request) -> Optional[dict]:
    """Return the signed-in user, or ``None``.  Never creates a database."""
    token = session_token(request)
    if not token:
        return None
    return account_service().current_user(token)


def require_user(user: Optional[dict] = Depends(optional_user)) -> dict:
    if not user:
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    return user


def require_when_configured(
    request: Request,
    user: Optional[dict] = Depends(optional_user),
    svc: AccountService = Depends(account_service),
) -> Optional[dict]:
    """Require a session only when accounts exist (``VET_AUTH_MODE=required``
    or ``auto`` with users).  Keeps single-user installs anonymous."""
    if user is None and svc.auth_required():
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    return user


# ---------------------------------------------------------------------------
# request helpers
# ---------------------------------------------------------------------------
def _http_error(exc: AuthError) -> HTTPException:
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
    return HTTPException(status_code=exc.status_code, detail=exc.message, headers=headers)


def call(fn, /, *args, **kwargs):
    """Run a service call and translate domain errors into HTTP responses."""
    try:
        return fn(*args, **kwargs)
    except AuthError as exc:
        raise _http_error(exc) from None


def check_origin(request: Request) -> None:
    """Reject cross-site browser writes (defence in depth with SameSite=Lax)."""
    if request.method in _SAFE_METHODS:
        return
    origin = request.headers.get("origin")
    if not origin:
        return  # curl / native client
    host = request.headers.get("host", "")
    allowed = {f"{request.url.scheme}://{host}"}
    settings = get_settings()
    if settings.cors_origins:
        allowed |= {origin_.strip() for origin_ in settings.cors_origins.split(",") if origin_.strip()}
    normalised = {item.rstrip("/") for item in allowed}
    if origin.rstrip("/") not in normalised:
        raise HTTPException(status_code=403, detail="Cross-origin request blocked.")


def _secure_cookie(request: Request, settings: Settings) -> bool:
    mode = settings.auth_cookie_secure
    if mode == "always":
        return True
    if mode == "never":
        return False
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    return request.url.scheme == "https" or forwarded == "https"


def _set_session_cookie(response: Response, request: Request, token: str, max_age: int) -> None:
    settings = get_settings()
    response.set_cookie(
        _cookie_name(settings), token,
        max_age=max_age, httponly=True, samesite="lax",
        secure=_secure_cookie(request, settings), path="/",
    )


def _clear_session_cookie(response: Response) -> None:
    settings = get_settings()
    response.delete_cookie(_cookie_name(settings), path="/")


def _client(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _device_id(svc: AccountService, user: dict) -> Optional[str]:
    enrollment = svc.sync_enrollment(user["id"])
    return enrollment.get("device_id") if enrollment else None


def _enqueue(svc: AccountService, user: dict) -> bool:
    """Only locally enrolled accounts have anywhere to send their records."""
    return svc.is_sync_enrolled(user["id"])


# ---------------------------------------------------------------------------
# payload models
# ---------------------------------------------------------------------------
class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=1024)
    username: str = Field("", max_length=64)
    display_name: str = Field("", max_length=80)
    invite_token: str = Field("", max_length=512)


class TokenRequest(BaseModel):
    token: str = Field(min_length=1, max_length=512)


class LoginRequest(BaseModel):
    identifier: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=1024)
    totp_code: str = Field("", max_length=16)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=1024)
    new_password: str = Field(min_length=1, max_length=1024)


class RecoveryRequest(BaseModel):
    identifier: str = Field(min_length=1, max_length=254)


class RecoveryConfirmRequest(BaseModel):
    token: str = Field(min_length=1, max_length=512)
    new_password: str = Field(min_length=1, max_length=1024)


class ChatSyncRequest(BaseModel):
    enabled: bool


class BookmarkRequest(BaseModel):
    question_id: str = Field(min_length=1, max_length=64)
    note: str = Field("", max_length=500)


class RoleRequest(BaseModel):
    role: str = Field(min_length=1, max_length=16)


class InviteRequest(BaseModel):
    role: str = Field(min_length=1, max_length=16)
    class_id: Optional[str] = Field(None, max_length=64)


class ClassRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class ClassMemberRequest(BaseModel):
    identifier: str = Field(min_length=1, max_length=254)


class DeviceRequest(BaseModel):
    name: str = Field("Sync device", max_length=100)


class EnrollRequest(BaseModel):
    identifier: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=1024)
    totp_code: str = Field("", max_length=16)
    device_name: str = Field("Sync device", max_length=100)


class SyncEventIn(BaseModel):
    id: str = Field(min_length=8, max_length=64)
    type: str = Field(min_length=1, max_length=32)
    schema_version: int = Field(1, ge=1, le=100)
    occurred_at: str = Field("", max_length=40)
    payload: dict = Field(default_factory=dict)


class SyncBatch(BaseModel):
    events: list[SyncEventIn] = Field(default_factory=list, max_length=500)


# ---------------------------------------------------------------------------
# authentication
# ---------------------------------------------------------------------------
@router.post("/auth/register", dependencies=[Depends(check_origin)])
def register(payload: RegisterRequest, request: Request):
    svc = account_service()
    return call(svc.register, email=payload.email, password=payload.password,
                username=payload.username, display_name=payload.display_name,
                invite_token=payload.invite_token, client=_client(request))


@router.post("/auth/verify", dependencies=[Depends(check_origin)])
def verify_email(payload: TokenRequest):
    return {"user": public_user(call(account_service().verify_email, payload.token))}


@router.post("/auth/resend", dependencies=[Depends(check_origin)])
def resend_verification(payload: RecoveryRequest):
    return call(account_service().resend_verification, payload.identifier)


@router.post("/auth/login", dependencies=[Depends(check_origin)])
def login(payload: LoginRequest, request: Request, response: Response):
    svc = account_service()
    result = call(svc.login, identifier=payload.identifier, password=payload.password,
                  totp_code=payload.totp_code, client=_client(request))
    max_age = max(0, int(result["expires_at"] - time.time()))
    _set_session_cookie(response, request, result["token"], max_age)
    return {"user": result["user"], "expires_at": result["expires_at"]}


@router.post("/auth/logout", dependencies=[Depends(check_origin)])
def logout(request: Request, response: Response):
    token = session_token(request)
    if token:
        call(account_service().logout, token)
    _clear_session_cookie(response)
    return {"ok": True}


@router.get("/auth/me")
def me(user: Optional[dict] = Depends(optional_user),
       svc: AccountService = Depends(account_service)):
    return {
        "user": public_user(user),
        "auth_required": svc.auth_required(),
        "chat_sync": svc.chat_sync_enabled(user["id"]) if user else False,
        "sync_enrolled": svc.is_sync_enrolled(user["id"]) if user else False,
    }


@router.post("/auth/change-password", dependencies=[Depends(check_origin)])
def change_password(payload: ChangePasswordRequest, request: Request, response: Response,
                    user: dict = Depends(require_user)):
    call(account_service().change_password, user["id"], payload.current_password,
         payload.new_password)
    _clear_session_cookie(response)
    return {"ok": True, "message": "Password changed. Sign in again."}


@router.post("/auth/recovery/request", dependencies=[Depends(check_origin)])
def recovery_request(payload: RecoveryRequest, request: Request):
    return call(account_service().request_recovery, payload.identifier, client=_client(request))


@router.post("/auth/recovery/confirm", dependencies=[Depends(check_origin)])
def recovery_confirm(payload: RecoveryConfirmRequest):
    return call(account_service().confirm_recovery, payload.token, payload.new_password)


# ---------------------------------------------------------------------------
# account: preferences, devices, data
# ---------------------------------------------------------------------------
@router.get("/account/preferences")
def preferences(user: dict = Depends(require_user),
                svc: AccountService = Depends(account_service)):
    return {"chat_sync": svc.chat_sync_enabled(user["id"]),
            "sync_enrolled": svc.is_sync_enrolled(user["id"])}


@router.post("/account/preferences", dependencies=[Depends(check_origin)])
def set_preferences(payload: ChatSyncRequest, user: dict = Depends(require_user),
                    svc: AccountService = Depends(account_service)):
    return {"chat_sync": call(svc.set_chat_sync, user["id"], payload.enabled),
            "sync_enrolled": svc.is_sync_enrolled(user["id"])}


@router.get("/account/export")
def export_account_data(user: dict = Depends(require_user),
                        svc: AccountService = Depends(account_service)):
    data = svc.store.export_user_data(user["id"])
    if data is None:
        raise HTTPException(status_code=404, detail="Account data was not found.")
    return data


@router.post("/account/devices", dependencies=[Depends(check_origin)])
def enroll_device(payload: DeviceRequest, user: dict = Depends(require_user),
                  svc: AccountService = Depends(account_service)):
    """Mint a sync device token for the signed-in user (shown once)."""
    return call(svc.create_sync_device, user, payload.name)


@router.get("/account/devices")
def devices(user: dict = Depends(require_user), svc: AccountService = Depends(account_service)):
    return {"devices": svc.store.list_devices(user["id"])}


@router.post("/account/devices/{device_id}/revoke", dependencies=[Depends(check_origin)])
def revoke_device(device_id: str, user: dict = Depends(require_user),
                  svc: AccountService = Depends(account_service)):
    return {"revoked": call(svc.revoke_device, user, device_id)}


@router.delete("/account", dependencies=[Depends(check_origin)])
def delete_account(response: Response, delete_account: bool = False,
                   user: dict = Depends(require_user),
                   svc: AccountService = Depends(account_service)):
    counts = call(svc.delete_data, user, None, delete_account)
    if delete_account:
        _clear_session_cookie(response)
    return {"deleted": counts}


# ---------------------------------------------------------------------------
# bookmarks and records
# ---------------------------------------------------------------------------
@router.get("/bookmarks")
def list_bookmarks(user: dict = Depends(require_user),
                   svc: AccountService = Depends(account_service)):
    return {"bookmarks": svc.store.list_bookmarks(user["id"])}


@router.post("/bookmarks", dependencies=[Depends(check_origin)])
def add_bookmark(payload: BookmarkRequest, user: dict = Depends(require_user),
                 svc: AccountService = Depends(account_service)):
    return call(svc.store.add_bookmark, user_id=user["id"], device_id=_device_id(svc, user),
                question_id=payload.question_id, note=payload.note,
                enqueue=_enqueue(svc, user))


@router.delete("/bookmarks/{question_id}", dependencies=[Depends(check_origin)])
def remove_bookmark(question_id: str, user: dict = Depends(require_user),
                    svc: AccountService = Depends(account_service)):
    return {"removed": call(svc.store.remove_bookmark, user_id=user["id"],
                            device_id=_device_id(svc, user), question_id=question_id,
                            enqueue=_enqueue(svc, user))}


@router.get("/records/summary")
def my_records(user: dict = Depends(require_user),
               svc: AccountService = Depends(account_service)):
    return {"summary": svc.store.quiz_summary(user["id"]),
            "bookmarks": svc.store.list_bookmarks(user["id"])}


@router.get("/students/{student_id}/records")
def student_records(student_id: str, user: dict = Depends(require_user),
                    svc: AccountService = Depends(account_service)):
    """Quiz history and bookmarks for a student you are allowed to see.

    Instructors only see students enrolled in their own classes.  Chat history
    is intentionally not exposed here: it is private unless the student opts in
    to sync, and even then it is not shared with staff automatically.
    """
    call(svc.require_student_access, user, student_id)
    target = svc.store.get_user(student_id)
    if not target:
        raise HTTPException(status_code=404, detail="No such student.")
    return {
        "student": public_user(target),
        "summary": svc.store.quiz_summary(student_id),
        "attempts": svc.store.list_quiz_attempts(student_id),
        "bookmarks": svc.store.list_bookmarks(student_id),
    }


# ---------------------------------------------------------------------------
# classes (instructors and administrators)
# ---------------------------------------------------------------------------
@router.get("/classes")
def list_classes(user: dict = Depends(require_user),
                 svc: AccountService = Depends(account_service)):
    return {"classes": call(svc.list_classes, user)}


@router.post("/classes", dependencies=[Depends(check_origin)])
def create_class(payload: ClassRequest, user: dict = Depends(require_user),
                 svc: AccountService = Depends(account_service)):
    return {"class": call(svc.create_class, user, payload.name)}


@router.get("/classes/{class_id}/members")
def class_members(class_id: str, user: dict = Depends(require_user),
                  svc: AccountService = Depends(account_service)):
    return {"members": call(svc.class_members, user, class_id)}


@router.post("/classes/{class_id}/members", dependencies=[Depends(check_origin)])
def add_member(class_id: str, payload: ClassMemberRequest,
               user: dict = Depends(require_user),
               svc: AccountService = Depends(account_service)):
    return call(svc.add_class_member, user, class_id, payload.identifier)


@router.delete("/classes/{class_id}/members/{student_id}",
               dependencies=[Depends(check_origin)])
def remove_member(class_id: str, student_id: str, user: dict = Depends(require_user),
                  svc: AccountService = Depends(account_service)):
    return {"removed": call(svc.remove_class_member, user, class_id, student_id)}


# ---------------------------------------------------------------------------
# administration
# ---------------------------------------------------------------------------
@router.get("/admin/users")
def admin_users(actor: dict = Depends(require_user)):
    call(account_service().require_admin, actor)
    users = []
    for record in account_service().store.list_users():
        item = public_user(record) or {}
        item["disabled"] = bool(record.get("disabled"))
        users.append(item)
    return {"users": users}


@router.post("/admin/users/{user_id}/role", dependencies=[Depends(check_origin)])
def admin_set_role(user_id: str, payload: RoleRequest, actor: dict = Depends(require_user),
                   svc: AccountService = Depends(account_service)):
    return call(svc.set_role, actor, user_id, payload.role)


@router.post("/admin/invites", dependencies=[Depends(check_origin)])
def admin_invite(payload: InviteRequest, actor: dict = Depends(require_user),
                 svc: AccountService = Depends(account_service)):
    # The plaintext invite token is returned exactly once; the client must hand
    # it to the invitee out of band.
    return call(svc.create_invite, actor, role=payload.role, class_id=payload.class_id)


@router.get("/admin/pending")
def admin_pending(actor: dict = Depends(require_user),
                  svc: AccountService = Depends(account_service)):
    """Sign-ups waiting for verification and open password-recovery requests."""
    return call(svc.pending_accounts, actor)


@router.post("/admin/users/{user_id}/verify", dependencies=[Depends(check_origin)])
def admin_verify_user(user_id: str, actor: dict = Depends(require_user),
                      svc: AccountService = Depends(account_service)):
    return call(svc.admin_verify_user, actor, user_id)


@router.post("/admin/users/{user_id}/reset-code", dependencies=[Depends(check_origin)])
def admin_reset_code(user_id: str, actor: dict = Depends(require_user),
                     svc: AccountService = Depends(account_service)):
    # The code is returned exactly once, to the administrator, who hands it to
    # the user in person. It is never logged.
    return call(svc.admin_issue_reset_code, actor, user_id)


@router.get("/admin/audit")
def admin_audit(limit: int = 50, actor: dict = Depends(require_user),
                svc: AccountService = Depends(account_service)):
    call(svc.require_admin, actor)
    return {"entries": svc.store.recent_audit(max(1, min(limit, 500)))}


@router.delete("/admin/users/{user_id}/data", dependencies=[Depends(check_origin)])
def admin_delete_user_data(user_id: str, delete_account: bool = False,
                           actor: dict = Depends(require_user),
                           svc: AccountService = Depends(account_service)):
    return {"deleted": call(svc.delete_data, actor, user_id, delete_account)}


# ---------------------------------------------------------------------------
# device-facing sync API (bearer device token, never a user password)
# ---------------------------------------------------------------------------
def device_auth(authorization: str = Header(default="")) -> dict:
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="A device token is required.")
    token = authorization[7:].strip()
    device = account_service().device_from_token(token)
    if not device:
        raise HTTPException(status_code=401, detail="That device token is invalid or revoked.")
    return device


@router.post("/sync/enroll")
def sync_enroll(payload: EnrollRequest, request: Request):
    """Exchange a user's server password for a long-lived device token.

    This is called by the *local app backend* (or the ``python -m
    vet_ai_tutor.sync`` CLI), never by the student's browser.  The password is
    verified, used once to mint a device token, and not stored anywhere.
    """
    svc = account_service()
    result = call(svc.login, identifier=payload.identifier, password=payload.password,
                  totp_code=payload.totp_code, client=_client(request))
    try:
        created = call(svc.create_sync_device,
                       svc.store.get_user(result["user"]["id"]), payload.device_name)
    finally:
        # The one-off login session is not needed after minting the device.
        svc.logout(result["token"])
    return {"server_user_id": result["user"]["id"], **created}


@router.get("/sync/ping")
def sync_ping(device: dict = Depends(device_auth)):
    return {"ok": True, "device_id": device["id"], "user_id": device["user_id"],
            "server_time": time.time()}


@router.post("/sync/events")
def sync_events(batch: SyncBatch, device: dict = Depends(device_auth),
                svc: AccountService = Depends(account_service)):
    accepted = duplicates = 0
    errors: list[str] = []
    for event in batch.events:
        try:
            stored = svc.store.apply_synced_event(
                user_id=device["user_id"], device_id=device["id"], event=event.model_dump())
        except ValueError as exc:
            errors.append(f"{event.id}: {exc}")
            continue
        if stored:
            accepted += 1
        else:
            duplicates += 1
    return {"accepted": accepted, "duplicates": duplicates, "errors": errors[:50]}


# ---------------------------------------------------------------------------
# sync status (local queue; never exposes server credentials)
# ---------------------------------------------------------------------------
@router.get("/sync/status")
def sync_status(user: dict = Depends(require_user),
                svc: AccountService = Depends(account_service)):
    settings = svc.settings
    enrollment = svc.sync_enrollment(user["id"])
    return {
        "enrolled": bool(enrollment),
        "device_id": enrollment.get("device_id") if enrollment else None,
        "device_name": enrollment.get("device_name") if enrollment else None,
        "server_user_id": enrollment.get("server_user_id") if enrollment else None,
        "enrolled_at": enrollment.get("enrolled_at") if enrollment else None,
        "sync_enabled": settings.sync_enabled,
        "server_configured": bool(settings.sync_url),
        "chat_sync_enabled": svc.chat_sync_enabled(user["id"]),
        "outbox": svc.store.outbox_stats(user["id"]),
    }


@router.post("/sync/now", dependencies=[Depends(check_origin)])
def sync_now(user: dict = Depends(require_user),
             svc: AccountService = Depends(account_service)):
    svc.store.force_retry_now()
    try:
        from vet_ai_tutor.sync.worker import run_once
        result = run_once(svc, user_id=user["id"])
    except Exception as exc:  # sync is best-effort and must never block the app
        return {"ok": False, "detail": str(exc),
                "outbox": svc.store.outbox_stats(user["id"])}
    return {"ok": True, "result": result, "outbox": svc.store.outbox_stats(user["id"])}
