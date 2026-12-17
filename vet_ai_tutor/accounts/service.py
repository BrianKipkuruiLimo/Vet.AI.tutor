"""Account, session, role and study-record service for the local app.

The local account database is the source of truth for offline use. No cloud
service is consulted to sign in: credentials are verified against the local
Argon2id hash, and sessions are opaque random tokens whose digests are stored.
"""
from __future__ import annotations

import os
import secrets
import time
import logging
from typing import Any, Optional, Protocol

from vet_ai_tutor.accounts.email import EmailDeliveryError, NodemailerEmailDelivery, SMTPEmailDelivery
from vet_ai_tutor.accounts import security
from vet_ai_tutor.accounts.store import ConflictError, LocalStore
from vet_ai_tutor.config import Settings, get_settings

VERIFICATION_TTL = 24 * 60 * 60
RECOVERY_TTL = 30 * 60
INVITE_TTL = 7 * 24 * 60 * 60
LOGIN_LIMIT = 5
LOGIN_WINDOW = 5 * 60
LOGIN_BLOCK = 5 * 60
RECOVERY_LIMIT = 3
RECOVERY_WINDOW = 60 * 60
RECOVERY_BLOCK = 15 * 60

ADMIN_RESET_TTL = 24 * 60 * 60
ADMIN_VERIFICATION_MESSAGE = (
    "Account created. Ask an administrator of this computer to verify it, then sign in.")
ADMIN_RECOVERY_MESSAGE = (
    "If that account exists, ask an administrator of this computer for a reset code.")

# Spend roughly the same work on an unknown identifier as on a real one.
_DUMMY_HASH = security.hash_password("not-a-real-password-for-timing")
logger = logging.getLogger(__name__)


class EmailDelivery(Protocol):
    def send_verification(self, recipient: str, token: str) -> None: ...

    def send_recovery(self, recipient: str, token: str) -> None: ...


class AuthError(Exception):
    """An authentication or authorization failure safe to show to a client."""

    def __init__(self, message: str, status_code: int = 401, retry_after: int = 0):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after


def public_user(user: Optional[dict]) -> Optional[dict]:
    if not user:
        return None
    return {key: user.get(key) for key in (
        "id", "email", "username", "display_name", "role", "email_verified", "created_at")}


class AccountService:
    def __init__(self, store: LocalStore, settings: Optional[Settings] = None,
                 email_delivery: Optional[EmailDelivery] = None):
        self.store = store
        self.settings = settings or get_settings()
        self.email_delivery = email_delivery
        if self.email_delivery is None and self.settings.email_delivery == "smtp":
            self.email_delivery = SMTPEmailDelivery(self.settings)
        elif self.email_delivery is None and self.settings.email_delivery == "nodemailer":
            self.email_delivery = NodemailerEmailDelivery(self.settings)

    # -- configuration / mode ----------------------------------------------
    @property
    def verification_by_admin(self) -> bool:
        """True offline ("local" or "disabled" delivery): an administrator vouches
        for new accounts and hands out reset codes in person instead of email."""
        return self.email_delivery is None

    @property
    def auth_mode(self) -> str:
        return self.settings.auth_mode

    def has_accounts(self) -> bool:
        # Avoid creating a database merely to answer "is auth on?" for a fresh
        # single-user install (existing anonymous behaviour stays unchanged).
        if not os.path.exists(self.store.path):
            return False
        return self.store.count_users() > 0

    def auth_required(self) -> bool:
        if self.auth_mode == "required":
            return True
        return self.auth_mode == "auto" and self.has_accounts()

    # -- token pepper -------------------------------------------------------
    def _pepper(self) -> str:
        pepper = self.store.get_meta("token_pepper")
        if not pepper:
            pepper = secrets.token_urlsafe(32)
            self.store.set_meta("token_pepper", pepper)
        return pepper

    def digest(self, token: str) -> str:
        return security.token_digest(token, self._pepper())

    # -- registration / verification ---------------------------------------
    def register(self, *, email: str, password: str, username: str = "",
                 display_name: str = "", invite_token: str = "",
                 client: str = "") -> dict:
        email = security.normalize_email(email)
        username = security.normalize_username(username) or email.partition("@")[0]
        problems = []
        if not security.valid_email(email):
            problems.append("Enter a valid email address.")
        problems += security.validate_username(username)
        problems += security.validate_password(
            password, email=email, username=username,
            min_length=self.settings.min_password_length)
        if problems:
            raise AuthError(" ".join(problems), status_code=422)

        role = "student"
        invite = None
        if invite_token:
            invite = self.store.consume_invite(self.digest(invite_token))
            if invite is None:
                raise AuthError("That invitation is invalid or has expired.", status_code=400)
            role = invite["role"]

        try:
            user = self.store.create_user(
                email=email, username=username, password_hash=security.hash_password(password),
                role=role, display_name=display_name.strip()[:80] or username,
            )
        except ConflictError as exc:
            raise AuthError(str(exc), status_code=409) from None

        if invite and invite.get("class_id") and role == "student":
            self.store.add_class_member(invite["class_id"], user["id"])
        elif invite and invite.get("class_id") and role == "instructor":
            # An instructor invitation may name the class they will own.
            with self.store.transaction() as conn:
                conn.execute("UPDATE classes SET instructor_id = ? WHERE id = ?",
                             (user["id"], invite["class_id"]))

        verification_token = self._issue_verification(user["id"])
        self.store.audit(user["id"], "user.register", user["id"], role)
        if self.email_delivery:
            try:
                self.email_delivery.send_verification(email, verification_token)
            except EmailDeliveryError as exc:
                logger.exception("Verification delivery failed for user %s", user["id"])
                raise AuthError(
                    "Verification email delivery is temporarily unavailable.", status_code=503,
                ) from exc
        result: dict[str, Any] = {
            "user": public_user(self.store.get_user(user["id"])),
            "verification_required": True,
            "email_delivery_configured": self.email_delivery is not None,
            "verification_by_admin": self.verification_by_admin,
        }
        if self.verification_by_admin:
            result["message"] = ADMIN_VERIFICATION_MESSAGE
        return result

    def _issue_verification(self, user_id: str) -> str:
        token = security.new_token()
        self.store.create_single_use_token(
            user_id, "verify_email", self.digest(token), time.time() + VERIFICATION_TTL)
        return token

    def verify_email(self, token: str) -> dict:
        user_id = self.store.consume_single_use_token("verify_email", self.digest(token))
        if not user_id:
            raise AuthError("That verification link is invalid or has expired.", status_code=400)
        self.store.update_user(user_id, email_verified=1)
        self.store.audit(user_id, "user.verify_email", user_id)
        return {"user": public_user(self.store.get_user(user_id))}

    def resend_verification(self, identifier: str) -> dict:
        user = self._find_identifier(identifier)
        result: dict = {"message": "If that account needs verification, a message has been sent."}
        if user and not user["email_verified"] and not user["disabled"]:
            if self.email_delivery:
                token = self._issue_verification(user["id"])
                try:
                    self.email_delivery.send_verification(user["email"], token)
                except EmailDeliveryError:
                    logger.exception("Verification resend failed for user %s", user["id"])
        result["email_delivery_configured"] = self.email_delivery is not None
        result["verification_by_admin"] = self.verification_by_admin
        if self.verification_by_admin:
            result["message"] = ADMIN_VERIFICATION_MESSAGE
        return result

    # -- sign in / out ------------------------------------------------------
    def _find_identifier(self, identifier: str) -> Optional[dict]:
        identifier = (identifier or "").strip()
        if not identifier:
            return None
        if "@" in identifier:
            return self.store.get_user_by_email(security.normalize_email(identifier))
        return self.store.get_user_by_username(identifier)

    def _check_rate(self, key: str, limit: int, window: int, block: int) -> None:
        state = self.store.rate_limit_state(key)
        now = time.time()
        if state["blocked_until"] > now:
            raise AuthError("Too many attempts. Try again later.", status_code=429,
                            retry_after=max(1, int(state["blocked_until"] - now)))
        if now - state["window_start"] > window:
            self.store.clear_auth_failures(key)

    def _record_failure(self, key: str, limit: int, window: int, block: int) -> None:
        self.store.register_auth_failure(key, window=window, limit=limit, block=block)

    def login(self, *, identifier: str, password: str, totp_code: str = "",
              client: str = "") -> dict:
        identifier = (identifier or "").strip()
        rate_key = f"login:{client}:{identifier.casefold()}"
        self._check_rate(rate_key, LOGIN_LIMIT, LOGIN_WINDOW, LOGIN_BLOCK)
        user = self._find_identifier(identifier)
        password_ok = security.verify_password(user["password_hash"] if user else _DUMMY_HASH,
                                               password or "")
        if not user or not password_ok:
            self._record_failure(rate_key, LOGIN_LIMIT, LOGIN_WINDOW, LOGIN_BLOCK)
            raise AuthError(security.GENERIC_AUTH_ERROR)
        if user["disabled"]:
            self._record_failure(rate_key, LOGIN_LIMIT, LOGIN_WINDOW, LOGIN_BLOCK)
            raise AuthError(security.GENERIC_AUTH_ERROR)
        if not user["email_verified"]:
            if self.verification_by_admin:
                raise AuthError("Your account is waiting for an administrator to verify it.",
                                status_code=403)
            raise AuthError("Verify your email address before signing in.", status_code=403)
        if user["role"] == "admin":
            if not user.get("totp_secret"):
                raise AuthError("Administrator MFA is not configured.", status_code=403)
            if not security.verify_totp(user["totp_secret"], totp_code or ""):
                self._record_failure(rate_key, LOGIN_LIMIT, LOGIN_WINDOW, LOGIN_BLOCK)
                raise AuthError("Enter a valid authenticator code.", status_code=401)
        if security.needs_rehash(user["password_hash"]):
            self.store.update_user(user["id"], password_hash=security.hash_password(password))
        self.store.clear_auth_failures(rate_key)
        token = security.new_token()
        expires_at = time.time() + self.settings.auth_session_hours * 3600
        self.store.create_session(user["id"], self.digest(token), expires_at)
        self.store.audit(user["id"], "user.login", user["id"])
        return {"user": public_user(user), "token": token, "expires_at": expires_at}

    def current_user(self, token: Optional[str]) -> Optional[dict]:
        if not token:
            return None
        session = self.store.get_session(self.digest(token))
        if not session:
            return None
        return self.store.get_user(session["user_id"])

    def logout(self, token: Optional[str]) -> None:
        if token:
            self.store.revoke_session(self.digest(token))

    def change_password(self, user_id: str, current_password: str, new_password: str) -> None:
        user = self.store.get_user(user_id)
        if not user or not security.verify_password(user["password_hash"], current_password or ""):
            raise AuthError("Current password is incorrect.")
        problems = security.validate_password(
            new_password, email=user["email"], username=user["username"],
            min_length=self.settings.min_password_length)
        if problems:
            raise AuthError(" ".join(problems), status_code=422)
        self.store.update_user(user_id, password_hash=security.hash_password(new_password))
        self.store.revoke_user_sessions(user_id)
        self.store.audit(user_id, "user.change_password", user_id)

    # -- recovery -----------------------------------------------------------
    def request_recovery(self, identifier: str, client: str = "") -> dict:
        rate_key = f"recovery:{client}"
        state = self.store.rate_limit_state(rate_key)
        now = time.time()
        if state["blocked_until"] > now:
            raise AuthError("Too many recovery attempts. Try again later.", status_code=429,
                            retry_after=max(1, int(state["blocked_until"] - now)))
        user = self._find_identifier(identifier)
        result: dict = {"message": security.GENERIC_RECOVERY_MESSAGE}
        if user and not user["disabled"]:
            token = security.new_token()
            self.store.create_single_use_token(
                user["id"], "recover_password", self.digest(token),
                time.time() + RECOVERY_TTL)
            self.store.audit(user["id"], "user.recovery_request", user["id"])
            if self.email_delivery:
                try:
                    self.email_delivery.send_recovery(user["email"], token)
                except EmailDeliveryError:
                    logger.exception("Recovery delivery failed for user %s", user["id"])
        else:
            self._record_failure(rate_key, RECOVERY_LIMIT, RECOVERY_WINDOW, RECOVERY_BLOCK)
        result["email_delivery_configured"] = self.email_delivery is not None
        result["recovery_by_admin"] = self.verification_by_admin
        if self.verification_by_admin:
            result["message"] = ADMIN_RECOVERY_MESSAGE
        return result

    def confirm_recovery(self, token: str, new_password: str) -> dict:
        user_id = self.store.consume_single_use_token("recover_password", self.digest(token))
        if not user_id:
            raise AuthError("That recovery link is invalid or has expired.", status_code=400)
        user = self.store.get_user(user_id)
        if not user:
            raise AuthError("That recovery link is invalid or has expired.", status_code=400)
        problems = security.validate_password(
            new_password, email=user["email"], username=user["username"],
            min_length=self.settings.min_password_length)
        if problems:
            raise AuthError(" ".join(problems), status_code=422)
        self.store.update_user(user_id, password_hash=security.hash_password(new_password))
        self.store.revoke_user_sessions(user_id)
        self.store.audit(user_id, "user.recovery_confirm", user_id)
        return {"message": "Password updated. Sign in with the new password."}

    # -- roles / invitations ------------------------------------------------
    def require_admin(self, actor: Optional[dict]) -> dict:
        if not actor:
            raise AuthError("Sign in as an administrator.", status_code=401)
        if actor["role"] != "admin":
            raise AuthError("Administrator access is required.", status_code=403)
        return actor

    def set_role(self, actor: dict, user_id: str, role: str) -> dict:
        self.require_admin(actor)
        if role not in ("student", "instructor", "admin"):
            raise AuthError("Unknown role.", status_code=422)
        target = self.store.get_user(user_id)
        if not target:
            raise AuthError("No such user.", status_code=404)
        if target["id"] == actor["id"] and role != "admin":
            raise AuthError("You cannot remove your own administrator role.", status_code=400)
        fields = {"role": role}
        provisioning = None
        if role == "admin" and not target.get("totp_secret"):
            secret = security.new_totp_secret()
            fields["totp_secret"] = secret
            provisioning = security.provisioning_uri(secret, target["email"])
        updated = self.store.update_user(user_id, **fields)
        self.store.revoke_user_sessions(user_id)
        self.store.audit(actor["id"], "user.set_role", user_id, role)
        return {"user": public_user(updated), "totp_provisioning_uri": provisioning}

    def create_invite(self, actor: dict, *, role: str, class_id: Optional[str] = None) -> dict:
        self.require_admin(actor)
        if role not in ("instructor", "admin"):
            raise AuthError("Invitations are only for staff roles.", status_code=422)
        if class_id and not self.store.get_class(class_id):
            raise AuthError("No such class.", status_code=404)
        token = security.new_token()
        invite = self.store.create_invite(
            role=role, token_hash=self.digest(token), created_by=actor["id"],
            expires_at=time.time() + INVITE_TTL, class_id=class_id)
        self.store.audit(actor["id"], "invite.create", invite["id"], role)
        return {**invite, "token": token}

    # -- classes ------------------------------------------------------------
    def create_class(self, actor: dict, name: str) -> dict:
        if not actor or actor["role"] not in ("instructor", "admin"):
            raise AuthError("Instructor or administrator access is required.", status_code=403)
        if not name.strip():
            raise AuthError("Class name is required.", status_code=422)
        instructor_id = actor["id"] if actor["role"] == "instructor" else None
        klass = self.store.create_class(name.strip(), instructor_id)
        self.store.audit(actor["id"], "class.create", klass["id"], name.strip())
        return klass

    def add_class_member(self, actor: dict, class_id: str, student: str) -> dict:
        klass = self.store.get_class(class_id)
        if not klass:
            raise AuthError("No such class.", status_code=404)
        self._require_class_manager(actor, klass)
        target = self._find_identifier(student)
        if not target:
            raise AuthError("No such user.", status_code=404)
        if target["role"] != "student":
            raise AuthError("Only students can be added to a class.", status_code=422)
        try:
            self.store.add_class_member(class_id, target["id"])
        except ConflictError as exc:
            raise AuthError(str(exc), status_code=409) from None
        self.store.audit(actor["id"], "class.add_member", class_id, target["id"])
        return {"class": klass, "student": public_user(target)}

    def _require_class_manager(self, actor: dict, klass: dict) -> None:
        if not actor:
            raise AuthError("Sign in to manage a class.", status_code=401)
        if actor["role"] == "admin":
            return
        if actor["role"] == "instructor" and klass["instructor_id"] == actor["id"]:
            return
        raise AuthError("You can only manage your own classes.", status_code=403)

    def list_classes(self, actor: dict) -> list:
        if not actor:
            raise AuthError("Sign in to view classes.", status_code=401)
        if actor["role"] == "admin":
            return self.store.list_classes()
        if actor["role"] == "instructor":
            return self.store.classes_for_instructor(actor["id"])
        return self.store.classes_for_student(actor["id"])

    def class_members(self, actor: dict, class_id: str) -> list:
        klass = self.store.get_class(class_id)
        if not klass:
            raise AuthError("No such class.", status_code=404)
        self._require_class_manager(actor, klass)
        return self.store.class_members(class_id)

    def remove_class_member(self, actor: dict, class_id: str, student_id: str) -> bool:
        klass = self.store.get_class(class_id)
        if not klass:
            raise AuthError("No such class.", status_code=404)
        self._require_class_manager(actor, klass)
        removed = self.store.remove_class_member(class_id, student_id)
        if removed:
            self.store.audit(actor["id"], "class.remove_member", class_id, student_id)
        return removed

    def can_view_student(self, actor: dict, student_id: str) -> bool:
        if actor["role"] == "admin":
            return True
        if actor["id"] == student_id:
            return True
        if actor["role"] == "instructor":
            return self.store.instructor_can_view(actor["id"], student_id)
        return False

    def require_student_access(self, actor: dict, student_id: str) -> None:
        if not self.can_view_student(actor, student_id):
            raise AuthError("You do not have access to that student's records.", status_code=403)

    # -- preferences / devices ---------------------------------------------
    def chat_sync_enabled(self, user_id: str) -> bool:
        return self.store.get_bool_meta(f"chat_sync:{user_id}", self.settings.chat_sync_opt_in)

    def set_chat_sync(self, user_id: str, enabled: bool) -> bool:
        self.store.set_bool_meta(f"chat_sync:{user_id}", bool(enabled))
        self.store.audit(user_id, "user.chat_sync", user_id, "on" if enabled else "off")
        return bool(enabled)

    def create_sync_device(self, actor: dict, name: str = "Sync device") -> dict:
        """Mint a device token. The plaintext token is returned once and never stored."""
        if not actor:
            raise AuthError("Sign in to enroll a device.", status_code=401)
        token = security.new_token()
        device = self.store.create_device(
            user_id=actor["id"], name=(name or "Sync device")[:100],
            token_hash=self.digest(token), sync_token=security.new_token())
        self.store.audit(actor["id"], "device.enroll", device["id"], device["name"])
        return {"device": {key: device.get(key) for key in
                           ("id", "name", "created_at", "last_seen_at")},
                "device_token": token}

    def device_from_token(self, token: str) -> Optional[dict]:
        """Resolve a bearer device token (revoked/disabled devices return None)."""
        if not token:
            return None
        device = self.store.get_device_by_token(self.digest(token))
        if device:
            self.store.touch_device(device["id"])
        return device

    # -- local sync enrollment ---------------------------------------------
    # Sync is opt-in per local user: enrolling on this machine records which
    # local account its outbox belongs to, so one student can never upload
    # another local account's events.
    def sync_enrollment(self, user_id: str) -> Optional[dict]:
        return self.store.get_enrollment(user_id)

    def is_sync_enrolled(self, user_id: str) -> bool:
        return self.store.get_enrollment(user_id) is not None

    def record_enrollment(self, user_id: str, *, server_user_id: Optional[str],
                          device_id: Optional[str], device_name: str,
                          token_file: str) -> dict:
        enrollment = {
            "server_user_id": server_user_id,
            "device_id": device_id,
            "device_name": device_name,
            "token_file": token_file,
            "enrolled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self.store.set_enrollment(user_id, enrollment)
        self.store.audit(user_id, "sync.enroll", device_id or "", device_name)
        return enrollment

    def clear_enrollment(self, user_id: str) -> bool:
        self.store.clear_enrollment(user_id)
        self.store.audit(user_id, "sync.unenroll", user_id, "")
        return True

    def revoke_device(self, actor: dict, device_id: str) -> bool:
        device = self.store.get_device(device_id)
        if not device:
            raise AuthError("No such device.", status_code=404)
        if device["user_id"] != actor["id"] and actor["role"] != "admin":
            raise AuthError("You can only revoke your own devices.", status_code=403)
        return self.store.revoke_device(device_id)

    def delete_data(self, actor: dict, user_id: Optional[str] = None,
                    delete_account: bool = False) -> dict:
        target = user_id or actor["id"]
        if target != actor["id"]:
            self.require_admin(actor)
        if target == actor["id"] and delete_account and actor["role"] == "admin":
            # Prevent an admin from deleting the last usable administrator by accident.
            admins = [u for u in self.store.list_users() if u["role"] == "admin" and not u["disabled"]]
            if len(admins) <= 1:
                raise AuthError("Create another administrator before deleting this account.",
                                status_code=400)
        counts = self.store.delete_user_data(target, delete_account=delete_account)
        self.store.audit(actor["id"], "user.delete_data", target,
                         f"account={delete_account}")
        return counts

    # -- offline verification and recovery (administrator) -----------------
    def pending_accounts(self, actor: dict) -> dict:
        """Accounts waiting for an administrator: unverified sign-ups and recovery requests."""
        self.require_admin(actor)
        return {
            "unverified": [public_user(user) for user in self.store.list_unverified_users()],
            "recovery_requests": [
                {**(public_user(user) or {}), "requested_at": user["requested_at"]}
                for user in self.store.pending_recovery_requests()],
        }

    def admin_verify_user(self, actor: dict, user_id: str) -> dict:
        self.require_admin(actor)
        user = self.store.get_user(user_id)
        if not user or user["disabled"]:
            raise AuthError("User not found.", status_code=404)
        if not user["email_verified"]:
            self.store.update_user(user_id, email_verified=1)
            self.store.invalidate_tokens(user_id, "verify_email")
            self.store.audit(actor["id"], "admin.verify_user", user_id)
        return {"user": public_user(self.store.get_user(user_id))}

    def admin_issue_reset_code(self, actor: dict, user_id: str) -> dict:
        """Issue a one-time password reset code for the administrator to hand over
        in person. Earlier reset codes stop working. Administrator accounts are
        excluded: they reset through ``scripts/create_admin.py --reset``."""
        self.require_admin(actor)
        user = self.store.get_user(user_id)
        if not user or user["disabled"]:
            raise AuthError("User not found.", status_code=404)
        if user["role"] == "admin":
            raise AuthError("Administrator passwords are reset on this computer with "
                            "scripts/create_admin.py --reset.", status_code=400)
        self.store.invalidate_tokens(user_id, "recover_password")
        token = security.new_token()
        expires_at = time.time() + ADMIN_RESET_TTL
        self.store.create_single_use_token(user_id, "recover_password", self.digest(token), expires_at)
        self.store.audit(actor["id"], "admin.issue_reset_code", user_id)
        return {"reset_code": token, "expires_at": expires_at, "user": public_user(user)}

    # -- first administrator ------------------------------------------------
    def bootstrap_admin(self, *, email: str, username: str, password: str) -> dict:
        """Create the first administrator. Refuses once any admin exists."""
        if os.path.exists(self.store.path):
            admins = [u for u in self.store.list_users() if u["role"] == "admin"]
            if admins:
                raise AuthError("An administrator already exists; sign in and use admin promotion.",
                                status_code=409)
        email = security.normalize_email(email)
        username = security.normalize_username(username) or email.partition("@")[0]
        problems = []
        if not security.valid_email(email):
            problems.append("Enter a valid email address.")
        problems += security.validate_username(username)
        problems += security.validate_password(
            password, email=email, username=username,
            min_length=self.settings.min_password_length)
        if problems:
            raise AuthError(" ".join(problems), status_code=422)
        secret = security.new_totp_secret()
        try:
            user = self.store.create_user(
                email=email, username=username,
                password_hash=security.hash_password(password), role="admin",
                display_name=username, email_verified=True, totp_secret=secret)
        except ConflictError as exc:
            raise AuthError(str(exc), status_code=409) from None
        self.store.audit(user["id"], "user.bootstrap_admin", user["id"])
        return {"user": public_user(user), "totp_secret": secret,
                "totp_provisioning_uri": security.provisioning_uri(secret, email)}


    def reset_admin_locally(self, identifier: str, password: str, *,
                            new_totp: bool = False) -> dict:
        """Reset an administrator's password (and optionally TOTP) from this computer.

        Only reachable from the command line (``scripts/create_admin.py --reset``):
        someone at the PC already controls the database file. All sessions of
        that administrator are signed out.
        """
        user = self._find_identifier(identifier)
        if not user or user["role"] != "admin":
            raise AuthError("No administrator with that email or username.", status_code=404)
        problems = security.validate_password(
            password, email=user["email"], username=user["username"],
            min_length=self.settings.min_password_length)
        if problems:
            raise AuthError(" ".join(problems), status_code=422)
        fields: dict[str, Any] = {"password_hash": security.hash_password(password),
                                  "disabled": 0, "email_verified": 1}
        secret = None
        if new_totp or not user.get("totp_secret"):
            secret = security.new_totp_secret()
            fields["totp_secret"] = secret
        self.store.update_user(user["id"], **fields)
        self.store.revoke_user_sessions(user["id"])
        self.store.audit(user["id"], "admin.local_reset", user["id"],
                         "totp" if secret else "")
        result: dict[str, Any] = {"user": public_user(self.store.get_user(user["id"]))}
        if secret:
            result["totp_secret"] = secret
            result["totp_provisioning_uri"] = security.provisioning_uri(secret, user["email"])
        return result


_SERVICES: dict[str, AccountService] = {}


def get_account_service(settings: Optional[Settings] = None) -> AccountService:
    settings = settings or get_settings()
    path = os.path.abspath(settings.local_state_db)
    service = _SERVICES.get(path)
    if service is None or service.settings is not settings:
        service = AccountService(LocalStore(path), settings)
        _SERVICES[path] = service
    return service


def reset_account_services() -> None:
    """Drop cached services (tests switch the database path)."""
    _SERVICES.clear()
