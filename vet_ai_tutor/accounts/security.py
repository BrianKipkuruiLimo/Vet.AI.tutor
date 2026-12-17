"""Password hashing, opaque tokens and TOTP helpers.

The same primitives are used by the local app and the sync server so there is
one identity implementation, not two. Passwords are hashed with Argon2id and
plaintext passwords never leave the request that supplied them.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct
from typing import Iterable, Optional

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

# OWASP-recommended Argon2id parameters (19 MiB, 2 iterations, 1 lane).
_hasher = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1,
                         hash_len=32, salt_len=16)

MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 128
MAX_EMAIL_LENGTH = 254
MAX_USERNAME_LENGTH = 32

# Deliberately small; the goal is to reject the most abused strings, not to
# ship a password dictionary.
_COMMON_PASSWORDS = {
    "password", "password1", "password123", "123456789012", "qwertyuiop",
    "letmein", "admin", "administrator", "welcome", "iloveyou", "changeme",
}

GENERIC_AUTH_ERROR = "Invalid email, username, or password."
GENERIC_RECOVERY_MESSAGE = (
    "If an account with that address exists, a recovery message has been sent."
)


def hash_password(password: str) -> str:
    """Return an Argon2id PHC string. Never log the input."""
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    """Constant-work verification that never raises on bad input."""
    if not isinstance(password_hash, str) or not password_hash:
        return False
    try:
        return _hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_rehash(password_hash: str) -> bool:
    try:
        return _hasher.check_needs_rehash(password_hash)
    except InvalidHashError:
        return True


def validate_password(password: str, *, email: str = "", username: str = "",
                      min_length: int = MIN_PASSWORD_LENGTH) -> list[str]:
    """Return human-readable policy violations; an empty list means valid."""
    problems: list[str] = []
    if not isinstance(password, str):
        return ["Password must be text."]
    if len(password) < min_length:
        problems.append(f"Password must be at least {min_length} characters.")
    if len(password) > MAX_PASSWORD_LENGTH:
        problems.append(f"Password must be at most {MAX_PASSWORD_LENGTH} characters.")
    if password.casefold() in _COMMON_PASSWORDS:
        problems.append("That password is too common.")
    local = password.casefold()
    if email and local == email.strip().casefold():
        problems.append("Password must not equal the email address.")
    if username and local == username.strip().casefold():
        problems.append("Password must not equal the username.")
    if password and password.strip() == "":
        problems.append("Password must not be only whitespace.")
    return problems


def normalize_email(email: str) -> str:
    return (email or "").strip().casefold()


def valid_email(email: str) -> bool:
    email = normalize_email(email)
    if not email or len(email) > MAX_EMAIL_LENGTH or email.count("@") != 1:
        return False
    local, _, domain = email.partition("@")
    return bool(local) and "." in domain and not domain.startswith(".") \
        and not domain.endswith(".") and " " not in email


def normalize_username(username: str) -> str:
    return (username or "").strip()


def validate_username(username: str) -> list[str]:
    name = normalize_username(username)
    problems: list[str] = []
    if len(name) < 3:
        problems.append("Username must be at least 3 characters.")
    if len(name) > MAX_USERNAME_LENGTH:
        problems.append(f"Username must be at most {MAX_USERNAME_LENGTH} characters.")
    if name and not all(c.isalnum() or c in "._-" for c in name):
        problems.append("Username may use letters, digits, dot, underscore and hyphen only.")
    return problems


# ---------------------------------------------------------------------------
# Opaque tokens
# ---------------------------------------------------------------------------

def new_token(nbytes: int = 32) -> str:
    """URL-safe random token. Returned to the caller; stored hashed."""
    return secrets.token_urlsafe(nbytes)


def token_digest(token: str, pepper: str = "") -> str:
    """SHA-256 digest used for looking up opaque tokens at rest."""
    return hashlib.sha256((pepper + (token or "")).encode("utf-8")).hexdigest()


def constant_time_equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left or "", right or "")


# ---------------------------------------------------------------------------
# TOTP (RFC 6238) for administrator accounts
# ---------------------------------------------------------------------------

def new_totp_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii").rstrip("=")


def _totp_code(secret: str, counter: int) -> str:
    padding = "=" * ((8 - len(secret) % 8) % 8)
    key = base64.b32decode(secret.upper() + padding)
    digest = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    value = struct.unpack(">I", digest[offset:offset + 4])[0] & 0x7FFFFFFF
    return f"{value % 1_000_000:06d}"


def totp_at(secret: str, at: Optional[float] = None, step: int = 30) -> str:
    import time
    timestamp = time.time() if at is None else at
    return _totp_code(secret, int(timestamp) // step)


def verify_totp(secret: str, code: str, at: Optional[float] = None,
                step: int = 30, window: int = 1) -> bool:
    """Accept a TOTP code within +/- `window` steps. Constant-time compare."""
    if not secret or not isinstance(code, str):
        return False
    code = code.strip()
    if len(code) != 6 or not code.isdigit():
        return False
    import time
    timestamp = time.time() if at is None else at
    counter = int(timestamp) // step
    for offset in range(-window, window + 1):
        if hmac.compare_digest(code, _totp_code(secret, counter + offset)):
            return True
    return False


def provisioning_uri(secret: str, account: str, issuer: str = "Vet AI Tutor") -> str:
    from urllib.parse import quote
    label = quote(f"{issuer}:{account}")
    return (f"otpauth://totp/{label}?secret={secret}&issuer={quote(issuer)}"
            "&algorithm=SHA1&digits=6&period=30")


def mask_email(email: str) -> str:
    local, _, domain = (email or "").partition("@")
    if not local or not domain:
        return "***"
    return f"{local[0]}***@{domain}"


def scrub_secrets(text: str, secrets_to_remove: Iterable[str] = ()) -> str:
    """Best-effort redaction used by log formatting."""
    result = text or ""
    for value in secrets_to_remove:
        if value:
            result = result.replace(value, "[redacted]")
    return result
