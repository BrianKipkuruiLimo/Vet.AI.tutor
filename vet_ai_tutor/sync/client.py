"""HTTP client for the device-facing sync API.

The device token is a bearer credential stored in a file readable only by the
service account.  User passwords are accepted solely by :func:`enroll`, sent
once over HTTPS, and never written anywhere.
"""
from __future__ import annotations

import json
import os
import re
import ssl
import urllib.error
import urllib.request
from typing import Optional

from vet_ai_tutor.config import Settings, get_settings

USER_AGENT = "VetAITutor-sync/1.0"


class SyncError(RuntimeError):
    """A sync request failed.  ``retry_after`` is set for HTTP 429/503."""

    def __init__(self, message: str, *, status: int = 0, retry_after: int = 0):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def _suffix(user_id: Optional[str]) -> str:
    """Tokens are per local user so one student can't upload another's outbox."""
    if not user_id:
        return ""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "", user_id)[:64]
    return f".{safe or 'user'}"


def token_path(settings: Optional[Settings] = None,
               user_id: Optional[str] = None) -> str:
    settings = settings or get_settings()
    return os.path.abspath(settings.sync_device_token_file) + _suffix(user_id)


def load_token(settings: Optional[Settings] = None,
               user_id: Optional[str] = None) -> Optional[str]:
    path = token_path(settings, user_id)
    try:
        with open(path, encoding="utf-8") as handle:
            token = handle.read().strip()
    except OSError:
        return None
    return token or None


def save_token(token: str, settings: Optional[Settings] = None,
               user_id: Optional[str] = None) -> str:
    path = token_path(settings, user_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Create with 0600 from the start so the token is never world-readable.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(token.strip())
    os.chmod(path, 0o600)
    return path


def clear_token(settings: Optional[Settings] = None,
                user_id: Optional[str] = None) -> bool:
    try:
        os.unlink(token_path(settings, user_id))
        return True
    except OSError:
        return False


def _request(url: str, *, data: Optional[dict] = None, token: Optional[str] = None,
             settings: Optional[Settings] = None) -> dict:
    settings = settings or get_settings()
    if not settings._url_is_safe(url):
        raise SyncError("Sync requests require HTTPS (HTTP is allowed only for localhost or explicit tests).")
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    body = None
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=body, headers=headers,
                                     method="POST" if data is not None else "GET")
    context = ssl.create_default_context()
    try:
        # URL scheme is validated before credentials are attached.
        with urllib.request.urlopen(request, timeout=settings.sync_timeout,  # nosec B310
                                    context=context) as response:
            raw = response.read(4 * 1024 * 1024)
    except urllib.error.HTTPError as exc:
        retry_after = 0
        try:
            retry_after = int(exc.headers.get("Retry-After", "0"))
        except (TypeError, ValueError):
            pass
        detail = ""
        try:
            detail = exc.read(4096).decode("utf-8", "replace")
        except Exception:
            pass
        raise SyncError(f"Sync server returned HTTP {exc.code}. {detail[:300]}".strip(),
                        status=exc.code, retry_after=retry_after) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SyncError(f"Sync server unavailable: {exc}") from None
    try:
        return json.loads(raw.decode("utf-8")) if raw else {}
    except ValueError:
        raise SyncError("Sync server returned a malformed response.") from None


def enroll(*, identifier: str, password: str, device_name: str = "Vet AI Tutor",
           totp_code: str = "", settings: Optional[Settings] = None,
           user_id: Optional[str] = None) -> dict:
    """Verify server credentials and persist the returned device token.

    ``user_id`` scopes the token file to a local account so a shared machine
    keeps one enrollment per student.
    """
    settings = settings or get_settings()
    if not settings.sync_url:
        raise SyncError("VET_SYNC_URL is not configured.")
    result = _request(
        settings.sync_url.rstrip("/") + "/sync/enroll",
        data={"identifier": identifier, "password": password,
              "device_name": device_name, "totp_code": totp_code},
        settings=settings)
    token = result.get("device_token")
    if not token:
        raise SyncError("Sync server did not return a device token.")
    save_token(token, settings, user_id)
    return {"server_user_id": result.get("server_user_id"),
            "device": result.get("device"),
            "token_file": token_path(settings, user_id)}


def post_events(events: list[dict], *, settings: Optional[Settings] = None,
                user_id: Optional[str] = None) -> dict:
    settings = settings or get_settings()
    token = load_token(settings, user_id)
    if not token:
        raise SyncError("This device is not enrolled; run the sync enrollment first.")
    if not settings.sync_url:
        raise SyncError("VET_SYNC_URL is not configured.")
    return _request(settings.sync_url.rstrip("/") + "/sync/events",
                    data={"events": events}, token=token, settings=settings)


def ping(settings: Optional[Settings] = None, user_id: Optional[str] = None) -> dict:
    settings = settings or get_settings()
    token = load_token(settings, user_id)
    if not token or not settings.sync_url:
        raise SyncError("This device is not enrolled.")
    return _request(settings.sync_url.rstrip("/") + "/sync/ping", token=token, settings=settings)
