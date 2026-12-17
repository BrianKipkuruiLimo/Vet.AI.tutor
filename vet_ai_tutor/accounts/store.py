"""Local SQLite persistence for accounts, study records and the sync outbox.

Everything a student does offline is written here and (for synced record
types) copied into ``outbox`` in the same transaction. A background worker
later uploads outbox entries; the local row is authoritative until the server
acknowledges the event id. The live database file is never uploaded.

The schema is versioned so a future release can migrate in place. Each
operation opens its own short-lived connection (SQLite connections are not
thread-safe), with WAL enabled for concurrent readers.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional

EVENT_SCHEMA_VERSION = 1
EVENT_TYPES = ("quiz.attempt", "bookmark.add", "bookmark.remove", "chat.message")

SCHEMA_VERSION = 1

_MIGRATIONS = [
    # --- version 1 -------------------------------------------------------
    """
    CREATE TABLE users (
        id TEXT PRIMARY KEY,
        email TEXT NOT NULL UNIQUE,
        username TEXT NOT NULL UNIQUE,
        display_name TEXT NOT NULL DEFAULT '',
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('student', 'instructor', 'admin')),
        email_verified INTEGER NOT NULL DEFAULT 0,
        totp_secret TEXT,
        disabled INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE sessions (
        token_hash TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        created_at TEXT NOT NULL,
        expires_at REAL NOT NULL,
        revoked_at TEXT
    );
    CREATE INDEX sessions_user ON sessions(user_id);
    CREATE TABLE devices (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        name TEXT NOT NULL DEFAULT '',
        token_hash TEXT NOT NULL UNIQUE,
        sync_token TEXT,
        created_at TEXT NOT NULL,
        last_seen_at TEXT,
        revoked_at TEXT
    );
    CREATE INDEX devices_user ON devices(user_id);
    CREATE TABLE events (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        device_id TEXT,
        type TEXT NOT NULL,
        schema_version INTEGER NOT NULL,
        occurred_at TEXT NOT NULL,
        payload TEXT NOT NULL,
        created_at TEXT NOT NULL,
        synced_at TEXT
    );
    CREATE INDEX events_user_type ON events(user_id, type);
    CREATE TABLE outbox (
        event_id TEXT PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
        attempts INTEGER NOT NULL DEFAULT 0,
        next_attempt_at REAL NOT NULL DEFAULT 0,
        last_error TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        synced_at TEXT
    );
    CREATE INDEX outbox_pending ON outbox(synced_at, next_attempt_at);
    CREATE TABLE quiz_attempts (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        device_id TEXT,
        question_id TEXT NOT NULL,
        choice INTEGER NOT NULL,
        correct INTEGER NOT NULL,
        topic TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL
    );
    CREATE INDEX quiz_attempts_user ON quiz_attempts(user_id, created_at);
    CREATE TABLE bookmarks (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        device_id TEXT,
        question_id TEXT NOT NULL,
        note TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        deleted_at TEXT
    );
    CREATE INDEX bookmarks_user ON bookmarks(user_id, created_at);
    CREATE TABLE chat_messages (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        device_id TEXT,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        content TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX chat_messages_session ON chat_messages(user_id, session_id, created_at);
    CREATE TABLE classes (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        instructor_id TEXT REFERENCES users(id) ON DELETE SET NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE class_members (
        class_id TEXT NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
        student_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        created_at TEXT NOT NULL,
        PRIMARY KEY (class_id, student_id)
    );
    CREATE TABLE invites (
        id TEXT PRIMARY KEY,
        token_hash TEXT NOT NULL UNIQUE,
        role TEXT NOT NULL CHECK (role IN ('instructor', 'admin')),
        class_id TEXT REFERENCES classes(id) ON DELETE SET NULL,
        created_by TEXT REFERENCES users(id) ON DELETE SET NULL,
        created_at TEXT NOT NULL,
        expires_at REAL NOT NULL,
        used_at TEXT
    );
    CREATE TABLE single_use_tokens (
        id TEXT PRIMARY KEY,
        token_hash TEXT NOT NULL UNIQUE,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        purpose TEXT NOT NULL CHECK (purpose IN ('verify_email', 'recover_password')),
        created_at TEXT NOT NULL,
        expires_at REAL NOT NULL,
        used_at TEXT
    );
    CREATE INDEX single_use_user_purpose ON single_use_tokens(user_id, purpose);
    CREATE TABLE auth_attempts (
        key TEXT PRIMARY KEY,
        count INTEGER NOT NULL DEFAULT 0,
        window_start REAL NOT NULL,
        blocked_until REAL NOT NULL DEFAULT 0
    );
    CREATE TABLE meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    CREATE TABLE audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        at TEXT NOT NULL,
        actor_id TEXT,
        action TEXT NOT NULL,
        target TEXT NOT NULL DEFAULT '',
        detail TEXT NOT NULL DEFAULT ''
    );
    """,
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex


class ConflictError(ValueError):
    """A unique field (email or username) is already in use."""


class StoreError(RuntimeError):
    pass


def validate_event(event_type: str, payload: dict) -> dict:
    """Validate and normalize one outbox payload. Raises ValueError."""
    if event_type not in EVENT_TYPES:
        raise ValueError(f"Unknown event type: {event_type}")
    if not isinstance(payload, dict):
        raise ValueError("Event payload must be an object")
    clean: Dict[str, Any] = {}
    if event_type == "quiz.attempt":
        qid = str(payload.get("question_id", ""))
        if not qid or len(qid) > 64:
            raise ValueError("question_id is required and at most 64 characters")
        choice = payload.get("choice")
        if not isinstance(choice, int) or isinstance(choice, bool) or not 0 <= choice <= 3:
            raise ValueError("choice must be an integer 0-3")
        if not isinstance(payload.get("correct"), bool):
            raise ValueError("correct must be a boolean")
        clean = {"question_id": qid, "choice": choice, "correct": payload["correct"],
                 "topic": str(payload.get("topic", ""))[:200]}
    elif event_type in ("bookmark.add", "bookmark.remove"):
        qid = str(payload.get("question_id", ""))
        if not qid or len(qid) > 64:
            raise ValueError("question_id is required and at most 64 characters")
        clean = {"question_id": qid}
        if event_type == "bookmark.add":
            clean["note"] = str(payload.get("note", ""))[:2000]
    elif event_type == "chat.message":
        role = payload.get("role")
        if role not in ("user", "assistant"):
            raise ValueError("chat role must be user or assistant")
        content = str(payload.get("content", ""))
        if not content or len(content) > 8000:
            raise ValueError("chat content is required and at most 8000 characters")
        session_id = str(payload.get("session_id", ""))
        if not session_id or len(session_id) > 128:
            raise ValueError("session_id is required and at most 128 characters")
        clean = {"session_id": session_id, "role": role, "content": content}
    return clean


class LocalStore:
    """SQLite-backed local state. Safe for use from multiple threads."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)

    # -- connection / schema ------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 15000")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    def migrate(self) -> None:
        with self.transaction() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
            row = conn.execute("SELECT version FROM schema_version").fetchone()
            current = row["version"] if row else 0
            for index, script in enumerate(_MIGRATIONS, start=1):
                if index <= current:
                    continue
                # Execute statement by statement: executescript() would commit
                # the surrounding transaction and lose atomicity.
                for statement in script.split(";"):
                    if statement.strip():
                        conn.execute(statement)
                if row:
                    conn.execute("UPDATE schema_version SET version = ?", (index,))
                else:
                    conn.execute("INSERT INTO schema_version (version) VALUES (?)", (index,))
                    row = True
                current = index

    def _ensure(self) -> None:
        """Create the schema on first use; cheap no-op afterwards."""
        if getattr(self, "_ready", False):
            return
        with self._reader() as conn:
            try:
                row = conn.execute("SELECT version FROM schema_version").fetchone()
            except sqlite3.OperationalError:
                row = None
        if not row or row["version"] < SCHEMA_VERSION:
            self.migrate()
        self._ready = True

    def close(self) -> None:
        self._ready = False

    # -- users --------------------------------------------------------------
    def create_user(self, *, email: str, username: str, password_hash: str,
                    role: str = "student", display_name: str = "",
                    email_verified: bool = False,
                    totp_secret: Optional[str] = None) -> dict:
        self._ensure()
        if role not in ("student", "instructor", "admin"):
            raise ValueError("Invalid role")
        user_id = new_id()
        now = utc_now()
        try:
            with self.transaction() as conn:
                conn.execute(
                    "INSERT INTO users (id, email, username, display_name, password_hash, role,"
                    " email_verified, totp_secret, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (user_id, email, username, display_name or username, password_hash, role,
                     int(email_verified), totp_secret, now, now),
                )
                self._audit(conn, None, "user.create", user_id, role)
        except sqlite3.IntegrityError as exc:
            field = "email" if "email" in str(exc).lower() else "username"
            raise ConflictError(f"That {field} is already registered.") from None
        return self.get_user(user_id)  # type: ignore[return-value]

    def get_user(self, user_id: str) -> Optional[dict]:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None

    def get_user_by_email(self, email: str) -> Optional[dict]:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        return dict(row) if row else None

    def get_user_by_username(self, username: str) -> Optional[dict]:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ? COLLATE NOCASE", (username,)).fetchone()
        return dict(row) if row else None

    def count_users(self) -> int:
        self._ensure()
        with self._reader() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def update_user(self, user_id: str, **fields) -> Optional[dict]:
        allowed = {"email", "username", "display_name", "password_hash", "role",
                   "email_verified", "totp_secret", "disabled"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_user(user_id)
        updates["updated_at"] = utc_now()
        assignments = ", ".join(f"{name} = ?" for name in updates)
        try:
            with self.transaction() as conn:
                # Identifiers are allowlisted above; all user values are bound.
                conn.execute(f"UPDATE users SET {assignments} WHERE id = ?",  # nosec B608
                             (*updates.values(), user_id))
        except sqlite3.IntegrityError as exc:
            field = "email" if "email" in str(exc).lower() else "username"
            raise ConflictError(f"That {field} is already registered.") from None
        return self.get_user(user_id)

    def list_users(self) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY created_at").fetchall()
        return [dict(row) for row in rows]

    def delete_user(self, user_id: str) -> None:
        """Delete the account and every local record it owns."""
        self._ensure()
        with self.transaction() as conn:
            conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            self._audit(conn, None, "user.delete", user_id)

    # -- sessions -----------------------------------------------------------
    def create_session(self, user_id: str, token_hash: str, expires_at: float) -> None:
        self._ensure()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at)"
                " VALUES (?, ?, ?, ?)", (token_hash, user_id, utc_now(), expires_at))

    def get_session(self, token_hash: str) -> Optional[dict]:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute(
                "SELECT s.*, u.id AS u_id FROM sessions s JOIN users u ON u.id = s.user_id"
                " WHERE s.token_hash = ? AND s.revoked_at IS NULL AND s.expires_at > ?"
                " AND u.disabled = 0", (token_hash, time.time())).fetchone()
        return dict(row) if row else None

    def revoke_session(self, token_hash: str) -> None:
        self._ensure()
        with self.transaction() as conn:
            conn.execute("UPDATE sessions SET revoked_at = ? WHERE token_hash = ? AND revoked_at IS NULL",
                         (utc_now(), token_hash))

    def revoke_user_sessions(self, user_id: str) -> None:
        self._ensure()
        with self.transaction() as conn:
            conn.execute("UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                         (utc_now(), user_id))

    def purge_expired_sessions(self) -> int:
        self._ensure()
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE expires_at <= ? OR revoked_at IS NOT NULL",
                               (time.time() - 86400,))
            return cur.rowcount

    # -- devices ------------------------------------------------------------
    def create_device(self, *, user_id: str, name: str, token_hash: str,
                      device_id: Optional[str] = None,
                      sync_token: Optional[str] = None) -> dict:
        self._ensure()
        device_id = device_id or new_id()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO devices (id, user_id, name, token_hash, sync_token, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (device_id, user_id, name[:100], token_hash, sync_token, utc_now()))
        return self.get_device(device_id)  # type: ignore[return-value]

    def sync_device_for_user(self, user_id: str) -> Optional[dict]:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute(
                "SELECT * FROM devices WHERE user_id = ? AND revoked_at IS NULL"
                " AND sync_token IS NOT NULL ORDER BY created_at DESC LIMIT 1",
                (user_id,)).fetchone()
        return dict(row) if row else None

    def get_device(self, device_id: str) -> Optional[dict]:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute("SELECT * FROM devices WHERE id = ?", (device_id,)).fetchone()
        return dict(row) if row else None

    def get_device_by_token(self, token_hash: str) -> Optional[dict]:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute(
                "SELECT d.*, u.role, u.email_verified, u.disabled FROM devices d"
                " JOIN users u ON u.id = d.user_id"
                " WHERE d.token_hash = ? AND d.revoked_at IS NULL AND u.disabled = 0",
                (token_hash,)).fetchone()
        return dict(row) if row else None

    def list_devices(self, user_id: str) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute(
                "SELECT id, name, created_at, last_seen_at, revoked_at FROM devices"
                " WHERE user_id = ? ORDER BY created_at", (user_id,)).fetchall()
        return [dict(row) for row in rows]

    def touch_device(self, device_id: str) -> None:
        self._ensure()
        with self.transaction() as conn:
            conn.execute("UPDATE devices SET last_seen_at = ? WHERE id = ?", (utc_now(), device_id))

    def revoke_device(self, device_id: str) -> bool:
        self._ensure()
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE devices SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                (utc_now(), device_id))
            if cur.rowcount:
                self._audit(conn, None, "device.revoke", device_id)
            return cur.rowcount > 0

    # -- timed single-use tokens -------------------------------------------
    def create_single_use_token(self, user_id: str, purpose: str, token_hash: str,
                                expires_at: float) -> None:
        self._ensure()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO single_use_tokens (id, token_hash, user_id, purpose, created_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (new_id(), token_hash, user_id, purpose, utc_now(), expires_at))

    def consume_single_use_token(self, purpose: str, token_hash: str) -> Optional[str]:
        self._ensure()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM single_use_tokens WHERE purpose = ? AND token_hash = ?"
                " AND used_at IS NULL AND expires_at > ?", (purpose, token_hash, time.time())).fetchone()
            if not row:
                return None
            conn.execute("UPDATE single_use_tokens SET used_at = ? WHERE id = ?", (utc_now(), row["id"]))
            return str(row["user_id"])

    def purge_expired_tokens(self) -> int:
        self._ensure()
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM single_use_tokens WHERE expires_at <= ?",
                               (time.time() - 86400,))
            return cur.rowcount

    def invalidate_tokens(self, user_id: str, purpose: str) -> int:
        """Mark every unused token of one purpose as used (e.g. before an admin reset)."""
        self._ensure()
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE single_use_tokens SET used_at = ? WHERE user_id = ? AND purpose = ?"
                " AND used_at IS NULL", (utc_now(), user_id, purpose))
            return cur.rowcount

    # -- offline verification (an administrator vouches) ---------------------
    def list_unverified_users(self) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute(
                "SELECT id, email, username, display_name, role, email_verified, created_at"
                " FROM users WHERE email_verified = 0 AND disabled = 0 ORDER BY created_at").fetchall()
        return [dict(row) for row in rows]

    def pending_recovery_requests(self, now: Optional[float] = None) -> List[dict]:
        """Users with an unexpired, unused password-recovery request (newest first)."""
        self._ensure()
        now = time.time() if now is None else now
        with self._reader() as conn:
            rows = conn.execute(
                "SELECT u.id, u.email, u.username, u.display_name, u.role,"
                " MAX(t.created_at) AS requested_at FROM single_use_tokens t"
                " JOIN users u ON u.id = t.user_id"
                " WHERE t.purpose = 'recover_password' AND t.used_at IS NULL AND t.expires_at > ?"
                " AND u.disabled = 0 GROUP BY u.id ORDER BY requested_at DESC", (now,)).fetchall()
        return [dict(row) for row in rows]

    # -- retention ------------------------------------------------------------
    def purge_retention(self, *, chat_before: str, audit_before: str,
                        outbox_before: str) -> Dict[str, int]:
        """Delete records older than the retention cut-offs (ISO-8601 UTC strings).

        - chat messages (and their local chat events) older than ``chat_before``;
          a chat event still waiting in the outbox is kept until it is sent;
        - audit entries older than ``audit_before``;
        - outbox rows already acknowledged by the server before ``outbox_before``
          (pending and failed rows are never deleted);
        - stale sign-in attempt counters that no longer block anyone.
        """
        self._ensure()
        counts: Dict[str, int] = {}
        with self.transaction() as conn:
            counts["chat_messages"] = conn.execute(
                "DELETE FROM chat_messages WHERE created_at < ?", (chat_before,)).rowcount
            counts["chat_events"] = conn.execute(
                "DELETE FROM events WHERE type = 'chat.message' AND created_at < ?"
                " AND NOT EXISTS (SELECT 1 FROM outbox o WHERE o.event_id = events.id"
                " AND o.synced_at IS NULL)", (chat_before,)).rowcount
            counts["audit_log"] = conn.execute(
                "DELETE FROM audit_log WHERE at < ?", (audit_before,)).rowcount
            counts["outbox"] = conn.execute(
                "DELETE FROM outbox WHERE synced_at IS NOT NULL AND synced_at < ?",
                (outbox_before,)).rowcount
            counts["auth_attempts"] = conn.execute(
                "DELETE FROM auth_attempts WHERE blocked_until < ? AND window_start < ?",
                (time.time(), time.time() - 86400)).rowcount
        return counts

    def vacuum(self) -> None:
        """Return freed pages to the file system (cannot run inside a transaction)."""
        self._ensure()
        conn = self._connect()
        try:
            conn.execute("VACUUM")
        finally:
            conn.close()

    def size_bytes(self) -> int:
        total = 0
        for suffix in ("", "-wal", "-shm"):
            try:
                total += os.path.getsize(self.path + suffix)
            except OSError:
                pass
        return total

    # -- attempts / rate limiting ------------------------------------------
    def rate_limit_state(self, key: str) -> dict:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute("SELECT * FROM auth_attempts WHERE key = ?", (key,)).fetchone()
        if not row:
            return {"count": 0, "window_start": 0.0, "blocked_until": 0.0}
        return dict(row)

    def register_auth_failure(self, key: str, *, window: int, limit: int, block: int) -> None:
        self._ensure()
        now = time.time()
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM auth_attempts WHERE key = ?", (key,)).fetchone()
            if not row or now - row["window_start"] > window:
                conn.execute(
                    "INSERT INTO auth_attempts (key, count, window_start, blocked_until)"
                    " VALUES (?, 1, ?, 0) ON CONFLICT(key) DO UPDATE SET"
                    " count = 1, window_start = excluded.window_start, blocked_until = 0",
                    (key, now))
                return
            count = int(row["count"]) + 1
            blocked = now + block if count >= limit else float(row["blocked_until"])
            conn.execute("UPDATE auth_attempts SET count = ?, blocked_until = ? WHERE key = ?",
                         (count, blocked, key))

    def clear_auth_failures(self, key: str) -> None:
        self._ensure()
        with self.transaction() as conn:
            conn.execute("DELETE FROM auth_attempts WHERE key = ?", (key,))

    # -- meta ---------------------------------------------------------------
    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self._ensure()
        with self.transaction() as conn:
            conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)"
                         " ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))

    def get_bool_meta(self, key: str, default: bool = False) -> bool:
        value = self.get_meta(key)
        return default if value is None else value == "1"

    def set_bool_meta(self, key: str, value: bool) -> None:
        self.set_meta(key, "1" if value else "0")

    # -- sync enrollment (local client) ------------------------------------
    # The token itself lives in a 0600 file; only non-secret bookkeeping is
    # stored here so the UI and worker know which local user is enrolled.
    def set_enrollment(self, user_id: str, enrollment: dict) -> None:
        self.set_meta(f"sync_enrollment:{user_id}", json.dumps(enrollment, sort_keys=True))

    def get_enrollment(self, user_id: str) -> Optional[dict]:
        raw = self.get_meta(f"sync_enrollment:{user_id}")
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def clear_enrollment(self, user_id: str) -> None:
        self._ensure()
        with self.transaction() as conn:
            conn.execute("DELETE FROM meta WHERE key = ?", (f"sync_enrollment:{user_id}",))

    def list_enrollments(self) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute(
                "SELECT key, value FROM meta WHERE key LIKE 'sync_enrollment:%'").fetchall()
        result = []
        for row in rows:
            user_id = row["key"].split(":", 1)[1]
            try:
                data = json.loads(row["value"])
            except ValueError:
                continue
            if isinstance(data, dict):
                result.append({"user_id": user_id, **data})
        return result

    # -- events / outbox ----------------------------------------------------
    def _insert_event(self, conn: sqlite3.Connection, *, user_id: str, device_id: Optional[str],
                      event_type: str, payload: dict, event_id: Optional[str] = None,
                      occurred_at: Optional[str] = None, enqueue: bool = True) -> dict:
        payload = validate_event(event_type, payload)
        event_id = event_id or new_id()
        occurred_at = occurred_at or utc_now()
        conn.execute(
            "INSERT INTO events (id, user_id, device_id, type, schema_version, occurred_at,"
            " payload, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (event_id, user_id, device_id, event_type, EVENT_SCHEMA_VERSION, occurred_at,
             json.dumps(payload, sort_keys=True, separators=(",", ":")), utc_now()))
        if enqueue:
            conn.execute("INSERT INTO outbox (event_id, created_at) VALUES (?, ?)",
                         (event_id, utc_now()))
        return {"id": event_id, "user_id": user_id, "device_id": device_id,
                "type": event_type, "schema_version": EVENT_SCHEMA_VERSION,
                "occurred_at": occurred_at, "payload": payload}

    def record_quiz_attempt(self, *, user_id: str, device_id: Optional[str], question_id: str,
                            choice: int, correct: bool, topic: str = "",
                            enqueue: bool = True) -> dict:
        """Store a graded answer and its outbox event atomically."""
        self._ensure()
        attempt_id = new_id()
        now = utc_now()
        payload = {"question_id": question_id, "choice": choice, "correct": bool(correct),
                   "topic": topic}
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO quiz_attempts (id, user_id, device_id, question_id, choice, correct,"
                " topic, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (attempt_id, user_id, device_id, question_id, choice, int(bool(correct)),
                 topic, now))
            event = self._insert_event(conn, user_id=user_id, device_id=device_id,
                                       event_type="quiz.attempt", payload=payload,
                                       enqueue=enqueue)
        return {"id": attempt_id, "event_id": event["id"], "created_at": now, **payload}

    def list_quiz_attempts(self, user_id: str, limit: int = 200) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute(
                "SELECT id, question_id, choice, correct, topic, created_at FROM quiz_attempts"
                " WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT ?",
                (user_id, limit)).fetchall()
        return [{**dict(row), "correct": bool(row["correct"])} for row in rows]

    def quiz_summary(self, user_id: str) -> dict:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS attempts, COALESCE(SUM(correct), 0) AS correct"
                " FROM quiz_attempts WHERE user_id = ?", (user_id,)).fetchone()
        attempts = int(row["attempts"])
        correct = int(row["correct"])
        return {"attempts": attempts, "correct": correct,
                "accuracy": round(correct / attempts, 3) if attempts else None}

    def add_bookmark(self, *, user_id: str, device_id: Optional[str], question_id: str,
                     note: str = "", enqueue: bool = True) -> dict:
        self._ensure()
        bookmark_id = new_id()
        now = utc_now()
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT id FROM bookmarks WHERE user_id = ? AND question_id = ? AND deleted_at IS NULL",
                (user_id, question_id)).fetchone()
            if existing:
                conn.execute("UPDATE bookmarks SET note = ? WHERE id = ?", (note, existing["id"]))
                bookmark_id = existing["id"]
            else:
                conn.execute(
                    "INSERT INTO bookmarks (id, user_id, device_id, question_id, note, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (bookmark_id, user_id, device_id, question_id, note, now))
            event = self._insert_event(conn, user_id=user_id, device_id=device_id,
                                       event_type="bookmark.add",
                                       payload={"question_id": question_id, "note": note},
                                       enqueue=enqueue)
        return {"id": bookmark_id, "question_id": question_id, "note": note,
                "created_at": now, "event_id": event["id"]}

    def remove_bookmark(self, *, user_id: str, device_id: Optional[str], question_id: str,
                        enqueue: bool = True) -> bool:
        self._ensure()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT id FROM bookmarks WHERE user_id = ? AND question_id = ? AND deleted_at IS NULL",
                (user_id, question_id)).fetchone()
            if not row:
                return False
            conn.execute("UPDATE bookmarks SET deleted_at = ? WHERE id = ?", (utc_now(), row["id"]))
            self._insert_event(conn, user_id=user_id, device_id=device_id,
                               event_type="bookmark.remove",
                               payload={"question_id": question_id}, enqueue=enqueue)
        return True

    def list_bookmarks(self, user_id: str) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute(
                "SELECT id, question_id, note, created_at FROM bookmarks"
                " WHERE user_id = ? AND deleted_at IS NULL ORDER BY created_at DESC",
                (user_id,)).fetchall()
        return [dict(row) for row in rows]

    def add_chat_message(self, *, user_id: str, device_id: Optional[str], session_id: str,
                         role: str, content: str, sync: bool) -> dict:
        """Persist one chat message. Outbox only when chat sync is opted in."""
        self._ensure()
        message_id = new_id()
        now = utc_now()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO chat_messages (id, user_id, device_id, session_id, role, content,"
                " created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (message_id, user_id, device_id, session_id, role, content, now))
            event = self._insert_event(
                conn, user_id=user_id, device_id=device_id, event_type="chat.message",
                payload={"session_id": session_id, "role": role, "content": content},
                enqueue=sync)
        return {"id": message_id, "role": role, "content": content, "created_at": now,
                "event_id": event["id"] if sync else None}

    def chat_history(self, user_id: str, session_id: str, limit: int = 100) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM chat_messages"
                " WHERE user_id = ? AND session_id = ? ORDER BY created_at, id LIMIT ?",
                (user_id, session_id, limit)).fetchall()
        return [dict(row) for row in rows]

    def clear_chat_history(self, user_id: str, session_id: Optional[str] = None) -> int:
        self._ensure()
        with self.transaction() as conn:
            if session_id is None:
                cur = conn.execute("DELETE FROM chat_messages WHERE user_id = ?", (user_id,))
            else:
                cur = conn.execute("DELETE FROM chat_messages WHERE user_id = ? AND session_id = ?",
                                   (user_id, session_id))
            return cur.rowcount

    def export_user_data(self, user_id: str) -> Optional[dict]:
        """Export a user's records without password, session, or device secrets."""
        self._ensure()
        with self._reader() as conn:
            user = conn.execute(
                "SELECT id, email, username, display_name, role, email_verified, created_at, updated_at"
                " FROM users WHERE id = ?", (user_id,)).fetchone()
            if user is None:
                return None
            data = {
                "exported_at": utc_now(),
                "account": dict(user),
                "quiz_attempts": [dict(row) for row in conn.execute(
                    "SELECT question_id, choice, correct, topic, created_at FROM quiz_attempts"
                    " WHERE user_id = ? ORDER BY created_at, id", (user_id,)).fetchall()],
                "bookmarks": [dict(row) for row in conn.execute(
                    "SELECT question_id, note, created_at, deleted_at FROM bookmarks"
                    " WHERE user_id = ? ORDER BY created_at, id", (user_id,)).fetchall()],
                "chat_messages": [dict(row) for row in conn.execute(
                    "SELECT session_id, role, content, created_at FROM chat_messages"
                    " WHERE user_id = ? ORDER BY created_at, id", (user_id,)).fetchall()],
                "devices": [dict(row) for row in conn.execute(
                    "SELECT id, name, created_at, last_seen_at, revoked_at FROM devices"
                    " WHERE user_id = ? ORDER BY created_at, id", (user_id,)).fetchall()],
                "classes": [dict(row) for row in conn.execute(
                    "SELECT id, name, instructor_id, created_at FROM classes"
                    " WHERE instructor_id = ? ORDER BY created_at, id", (user_id,)).fetchall()],
                "chat_sync_opt_in": self.get_bool_meta(f"chat_sync:{user_id}", False),
                "consent_records": [dict(row) for row in conn.execute(
                    "SELECT at, action, detail FROM audit_log"
                    " WHERE actor_id = ? AND action = 'user.chat_sync' ORDER BY id", (user_id,)).fetchall()],
            }
        return data

    def enqueue_event(self, *, user_id: str, device_id: Optional[str], event_type: str,
                      payload: dict) -> dict:
        self._ensure()
        with self.transaction() as conn:
            return self._insert_event(conn, user_id=user_id, device_id=device_id,
                                      event_type=event_type, payload=payload)

    def apply_synced_event(self, *, user_id: str, device_id: Optional[str], event: dict) -> bool:
        """Store one event uploaded by a device. Returns False for duplicates.

        The event id is the idempotency key, so a client may retry a batch as
        often as it likes after a network failure.
        """
        self._ensure()
        event_id = str(event.get("id") or "")[:64]
        event_type = str(event.get("type") or "")
        if not event_id or len(event_id) < 8:
            raise ValueError("event id is required")
        payload = validate_event(event_type, event.get("payload") or {})
        occurred_at = str(event.get("occurred_at") or "")[:40] or utc_now()
        with self.transaction() as conn:
            exists = conn.execute("SELECT 1 FROM events WHERE id = ?", (event_id,)).fetchone()
            if exists:
                return False
            conn.execute(
                "INSERT INTO events (id, user_id, device_id, type, schema_version, occurred_at,"
                " payload, created_at, synced_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (event_id, user_id, device_id, event_type, EVENT_SCHEMA_VERSION, occurred_at,
                 json.dumps(payload, sort_keys=True, separators=(",", ":")), utc_now(), utc_now()))
            if event_type == "quiz.attempt":
                conn.execute(
                    "INSERT OR IGNORE INTO quiz_attempts (id, user_id, device_id, question_id,"
                    " choice, correct, topic, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (event_id, user_id, device_id, payload["question_id"], payload["choice"],
                     int(payload["correct"]), payload.get("topic", ""), occurred_at))
            elif event_type == "bookmark.add":
                existing = conn.execute(
                    "SELECT id FROM bookmarks WHERE user_id = ? AND question_id = ?"
                    " AND deleted_at IS NULL",
                    (user_id, payload["question_id"])).fetchone()
                if existing:
                    conn.execute("UPDATE bookmarks SET note = ? WHERE id = ?",
                                 (payload.get("note", ""), existing["id"]))
                else:
                    conn.execute(
                        "INSERT INTO bookmarks (id, user_id, device_id, question_id, note, created_at)"
                        " VALUES (?, ?, ?, ?, ?, ?)",
                        (new_id(), user_id, device_id, payload["question_id"],
                         payload.get("note", ""), occurred_at))
            elif event_type == "bookmark.remove":
                conn.execute(
                    "UPDATE bookmarks SET deleted_at = ? WHERE user_id = ? AND question_id = ?"
                    " AND deleted_at IS NULL", (utc_now(), user_id, payload["question_id"]))
            elif event_type == "chat.message":
                conn.execute(
                    "INSERT OR IGNORE INTO chat_messages (id, user_id, device_id, session_id,"
                    " role, content, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (event_id, user_id, device_id, payload["session_id"], payload["role"],
                     payload["content"], occurred_at))
        return True

    def pending_events(self, limit: int = 100, now: Optional[float] = None,
                       user_id: Optional[str] = None) -> List[dict]:
        self._ensure()
        now = time.time() if now is None else now
        where = ["o.synced_at IS NULL", "o.next_attempt_at <= ?"]
        params: List = [now]
        if user_id:
            where.append("e.user_id = ?")
            params.append(user_id)
        params.append(limit)
        with self._reader() as conn:
        # Scope clauses contain only fixed SQL; user ids and limits are bound.
            rows = conn.execute(
                "SELECT e.id, e.user_id, e.device_id, e.type, e.schema_version, e.occurred_at,"
                " e.payload, o.attempts FROM events e JOIN outbox o ON o.event_id = e.id"
            " WHERE " + " AND ".join(where) +  # nosec B608
                " ORDER BY o.next_attempt_at, e.created_at LIMIT ?", params).fetchall()
        events = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item["payload"])
            events.append(item)
        return events

    @staticmethod
    def _outbox_scope(user_id: Optional[str]) -> tuple[str, List]:
        if not user_id:
            return "", []
        return (" JOIN events e ON e.id = outbox.event_id WHERE e.user_id = ?", [user_id])

    def pending_count(self, user_id: Optional[str] = None) -> int:
        self._ensure()
        clause, params = self._outbox_scope(user_id)
        if clause:
            sql = "SELECT COUNT(*) FROM outbox" + clause + " AND outbox.synced_at IS NULL"  # nosec B608
        else:
            sql = "SELECT COUNT(*) FROM outbox WHERE synced_at IS NULL"
        with self._reader() as conn:
            return int(conn.execute(sql, params).fetchone()[0])

    def failed_count(self, user_id: Optional[str] = None) -> int:
        self._ensure()
        clause, params = self._outbox_scope(user_id)
        cond = " outbox.synced_at IS NULL AND outbox.attempts > 0"
        sql = "SELECT COUNT(*) FROM outbox" + (clause + " AND" + cond if clause else " WHERE" + cond)  # nosec B608
        with self._reader() as conn:
            return int(conn.execute(sql, params).fetchone()[0])

    def oldest_pending_at(self, user_id: Optional[str] = None) -> Optional[str]:
        self._ensure()
        clause, params = self._outbox_scope(user_id)
        cond = " outbox.synced_at IS NULL"
        sql = "SELECT MIN(outbox.created_at) FROM outbox" + (clause + " AND" + cond if clause else " WHERE" + cond)  # nosec B608
        with self._reader() as conn:
            row = conn.execute(sql, params).fetchone()
        return row[0] if row and row[0] else None

    def mark_synced(self, event_ids: Iterable[str]) -> int:
        self._ensure()
        ids = list(event_ids)
        if not ids:
            return 0
        now_iso = utc_now()
        with self.transaction() as conn:
            count = 0
            for event_id in ids:
                cur = conn.execute(
                    "UPDATE outbox SET synced_at = ?, last_error = '' WHERE event_id = ?"
                    " AND synced_at IS NULL", (now_iso, event_id))
                if cur.rowcount:
                    conn.execute("UPDATE events SET synced_at = ? WHERE id = ?", (now_iso, event_id))
                    count += 1
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('last_sync_at', ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value", (now_iso,))
        return count

    def mark_failed(self, event_ids: Iterable[str], error: str, *,
                    base_delay: float, max_delay: float) -> List[dict]:
        """Record a failed attempt and schedule an exponential retry with jitter."""
        import random
        self._ensure()
        scheduled = []
        now = time.time()
        with self.transaction() as conn:
            for event_id in list(event_ids):
                row = conn.execute(
                    "SELECT attempts FROM outbox WHERE event_id = ? AND synced_at IS NULL",
                    (event_id,)).fetchone()
                if not row:
                    continue
                attempts = int(row["attempts"]) + 1
                delay = min(max_delay, base_delay * (2 ** (attempts - 1)))
                delay *= random.uniform(0.7, 1.3)  # jitter
                next_at = now + delay
                conn.execute(
                    "UPDATE outbox SET attempts = ?, next_attempt_at = ?, last_error = ?"
                    " WHERE event_id = ?", (attempts, next_at, error[:500], event_id))
                scheduled.append({"event_id": event_id, "attempts": attempts,
                                  "next_attempt_at": next_at})
        return scheduled

    def force_retry_now(self) -> int:
        self._ensure()
        with self.transaction() as conn:
            cur = conn.execute("UPDATE outbox SET next_attempt_at = 0 WHERE synced_at IS NULL")
            return cur.rowcount

    def outbox_stats(self, user_id: Optional[str] = None) -> dict:
        self._ensure()
        with self._reader() as conn:
            last = conn.execute("SELECT value FROM meta WHERE key = 'last_sync_at'").fetchone()
        return {"pending": self.pending_count(user_id),
                "failed": self.failed_count(user_id),
                "oldest_pending_at": self.oldest_pending_at(user_id),
                "last_sync_at": last[0] if last else None}

    # -- classes / invites --------------------------------------------------
    def create_class(self, name: str, instructor_id: Optional[str]) -> dict:
        self._ensure()
        class_id = new_id()
        with self.transaction() as conn:
            conn.execute("INSERT INTO classes (id, name, instructor_id, created_at) VALUES (?, ?, ?, ?)",
                         (class_id, name[:200], instructor_id, utc_now()))
        return self.get_class(class_id)  # type: ignore[return-value]

    def get_class(self, class_id: str) -> Optional[dict]:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute("SELECT * FROM classes WHERE id = ?", (class_id,)).fetchone()
        return dict(row) if row else None

    def list_classes(self) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute("SELECT * FROM classes ORDER BY name").fetchall()
        return [dict(row) for row in rows]

    def add_class_member(self, class_id: str, student_id: str) -> None:
        self._ensure()
        try:
            with self.transaction() as conn:
                conn.execute("INSERT INTO class_members (class_id, student_id, created_at)"
                             " VALUES (?, ?, ?)", (class_id, student_id, utc_now()))
        except sqlite3.IntegrityError:
            raise ConflictError("That student is already in the class.") from None

    def remove_class_member(self, class_id: str, student_id: str) -> bool:
        self._ensure()
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM class_members WHERE class_id = ? AND student_id = ?",
                               (class_id, student_id))
            return cur.rowcount > 0

    def class_members(self, class_id: str) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute(
                "SELECT u.id, u.email, u.username, u.display_name FROM class_members m"
                " JOIN users u ON u.id = m.student_id WHERE m.class_id = ? ORDER BY u.username",
                (class_id,)).fetchall()
        return [dict(row) for row in rows]

    def classes_for_instructor(self, instructor_id: str) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute("SELECT * FROM classes WHERE instructor_id = ? ORDER BY name",
                                (instructor_id,)).fetchall()
        return [dict(row) for row in rows]

    def classes_for_student(self, student_id: str) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute(
                "SELECT c.* FROM class_members m JOIN classes c ON c.id = m.class_id"
                " WHERE m.student_id = ? ORDER BY c.name", (student_id,)).fetchall()
        return [dict(row) for row in rows]

    def instructor_can_view(self, instructor_id: str, student_id: str) -> bool:
        self._ensure()
        with self._reader() as conn:
            row = conn.execute(
                "SELECT 1 FROM class_members m JOIN classes c ON c.id = m.class_id"
                " WHERE m.student_id = ? AND c.instructor_id = ? LIMIT 1",
                (student_id, instructor_id)).fetchone()
        return row is not None

    def create_invite(self, *, role: str, token_hash: str, created_by: Optional[str],
                      expires_at: float, class_id: Optional[str] = None) -> dict:
        self._ensure()
        invite_id = new_id()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO invites (id, token_hash, role, class_id, created_by, created_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (invite_id, token_hash, role, class_id, created_by, utc_now(), expires_at))
        return {"id": invite_id, "role": role, "class_id": class_id, "expires_at": expires_at}

    def consume_invite(self, token_hash: str) -> Optional[dict]:
        self._ensure()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM invites WHERE token_hash = ? AND used_at IS NULL AND expires_at > ?",
                (token_hash, time.time())).fetchone()
            if not row:
                return None
            conn.execute("UPDATE invites SET used_at = ? WHERE id = ?", (utc_now(), row["id"]))
            return dict(row)

    # -- audit --------------------------------------------------------------
    def _audit(self, conn: sqlite3.Connection, actor_id: Optional[str], action: str,
               target: str = "", detail: str = "") -> None:
        conn.execute("INSERT INTO audit_log (at, actor_id, action, target, detail)"
                     " VALUES (?, ?, ?, ?, ?)", (utc_now(), actor_id, action, target, detail[:1000]))

    def audit(self, actor_id: Optional[str], action: str, target: str = "", detail: str = "") -> None:
        self._ensure()
        with self.transaction() as conn:
            self._audit(conn, actor_id, action, target, detail)

    def recent_audit(self, limit: int = 50) -> List[dict]:
        self._ensure()
        with self._reader() as conn:
            rows = conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    # -- deletion -----------------------------------------------------------
    def delete_user_data(self, user_id: str, *, delete_account: bool = False) -> dict:
        """Delete a user's study data, optionally the account itself."""
        self._ensure()
        with self.transaction() as conn:
            counts = {}
            for table in ("quiz_attempts", "bookmarks", "chat_messages"):
                # Table names come from this fixed tuple; the user id is bound.
                cur = conn.execute(f"DELETE FROM {table} WHERE user_id = ?",  # nosec B608
                                   (user_id,))
                counts[table] = cur.rowcount
            # Remove queued events too: the server never sees deleted study data.
            event_ids = [r[0] for r in conn.execute(
                "SELECT id FROM events WHERE user_id = ?", (user_id,)).fetchall()]
            conn.execute("DELETE FROM events WHERE user_id = ?", (user_id,))
            counts["events"] = len(event_ids)
            conn.execute("UPDATE devices SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                         (utc_now(), user_id))
            conn.execute("UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                         (utc_now(), user_id))
            if delete_account:
                conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
                counts["account"] = 1
            self._audit(conn, user_id, "user.data_delete", user_id,
                        json.dumps({"delete_account": delete_account}))
        return counts
