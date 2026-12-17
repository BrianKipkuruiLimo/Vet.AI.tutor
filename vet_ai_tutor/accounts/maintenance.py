"""Scheduled clean-up of the local account database.

Runs inside the API process: shortly after start, then every
``VET_MAINTENANCE_INTERVAL`` seconds. It removes expired sessions and
single-use tokens, and records older than the retention settings
(chat history, audit log, acknowledged outbox rows), then compacts the file.

It never creates the database: a fresh single-user install without accounts
is left untouched.
"""
from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Optional

from vet_ai_tutor.accounts.store import LocalStore
from vet_ai_tutor.config import Settings

logger = logging.getLogger(__name__)

FIRST_RUN_DELAY = 60.0


def _cutoff(now: datetime, days: int) -> str:
    return (now - timedelta(days=days)).isoformat(timespec="seconds")


def run_maintenance(store: LocalStore, settings: Settings,
                    now: Optional[datetime] = None) -> Optional[dict]:
    """Purge expired and out-of-retention records. Returns counts, or None
    when there is no database yet."""
    if not os.path.exists(store.path):
        return None
    now = now or datetime.now(timezone.utc)
    counts = {
        "sessions": store.purge_expired_sessions(),
        "tokens": store.purge_expired_tokens(),
    }
    counts.update(store.purge_retention(
        chat_before=_cutoff(now, settings.retention_chat_days),
        audit_before=_cutoff(now, settings.retention_audit_days),
        outbox_before=_cutoff(now, settings.retention_outbox_days),
    ))
    if any(counts.values()):
        store.vacuum()
    counts["size_bytes"] = store.size_bytes()
    logger.info("Account database maintenance: %s", counts)
    return counts


def _loop(store: LocalStore, settings: Settings, stop: threading.Event,
          first_delay: float) -> None:
    delay = first_delay
    while not stop.wait(delay):
        try:
            run_maintenance(store, settings)
        except Exception:
            logger.exception("Account database maintenance failed; will retry next interval.")
        delay = settings.maintenance_interval


def start_background(settings: Settings,
                     first_delay: float = FIRST_RUN_DELAY) -> threading.Event:
    """Start the maintenance thread. Set the returned event to stop it."""
    stop = threading.Event()
    store = LocalStore(settings.local_state_db)
    threading.Thread(target=_loop, args=(store, settings, stop, first_delay),
                     name="vet-db-maintenance", daemon=True).start()
    return stop
