"""Background outbox worker.

Principle: the app stays fully usable offline.  Uploads happen in a daemon
thread; any failure is recorded on the outbox row and retried with exponential
backoff.  Nothing here ever blocks a question, quiz or local history read.
"""
from __future__ import annotations

import logging
import threading
from typing import Optional

from vet_ai_tutor.accounts.service import AccountService
from vet_ai_tutor.config import Settings, get_settings
from vet_ai_tutor.sync import client

logger = logging.getLogger(__name__)

BASE_RETRY_SECONDS = 5.0


def _wire_event(row: dict) -> dict:
    return {
        "id": row["id"],
        "type": row["type"],
        "schema_version": row.get("schema_version", 1),
        "occurred_at": row.get("occurred_at", ""),
        "payload": row.get("payload") or {},
    }


def run_once(svc: AccountService, settings: Optional[Settings] = None,
             user_id: Optional[str] = None) -> dict:
    """Upload one batch.  Safe to call concurrently; returns a small summary.

    With no ``user_id`` every locally enrolled account gets its own batch, so a
    shared machine never uploads one student's records under another's device.
    """
    settings = settings or svc.settings
    if not settings.sync_enabled:
        return {"skipped": "sync disabled"}
    if not settings.sync_url:
        return {"skipped": "no sync server configured"}

    if user_id is None:
        enrollments = svc.store.list_enrollments()
        if not enrollments:
            return {"skipped": "device not enrolled"}
        results = []
        for item in enrollments:
            try:
                results.append({"user_id": item["user_id"],
                                **run_once(svc, settings, user_id=item["user_id"])})
            except Exception as exc:  # one bad account must not stop the rest
                logger.exception("Sync failed for one local account")
                results.append({"user_id": item["user_id"], "error": str(exc)})
        return {"users": len(results), "results": results}

    if client.load_token(settings, user_id) is None:
        return {"skipped": "device not enrolled"}

    rows = svc.store.pending_events(limit=settings.sync_batch_size, user_id=user_id)
    if not rows:
        return {"sent": 0, "pending": svc.store.pending_count(user_id)}

    event_ids = [row["id"] for row in rows]
    try:
        reply = client.post_events([_wire_event(row) for row in rows],
                                   settings=settings, user_id=user_id)
    except client.SyncError as exc:
        delay = max(BASE_RETRY_SECONDS, float(exc.retry_after or 0))
        svc.store.mark_failed(event_ids, str(exc), base_delay=delay,
                              max_delay=settings.sync_max_backoff)
        logger.warning("Sync upload failed (%d events): %s", len(event_ids), exc)
        return {"sent": 0, "failed": len(event_ids), "error": str(exc)}

    errors = reply.get("errors") or []
    bad = {str(item).split(":", 1)[0] for item in errors}
    good = [event_id for event_id in event_ids if event_id not in bad]
    synced = svc.store.mark_synced(good)
    if bad:
        svc.store.mark_failed(bad, "; ".join(errors)[:500],
                              base_delay=BASE_RETRY_SECONDS,
                              max_delay=settings.sync_max_backoff)
    return {"sent": len(event_ids), "synced": synced, "rejected": len(bad),
            "pending": svc.store.pending_count(user_id)}


def _loop(stop: threading.Event, settings: Settings) -> None:
    from vet_ai_tutor.accounts.service import get_account_service

    while not stop.is_set():
        try:
            run_once(get_account_service(settings), settings)
        except Exception:
            # Never let a bug in sync take down the background thread silently.
            logger.exception("Unexpected sync worker error")
        stop.wait(settings.sync_interval)


def start_background(settings: Optional[Settings] = None,
                     stop_event: Optional[threading.Event] = None
                     ) -> tuple[Optional[threading.Thread], threading.Event]:
    """Start the daemon worker when a sync server is configured and enrolled."""
    settings = settings or get_settings()
    stop = stop_event or threading.Event()
    if not (settings.sync_enabled and settings.sync_url):
        return None, stop
    from vet_ai_tutor.accounts.service import get_account_service

    if not get_account_service(settings).store.list_enrollments():
        logger.info("Sync worker not started: no local account is enrolled.")
        return None, stop
    thread = threading.Thread(target=_loop, args=(stop, settings),
                              name="vet-sync", daemon=True)
    thread.start()
    logger.info("Sync worker started (interval=%ss).", settings.sync_interval)
    return thread, stop
