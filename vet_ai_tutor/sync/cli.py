"""Command-line control for local study-record sync.

Enrollment ties a **local** account to a remote sync server: the device token
is written to a per-user file (mode 0600) and the local account records which
device it owns.  The API keeps working fully offline whether or not this has
been run; without enrollment the outbox simply never uploads.

    python -m vet_ai_tutor.sync enroll --local-user alice@example.org
    python -m vet_ai_tutor.sync status
    python -m vet_ai_tutor.sync ping
    python -m vet_ai_tutor.sync now
    python -m vet_ai_tutor.sync unenroll --local-user alice@example.org

Secrets are never passed on the command line unless ``--password`` is given
explicitly (it then appears in shell history and is discouraged).
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
from typing import Any, Optional

from vet_ai_tutor.accounts.security import normalize_email
from vet_ai_tutor.accounts.service import AccountService, AuthError, get_account_service
from vet_ai_tutor.config import Settings, get_settings
from vet_ai_tutor.sync import client
from vet_ai_tutor.sync import worker


def _lookup_local(svc: AccountService, value: str) -> Optional[dict]:
    """Resolve one local account by id, email or username."""
    ident = value.strip()
    if not ident:
        return None
    user = svc.store.get_user(ident)
    if not user and "@" in ident:
        user = svc.store.get_user_by_email(normalize_email(ident))
    if not user:
        user = svc.store.get_user_by_username(ident)
    return user


def _resolve_local(svc: AccountService, *, user_id: Optional[str] = None,
                   identifier: Optional[str] = None) -> dict:
    """Find the local account an outbox belongs to.

    ``user_id`` and ``identifier`` may both match an id, email or username.
    With neither flag a single-account machine resolves automatically; several
    accounts require an explicit choice so records are never uploaded under the
    wrong student.
    """
    if user_id:
        user = _lookup_local(svc, user_id)
        if not user:
            raise client.SyncError(f"No local account matches {user_id!r}.")
        return user
    if identifier:
        user = _lookup_local(svc, identifier)
        if not user:
            raise client.SyncError(f"No local account matches {identifier!r}.")
        return user
    users = svc.store.list_users()
    if len(users) == 1:
        return users[0]
    if not users:
        raise client.SyncError(
            "No local accounts exist yet. Register in the app before enrolling sync.")
    raise client.SyncError("Several local accounts exist; choose one with --local-user.")


def _format_stats(stats: dict) -> str:
    return (f"pending={stats.get('pending', 0)} failed={stats.get('failed', 0)} "
            f"oldest={stats.get('oldest_pending_at') or '-'} "
            f"last_sync={stats.get('last_sync_at') or 'never'}")


def _cmd_enroll(args, svc: AccountService, settings: Settings) -> int:
    user = _resolve_local(svc, user_id=args.local_user, identifier=args.identifier)
    if args.local_user and args.identifier:
        # Never store one student's server token under another local account.
        matched = _lookup_local(svc, args.identifier)
        if matched and matched["id"] != user["id"]:
            raise client.SyncError(
                f"--local-user and --identifier name different local accounts "
                f"({user['email']} vs {matched['email']}); refusing to enroll.")
    password = args.password or getpass.getpass(f"Sync server password for {args.identifier}: ")
    if not password:
        raise client.SyncError("No password supplied.")
    result = client.enroll(identifier=args.identifier, password=password,
                           device_name=args.device_name, totp_code=args.totp_code,
                           settings=settings, user_id=user["id"])
    device = result.get("device") or {}
    enrollment = svc.record_enrollment(
        user["id"],
        server_user_id=result.get("server_user_id"),
        device_id=device.get("id"),
        device_name=device.get("name") or args.device_name,
        token_file=result["token_file"])
    print(f"Enrolled local account {user['email']} as device "
          f"{enrollment['device_id'] or '(unknown)'}.")
    print(f"Token file: {enrollment['token_file']} (mode 0600)")
    return 0


def _cmd_status(args, svc: AccountService, settings: Settings) -> int:
    report: dict[str, Any] = {
        "sync_enabled": settings.sync_enabled,
        "server_configured": bool(settings.sync_url),
        "server_url": settings.sync_url or None,
        "users": [],
    }
    for item in svc.store.list_enrollments():
        user = svc.store.get_user(item["user_id"])
        report["users"].append({
            "user_id": item["user_id"],
            "email": user["email"] if user else None,
            "device_id": item.get("device_id"),
            "device_name": item.get("device_name"),
            "enrolled_at": item.get("enrolled_at"),
            "outbox": svc.store.outbox_stats(item["user_id"]),
        })
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(f"sync_enabled={report['sync_enabled']} "
          f"server_configured={report['server_configured']}"
          + (f" ({report['server_url']})" if report["server_url"] else ""))
    if not report["users"]:
        print("No local account is enrolled.")
        return 0
    for item in report["users"]:
        print(f"- {item['email'] or item['user_id']}: device={item['device_id'] or '-'} "
              f"enrolled_at={item['enrolled_at'] or '-'} {_format_stats(item['outbox'])}")
    return 0


def _cmd_ping(args, svc: AccountService, settings: Settings) -> int:
    user = _resolve_local(svc, user_id=args.local_user)
    reply = client.ping(settings, user_id=user["id"])
    print(f"Ping OK for {user['email']}: {json.dumps(reply, sort_keys=True)}")
    return 0


def _cmd_now(args, svc: AccountService, settings: Settings) -> int:
    if args.local_user:
        user = _resolve_local(svc, user_id=args.local_user)
        result = worker.run_once(svc, settings, user_id=user["id"])
    else:
        result = worker.run_once(svc, settings)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_unenroll(args, svc: AccountService, settings: Settings) -> int:
    user = _resolve_local(svc, user_id=args.local_user)
    removed = client.clear_token(settings, user_id=user["id"])
    svc.clear_enrollment(user["id"])
    detail = "removed the token file" if removed else "no token file was present"
    print(f"Unenrolled {user['email']} ({detail}). Local records were kept.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vet_ai_tutor.sync",
        description="Enroll and control local study-record sync.")
    sub = parser.add_subparsers(dest="command", required=True)

    enroll = sub.add_parser("enroll", help="exchange server credentials for a device token")
    enroll.add_argument("--identifier", required=True,
                        help="email or username on the sync server")
    enroll.add_argument("--local-user", default=None,
                        help="local account id/email/username whose records are uploaded")
    enroll.add_argument("--device-name", default="Vet AI Tutor")
    enroll.add_argument("--totp-code", default="", help="authenticator code for admin accounts")
    enroll.add_argument("--password", default=None,
                        help="password on the command line (discouraged; prompts otherwise)")
    enroll.set_defaults(func=_cmd_enroll)

    status = sub.add_parser("status", help="show enrollments and outbox state")
    status.add_argument("--json", action="store_true", help="machine-readable output")
    status.set_defaults(func=_cmd_status)

    ping = sub.add_parser("ping", help="verify the stored device token")
    ping.add_argument("--local-user", default=None)
    ping.set_defaults(func=_cmd_ping)

    now = sub.add_parser("now", help="upload pending events immediately")
    now.add_argument("--local-user", default=None,
                     help="upload one account (default: every enrolled account)")
    now.set_defaults(func=_cmd_now)

    unenroll = sub.add_parser("unenroll", help="forget the local enrollment and token")
    unenroll.add_argument("--local-user", default=None)
    unenroll.set_defaults(func=_cmd_unenroll)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    svc = get_account_service(settings)
    try:
        return args.func(args, svc, settings)
    except (client.SyncError, AuthError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
