#!/usr/bin/env python3
"""Create the first administrator, or reset an administrator, on this computer.

Offline installs have no email, so an administrator verifies new accounts in
the app ("Pending accounts"). This script creates that first administrator.
It must be run on the PC that holds the account database: whoever can run it
already controls the database file, so no network or email step is needed.

    python scripts/create_admin.py                      # first administrator
    python scripts/create_admin.py --reset admin        # new password
    python scripts/create_admin.py --reset admin --new-totp

Passwords are typed at a hidden prompt, never passed on the command line.
Administrators also sign in with a 6-digit authenticator code (TOTP): add the
printed secret to an authenticator app (it works without internet).
"""
import argparse
import getpass
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vet_ai_tutor.accounts.service import AccountService, AuthError  # noqa: E402
from vet_ai_tutor.accounts.store import LocalStore  # noqa: E402
from vet_ai_tutor.config import get_settings, project_path  # noqa: E402


def _password(prompt_input=getpass.getpass) -> str:
    first = prompt_input("New password: ")
    if first != prompt_input("Repeat password: "):
        raise AuthError("The passwords do not match.", status_code=422)
    return first


def _print_totp(result: dict) -> None:
    if result.get("totp_secret"):
        print("\nAuthenticator secret (shown once, keep it private):")
        print(f"  {result['totp_secret']}")
        print("Or add this link to an authenticator app:")
        print(f"  {result['totp_provisioning_uri']}")


def main(argv=None, prompt_input=getpass.getpass, text_input=input) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reset", metavar="EMAIL_OR_USERNAME",
                        help="reset this administrator's password instead of creating one")
    parser.add_argument("--new-totp", action="store_true",
                        help="with --reset: also issue a new authenticator secret")
    parser.add_argument("--db", help="account database (default: VET_LOCAL_STATE_DB)")
    args = parser.parse_args(argv)

    settings = get_settings()
    store = LocalStore(args.db or project_path(settings.local_state_db))
    service = AccountService(store, settings)
    try:
        if args.reset:
            result = service.reset_admin_locally(args.reset, _password(prompt_input),
                                                 new_totp=args.new_totp)
            print(f"Password reset for {result['user']['email']}; their sessions were signed out.")
        else:
            email = text_input("Administrator email: ").strip()
            username = text_input("Username (optional): ").strip()
            result = service.bootstrap_admin(email=email, username=username,
                                             password=_password(prompt_input))
            print(f"Administrator {result['user']['email']} created.")
        _print_totp(result)
    except AuthError as exc:
        print(f"Error: {exc.message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
