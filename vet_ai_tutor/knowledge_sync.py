"""Signed knowledge update channel.

The app never trusts a downloaded index until it has been verified.  A release
is described by a small JSON manifest::

    {
      "channel": "stable",
      "version": "v2026.03.01",
      "url": "https://example.org/knowledge/vet_patch.zip",
      "sha256": "<64 hex characters>",
      "size": 12345678
    }

The referenced ZIP is itself signed with the developer's Ed25519 key and is
applied atomically by ``scripts.apply_data_patch`` (signature, checksums and
database contents are all validated before the live index is replaced).

Machines that never reach the network can import a signed bundle directly with
:func:`import_bundle`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import ssl
import tempfile
import threading
import urllib.error
import urllib.request
from typing import Callable, Optional
from urllib.parse import urljoin, urlparse

from vet_ai_tutor.config import MAX_PATCH_BYTES, UPDATE_LOG_PATH, Settings, get_settings, project_path

logger = logging.getLogger(__name__)

USER_AGENT = "VetAITutor-knowledge/1.0"
MANIFEST_LIMIT = 1024 * 1024
UPDATE_LOG = UPDATE_LOG_PATH


class KnowledgeSyncError(RuntimeError):
    """A knowledge release could not be fetched, verified or applied."""


def _manifest_url(settings: Settings) -> str:
    if settings.knowledge_manifest_url:
        return settings.knowledge_manifest_url
    if settings.knowledge_sync_url:
        return (settings.knowledge_sync_url.rstrip("/")
                + f"/knowledge/{settings.knowledge_channel}/manifest.json")
    return ""


def _open(url: str, *, timeout: int):
    parsed = urlparse(url)
    if parsed.username or parsed.password or not (
        parsed.scheme == "https"
        or (parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"})
    ):
        raise KnowledgeSyncError("Knowledge URLs must use HTTPS (HTTP is allowed only on localhost).")
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    context = ssl.create_default_context()
    # Scheme validation above prevents file/custom URL handlers.
    return urllib.request.urlopen(request, timeout=timeout, context=context)  # nosec B310


def _validate_manifest(manifest: dict, base_url: str) -> dict:
    if not isinstance(manifest, dict):
        raise KnowledgeSyncError("Knowledge manifest must be a JSON object.")
    version = manifest.get("version")
    if not isinstance(version, str) or not version.strip():
        raise KnowledgeSyncError("Knowledge manifest is missing a version.")
    url = manifest.get("url")
    if not isinstance(url, str) or not url.strip():
        raise KnowledgeSyncError("Knowledge manifest is missing a patch URL.")
    digest = manifest.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise KnowledgeSyncError("Knowledge manifest has no SHA-256 checksum.")
    try:
        int(digest, 16)
    except ValueError:
        raise KnowledgeSyncError("Knowledge manifest checksum is not hexadecimal.") from None
    size = manifest.get("size")
    if not isinstance(size, int) or size <= 0:
        raise KnowledgeSyncError("Knowledge manifest has an invalid patch size.")
    if size > MAX_PATCH_BYTES:
        raise KnowledgeSyncError("Knowledge patch exceeds the configured size limit.")
    channel = manifest.get("channel")
    if channel is not None and not isinstance(channel, str):
        raise KnowledgeSyncError("Knowledge manifest channel is invalid.")
    resolved_url = urljoin(base_url, url)
    base = urlparse(base_url)
    target = urlparse(resolved_url)
    if target.scheme != base.scheme or target.netloc.casefold() != base.netloc.casefold():
        raise KnowledgeSyncError("Knowledge patch URL must remain on the configured manifest origin.")
    if target.username or target.password:
        raise KnowledgeSyncError("Knowledge patch URL must not contain credentials.")
    return {**manifest, "version": version.strip(), "url": resolved_url,
            "sha256": digest.lower(), "size": size}


def fetch_manifest(settings: Optional[Settings] = None) -> dict:
    """Fetch and sanity-check the signed release manifest (does not apply it)."""
    settings = settings or get_settings()
    url = _manifest_url(settings)
    if not url:
        raise KnowledgeSyncError("No knowledge manifest URL is configured.")
    try:
        with _open(url, timeout=settings.sync_timeout) as response:
            raw = response.read(MANIFEST_LIMIT + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise KnowledgeSyncError(f"Could not fetch the knowledge manifest: {exc}") from None
    if len(raw) > MANIFEST_LIMIT:
        raise KnowledgeSyncError("Knowledge manifest is too large.")
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise KnowledgeSyncError("Knowledge manifest is not valid JSON.") from None
    return _validate_manifest(manifest, url)


def current_version() -> Optional[str]:
    """Version of the last successfully applied patch, if any."""
    path = project_path(UPDATE_LOG)
    try:
        with open(path, encoding="utf-8") as handle:
            history = json.load(handle)
    except (OSError, ValueError):
        return None
    if isinstance(history, list) and history:
        version = history[-1].get("version") if isinstance(history[-1], dict) else None
        return version if isinstance(version, str) else None
    return None


def _download(manifest: dict, settings: Settings) -> str:
    limit = int(manifest["size"])
    handle, path = tempfile.mkstemp(prefix="vet-knowledge-", suffix=".zip")
    digest = hashlib.sha256()
    written = 0
    try:
        with os.fdopen(handle, "wb") as out:
            try:
                with _open(manifest["url"], timeout=settings.sync_timeout) as response:
                    while True:
                        chunk = response.read(1024 * 256)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > limit:
                            raise KnowledgeSyncError(
                                "Knowledge patch is larger than the manifest states.")
                        digest.update(chunk)
                        out.write(chunk)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise KnowledgeSyncError(f"Could not download the knowledge patch: {exc}") from None
        if written != limit or digest.hexdigest() != manifest["sha256"]:
            raise KnowledgeSyncError("Downloaded knowledge patch failed checksum verification.")
        return path
    except Exception:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise


def apply_manifest(manifest: dict, settings: Optional[Settings] = None,
                   *, force: bool = False) -> dict:
    """Download, verify and atomically apply a release manifest."""
    settings = settings or get_settings()
    version = manifest["version"]
    if not force and version == current_version():
        return {"updated": False, "version": version, "reason": "already current"}
    path = _download(manifest, settings)
    try:
        from scripts.apply_data_patch import apply_patch
        result = apply_patch(path)
    except Exception as exc:
        raise KnowledgeSyncError(f"Knowledge patch could not be applied: {exc}") from exc
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    logger.info("Applied knowledge release %s", version)
    return {"updated": True, "version": version, **result}


def import_bundle(path: str, settings: Optional[Settings] = None) -> dict:
    """Apply a signed patch file already on disk (fully offline import)."""
    if not os.path.isfile(path):
        raise KnowledgeSyncError(f"No such patch file: {path}")
    try:
        from scripts.apply_data_patch import apply_patch
        result = apply_patch(path)
    except Exception as exc:
        raise KnowledgeSyncError(f"Knowledge patch could not be applied: {exc}") from exc
    logger.info("Imported knowledge bundle %s", result.get("version"))
    return {"updated": True, **result}


def check(settings: Optional[Settings] = None) -> dict:
    """Report whether a newer release is available without downloading it."""
    manifest = fetch_manifest(settings)
    current = current_version()
    return {"available": manifest["version"] != current,
            "version": manifest["version"], "current_version": current,
            "size": manifest["size"], "channel": manifest.get("channel")}


def update_if_newer(settings: Optional[Settings] = None, *,
                    force: bool = False) -> dict:
    manifest = fetch_manifest(settings)
    return apply_manifest(manifest, settings, force=force)


def _loop(stop: threading.Event, settings: Settings,
          on_applied: Optional[Callable[[dict], None]]) -> None:
    while not stop.is_set():
        try:
            manifest = fetch_manifest(settings)
            if manifest["version"] != current_version():
                if settings.knowledge_auto_apply:
                    result = apply_manifest(manifest, settings)
                    if on_applied:
                        on_applied(result)
                else:
                    logger.info("Knowledge release %s is available (auto-apply is off).",
                                manifest["version"])
        except Exception:
            logger.exception("Knowledge update check failed")
        stop.wait(settings.knowledge_check_interval)


def start_background(settings: Optional[Settings] = None,
                     stop_event: Optional[threading.Event] = None,
                     on_applied: Optional[Callable[[dict], None]] = None
                     ) -> tuple[Optional[threading.Thread], threading.Event]:
    """Start the periodic knowledge check when a manifest URL is configured."""
    settings = settings or get_settings()
    stop = stop_event or threading.Event()
    if not _manifest_url(settings):
        return None, stop
    thread = threading.Thread(target=_loop, args=(stop, settings, on_applied),
                              name="vet-knowledge", daemon=True)
    thread.start()
    logger.info("Knowledge update worker started (interval=%ss).",
                settings.knowledge_check_interval)
    return thread, stop


def _cli(argv=None) -> int:
    """Offline-friendly knowledge release management.

        python -m vet_ai_tutor.knowledge_sync check
        python -m vet_ai_tutor.knowledge_sync update [--force]
        python -m vet_ai_tutor.knowledge_sync import /path/to/vet_patch.zip
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="python -m vet_ai_tutor.knowledge_sync",
        description="Check, download or import signed knowledge releases.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="report whether a newer signed release is available")
    update = sub.add_parser("update", help="download and apply the newest signed release")
    update.add_argument("--force", action="store_true",
                        help="re-apply even when the version matches")
    imp = sub.add_parser("import", help="apply a signed patch file already on disk")
    imp.add_argument("patch", help="path to the signed .zip produced by create_data_patch")
    args = parser.parse_args(argv)

    try:
        if args.command == "check":
            result = check()
        elif args.command == "update":
            result = update_if_newer(force=args.force)
        else:
            result = import_bundle(args.patch)
    except KnowledgeSyncError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_cli())
