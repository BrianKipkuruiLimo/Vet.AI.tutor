#!/usr/bin/env python3
"""Create and verify maintenance-window backups of the runtime data directory."""
import argparse
import hashlib
import io
import json
import os
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


def _files(source: Path) -> list[Path]:
    if not source.is_dir():
        raise ValueError(f"Data directory does not exist: {source}")
    files = []
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Refusing to back up symlink: {path}")
        if path.is_file():
            files.append(path)
    if not files:
        raise ValueError(f"Refusing to create an empty backup: {source}")
    return files


def _hash_stream(stream) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return _hash_stream(stream)


def create_backup(source: Path, archive: Path) -> str:
    source = source.resolve()
    files = _files(source)
    if archive.exists():
        raise FileExistsError(f"Refusing to overwrite backup: {archive}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": {
            path.relative_to(source).as_posix(): {
                "sha256": _sha256(path),
                "mode": path.stat().st_mode & 0o777,
            }
            for path in files
        },
    }
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=archive.parent, prefix=f".{archive.name}.", suffix=".tmp", delete=False
        ) as temp:
            temp_path = Path(temp.name)
        with tarfile.open(temp_path, "w:gz") as bundle:
            for path in files:
                bundle.add(path, arcname=PurePosixPath("payload") / path.relative_to(source).as_posix())
            info = tarfile.TarInfo("manifest.json")
            content = json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8")
            info.size = len(content)
            bundle.addfile(info, io.BytesIO(content))
        os.link(temp_path, archive)
        temp_path.unlink()
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    return _sha256(archive)


def verify_backup(archive: Path) -> dict:
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)):
            raise ValueError("Backup contains duplicate archive paths.")
        if any(not member.isfile() for member in members):
            raise ValueError("Backup contains a non-file member.")
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe backup path: {name}")
            if name != "manifest.json" and not name.startswith("payload/"):
                raise ValueError(f"Unexpected backup path: {name}")
        manifest_stream = bundle.extractfile("manifest.json")
        if manifest_stream is None:
            raise ValueError("Backup manifest is missing.")
        manifest = json.load(manifest_stream)
        expected = manifest.get("files")
        if not isinstance(expected, dict) or set(expected) != {
            name.removeprefix("payload/") for name in names if name.startswith("payload/")
        }:
            raise ValueError("Backup manifest file list does not match the archive.")
        for relative, details in expected.items():
            if not isinstance(details, dict) or not isinstance(details.get("sha256"), str):
                raise ValueError(f"Invalid backup checksum entry: {relative}")
            stream = bundle.extractfile(f"payload/{relative}")
            if stream is None or _hash_stream(stream) != details["sha256"]:
                raise ValueError(f"Backup checksum mismatch: {relative}")
        return manifest


def restore_to_staging(archive: Path, destination: Path) -> None:
    verify_backup(archive)
    if destination.is_symlink():
        raise ValueError(f"Restore destination cannot be a symlink: {destination}")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Restore destination must be empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle.getmembers():
            if member.name == "manifest.json":
                continue
            relative = PurePosixPath(member.name).relative_to("payload")
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            stream = bundle.extractfile(member)
            if stream is None:
                raise ValueError(f"Could not read backup member: {member.name}")
            with target.open("xb") as output:
                output.write(stream.read())
            os.chmod(target, member.mode & 0o777)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    backup = commands.add_parser("backup", help="create a compressed data backup")
    backup.add_argument("--source", type=Path, required=True)
    backup.add_argument("--archive", type=Path, required=True)
    verify = commands.add_parser("verify", help="verify archive paths and checksums")
    verify.add_argument("--archive", type=Path, required=True)
    restore = commands.add_parser("restore", help="restore verified data into an empty staging directory")
    restore.add_argument("--archive", type=Path, required=True)
    restore.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "backup":
        print(f"PASS: backup created; sha256={create_backup(args.source, args.archive)}")
    elif args.command == "verify":
        manifest = verify_backup(args.archive)
        print(f"PASS: verified {len(manifest['files'])} files from {manifest['created_at']}")
    else:
        restore_to_staging(args.archive, args.destination)
        print(f"PASS: verified backup restored to staging directory {args.destination}")


if __name__ == "__main__":
    main()
