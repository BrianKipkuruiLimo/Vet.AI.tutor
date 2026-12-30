#!/usr/bin/env python3
"""Build the downloadable Vet AI Tutor release zips for Windows and Linux.

Each zip holds the app code, the knowledge index, the public key that verifies
knowledge patches, and that system's install/run scripts. On the student's
laptop the installer downloads the Python packages, Ollama and the models
(internet needed once); after that the tutor runs offline.

Usage (from the vet-ai-tutor directory, with the API stopped):
    python scripts/build_release.py                    # every target
    python scripts/build_release.py --target windows

Upload the zips and SHA256SUMS.txt from dist/ to a GitHub Release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vet_ai_tutor.config import Settings, get_settings, project_path  # noqa: E402

TARGETS = ("windows", "linux")
APP_FILES = ("pyproject.toml", "uv.lock", ".python-version", "requirements.txt", "README.md", "LICENSE")
APP_DIRS = ("vet_ai_tutor", "static", "scripts")
DOC_FILES = ("docs/OFFLINE_INSTALL.md",)
IGNORE_IN_CODE = shutil.ignore_patterns(
    "__pycache__", "*.pyc", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "*.pem", "*.key", ".env", "*.db", "*.sqlite", "*.log",
)
PRIVATE_KEY_RE = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----")
FORBIDDEN_NAMES = {".env", "patch_signing_key.pem", "sync_device_token", ".admin_token"}
# Where the shipped app (running on default settings) looks for them.
INDEX_DEST = Path(Settings.model_fields["vector_path"].default)
PUBLIC_KEY_DEST = Path(Settings.model_fields["patch_public_key_path"].default)


def default_setting(name: str) -> str:
    """The shipped app has no .env, so it runs on the defaults, not on this machine's settings."""
    return str(Settings.model_fields[name].default)


def project_version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def ensure_api_stopped() -> None:
    """Copying the index while the API writes to it can produce a broken copy."""
    lock = Path(project_path(get_settings().local_state_db) + ".worker.lock")
    if not lock.is_file():
        return
    conn = sqlite3.connect(lock, timeout=0, isolation_level=None)
    try:
        conn.execute("BEGIN EXCLUSIVE")
        conn.execute("ROLLBACK")
    except sqlite3.OperationalError:
        raise ValueError("The Vet AI Tutor API is running. Stop it, then build again.") from None
    finally:
        conn.close()


def check_index(index: Path, validate: bool) -> None:
    if not (index / "chroma.sqlite3").is_file():
        raise ValueError(f"Knowledge index not found at {index}. Build it with scripts/rebuild_vectorstore.py.")
    info_path = index / "index_info.json"
    if info_path.is_file():
        built_with = json.loads(info_path.read_text(encoding="utf-8")).get("embedding_model")
        expected = default_setting("embedding_model")
        if built_with and built_with != expected:
            raise ValueError(f"The index was built with {built_with}, but the app ships with {expected}; "
                             "rebuild the index first.")
    if validate:
        from scripts.create_data_patch import validate_index
        validate_index(index)


def check_no_secrets(bundle: Path, skip: Path) -> None:
    for path in bundle.rglob("*"):
        if not path.is_file() or skip in path.parents:
            continue
        if path.name in FORBIDDEN_NAMES:
            raise ValueError(f"Refusing to ship a secret file: {path.relative_to(bundle)}")
        if PRIVATE_KEY_RE.search(path.read_bytes()):
            raise ValueError(f"Refusing to ship private key material in {path.relative_to(bundle)}")


def stage(bundle: Path, target: str, index: Path, public_key: Path) -> None:
    for name in APP_FILES:
        shutil.copy2(ROOT / name, bundle / name)
    for name in APP_DIRS:
        shutil.copytree(ROOT / name, bundle / name, ignore=IGNORE_IN_CODE)
    for name in DOC_FILES:
        (bundle / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, bundle / name)
    shutil.copytree(index, bundle / INDEX_DEST)
    shutil.copy2(public_key, bundle / PUBLIC_KEY_DEST)

    models = [default_setting("llm_model"), default_setting("embedding_model")]
    (bundle / "models.txt").write_text(
        "# Ollama models the installer downloads (one per line)\n" + "\n".join(models) + "\n",
        encoding="utf-8")

    for script in sorted((ROOT / "packaging" / target).iterdir()):
        dest = bundle / script.name
        text = script.read_text(encoding="utf-8")
        if target == "windows":
            # cmd.exe and PowerShell 5.1 expect CRLF; keep the files ASCII.
            text.encode("ascii")
            dest.write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))
        else:
            dest.write_text(text, encoding="utf-8", newline="\n")
            dest.chmod(0o755)

    install, run = ("install.bat", "run.bat") if target == "windows" else ("bash install.sh", "bash run.sh")
    newline = "\r\n" if target == "windows" else "\n"
    readme = [
        f"Vet AI Tutor {project_version()} for {target.capitalize()}",
        "",
        f"1. Install once (needs internet, about 2 GB):  {install}",
        f"2. Start the tutor (works offline):            {run}",
        "",
        "Full guide and troubleshooting: docs/OFFLINE_INSTALL.md",
        "",
        "Study aid only, not veterinary advice. Check every answer against the",
        "cited source and a qualified veterinarian before acting on it.",
        "MIT Licence (see LICENSE), (c) 2026 Brian Kipkurui Limo.",
    ]
    (bundle / "README-FIRST.txt").write_bytes((newline.join(readme) + newline).encode("ascii"))


def build(target: str, output_dir: Path, index: Path | None = None, public_key: Path | None = None,
          validate: bool = True) -> Path:
    if target not in TARGETS:
        raise ValueError(f"Unknown target {target!r}; choose from {', '.join(TARGETS)}")
    settings = get_settings()  # sources: this machine's active index and key
    index = Path(index or project_path(settings.vector_path)).resolve()
    public_key = Path(public_key or project_path(settings.patch_public_key_path)).resolve()
    if not public_key.is_file():
        raise ValueError(f"Patch public key missing: {public_key}. Run scripts/generate_signing_key.py once "
                         "(and back up the private key it creates) before building a release.")
    from vet_ai_tutor.signing import validate_public_key
    validate_public_key(public_key)
    check_index(index, validate)

    name = f"VetAITutor-{project_version()}-{target}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{name}.zip"
    with tempfile.TemporaryDirectory(prefix="vet-ai-release-") as tmp:
        bundle = Path(tmp) / name
        bundle.mkdir()
        stage(bundle, target, index, public_key)
        check_no_secrets(bundle, skip=bundle / INDEX_DEST)
        partial = output.with_suffix(".zip.partial")
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(bundle.parent))
        partial.replace(output)
    return output


def write_checksums(output_dir: Path) -> Path:
    sums = output_dir / "SHA256SUMS.txt"
    lines = []
    for zip_path in sorted(output_dir.glob("VetAITutor-*.zip")):
        lines.append(f"{hashlib.sha256(zip_path.read_bytes()).hexdigest()}  {zip_path.name}")
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", choices=TARGETS + ("all",), default="all")
    parser.add_argument("--output-dir", default=str(ROOT / "dist"))
    parser.add_argument("--index", help="Knowledge index to ship (default: the configured default path)")
    args = parser.parse_args()
    try:
        ensure_api_stopped()
        output_dir = Path(args.output_dir).resolve()
        for target in TARGETS if args.target == "all" else (args.target,):
            print(f"Building {target} ...", flush=True)
            result = build(target, output_dir, index=Path(args.index) if args.index else None)
            print(f"  {result} ({result.stat().st_size / 1024**2:.0f} MB)")
        print(f"Checksums: {write_checksums(output_dir)}")
    except Exception as exc:
        parser.exit(1, f"Release build failed: {exc}\n")


if __name__ == "__main__":
    main()
