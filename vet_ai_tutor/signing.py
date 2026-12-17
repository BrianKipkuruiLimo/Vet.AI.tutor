"""Ed25519 signing for knowledge patches.

The patch manifest lists a SHA-256 checksum for every index file, so signing
the manifest bytes authenticates the whole patch. Checksums alone only detect
corruption: anyone able to build a ZIP can also compute matching checksums.

The private key stays on the developer machine (default:
~/.config/vet-ai-tutor/patch_signing_key.pem). The public key ships with the
app (data/patch_signing_public.pem) and is safe to commit.
"""
import base64
import hashlib
import json
import os
from pathlib import Path

SIGNATURE_FILE = "manifest.sig"
FAISS_MANIFEST_FILE = "vet_release_manifest.json"
FAISS_SIGNATURE_FILE = "vet_release_manifest.sig"


def generate_keypair(private_path: str | Path, public_path: str | Path, overwrite: bool = False) -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    private_path, public_path = Path(private_path), Path(public_path)
    if private_path.exists() and not overwrite:
        raise FileExistsError(f"Signing key already exists: {private_path}")
    key = Ed25519PrivateKey.generate()
    private_path.parent.mkdir(parents=True, exist_ok=True)
    public_path.parent.mkdir(parents=True, exist_ok=True)
    private_bytes = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    )
    # Create the private key readable by the owner only.
    fd = os.open(private_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(private_bytes)
    public_path.write_bytes(key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo,
    ))


def sign(data: bytes, private_key_path: str | Path) -> bytes:
    """Return a base64-encoded Ed25519 signature of `data`."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = serialization.load_pem_private_key(Path(private_key_path).read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("Patch signing key must be an Ed25519 private key")
    return base64.b64encode(key.sign(data))


def validate_public_key(public_key_path: str | Path):
    """Load the configured key or raise unless it is a readable Ed25519 public key."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    key = serialization.load_pem_public_key(Path(public_key_path).read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("Patch public key must be an Ed25519 public key")
    return key


def verify(data: bytes, signature_b64: bytes, public_key_path: str | Path) -> None:
    """Raise ValueError unless `signature_b64` is a valid signature of `data`."""
    from cryptography.exceptions import InvalidSignature

    key = validate_public_key(public_key_path)
    try:
        key.verify(base64.b64decode(signature_b64, validate=True), data)
    except (InvalidSignature, ValueError) as exc:
        raise ValueError("Patch signature is invalid") from exc


def _faiss_file_hashes(index_path: str | Path) -> dict[str, str]:
    index_path = Path(index_path)
    if not (index_path / "index.faiss").is_file() or not (index_path / "index.pkl").is_file():
        raise ValueError("FAISS index is incomplete")
    hashes = {}
    for path in sorted(index_path.rglob("*")):
        if path.is_symlink():
            raise ValueError("FAISS index artifacts cannot contain symlinks")
        relative = path.relative_to(index_path).as_posix()
        if path.is_file() and relative not in {FAISS_MANIFEST_FILE, FAISS_SIGNATURE_FILE}:
            hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def sign_faiss_index(index_path: str | Path, private_key_path: str | Path) -> None:
    """Sign hashes of every file in a complete FAISS index directory."""
    manifest = {
        "format": 1,
        "vector_backend": "faiss",
        "files": _faiss_file_hashes(index_path),
    }
    data = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    signature = sign(data, private_key_path)
    root = Path(index_path)
    (root / FAISS_MANIFEST_FILE).write_bytes(data)
    (root / FAISS_SIGNATURE_FILE).write_bytes(signature)


def verify_faiss_index(index_path: str | Path, public_key_path: str | Path) -> None:
    """Verify the signed file inventory before any FAISS pickle is deserialized."""
    root = Path(index_path)
    manifest_path = root / FAISS_MANIFEST_FILE
    signature_path = root / FAISS_SIGNATURE_FILE
    if not manifest_path.is_file() or not signature_path.is_file():
        raise ValueError("FAISS index has no signed release manifest")
    data = manifest_path.read_bytes()
    verify(data, signature_path.read_bytes(), public_key_path)
    try:
        manifest = json.loads(data)
    except json.JSONDecodeError as exc:
        raise ValueError("FAISS release manifest is invalid") from exc
    if (not isinstance(manifest, dict) or manifest.get("format") != 1
            or manifest.get("vector_backend") != "faiss"
            or not isinstance(manifest.get("files"), dict)):
        raise ValueError("FAISS release manifest has an unsupported format")
    if manifest["files"] != _faiss_file_hashes(root):
        raise ValueError("FAISS index files do not match the signed release manifest")


def load_faiss_index(vector_store, index_path: str | Path, embeddings,
                     *, allow_deserialization: bool, public_key_path: str | Path):
    """Load FAISS only after explicit opt-in and signed-file verification."""
    if not allow_deserialization:
        raise RuntimeError(
            "FAISS deserialization is disabled; use Chroma or enable it only for signed trusted artifacts."
        )
    verify_faiss_index(index_path, public_key_path)
    return vector_store.load_local(
        str(index_path), embeddings, allow_dangerous_deserialization=True,
    )
