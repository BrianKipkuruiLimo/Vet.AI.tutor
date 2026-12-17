import stat

import pytest

from scripts.backup_data import create_backup, restore_to_staging, verify_backup


def test_backup_verify_restore_preserves_contents_and_private_modes(tmp_path):
    source = tmp_path / "runtime"
    source.mkdir()
    (source / "chroma").mkdir()
    (source / "chroma" / "data.bin").write_bytes(b"index-data")
    token = source / "device-token"
    token.write_text("secret", encoding="utf-8")
    token.chmod(0o600)
    archive = tmp_path / "backup.tar.gz"

    checksum = create_backup(source, archive)
    manifest = verify_backup(archive)
    destination = tmp_path / "restore-stage"
    restore_to_staging(archive, destination)

    assert len(checksum) == 64
    assert manifest["files"]["device-token"]["mode"] == 0o600
    assert (destination / "chroma" / "data.bin").read_bytes() == b"index-data"
    assert stat.S_IMODE((destination / "device-token").stat().st_mode) == 0o600
    with pytest.raises(FileExistsError, match="overwrite"):
        create_backup(source, archive)


def test_restore_refuses_nonempty_destination(tmp_path):
    archive = tmp_path / "backup.tar.gz"
    source = tmp_path / "runtime"
    source.mkdir()
    (source / "state.db").write_bytes(b"state")
    create_backup(source, archive)
    destination = tmp_path / "not-empty"
    destination.mkdir()
    (destination / "keep").touch()

    with pytest.raises(ValueError, match="must be empty"):
        restore_to_staging(archive, destination)
