"""Release zips (scripts/build_release.py): contents, secrets and scripts."""
import json
import sqlite3
import zipfile
from pathlib import Path

import pytest

from scripts import build_release
from vet_ai_tutor.config import Settings
from vet_ai_tutor.signing import generate_keypair

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def sources(tmp_path):
    index = tmp_path / "index"
    index.mkdir()
    (index / "chroma.sqlite3").write_bytes(b"not a real index")
    (index / "index_info.json").write_text(json.dumps({"embedding_model": "nomic-embed-text"}))
    private, public = tmp_path / "keys" / "patch_signing_key.pem", tmp_path / "public.pem"
    generate_keypair(str(private), str(public))
    return index, public


def _build(tmp_path, sources, target):
    index, public = sources
    return build_release.build(target, tmp_path / "dist", index=index, public_key=public, validate=False)


def _names(zip_path):
    with zipfile.ZipFile(zip_path) as zf:
        return {name.split("/", 1)[1] for name in zf.namelist()}, zf


@pytest.mark.parametrize("target,scripts", [
    ("windows", {"install.bat", "install.ps1", "run.bat", "run.ps1"}),
    ("linux", {"install.sh", "run.sh"}),
])
def test_bundle_has_app_index_key_and_target_scripts(tmp_path, sources, target, scripts):
    zip_path = _build(tmp_path, sources, target)
    assert zip_path.name == f"VetAITutor-{build_release.project_version()}-{target}.zip"
    names, _ = _names(zip_path)
    for required in ("pyproject.toml", "uv.lock", ".python-version", "LICENSE", "README-FIRST.txt",
                     "models.txt", "docs/OFFLINE_INSTALL.md", "vet_ai_tutor/api.py", "static/chat.html",
                     "scripts/start.sh", "scripts/create_admin.py",
                     "data/chroma_db/chroma.sqlite3", "data/patch_signing_public.pem"):
        assert required in names, required
    assert scripts <= names
    other = {"install.sh", "run.sh"} if target == "windows" else {"install.bat", "run.ps1"}
    assert not other & names
    assert not any("__pycache__" in name or name.endswith(".pyc") for name in names)


def test_bundle_paths_match_shipped_defaults():
    assert build_release.INDEX_DEST == Path(Settings.model_fields["vector_path"].default)
    assert build_release.PUBLIC_KEY_DEST == Path(Settings.model_fields["patch_public_key_path"].default)


def test_models_txt_lists_default_models_not_local_env(tmp_path, sources, monkeypatch):
    monkeypatch.setenv("VET_LLM_MODEL", "llama3:latest")
    with zipfile.ZipFile(_build(tmp_path, sources, "linux")) as zf:
        text = zf.read(next(n for n in zf.namelist() if n.endswith("/models.txt"))).decode()
    models = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert models == [Settings.model_fields["llm_model"].default, "nomic-embed-text"]
    assert models[0] == "qwen3:1.7b"


def test_windows_scripts_are_ascii_crlf(tmp_path, sources):
    with zipfile.ZipFile(_build(tmp_path, sources, "windows")) as zf:
        for name in zf.namelist():
            if name.endswith((".bat", ".ps1", "README-FIRST.txt")):
                data = zf.read(name)
                data.decode("ascii")
                assert b"\n" not in data.replace(b"\r\n", b""), name


def test_linux_scripts_are_executable(tmp_path, sources):
    with zipfile.ZipFile(_build(tmp_path, sources, "linux")) as zf:
        for name in zf.namelist():
            if name.endswith(("/install.sh", "/run.sh")):
                assert (zf.getinfo(name).external_attr >> 16) & 0o111, name


def test_private_key_is_never_shipped(tmp_path, sources, monkeypatch):
    index, public = sources
    stage = build_release.stage

    def leaky_stage(bundle, target, index, public_key):
        stage(bundle, target, index, public_key)
        (bundle / "vet_ai_tutor" / "leaked.txt").write_bytes(
            (tmp_path / "keys" / "patch_signing_key.pem").read_bytes())

    monkeypatch.setattr(build_release, "stage", leaky_stage)
    with pytest.raises(ValueError, match="private key"):
        build_release.build("linux", tmp_path / "dist", index=index, public_key=public, validate=False)
    assert not list((tmp_path / "dist").glob("*.zip"))


def test_code_dirs_skip_secret_files(tmp_path, sources, monkeypatch):
    fake_root = tmp_path / "root"
    for name in build_release.APP_FILES + build_release.DOC_FILES:
        (fake_root / name).parent.mkdir(parents=True, exist_ok=True)
        (fake_root / name).write_text('[project]\nversion = "9.9.9"\n' if name == "pyproject.toml" else "x")
    for name in build_release.APP_DIRS:
        (fake_root / name).mkdir()
        (fake_root / name / "ok.py").write_text("x")
    (fake_root / "scripts" / ".env").write_text("VET_ADMIN_TOKEN=secret")
    (fake_root / "vet_ai_tutor" / "patch_signing_key.pem").write_text("secret")
    (fake_root / "packaging" / "linux").mkdir(parents=True)
    (fake_root / "packaging" / "linux" / "run.sh").write_text("echo hi\n")
    monkeypatch.setattr(build_release, "ROOT", fake_root)
    names, _ = _names(_build(tmp_path, sources, "linux"))
    assert "vet_ai_tutor/ok.py" in names
    assert "scripts/.env" not in names and "vet_ai_tutor/patch_signing_key.pem" not in names


def test_missing_public_key_and_wrong_embedding_are_refused(tmp_path, sources):
    index, public = sources
    with pytest.raises(ValueError, match="generate_signing_key"):
        build_release.build("linux", tmp_path / "d", index=index, public_key=tmp_path / "nope.pem",
                            validate=False)
    (index / "index_info.json").write_text(json.dumps({"embedding_model": "other-embed"}))
    with pytest.raises(ValueError, match="rebuild the index"):
        build_release.build("linux", tmp_path / "d", index=index, public_key=public, validate=False)


def test_refuses_while_api_holds_worker_lock(tmp_path, monkeypatch):
    lock = tmp_path / "vet_local.db.worker.lock"

    class FakeSettings:
        local_state_db = str(tmp_path / "vet_local.db")

    monkeypatch.setattr(build_release, "get_settings", lambda: FakeSettings)
    monkeypatch.setattr(build_release, "project_path", lambda p: p)
    build_release.ensure_api_stopped()  # no lock file yet
    holder = sqlite3.connect(lock, timeout=0, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(ValueError, match="API is running"):
            build_release.ensure_api_stopped()
    finally:
        holder.close()
    build_release.ensure_api_stopped()


def test_checksums_cover_every_zip(tmp_path, sources):
    for target in build_release.TARGETS:
        _build(tmp_path, sources, target)
    lines = build_release.write_checksums(tmp_path / "dist").read_text().splitlines()
    assert sorted(line.split("  ")[1] for line in lines) == sorted(
        p.name for p in (tmp_path / "dist").glob("*.zip"))


def test_packaging_scripts_point_at_real_files():
    for bat, ps1 in (("install.bat", "install.ps1"), ("run.bat", "run.ps1")):
        assert f'%~dp0{ps1}"' in (ROOT / "packaging" / "windows" / bat).read_text()
    assert "scripts/start.sh" in (ROOT / "packaging" / "linux" / "run.sh").read_text()
    for script in ("install.sh", "install.ps1"):
        text = (ROOT / "packaging" / ("linux" if script.endswith(".sh") else "windows") / script).read_text()
        assert "uv sync --locked --no-dev" in text and "models.txt" in text
