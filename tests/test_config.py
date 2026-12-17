"""Tests for the typed settings in vet_ai_tutor.config."""
import pytest

from vet_ai_tutor import config


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Ignore any VET_* variables set on the machine running the tests."""
    import os
    for name in [n for n in os.environ if n.startswith("VET_")]:
        monkeypatch.delenv(name)


def load(env_file=None, **env):
    """Build settings from the given VET_* variables only (no real .env)."""
    return config.load_settings(env_file=env_file, **env)


def test_defaults_match_constants():
    s = load()
    assert s.llm_model == "qwen2.5:0.5b"
    assert s.retriever_k == 5 and s.chunk_size == 600
    assert s.offline_only is True and s.use_reranker is False
    assert s.cors_origins == "http://localhost:8000,http://127.0.0.1:8000"


def test_environment_variables_are_typed(monkeypatch):
    monkeypatch.setenv("VET_RETRIEVER_K", "8")
    monkeypatch.setenv("VET_LLM_REASONING", "yes")
    monkeypatch.setenv("VET_EMBEDDING_PREFIXES", "OFF")
    monkeypatch.setenv("VET_API_PORT", "9000")
    s = load()
    assert s.retriever_k == 8 and s.llm_reasoning is True
    assert s.embedding_prefixes == "off"
    assert s.cors_origins == "http://localhost:9000,http://127.0.0.1:9000"


def test_platform_port_is_used_unless_vet_api_port_is_set(monkeypatch):
    monkeypatch.setenv("PORT", "10000")
    monkeypatch.delenv("VET_API_PORT", raising=False)
    assert load().api_port == 10000
    monkeypatch.setenv("VET_API_PORT", "9000")
    assert load().api_port == 9000


def test_sync_url_safety_only_allows_http_for_localhost_or_explicit_test_setting():
    settings = load(sync_allow_insecure=True)
    assert settings._url_is_safe("https://sync.example.org")
    assert settings._url_is_safe("http://127.0.0.1:8000")
    assert settings._url_is_safe("http://sync.example.org")
    assert not settings._url_is_safe("file:///etc/passwd")
    assert not settings._url_is_safe("http://user:pass@sync.example.org")


@pytest.mark.parametrize("name, value, message", [
    ("VET_RETRIEVER_K", "0", "VET_RETRIEVER_K"),
    ("VET_RETRIEVER_K", "five", "VET_RETRIEVER_K"),
    ("VET_VECTOR_BACKEND", "pinecone", "VET_VECTOR_BACKEND"),
    ("VET_CHUNK_SIZE", "50", "VET_CHUNK_SIZE"),
    ("VET_LLM_NUM_CTX", "256", "VET_LLM_NUM_CTX"),
    ("VET_OFFLINE_ONLY", "maybe", "VET_OFFLINE_ONLY"),
])
def test_invalid_values_name_the_variable(monkeypatch, name, value, message):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=message):
        load()


def test_cross_field_rules(monkeypatch):
    monkeypatch.setenv("VET_CHUNK_OVERLAP", "600")
    with pytest.raises(ValueError, match="VET_CHUNK_OVERLAP .* must be <"):
        load()
    monkeypatch.delenv("VET_CHUNK_OVERLAP")
    monkeypatch.setenv("VET_RETRIEVER_K", "10")
    monkeypatch.setenv("VET_RETRIEVAL_CANDIDATES", "5")
    with pytest.raises(ValueError, match="VET_RETRIEVAL_CANDIDATES"):
        load()


def test_cloud_profile_requires_production_security_settings():
    settings = load(
        deployment_profile="cloud", auth_mode="required", api_host="0.0.0.0",
        api_reload=False, auth_cookie_secure="always",
        cors_origins="https://tutor.example.org", admin_token="x" * 40,
        email_delivery="smtp", account_public_url="https://tutor.example.org",
        smtp_host="smtp.example.org", smtp_from="no-reply@example.org", smtp_starttls=True,
        ollama_base_url="https://ollama.example.org", ollama_api_key="model-secret",
    )
    assert settings.deployment_profile == "cloud"


@pytest.mark.parametrize("override, message", [
    ({"auth_mode": "auto"}, "VET_AUTH_MODE"),
    ({"cors_origins": "*"}, "VET_CORS_ORIGINS"),
    ({"auth_cookie_secure": "auto"}, "VET_AUTH_COOKIE_SECURE"),
    ({"api_reload": True}, "VET_API_HOST"),
    ({"admin_token": "short"}, "VET_ADMIN_TOKEN"),
    ({"dev_echo_tokens": True}, "Development token echo"),
    ({"sync_allow_insecure": True}, "insecure sync"),
    ({"email_delivery": "disabled"}, "SMTP delivery"),
    ({"smtp_starttls": False}, "SMTP delivery"),
    ({"ollama_api_key": ""}, "HTTPS Ollama URL"),
    ({"ollama_base_url": "http://ollama.example.org"}, "HTTPS Ollama URL"),
])
def test_cloud_profile_rejects_insecure_overrides(override, message):
    settings = {
        "deployment_profile": "cloud", "auth_mode": "required", "api_host": "0.0.0.0",
        "api_reload": False, "auth_cookie_secure": "always",
        "cors_origins": "https://tutor.example.org", "admin_token": "x" * 40,
        "email_delivery": "smtp", "account_public_url": "https://tutor.example.org",
        "smtp_host": "smtp.example.org", "smtp_from": "no-reply@example.org",
        "smtp_starttls": True,
        "ollama_base_url": "https://ollama.example.org", "ollama_api_key": "model-secret",
    }
    settings.update(override)
    with pytest.raises(ValueError, match=message):
        load(**settings)


def test_env_file_is_read_and_environment_wins(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("VET_LLM_MODEL=qwen3:4b\nVET_RETRIEVER_K=7\n", encoding="utf-8")
    assert load(str(env_file)).llm_model == "qwen3:4b"
    monkeypatch.setenv("VET_RETRIEVER_K", "3")
    s = load(str(env_file))
    assert s.retriever_k == 3
    sources = {name: source for name, _, source in config.describe(s, env_file=str(env_file))}
    assert sources["VET_LLM_MODEL"] == ".env"
    assert sources["VET_RETRIEVER_K"] == "environment"
    assert sources["VET_CHUNK_SIZE"] == "default"


def test_unknown_variables_get_suggestions(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("VET_CHUNK_SIZ=800\n", encoding="utf-8")
    unknown = config.unknown_variables({"VET_LLM_MODLE": "x", "VET_LLM_MODEL": "y", "PATH": "/bin"},
                                       env_file=str(env_file))
    assert unknown == {"VET_LLM_MODLE": "VET_LLM_MODEL", "VET_CHUNK_SIZ": "VET_CHUNK_SIZE"}
    assert config.unknown_variables({"VET_COMPLETELY_DIFFERENT_THING": "1"}, env_file=None) == {
        "VET_COMPLETELY_DIFFERENT_THING": None}


def test_admin_token_is_masked():
    rows = {name: value for name, value, _ in config.describe(load(admin_token="s3cret"), environ={},
                                                             env_file=None)}
    assert rows["VET_ADMIN_TOKEN"] == "(set)"
    assert "s3cret" not in str(rows)


def test_smtp_password_is_masked():
    rows = {name: value for name, value, _ in config.describe(
        load(smtp_password="smtp-secret"), environ={}, env_file=None,
    )}
    assert rows["VET_SMTP_PASSWORD"] == "(set)"
    assert "smtp-secret" not in str(rows)


def test_nodemailer_token_is_masked():
    rows = {name: value for name, value, _ in config.describe(
        load(nodemailer_token="node-secret"), environ={}, env_file=None,
    )}
    assert rows["VET_NODEMAILER_TOKEN"] == "(set)"
    assert "node-secret" not in str(rows)


def test_nodemailer_requires_local_url_and_shared_secret():
    with pytest.raises(ValueError, match="VET_NODEMAILER_URL"):
        load(
            email_delivery="nodemailer",
            account_public_url="http://localhost:8000",
            smtp_host="smtp.example.org",
            smtp_from="no-reply@example.org",
            nodemailer_url="https://smtp.example.org",
            nodemailer_token="x" * 32,
        )
    with pytest.raises(ValueError, match="VET_NODEMAILER_TOKEN"):
        load(
            email_delivery="nodemailer",
            account_public_url="http://localhost:8000",
            smtp_host="smtp.example.org",
            smtp_from="no-reply@example.org",
            nodemailer_token="short",
        )


def test_env_example_documents_every_setting():
    text = config.env_example()
    for field, info in config.Settings.model_fields.items():
        assert f"# {config.env_name(field)}=" in text
        assert info.description in text
    assert "s3cret" not in text
    assert "# VET_OFFLINE_ONLY=1" in text and "# VET_ADMIN_TOKEN=\n" in text
    assert "# VET_API_PORT=\n" in text
