import smtplib
from email.message import EmailMessage

import pytest
import requests

from vet_ai_tutor.accounts.email import EmailDeliveryError, NodemailerEmailDelivery, SMTPEmailDelivery
from vet_ai_tutor.accounts.service import AccountService, AuthError
from vet_ai_tutor.accounts.store import LocalStore
from vet_ai_tutor.config import load_settings


class FakeSMTP:
    instances = []

    def __init__(self, host, port, timeout):
        self.args = (host, port, timeout)
        self.started_tls = False
        self.sent = []
        self.__class__.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def ehlo(self):
        pass

    def starttls(self, context):
        self.started_tls = context is not None

    def login(self, username, password):
        self.credentials = (username, password)

    def send_message(self, message):
        self.sent.append(message)


def smtp_settings(tmp_path, **overrides):
    settings = {
        "env_file": None,
        "email_delivery": "smtp",
        "account_public_url": "https://tutor.example.org",
        "smtp_host": "smtp.example.org",
        "smtp_from": "no-reply@example.org",
        "smtp_username": "mailer",
        "smtp_password": "secret-password",
        "local_state_db": str(tmp_path / "state.db"),
    }
    settings.update(overrides)
    return load_settings(**settings)


def test_smtp_delivery_uses_tls_and_fragment_tokens(tmp_path, monkeypatch):
    FakeSMTP.instances.clear()
    monkeypatch.setattr("vet_ai_tutor.accounts.email.smtplib.SMTP", FakeSMTP)
    delivery = SMTPEmailDelivery(smtp_settings(tmp_path))

    delivery.send_verification("student@example.org", "private-token")
    delivery.send_recovery("student@example.org", "recovery-token")

    assert all(server.started_tls for server in FakeSMTP.instances)
    assert all(server.credentials == ("mailer", "secret-password") for server in FakeSMTP.instances)
    messages = [message for server in FakeSMTP.instances for message in server.sent]
    assert all(isinstance(message, EmailMessage) for message in messages)
    assert "#verify_token=private-token" in messages[0].get_content()
    assert "#recovery_token=recovery-token" in messages[1].get_content()


def test_smtp_failure_is_explicit_and_does_not_include_message_token(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise smtplib.SMTPConnectError(421, b"unavailable")

    monkeypatch.setattr("vet_ai_tutor.accounts.email.smtplib.SMTP", fail)
    delivery = SMTPEmailDelivery(smtp_settings(tmp_path))
    with pytest.raises(EmailDeliveryError) as error:
        delivery.send_verification("student@example.org", "must-not-leak")
    assert "must-not-leak" not in str(error.value)


def test_nodemailer_delivery_posts_to_local_sidecar(tmp_path, monkeypatch):
    calls = []

    class Response:
        def raise_for_status(self):
            return None

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    monkeypatch.setattr("vet_ai_tutor.accounts.email.requests.post", post)
    settings = load_settings(
        env_file=None,
        email_delivery="nodemailer",
        account_public_url="https://tutor.example.org",
        smtp_host="smtp.example.org",
        smtp_from="no-reply@example.org",
        nodemailer_token="x" * 32,
        local_state_db=str(tmp_path / "state.db"),
    )
    delivery = NodemailerEmailDelivery(settings)

    delivery.send_verification("student@example.org", "private-token")

    url, request = calls[0]
    assert url == "http://127.0.0.1:3001/send"
    assert request["headers"]["Authorization"] == f"Bearer {'x' * 32}"
    assert "#verify_token=private-token" in request["json"]["text"]
    assert "private-token" not in request["headers"]["Authorization"]


def test_nodemailer_failure_is_explicit_and_does_not_include_message_token(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise requests.ConnectionError("sidecar unavailable")

    monkeypatch.setattr("vet_ai_tutor.accounts.email.requests.post", fail)
    settings = load_settings(
        env_file=None,
        email_delivery="nodemailer",
        account_public_url="https://tutor.example.org",
        smtp_host="smtp.example.org",
        smtp_from="no-reply@example.org",
        nodemailer_token="x" * 32,
        local_state_db=str(tmp_path / "state.db"),
    )
    delivery = NodemailerEmailDelivery(settings)

    with pytest.raises(EmailDeliveryError) as error:
        delivery.send_verification("student@example.org", "must-not-leak")

    assert "must-not-leak" not in str(error.value)


def test_account_tokens_are_delivered_not_returned_and_remain_single_use(tmp_path, caplog):
    class Delivery:
        verification_token = ""
        recovery_token = ""

        def send_verification(self, recipient, token):
            self.verification_token = token

        def send_recovery(self, recipient, token):
            self.recovery_token = token

    settings = load_settings(env_file=None, local_state_db=str(tmp_path / "state.db"))
    delivery = Delivery()
    service = AccountService(LocalStore(settings.local_state_db), settings, delivery)
    registered = service.register(
        email="student@example.org", password="a sufficiently long password",
    )
    assert "verification_token" not in registered
    assert registered["email_delivery_configured"]
    connection = service.store._connect()
    try:
        row = connection.execute(
            "SELECT token_hash FROM single_use_tokens WHERE purpose='verify_email'",
        ).fetchone()
    finally:
        connection.close()
    assert row["token_hash"] == service.digest(delivery.verification_token)
    service.verify_email(delivery.verification_token)
    with pytest.raises(AuthError, match="invalid or has expired"):
        service.verify_email(delivery.verification_token)

    recovery = service.request_recovery("student@example.org")
    assert "recovery_token" not in recovery
    assert recovery["message"]
    assert delivery.recovery_token
    assert delivery.recovery_token not in caplog.text


def test_provider_failures_are_reported_without_echoing_tokens(tmp_path, caplog):
    class FailingDelivery:
        token = ""

        def send_verification(self, recipient, token):
            self.token = token
            raise EmailDeliveryError("provider unavailable")

        def send_recovery(self, recipient, token):
            self.token = token
            raise EmailDeliveryError("provider unavailable")

    settings = load_settings(env_file=None, local_state_db=str(tmp_path / "state.db"))
    delivery = FailingDelivery()
    service = AccountService(LocalStore(settings.local_state_db), settings, delivery)
    with pytest.raises(AuthError, match="temporarily unavailable") as failure:
        service.register(email="student@example.org", password="a sufficiently long password")
    assert str(failure.value) != delivery.token
    assert delivery.token not in caplog.text

    recovery = service.request_recovery("student@example.org")
    assert recovery["message"] and recovery["email_delivery_configured"]
    assert delivery.token not in str(recovery)
    assert delivery.token not in caplog.text
