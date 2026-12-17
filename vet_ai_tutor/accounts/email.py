"""Account email delivery adapters."""
from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage
from urllib.parse import quote, urljoin

import requests

from vet_ai_tutor.config import Settings


class EmailDeliveryError(RuntimeError):
    """Raised when an account message cannot be delivered."""


class SMTPEmailDelivery:
    def __init__(self, settings: Settings):
        if not settings.smtp_host or not settings.smtp_from or not settings.account_public_url:
            raise ValueError("SMTP host, sender, and public account URL are required")
        self.settings = settings

    def send_verification(self, recipient: str, token: str) -> None:
        self._send(
            recipient,
            "Verify your Vet AI Tutor account",
            "Open this link to verify your email address:\n\n"
            f"{self._link('verify_token', token)}\n",
        )

    def send_recovery(self, recipient: str, token: str) -> None:
        self._send(
            recipient,
            "Reset your Vet AI Tutor password",
            "Open this link to set a new password:\n\n"
            f"{self._link('recovery_token', token)}\n",
        )

    def _link(self, name: str, token: str) -> str:
        base = self.settings.account_public_url.rstrip("/") + "/"
        return urljoin(base, f"#{name}={quote(token, safe='')}")

    def _send(self, recipient: str, subject: str, body: str) -> None:
        message = EmailMessage()
        message["From"] = self.settings.smtp_from
        message["To"] = recipient
        message["Subject"] = subject
        message.set_content(body)
        try:
            with smtplib.SMTP(
                self.settings.smtp_host,
                self.settings.smtp_port,
                timeout=self.settings.smtp_timeout,
            ) as server:
                server.ehlo()
                if self.settings.smtp_starttls:
                    server.starttls(context=ssl.create_default_context())
                    server.ehlo()
                if self.settings.smtp_username:
                    server.login(self.settings.smtp_username, self.settings.smtp_password)
                server.send_message(message)
        except (OSError, smtplib.SMTPException) as exc:
            raise EmailDeliveryError("SMTP account email delivery failed") from exc


class NodemailerEmailDelivery:
    """Send account email through a local Nodemailer sidecar."""

    def __init__(self, settings: Settings):
        if not settings.nodemailer_url or not settings.nodemailer_token:
            raise ValueError("Nodemailer URL and shared token are required")
        self.settings = settings

    def send_verification(self, recipient: str, token: str) -> None:
        self._send(
            recipient,
            "Verify your Vet AI Tutor account",
            "Open this link to verify your email address:\n\n"
            f"{self._link('verify_token', token)}\n",
        )

    def send_recovery(self, recipient: str, token: str) -> None:
        self._send(
            recipient,
            "Reset your Vet AI Tutor password",
            "Open this link to set a new password:\n\n"
            f"{self._link('recovery_token', token)}\n",
        )

    def _link(self, name: str, token: str) -> str:
        base = self.settings.account_public_url.rstrip("/") + "/"
        return urljoin(base, f"#{name}={quote(token, safe='')}")

    def _send(self, recipient: str, subject: str, body: str) -> None:
        try:
            response = requests.post(
                self.settings.nodemailer_url.rstrip("/") + "/send",
                headers={"Authorization": f"Bearer {self.settings.nodemailer_token}"},
                json={"to": recipient, "subject": subject, "text": body},
                timeout=self.settings.nodemailer_timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise EmailDeliveryError("Nodemailer account email delivery failed") from exc
