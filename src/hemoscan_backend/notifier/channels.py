"""Where a Panic Room message can go: Telegram and e-mail.

A channel returns an outcome instead of raising, so one dead mailbox cannot
stop the Telegram message to the same shift. Error text is built here, never
copied from a library exception wholesale: an HTTP error from the Telegram
client quotes the request URL, and that URL contains the bot token.
"""

from __future__ import annotations

import hashlib
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Protocol

import httpx

TELEGRAM_API = "https://api.telegram.org"


@dataclass(frozen=True)
class Delivery:
    delivered: bool
    error: str | None = None


@dataclass(frozen=True)
class Recipient:
    channel: str
    address: str

    @property
    def key(self) -> str:
        """Stable identity for the journal, without storing the address."""

        return hashlib.sha256(f"{self.channel}:{self.address}".encode("utf-8")).hexdigest()[:32]

    @property
    def masked(self) -> str:
        if self.channel == "telegram":
            return f"tg:…{self.address[-4:]}"
        local, _, domain = self.address.partition("@")
        return f"{local[:1]}***@{domain}" if domain else "***"


class Channel(Protocol):
    name: str

    def send(self, address: str, subject: str, text: str) -> Delivery: ...


class TelegramChannel:
    name = "telegram"

    def __init__(self, token: str, *, client: httpx.Client | None = None, timeout: float = 10.0) -> None:
        self._token = token
        self._client = client or httpx.Client(timeout=timeout)

    def send(self, address: str, subject: str, text: str) -> Delivery:
        try:
            response = self._client.post(
                f"{TELEGRAM_API}/bot{self._token}/sendMessage",
                json={"chat_id": address, "text": f"{subject}\n\n{text}", "disable_web_page_preview": True},
            )
        except httpx.HTTPError as error:
            return Delivery(False, f"telegram: {type(error).__name__}")
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.status_code == 200 and body.get("ok"):
            return Delivery(True)
        # Telegram's own description ("chat not found", "bot was blocked")
        # never contains the token.
        description = str(body.get("description") or "")[:200]
        return Delivery(False, f"telegram HTTP {response.status_code}: {description}".rstrip(": "))


class EmailChannel:
    name = "email"

    def __init__(
        self,
        *,
        host: str,
        port: int,
        sender: str,
        user: str = "",
        password: str = "",
        starttls: bool = True,
        timeout: float = 15.0,
        smtp_factory=smtplib.SMTP,
    ) -> None:
        self._host, self._port, self._sender = host, port, sender
        self._user, self._password, self._starttls = user, password, starttls
        self._timeout = timeout
        self._smtp_factory = smtp_factory

    def send(self, address: str, subject: str, text: str) -> Delivery:
        message = EmailMessage()
        message["From"] = self._sender
        message["To"] = address
        message["Subject"] = subject
        message.set_content(text)
        try:
            with self._smtp_factory(self._host, self._port, timeout=self._timeout) as smtp:
                if self._starttls:
                    smtp.starttls()
                if self._user:
                    smtp.login(self._user, self._password)
                smtp.send_message(message)
        except (smtplib.SMTPException, OSError) as error:
            # SMTP replies do not echo the password; the class name plus the
            # server's reply is what an administrator needs.
            return Delivery(False, f"email: {type(error).__name__}: {error}"[:300])
        return Delivery(True)
