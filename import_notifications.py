import json
import logging
import os
import smtplib
import ssl
import urllib.request
from email.message import EmailMessage
from typing import Mapping


logger = logging.getLogger(__name__)


def send_import_alert(
    event: Mapping[str, object],
    settings: Mapping[str, object] | None = None,
) -> list[str]:
    configured = dict(os.environ)
    if settings:
        configured.update(
            {
                key: str(value)
                for key, value in settings.items()
                if value is not None
            }
        )
    failures: list[str] = []
    webhook_url = configured.get("IMPORT_ALERT_WEBHOOK_URL", "").strip()
    if webhook_url:
        try:
            request = urllib.request.Request(
                webhook_url,
                data=json.dumps(dict(event)).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                if not 200 <= response.status < 300:
                    raise RuntimeError(f"Webhook returned HTTP {response.status}.")
        except Exception as exc:
            logger.exception("Could not send dataset import webhook notification")
            failures.append(f"webhook: {type(exc).__name__}")

    smtp_host = configured.get("IMPORT_SMTP_HOST", "").strip()
    if smtp_host:
        try:
            smtp_port = int(configured.get("IMPORT_SMTP_PORT", "587"))
            sender = configured.get("IMPORT_SMTP_FROM", "").strip()
            recipients = [
                address.strip()
                for address in configured.get("IMPORT_ALERT_EMAILS", "").split(",")
                if address.strip()
            ]
            if not sender or not recipients:
                raise ValueError("set IMPORT_SMTP_FROM and IMPORT_ALERT_EMAILS")
            message = EmailMessage()
            message["Subject"] = (
                f"Dataset import {event.get('status')}: {event.get('dataset')}"
            )
            message["From"] = sender
            message["To"] = ", ".join(recipients)
            message.set_content(json.dumps(dict(event), indent=2, default=str))
            with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as client:
                client.starttls(context=ssl.create_default_context())
                username = configured.get("IMPORT_SMTP_USER", "").strip()
                password = configured.get("IMPORT_SMTP_PASSWORD", "")
                if username:
                    client.login(username, password)
                client.send_message(message)
        except Exception as exc:
            logger.exception("Could not send dataset import email notification")
            failures.append(f"email: {type(exc).__name__}")
    return failures
