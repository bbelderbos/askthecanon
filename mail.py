import logging

import requests
from decouple import config

logger = logging.getLogger(__name__)

RESEND_URL = "https://api.resend.com/emails"
RESEND_API_KEY = config("RESEND_API_KEY", default="")
MAIL_FROM = config("MAIL_FROM", default="Ask the Canon <bob@send.belderbos.dev>")
HTTP_TIMEOUT = 10

LOGIN_TEXT = """Here is your link to log in to Ask the Canon:

{link}

It works once and expires in 15 minutes. If you didn't ask for it, ignore this email.
"""


class MailNotConfigured(RuntimeError):
    pass


LOCAL_PREFIXES = ("http://localhost", "http://127.0.0.1")


def send_login_link(to: str, link: str) -> None:
    if not RESEND_API_KEY:
        if not link.startswith(LOCAL_PREFIXES):
            # never fall back to logging a live login link
            raise MailNotConfigured("RESEND_API_KEY is not set")
        logger.warning("RESEND_API_KEY not set; login link for %s: %s", to, link)
        return
    response = requests.post(
        RESEND_URL,
        headers={"Authorization": f"Bearer {RESEND_API_KEY}"},
        json={
            "from": MAIL_FROM,
            "to": [to],
            "subject": "Your Ask the Canon login link",
            "text": LOGIN_TEXT.format(link=link),
        },
        timeout=HTTP_TIMEOUT,
    )
    response.raise_for_status()
