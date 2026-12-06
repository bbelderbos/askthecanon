import pytest
import requests

import mail


class FakeResponse:
    def __init__(self, status: int = 200):
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


def test_send_login_link_posts_to_resend(monkeypatch):
    sent = {}

    def fake_post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, json=json)
        return FakeResponse()

    monkeypatch.setattr(mail, "RESEND_API_KEY", "re_test")
    monkeypatch.setattr(mail.requests, "post", fake_post)
    mail.send_login_link("bob@example.com", "https://askthecanon.com/v1/login/abc")

    assert sent["url"] == mail.RESEND_URL
    assert sent["headers"]["Authorization"] == "Bearer re_test"
    assert sent["json"]["to"] == ["bob@example.com"]
    assert sent["json"]["from"] == mail.MAIL_FROM
    assert "https://askthecanon.com/v1/login/abc" in sent["json"]["text"]


def test_send_login_link_raises_on_api_error(monkeypatch):
    monkeypatch.setattr(mail, "RESEND_API_KEY", "re_test")
    monkeypatch.setattr(mail.requests, "post", lambda *a, **kw: FakeResponse(422))
    with pytest.raises(requests.HTTPError):
        mail.send_login_link("bob@example.com", "https://x/v1/login/abc")


def test_send_login_link_without_key_logs_instead(monkeypatch, caplog):
    def fail(*a, **kw):
        raise AssertionError("must not call Resend without a key")

    monkeypatch.setattr(mail, "RESEND_API_KEY", "")
    monkeypatch.setattr(mail.requests, "post", fail)
    mail.send_login_link("bob@example.com", "http://localhost:8000/v1/login/abc")
    assert "http://localhost:8000/v1/login/abc" in caplog.text


def test_send_login_link_without_key_refuses_live_links(monkeypatch, caplog):
    monkeypatch.setattr(mail, "RESEND_API_KEY", "")
    with pytest.raises(mail.MailNotConfigured):
        mail.send_login_link("bob@example.com", "https://askthecanon.com/v1/login/abc")
    assert "abc" not in caplog.text
