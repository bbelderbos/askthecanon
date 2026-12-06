import pytest
import requests
from fastapi.testclient import TestClient
from sqlmodel import create_engine

import db
import web


@pytest.fixture
def store(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setattr(db, "engine", engine)
    db.init_db()
    return db


@pytest.fixture(autouse=True)
def _reset_limiter():
    web.limiter.reset()
    yield


@pytest.fixture
def outbox(monkeypatch) -> list[tuple[str, str]]:
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(
        web, "send_login_link", lambda to, link: sent.append((to, link))
    )
    return sent


@pytest.fixture
def client() -> TestClient:
    # the session cookie is Secure, so the client must speak https to send it back
    return TestClient(web.app, base_url="https://testserver")


def log_in(client: TestClient, outbox, email: str = "bob@example.com") -> None:
    client.post("/v1/login", json={"email": email})
    token = outbox[-1][1].rsplit("/", 1)[1]
    client.post(f"/v1/login/{token}", follow_redirects=False)


def test_login_emails_a_link(store, outbox, client):
    r = client.post("/v1/login", json={"email": "Bob@Example.com"})
    assert r.status_code == 200
    assert outbox[0][0] == "bob@example.com"
    assert outbox[0][1].startswith(f"{web.BASE_URL}/v1/login/")


def test_login_rejects_invalid_email(store, outbox, client):
    r = client.post("/v1/login", json={"email": "not-an-email"})
    assert r.status_code == 422
    assert outbox == []


def test_login_caps_emails_per_address_without_saying_so(
    store, outbox, client, monkeypatch
):
    monkeypatch.setattr(web, "LOGIN_EMAILS_PER_HOUR", 2)
    responses = [
        client.post("/v1/login", json={"email": "bob@example.com"}) for _ in range(3)
    ]
    assert [r.status_code for r in responses] == [200, 200, 200]
    assert len(outbox) == 2


def test_login_reports_mail_failure(store, client, monkeypatch):
    def broken(to, link):
        raise requests.ConnectionError("resend down")

    monkeypatch.setattr(web, "send_login_link", broken)
    r = client.post("/v1/login", json={"email": "bob@example.com"})
    assert r.status_code == 503


def test_login_link_page_does_not_consume_the_token(store, outbox, client):
    # mail scanners prefetch links with GET; only the form's POST logs in
    client.post("/v1/login", json={"email": "bob@example.com"})
    link = outbox[0][1].removeprefix(web.BASE_URL)
    page = client.get(link)
    assert page.status_code == 200
    assert f'action="{link}"' in page.text
    r = client.post(link, follow_redirects=False)
    assert r.headers["location"] == "/"


def test_confirming_login_sets_session_cookie(store, outbox, client):
    log_in(client, outbox)
    assert client.get("/v1/me").json() == {"email": "bob@example.com"}


def test_session_cookie_is_httponly_secure_lax(store, outbox, client):
    client.post("/v1/login", json={"email": "bob@example.com"})
    token = outbox[0][1].rsplit("/", 1)[1]
    r = client.post(f"/v1/login/{token}", follow_redirects=False)
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "secure" in cookie
    assert "samesite=lax" in cookie


def test_used_login_link_redirects_as_expired(store, outbox, client):
    log_in(client, outbox)
    token = outbox[0][1].rsplit("/", 1)[1]
    r = client.post(f"/v1/login/{token}", follow_redirects=False)
    assert r.headers["location"] == "/?login=expired"


def test_me_requires_login(store, client):
    assert client.get("/v1/me").status_code == 401


def test_logout_ends_the_session(store, outbox, client):
    log_in(client, outbox)
    stolen = client.cookies[web.SESSION_COOKIE]
    assert client.post("/v1/logout").status_code == 200
    assert client.get("/v1/me").status_code == 401
    # the server forgot the session too, not just the browser
    assert db.session_user(stolen) is None
