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


def passage(**overrides) -> dict[str, str]:
    return {
        "author": "Montaigne",
        "title": "Essays",
        "label": "Chapter XIX",
        "text": "To philosophise is to learn to die.",
    } | overrides


def test_saved_routes_require_login(store, client):
    assert client.get("/v1/saved").status_code == 401
    assert client.post("/v1/saved", json=passage()).status_code == 401
    assert client.delete("/v1/saved/1").status_code == 401


def test_save_then_list_passages(store, outbox, client):
    log_in(client, outbox)
    r = client.post("/v1/saved", json=passage())
    assert r.status_code == 200
    saved = r.json()
    assert saved["text"] == "To philosophise is to learn to die."
    assert client.get("/v1/saved").json() == [saved]


def test_saving_twice_keeps_one(store, outbox, client):
    log_in(client, outbox)
    first = client.post("/v1/saved", json=passage()).json()
    again = client.post("/v1/saved", json=passage()).json()
    assert again["id"] == first["id"]
    assert len(client.get("/v1/saved").json()) == 1


def test_save_rejects_oversized_text(store, outbox, client):
    log_in(client, outbox)
    r = client.post("/v1/saved", json=passage(text="x" * 20_001))
    assert r.status_code == 422


def test_delete_saved_passage(store, outbox, client):
    log_in(client, outbox)
    saved = client.post("/v1/saved", json=passage()).json()
    assert client.delete(f"/v1/saved/{saved['id']}").status_code == 204
    assert client.get("/v1/saved").json() == []


def test_cannot_see_or_delete_another_users_passage(store, outbox):
    bob = TestClient(web.app, base_url="https://testserver")
    ann = TestClient(web.app, base_url="https://testserver")
    log_in(bob, outbox, "bob@example.com")
    log_in(ann, outbox, "ann@example.com")
    saved = bob.post("/v1/saved", json=passage()).json()
    assert ann.get("/v1/saved").json() == []
    assert ann.delete(f"/v1/saved/{saved['id']}").status_code == 404
    assert len(bob.get("/v1/saved").json()) == 1


def test_delete_account_logs_out_and_removes_data(store, outbox, client):
    log_in(client, outbox)
    client.post("/v1/saved", json=passage())
    assert client.delete("/v1/me").status_code == 204
    assert client.get("/v1/me").status_code == 401
    log_in(client, outbox)
    assert client.get("/v1/saved").json() == []


def test_delete_account_requires_login(store, client):
    assert client.delete("/v1/me").status_code == 401


def test_privacy_page_is_served(client):
    r = client.get("/privacy")
    assert r.status_code == 200
    assert "Privacy" in r.text


def test_kept_passage_never_stores_the_question(store, outbox, client):
    log_in(client, outbox)
    saved = client.post(
        "/v1/saved", json=passage() | {"query": "my secret grief"}
    ).json()
    assert "query" not in saved
    with db.engine.connect() as conn:
        rows = conn.exec_driver_sql("SELECT * FROM savedpassage").fetchall()
    assert "my secret grief" not in str(rows)


def test_home_page_loads_no_third_party_analytics_and_hides_referrer_query(client):
    html = client.get("/").text
    assert "checkpulse" not in html
    assert '<meta name="referrer" content="strict-origin-when-cross-origin"' in html
