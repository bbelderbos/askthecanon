from datetime import timedelta

import pytest
from sqlmodel import Session, select

import db
from db import (
    LoginToken,
    PdfEvent,
    QuoteEvent,
    ReadEvent,
    SearchEvent,
    User,
    UserSession,
)


@pytest.fixture
def store(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "engine", db.build_engine(tmp_path / "test.db"))
    db.init_db()
    return db


def passage(**overrides) -> dict[str, str]:
    return {
        "query": "how to face death",
        "author": "Montaigne",
        "title": "Essays",
        "label": "Chapter XIX",
        "text": "To philosophise is to learn to die.",
    } | overrides


def test_get_or_create_user_normalizes_email(store):
    first = store.get_or_create_user("  Bob@Example.com ")
    again = store.get_or_create_user("bob@example.com")
    assert first.email == "bob@example.com"
    assert again.id == first.id


def test_login_token_logs_in_once(store):
    token = store.create_login_token("Bob@Example.com")
    assert store.consume_login_token(token).email == "bob@example.com"
    assert store.consume_login_token(token) is None


def test_requesting_a_login_creates_no_user(store):
    store.create_login_token("bob@example.com")
    with Session(store.engine) as session:
        assert session.exec(select(User)).all() == []


def test_login_token_is_stored_hashed(store):
    token = store.create_login_token("bob@example.com")
    with Session(store.engine) as session:
        stored = session.exec(select(LoginToken)).one()
    assert token not in stored.token_hash


def test_expired_login_token_is_rejected(store, monkeypatch):
    token = store.create_login_token("bob@example.com")
    later = db._now() + db.LOGIN_TOKEN_TTL + timedelta(seconds=1)
    monkeypatch.setattr(db, "_now", lambda: later)
    assert store.consume_login_token(token) is None


def test_unknown_login_token_is_rejected(store):
    assert store.consume_login_token("nope") is None


def test_login_requests_since_counts_recent_tokens_per_email(store):
    start = db._now()
    store.create_login_token("bob@example.com")
    store.create_login_token("BOB@example.com")
    store.create_login_token("ann@example.com")
    assert store.login_requests_since("bob@example.com", start) == 2
    later = start + timedelta(hours=2)
    assert store.login_requests_since("bob@example.com", later) == 0


def test_session_resolves_to_its_user(store):
    user = store.get_or_create_user("bob@example.com")
    token = store.create_session(user.id)
    assert store.session_user(token).id == user.id


def test_deleted_session_no_longer_resolves(store):
    user = store.get_or_create_user("bob@example.com")
    token = store.create_session(user.id)
    store.delete_session(token)
    assert store.session_user(token) is None


def test_expired_session_is_rejected(store, monkeypatch):
    user = store.get_or_create_user("bob@example.com")
    token = store.create_session(user.id)
    later = db._now() + db.SESSION_TTL + timedelta(seconds=1)
    monkeypatch.setattr(db, "_now", lambda: later)
    assert store.session_user(token) is None


def test_save_passage_lists_newest_first(store):
    user = store.get_or_create_user("bob@example.com")
    store.save_passage(user.id, **passage())
    store.save_passage(user.id, **passage(text="Another passage."))
    saved = store.list_saved(user.id)
    assert [s.text for s in saved] == [
        "Another passage.",
        "To philosophise is to learn to die.",
    ]


def test_saving_same_passage_twice_keeps_one(store):
    user = store.get_or_create_user("bob@example.com")
    first = store.save_passage(user.id, **passage())
    again = store.save_passage(user.id, **passage(query="a different question"))
    assert again.id == first.id
    assert len(store.list_saved(user.id)) == 1


def test_users_only_see_their_own_passages(store):
    bob = store.get_or_create_user("bob@example.com")
    ann = store.get_or_create_user("ann@example.com")
    store.save_passage(bob.id, **passage())
    assert store.list_saved(ann.id) == []


def test_delete_saved_only_removes_own_passage(store):
    bob = store.get_or_create_user("bob@example.com")
    ann = store.get_or_create_user("ann@example.com")
    saved = store.save_passage(bob.id, **passage())
    assert store.delete_saved(ann.id, saved.id) is False
    assert store.delete_saved(bob.id, saved.id) is True
    assert store.list_saved(bob.id) == []


def test_delete_user_removes_everything_of_theirs(store):
    bob = store.get_or_create_user("bob@example.com")
    ann = store.get_or_create_user("ann@example.com")
    session = store.create_session(bob.id)
    store.create_login_token("bob@example.com")
    store.save_passage(bob.id, **passage())
    store.save_passage(ann.id, **passage())

    store.delete_user(bob.id)

    assert store.session_user(session) is None
    assert store.list_saved(bob.id) == []
    assert (
        store.login_requests_since("bob@example.com", db._now() - timedelta(hours=1))
        == 0
    )
    with Session(store.engine) as s:
        assert [u.email for u in s.exec(select(User))] == ["ann@example.com"]
    assert len(store.list_saved(ann.id)) == 1


def test_purge_strips_questions_older_than_retention(store):
    old = db._now() - db.QUESTION_RETENTION - timedelta(days=1)
    store.record(SearchEvent(query="old worry", results="[]", created_at=old))
    store.record(
        QuoteEvent(query="old", author="a", title="t", text="x", created_at=old)
    )
    store.record(ReadEvent(query="old", author="a", title="t", ms=1, created_at=old))
    store.record(PdfEvent(query="old", passages=1, created_at=old))
    store.record(SearchEvent(query="fresh worry", results="[]"))

    store.purge()

    with Session(store.engine) as s:
        queries = [
            e.query
            for model in (SearchEvent, QuoteEvent, ReadEvent, PdfEvent)
            for e in s.exec(select(model))
        ]
    assert sorted(queries) == ["", "", "", "", "fresh worry"]
    assert store.stats()["all_time"]["queries"] == 2


def test_purge_removes_stale_login_tokens_and_expired_sessions(store, monkeypatch):
    user = store.get_or_create_user("bob@example.com")
    token = store.create_login_token("bob@example.com")
    session = store.create_session(user.id)
    later = db._now() + db.SESSION_TTL + timedelta(days=1)
    monkeypatch.setattr(db, "_now", lambda: later)

    store.purge()

    with Session(store.engine) as s:
        assert s.exec(select(LoginToken)).all() == []
        assert s.exec(select(UserSession)).all() == []
    assert store.consume_login_token(token) is None
    assert store.session_user(session) is None


def test_failed_insert_does_not_log_the_question(store, caplog):
    store.record(SearchEvent(query="first", results="[]", id=1))
    store.record(SearchEvent(query="my secret grief", results="[]", id=1))
    assert "failed to record" in caplog.text
    assert "my secret grief" not in caplog.text
