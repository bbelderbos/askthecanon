from datetime import timedelta

import pytest
from sqlmodel import Session, create_engine, select

import db
from db import LoginToken


@pytest.fixture
def store(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setattr(db, "engine", engine)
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
    user = store.get_or_create_user("bob@example.com")
    token = store.create_login_token(user.id)
    assert store.consume_login_token(token).id == user.id
    assert store.consume_login_token(token) is None


def test_login_token_is_stored_hashed(store):
    user = store.get_or_create_user("bob@example.com")
    token = store.create_login_token(user.id)
    with Session(store.engine) as session:
        stored = session.exec(select(LoginToken)).one()
    assert token not in stored.token_hash


def test_expired_login_token_is_rejected(store, monkeypatch):
    user = store.get_or_create_user("bob@example.com")
    token = store.create_login_token(user.id)
    later = db._now() + db.LOGIN_TOKEN_TTL + timedelta(seconds=1)
    monkeypatch.setattr(db, "_now", lambda: later)
    assert store.consume_login_token(token) is None


def test_unknown_login_token_is_rejected(store):
    assert store.consume_login_token("nope") is None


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
