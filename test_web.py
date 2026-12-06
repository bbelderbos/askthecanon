from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPBasicCredentials
from fastapi.testclient import TestClient
from sqlmodel import create_engine

import db
import main
import web
from db import PdfEvent, QuoteEvent, ReadEvent, SearchEvent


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


def test_stats_empty_db_returns_zeros(store):
    s = store.stats()
    assert s["week"] == {
        "queries": 0,
        "reads": 0,
        "shares": 0,
        "pdfs": 0,
        "reading_minutes": 0,
        "avg_read_seconds": 0,
        "keeps": 0,
        "signups": 0,
    }
    assert s["top_reads"] == []
    assert s["top_kept"] == []


def test_stats_counts_keeps_and_signups(store):
    bob = store.get_or_create_user("bob@example.com")
    ann = store.get_or_create_user("ann@example.com")
    kept = {"author": "Plato", "title": "Republic", "label": "I"}
    store.save_passage(bob.id, text="The unexamined life.", **kept)
    store.save_passage(ann.id, text="The unexamined life.", **kept)
    store.save_passage(ann.id, text="Another.", **kept)
    s = store.stats()
    assert (s["week"]["keeps"], s["week"]["signups"]) == (3, 2)
    assert s["top_kept"][0] == {
        "author": "Plato",
        "title": "Republic",
        "text": "The unexamined life.",
        "n": 2,
    }


def test_stats_counts_each_event_type(store):
    store.record(SearchEvent(query="q", results="[]"))
    store.record(QuoteEvent(query="q", author="a", title="t", text="x"))
    store.record(PdfEvent(query="q", passages=2))
    store.record(ReadEvent(query="q", author="a", title="t", ms=1000))
    week = store.stats()["week"]
    assert (week["queries"], week["shares"], week["pdfs"], week["reads"]) == (
        1,
        1,
        1,
        1,
    )


def test_stats_reading_time_converts_ms(store):
    store.record(ReadEvent(query="q", author="a", title="t", ms=30000))
    store.record(ReadEvent(query="q", author="a", title="t", ms=90000))
    week = store.stats()["week"]
    assert week["reading_minutes"] == 2.0  # (30s + 90s) / 60
    assert week["avg_read_seconds"] == 60.0


def test_stats_top_reads_needs_three_reads_and_sorts_by_dwell(store):
    for ms in (10000, 20000, 30000):  # avg 20s, qualifies
        store.record(ReadEvent(query="q", author="Plato", title="Republic", ms=ms))
    for ms in (99000, 99000):  # only two reads, excluded despite long dwell
        store.record(ReadEvent(query="q", author="Homer", title="Iliad", ms=ms))
    top = store.stats()["top_reads"]
    assert [r["title"] for r in top] == ["Republic"]
    assert top[0]["reads"] == 3
    assert top[0]["avg_seconds"] == 20.0


def test_stats_window_separates_week_from_all_time(store):
    old = datetime.now(UTC) - timedelta(days=10)
    store.record(SearchEvent(query="old", results="[]", created_at=old))
    store.record(SearchEvent(query="new", results="[]"))
    s = store.stats()
    assert s["week"]["queries"] == 1
    assert s["all_time"]["queries"] == 2


def _auth(username="admin", password="secret"):
    return HTTPBasicCredentials(username=username, password=password)


def test_stats_auth_unconfigured_returns_503(monkeypatch):
    monkeypatch.delenv("STATS_PASSWORD", raising=False)
    with pytest.raises(HTTPException) as exc:
        web.require_stats_auth(_auth())
    assert exc.value.status_code == 503


def test_stats_auth_rejects_wrong_credentials(monkeypatch):
    monkeypatch.setenv("STATS_USER", "admin")
    monkeypatch.setenv("STATS_PASSWORD", "secret")
    with pytest.raises(HTTPException) as exc:
        web.require_stats_auth(_auth(password="wrong"))
    assert exc.value.status_code == 401


def test_stats_auth_accepts_correct_credentials(monkeypatch):
    monkeypatch.setenv("STATS_USER", "admin")
    monkeypatch.setenv("STATS_PASSWORD", "secret")
    assert web.require_stats_auth(_auth()) is None


def test_cards_mount_serves_png():
    card_dir = web.CARDS_DIR / "_mount_test"
    card_dir.mkdir(parents=True, exist_ok=True)
    png = b"\x89PNG\r\n\x1a\n"
    (card_dir / "card-1.png").write_bytes(png)
    try:
        # no `with` block, so the heavy lifespan pre-warm never runs
        response = TestClient(web.app).get("/cards/_mount_test/card-1.png")
        assert response.status_code == 200
        assert response.content == png
    finally:
        (card_dir / "card-1.png").unlink()
        card_dir.rmdir()


def test_v1_routes_registered_and_api_removed():
    client = TestClient(web.app)
    # 422 (missing required q) proves /v1/ask is routed, not 404
    assert client.get("/v1/ask").status_code == 422
    assert client.get("/api/ask").status_code == 404


def test_read_endpoint_records_dwell(store):
    client = TestClient(web.app)
    res = client.post(
        "/v1/read", json={"query": "q", "author": "a", "title": "t", "ms": 5000}
    )
    assert res.status_code == 200
    assert store.stats()["week"]["reads"] == 1


def test_pdf_endpoint_records_only_after_successful_generation(store, monkeypatch):
    monkeypatch.setattr(web, "weave_pdf", lambda doc, css: b"%PDF-")
    client = TestClient(web.app)
    res = client.post(
        "/v1/pdf", json={"query": "q", "items": [{"text": "x"}, {"text": "y"}]}
    )
    assert res.status_code == 200
    assert store.stats()["week"]["pdfs"] == 1


def test_pdf_endpoint_does_not_record_on_failure(store, monkeypatch):
    def boom(doc, css):
        raise RuntimeError("no weasyprint")

    monkeypatch.setattr(web, "weave_pdf", boom)
    client = TestClient(web.app)
    with pytest.raises(RuntimeError):
        client.post("/v1/pdf", json={"query": "q", "items": [{"text": "x"}]})
    assert store.stats()["week"]["pdfs"] == 0


def test_rate_limit_returns_429_after_pdf_limit(store, monkeypatch):
    monkeypatch.setattr(web, "weave_pdf", lambda doc, css: b"%PDF-")
    client = TestClient(web.app)
    payload = {"query": "q", "items": [{"text": "x"}]}
    codes = [client.post("/v1/pdf", json=payload).status_code for _ in range(11)]
    assert codes.count(200) == 10  # PDF_LIMIT default is 10/minute
    assert codes[-1] == 429


def test_ask_returns_passage_text_loaded_on_demand(store, monkeypatch, tmp_path):
    (tmp_path / "7.chunks.json").write_text('[{"label": "I", "text": "the woods"}]')
    monkeypatch.setattr(main, "BOOKS_DIR", tmp_path)
    main._book_texts.cache_clear()
    np.save(tmp_path / "7.npy", np.zeros((1, 3), dtype=np.float16))
    library = main.load_library()
    monkeypatch.setattr(web, "library", lambda: library)
    monkeypatch.setattr(web, "search_passages", lambda *a: [(0, 0.9)])

    r = TestClient(web.app).get("/v1/ask", params={"q": "nature"})

    assert r.json()[0]["text"] == "the woods"
    main._book_texts.cache_clear()


def test_ask_skips_books_changed_on_disk_since_startup(store, monkeypatch, tmp_path):
    (tmp_path / "7.chunks.json").write_text('[{"label": "I", "text": "the woods"}]')
    np.save(tmp_path / "7.npy", np.zeros((1, 3), dtype=np.float16))
    monkeypatch.setattr(main, "BOOKS_DIR", tmp_path)
    main._book_texts.cache_clear()
    library = main.load_library()
    (tmp_path / "7.chunks.json").unlink()  # a sync removed the book
    monkeypatch.setattr(web, "library", lambda: library)
    monkeypatch.setattr(web, "search_passages", lambda *a: [(0, 0.9)])

    r = TestClient(web.app).get("/v1/ask", params={"q": "nature"})

    assert r.status_code == 200
    assert r.json() == []


def test_ask_does_not_log_the_question(store, monkeypatch, tmp_path, caplog):
    _fake_library(monkeypatch, tmp_path)
    with caplog.at_level("INFO"):
        TestClient(web.app).get("/v1/ask", params={"q": "my secret grief"})
    assert "my secret grief" not in caplog.text


def test_global_privacy_control_skips_recording(store, monkeypatch, tmp_path):
    _fake_library(monkeypatch, tmp_path)
    client = TestClient(web.app)
    client.get("/v1/ask", params={"q": "nature"}, headers={"Sec-GPC": "1"})
    client.post("/v1/read", json={"query": "q", "ms": 5}, headers={"Sec-GPC": "1"})
    week = store.stats()["week"]
    assert (week["queries"], week["reads"]) == (0, 0)


def _fake_library(monkeypatch, tmp_path):
    (tmp_path / "7.chunks.json").write_text('[{"label": "I", "text": "the woods"}]')
    monkeypatch.setattr(main, "BOOKS_DIR", tmp_path)
    main._book_texts.cache_clear()
    np.save(tmp_path / "7.npy", np.zeros((1, 3), dtype=np.float16))
    library = main.load_library()
    monkeypatch.setattr(web, "library", lambda: library)
    monkeypatch.setattr(web, "search_passages", lambda *a: [(0, 0.9)])


def test_no_endpoint_stores_the_question(store, monkeypatch, tmp_path):
    _fake_library(monkeypatch, tmp_path)
    monkeypatch.setattr(web, "weave_pdf", lambda doc, css: b"%PDF-")
    client = TestClient(web.app)
    secret = "my secret grief"
    client.get("/v1/ask", params={"q": secret})
    client.post(
        "/v1/read", json={"query": secret, "author": "a", "title": "t", "ms": 5}
    )
    client.post("/v1/quote", json={"query": secret, "text": "x"})
    client.post("/v1/pdf", json={"query": secret, "items": [{"text": "x"}]})
    with db.engine.connect() as conn:
        dump = [
            conn.exec_driver_sql(f"SELECT * FROM {t}").fetchall()
            for t in ("searchevent", "readevent", "quoteevent", "pdfevent")
        ]
    assert all(dump), "each endpoint should still record its event"
    assert secret not in str(dump)
