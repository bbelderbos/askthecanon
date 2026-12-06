import hashlib
import logging
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path

from typing import Any

from sqlalchemy import Engine, delete, text, update
from sqlmodel import Field, Session, SQLModel, col, create_engine, func, select

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / "classics.db"


def build_engine(path: Path) -> Engine:
    # hide_parameters: a failed insert must not echo a question into the log
    return create_engine(f"sqlite:///{path}", hide_parameters=True)


engine = build_engine(DB_PATH)


def _now() -> datetime:
    return datetime.now(UTC)


class SearchEvent(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    query: str
    # JSON: [{"id", "label", "offset", "score"}, ...] of the shown passages
    results: str
    created_at: datetime = Field(default_factory=_now)


class QuoteEvent(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    query: str
    author: str
    title: str
    text: str
    created_at: datetime = Field(default_factory=_now)


class PdfEvent(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    query: str
    passages: int
    created_at: datetime = Field(default_factory=_now)


class ReadEvent(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    query: str
    author: str
    title: str
    # dwell time on an expanded passage, in milliseconds
    ms: int
    created_at: datetime = Field(default_factory=_now)


class User(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    email: str = Field(unique=True, index=True)
    created_at: datetime = Field(default_factory=_now)


class LoginToken(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    # an email, not a user: the account is created only once the link is clicked
    email: str = Field(index=True)
    # sha256 of the emailed token, so a leaked DB holds no usable login links
    token_hash: str = Field(unique=True, index=True)
    expires_at: datetime
    used_at: datetime | None = None
    created_at: datetime = Field(default_factory=_now)


class UserSession(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    token_hash: str = Field(unique=True, index=True)
    expires_at: datetime


class SavedPassage(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    query: str
    author: str
    title: str
    label: str
    # a copy, not a library reference, so saved passages survive a re-index
    text: str
    created_at: datetime = Field(default_factory=_now)


LOGIN_TOKEN_TTL = timedelta(minutes=15)
QUESTION_RETENTION = timedelta(days=30)
SESSION_TTL = timedelta(days=30)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _as_utc(moment: datetime) -> datetime:
    # SQLite drops tzinfo on the way back; every stored datetime is UTC
    return moment.replace(tzinfo=UTC)


def _normalize(email: str) -> str:
    return email.strip().lower()


def get_or_create_user(email: str) -> User:
    email = _normalize(email)
    with Session(engine) as session:
        user = session.exec(select(User).where(User.email == email)).first()
        if user is None:
            user = User(email=email)
            session.add(user)
            session.commit()
            session.refresh(user)
        return user


def create_login_token(email: str) -> str:
    token = secrets.token_urlsafe(32)
    with Session(engine) as session:
        session.add(
            LoginToken(
                email=_normalize(email),
                token_hash=_hash(token),
                expires_at=_now() + LOGIN_TOKEN_TTL,
            )
        )
        session.commit()
    return token


def login_requests_since(email: str, since: datetime) -> int:
    with Session(engine) as session:
        recent = session.exec(
            select(func.count()).where(
                LoginToken.email == _normalize(email),
                # stored naive (UTC), so compare naive
                LoginToken.created_at >= since.replace(tzinfo=None),
            )
        )
        return recent.one()


def consume_login_token(token: str) -> User | None:
    with Session(engine) as session:
        login = session.exec(
            select(LoginToken).where(LoginToken.token_hash == _hash(token))
        ).first()
        if login is None or login.used_at or _as_utc(login.expires_at) <= _now():
            return None
        login.used_at = _now()
        session.add(login)
        session.commit()
        email = login.email
    return get_or_create_user(email)


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    with Session(engine) as session:
        session.add(
            UserSession(
                user_id=user_id,
                token_hash=_hash(token),
                expires_at=_now() + SESSION_TTL,
            )
        )
        session.commit()
    return token


def session_user(token: str) -> User | None:
    with Session(engine) as session:
        found = session.exec(
            select(UserSession).where(UserSession.token_hash == _hash(token))
        ).first()
        if found is None or _as_utc(found.expires_at) <= _now():
            return None
        return session.get(User, found.user_id)


def delete_session(token: str) -> None:
    with Session(engine) as session:
        found = session.exec(
            select(UserSession).where(UserSession.token_hash == _hash(token))
        ).first()
        if found:
            session.delete(found)
            session.commit()


def save_passage(
    user_id: int, query: str, author: str, title: str, label: str, text: str
) -> SavedPassage:
    with Session(engine) as session:
        existing = session.exec(
            select(SavedPassage).where(
                SavedPassage.user_id == user_id,
                SavedPassage.author == author,
                SavedPassage.title == title,
                SavedPassage.text == text,
            )
        ).first()
        if existing:
            return existing
        saved = SavedPassage(
            user_id=user_id,
            query=query,
            author=author,
            title=title,
            label=label,
            text=text,
        )
        session.add(saved)
        session.commit()
        session.refresh(saved)
        return saved


def list_saved(user_id: int) -> list[SavedPassage]:
    with Session(engine) as session:
        return list(
            session.exec(
                select(SavedPassage)
                .where(SavedPassage.user_id == user_id)
                .order_by(col(SavedPassage.id).desc())
            )
        )


def delete_saved(user_id: int, saved_id: int) -> bool:
    with Session(engine) as session:
        saved = session.get(SavedPassage, saved_id)
        if saved is None or saved.user_id != user_id:
            return False
        session.delete(saved)
        session.commit()
        return True


def delete_user(user_id: int) -> None:
    with Session(engine) as session:
        user = session.get(User, user_id)
        if user is None:
            return
        for model in (SavedPassage, UserSession):
            for row in session.exec(select(model).where(model.user_id == user_id)):
                session.delete(row)
        for token in session.exec(
            select(LoginToken).where(LoginToken.email == user.email)
        ):
            session.delete(token)
        session.delete(user)
        session.commit()


def purge() -> None:
    """Enforce the retention periods in static/privacy.html."""
    # SQLite holds these datetimes naive (UTC)
    now = _now().replace(tzinfo=None)
    questions_before = now - QUESTION_RETENTION
    with Session(engine) as session:
        for model in (SearchEvent, QuoteEvent, ReadEvent, PdfEvent):
            session.exec(
                update(model)
                .where(col(model.created_at) < questions_before, col(model.query) != "")
                .values(query="")
            )
        session.exec(
            delete(LoginToken).where(
                col(LoginToken.created_at) < now - timedelta(days=1)
            )
        )
        session.exec(delete(UserSession).where(col(UserSession.expires_at) < now))
        session.commit()
    logger.info(
        "purged questions before %s, stale login tokens and sessions", questions_before
    )


def init_db() -> None:
    SQLModel.metadata.create_all(engine)


def record(event: SQLModel) -> None:
    try:
        with Session(engine) as session:
            session.add(event)
            session.commit()
    except Exception:
        logger.exception("failed to record %s", type(event).__name__)


WEEK = "datetime('now', '-7 days')"


def stats() -> dict[str, Any]:
    with engine.connect() as conn:

        def one(sql: str) -> int | float:
            return conn.execute(text(sql)).scalar() or 0

        def rows(sql: str) -> list[dict[str, Any]]:
            return [dict(r) for r in conn.execute(text(sql)).mappings()]

        def counts(window: str) -> dict[str, Any]:
            return {
                "queries": one(f"SELECT count(*) FROM searchevent {window}"),
                "reads": one(f"SELECT count(*) FROM readevent {window}"),
                "shares": one(f"SELECT count(*) FROM quoteevent {window}"),
                "pdfs": one(f"SELECT count(*) FROM pdfevent {window}"),
                "reading_minutes": round(
                    one(f"SELECT coalesce(sum(ms), 0) FROM readevent {window}")
                    / 60000.0,
                    1,
                ),
                "keeps": one(f"SELECT count(*) FROM savedpassage {window}"),
                "signups": one(f'SELECT count(*) FROM "user" {window}'),
            }

        week = counts(f"WHERE created_at >= {WEEK}")
        week["avg_read_seconds"] = round(
            one(
                f"SELECT coalesce(avg(ms), 0) FROM readevent WHERE created_at >= {WEEK}"
            )
            / 1000.0,
            1,
        )
        return {
            "week": week,
            "all_time": counts(""),
            "top_searches": rows(
                f"SELECT query, count(*) AS n FROM searchevent "
                f"WHERE created_at >= {WEEK} GROUP BY query ORDER BY n DESC, query LIMIT 15"
            ),
            "top_reads": rows(
                f"SELECT author, title, count(*) AS reads, "
                f"round(avg(ms) / 1000.0, 1) AS avg_seconds FROM readevent "
                f"WHERE created_at >= {WEEK} GROUP BY author, title "
                f"HAVING reads >= 3 ORDER BY avg_seconds DESC LIMIT 10"
            ),
            "top_kept": rows(
                "SELECT author, title, text, count(*) AS n FROM savedpassage "
                "GROUP BY author, title, text ORDER BY n DESC, max(created_at) DESC "
                "LIMIT 10"
            ),
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    purge()
