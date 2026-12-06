from contextlib import asynccontextmanager
import json
import logging
import os
import re
import secrets
import time
from datetime import UTC, datetime, timedelta
from functools import cache
from html import escape
from pathlib import Path
from typing import cast

import numpy as np
import requests
from decouple import config
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from mdweaver import weave_pdf
from pydantic import BaseModel, EmailStr, Field
from sqlmodel import SQLModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.types import ExceptionHandler

from db import (
    SESSION_TTL,
    PdfEvent,
    QuoteEvent,
    ReadEvent,
    SearchEvent,
    User,
    consume_login_token,
    create_login_token,
    create_session,
    delete_saved,
    delete_session,
    delete_user,
    init_db,
    list_saved,
    login_requests_since,
    record,
    save_passage,
    session_user,
    stats,
)
from mail import MailNotConfigured, send_login_link
from main import (
    embed,
    Passage,
    humanize_author,
    load_library,
    reflow,
    search_passages,
    StaleLibraryError,
    with_text,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    init_db()

    logger.info("Pre-warming vector library and loading transformer models into RAM...")
    _ = library()  # Pre-loads the book arrays
    _ = embed(["warmup"])  # Forces PyTorch to wake up and allocate memory
    logger.info("System pre-warmed successfully. Ready for traffic.")

    yield


app = FastAPI(title="classics", lifespan=lifespan)

# get_remote_address reads request.client.host, so behind a proxy run uvicorn/
# gunicorn with --forwarded-allow-ips to limit per user rather than per proxy.
# Storage is in-memory: with multiple workers each holds its own counts; point
# it at Redis (storage_uri=) once you scale past one worker.
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
# slowapi types the handler's exc as RateLimitExceeded, narrower than the
# Exception that Starlette's add_exception_handler expects
app.add_exception_handler(
    RateLimitExceeded, cast(ExceptionHandler, _rate_limit_exceeded_handler)
)

# consumer-facing API, versioned so installed mobile clients keep working across
# changes; the browser UI in static/index.html targets these same routes
v1 = APIRouter(prefix="/v1")

ASK_LIMIT = config("ASK_RATE_LIMIT", default="30/minute")
PDF_LIMIT = config("PDF_RATE_LIMIT", default="10/minute")
WRITE_LIMIT = config("WRITE_RATE_LIMIT", default="60/minute")
LOGIN_LIMIT = config("LOGIN_RATE_LIMIT", default="10/hour")
LOGIN_EMAILS_PER_HOUR = 5
BASE_URL = config("BASE_URL", default="https://askthecanon.com")
SESSION_COOKIE = "atc_session"

INDEX_HTML = Path(__file__).parent / "static" / "index.html"
STATS_HTML = Path(__file__).parent / "static" / "stats.html"
PRIVACY_HTML = Path(__file__).parent / "static" / "privacy.html"
FAVICON = Path(__file__).parent / "static" / "favicon.svg"

# staging area for social quote cards; Buffer fetches these by URL when a post is
# queued, then re-hosts its own copy — so they need not live here permanently
CARDS_DIR = Path(__file__).parent / "cards"
CARDS_DIR.mkdir(exist_ok=True)
app.mount("/cards", StaticFiles(directory=CARDS_DIR), name="cards")

security = HTTPBasic()


def require_stats_auth(creds: HTTPBasicCredentials = Depends(security)) -> None:
    password = os.environ.get("STATS_PASSWORD")
    if not password:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "stats dashboard not configured"
        )
    user = os.environ.get("STATS_USER", "admin")
    ok = secrets.compare_digest(creds.username, user) & secrets.compare_digest(
        creds.password, password
    )
    if not ok:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "invalid credentials",
            headers={"WWW-Authenticate": "Basic"},
        )


def track(request: Request, event: SQLModel) -> None:
    # Global Privacy Control is the browser-level way to object to analytics
    if request.headers.get("sec-gpc") != "1":
        record(event)


@cache
def library() -> tuple[list[Passage], np.ndarray]:
    return load_library()


class Match(BaseModel):
    rank: int
    score: float
    cite: str
    author: str
    title: str
    label: str
    text: str
    summary: str = ""
    book_id: int = 0


@app.get("/")
def home() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/favicon.svg")
def favicon() -> FileResponse:
    return FileResponse(FAVICON, media_type="image/svg+xml")


@app.get("/privacy")
def privacy() -> FileResponse:
    return FileResponse(PRIVACY_HTML)


@app.get("/stats")
def stats_page(_: None = Depends(require_stats_auth)) -> FileResponse:
    return FileResponse(STATS_HTML)


@app.get("/api/stats")
def api_stats(_: None = Depends(require_stats_auth)) -> dict:
    return stats()


@v1.get("/ask")
@limiter.limit(ASK_LIMIT)
def ask(
    request: Request, q: str, k: int = 5, per_book: int = 2, floor: float = 0.6
) -> list[Match]:
    # should load from cache at this point, because it's pre-warmed in the
    # lifespan context manager
    passages, vectors = library()
    if not passages:
        return []
    t0 = time.perf_counter()
    ranked = search_passages(q, passages, vectors, k, per_book, floor)
    shown = [
        {
            "id": passages[i].book_id,
            "label": passages[i].label,
            "offset": passages[i].offset,
            "score": round(score, 3),
        }
        for i, score in ranked
    ]
    track(request, SearchEvent(query=q, results=json.dumps(shown)))
    t1 = time.perf_counter()
    logger.info(
        # never the question itself: it can reveal health, belief or grief
        "ask chars=%d results=%d search=%.2fs",
        len(q),
        len(ranked),
        t1 - t0,
    )
    hits = []
    for i, score in ranked:
        try:
            hits.append((with_text(passages[i]), score))
        except StaleLibraryError:
            logger.warning(
                "books/ changed since startup; restart to reload", exc_info=True
            )
    return [
        Match(
            rank=rank,
            score=score,
            cite=p.cite(),
            author=p.author,
            title=p.title,
            label=p.label,
            text=reflow(p.text),
            summary=p.summary,
            book_id=p.book_id,
        )
        for rank, (p, score) in enumerate(hits, 1)
    ]


class QuoteIn(BaseModel):
    query: str = ""
    author: str = ""
    title: str = ""
    text: str


@v1.post("/quote")
@limiter.limit(WRITE_LIMIT)
def quote(request: Request, body: QuoteIn) -> dict[str, bool]:
    track(
        request,
        QuoteEvent(
            query=body.query,
            author=body.author,
            title=body.title,
            text=body.text,
        ),
    )
    return {"ok": True}


class ReadIn(BaseModel):
    query: str = ""
    author: str = ""
    title: str = ""
    ms: int


@v1.post("/read")
@limiter.limit(WRITE_LIMIT)
def read(request: Request, body: ReadIn) -> dict[str, bool]:
    track(
        request,
        ReadEvent(
            query=body.query,
            author=body.author,
            title=body.title,
            ms=body.ms,
        ),
    )
    return {"ok": True}


# mirrors static/index.html's light palette so the PDF matches the share images
PDF_CSS = """
@page {
    size: A4;
    margin: 2.4cm 2cm 2cm;
    @top-left { content: "CLASSICS"; font-family: Georgia, serif; font-size: 8pt; letter-spacing: 3px; color: #b9ad97; }
    @top-right { content: "askthecanon.com"; font-family: Georgia, serif; font-size: 8pt; color: #b9ad97; }
    @bottom-center { content: counter(page); font-family: Georgia, serif; font-size: 9pt; color: #b9ad97; }
}
html { background: #fffdf8; }
body {
    font-family: Georgia, "Gelasio", "Times New Roman", serif;
    color: #2b2622;
    font-size: 11.5pt;
    line-height: 1.75;
}
.doc-head { text-align: center; margin: 0 0 2.6rem; }
.doc-head .eyebrow {
    font-style: italic; color: #8a7f6f; font-size: 9.5pt;
    letter-spacing: 1px; text-transform: uppercase; margin: 0 0 0.5rem;
}
.doc-head h1 { font-size: 22pt; font-weight: normal; margin: 0; line-height: 1.25; }
.passage { margin: 0 0 2.4rem; }
.passage + .passage { border-top: 1px solid #e2d9c8; padding-top: 2.4rem; }
.passage .where { font-size: 13pt; font-weight: bold; color: #8a5a2b; margin: 0 0 0.15rem; break-after: avoid; }
.passage .label {
    font-size: 8.5pt; letter-spacing: 1px; text-transform: uppercase;
    color: #8a7f6f; margin: 0 0 1.1rem; break-after: avoid;
}
.passage p.text { margin: 0 0 1rem; text-align: justify; hyphens: auto; }
u { text-decoration-color: rgba(138, 90, 43, 0.5); text-underline-offset: 2px; }
"""


class PdfItem(BaseModel):
    author: str = ""
    title: str = ""
    label: str = ""
    text: str


class PdfIn(BaseModel):
    query: str = ""
    items: list[PdfItem]


def _pdf_document(query: str, items: list[PdfItem]) -> str:
    parts = ['<div class="doc-head">']
    if query:
        parts.append('<p class="eyebrow">You asked</p>')
        parts.append(f"<h1>{escape(query)}</h1>")
    parts.append("</div>")
    for item in items:
        where = " · ".join(p for p in (humanize_author(item.author), item.title) if p)
        parts.append('<div class="passage">')
        parts.append(f'<p class="where">{escape(where)}</p>')
        if item.label:
            parts.append(f'<p class="label">{escape(item.label)}</p>')
        for para in (p.strip() for p in item.text.split("\n\n")):
            if para:
                parts.append(f'<p class="text">{escape(para)}</p>')
        parts.append("</div>")
    return "\n".join(parts)


def _slug(query: str) -> str:
    base = re.sub(r"[^\w]+", "-", query.lower()).strip("-")
    return f"classics-{base}.pdf" if base else "classics.pdf"


@v1.post("/pdf")
@limiter.limit(PDF_LIMIT)
def pdf(request: Request, body: PdfIn) -> Response:
    document = _pdf_document(body.query, body.items)
    data = weave_pdf(document, PDF_CSS)
    track(request, PdfEvent(query=body.query, passages=len(body.items)))
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{_slug(body.query)}"'},
    )


class LoginIn(BaseModel):
    email: EmailStr


@v1.post("/login")
@limiter.limit(LOGIN_LIMIT)
def login(request: Request, body: LoginIn) -> dict[str, bool]:
    # same answer whether or not the address has an account or hit its cap
    since = datetime.now(UTC) - timedelta(hours=1)
    if login_requests_since(body.email, since) >= LOGIN_EMAILS_PER_HOUR:
        return {"ok": True}
    token = create_login_token(body.email)
    try:
        send_login_link(body.email.lower(), f"{BASE_URL}/v1/login/{token}")
    except (requests.RequestException, MailNotConfigured):
        logger.exception("failed to send login link")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "could not send the email, try again"
        )
    return {"ok": True}


LOGIN_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Log in · Ask the Canon</title>
</head>
<body style="font-family: Georgia, serif; text-align: center; margin-top: 20vh">
<form method="post" action="{action}">
<button type="submit" style="font: inherit; padding: 0.6rem 1.4rem">Log in to Ask the Canon</button>
</form>
</body>
</html>
"""


@v1.get("/login/{token}", response_class=HTMLResponse)
def login_page(token: str) -> HTMLResponse:
    # a button, not an instant login: mail scanners GET links and would burn the token
    return HTMLResponse(LOGIN_PAGE.format(action=escape(f"/v1/login/{token}")))


@v1.post("/login/{token}")
def confirm_login(token: str) -> RedirectResponse:
    user = consume_login_token(token)
    if user is None or user.id is None:
        return RedirectResponse("/?login=expired", status.HTTP_303_SEE_OTHER)
    response = RedirectResponse("/", status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        SESSION_COOKIE,
        create_session(user.id),
        max_age=int(SESSION_TTL.total_seconds()),
        httponly=True,
        secure=True,
        samesite="lax",
    )
    return response


def current_user(request: Request) -> User:
    token = request.cookies.get(SESSION_COOKIE)
    user = session_user(token) if token else None
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "log in first")
    return user


@v1.get("/me")
def me(user: User = Depends(current_user)) -> dict[str, str]:
    return {"email": user.email}


@v1.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
def delete_account(user: User = Depends(current_user)) -> Response:
    assert user.id is not None
    delete_user(user.id)
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(SESSION_COOKIE, httponly=True, secure=True, samesite="lax")
    return response


@v1.post("/logout")
def logout(request: Request) -> Response:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        delete_session(token)
    response = Response(status_code=status.HTTP_200_OK)
    response.delete_cookie(SESSION_COOKIE, httponly=True, secure=True, samesite="lax")
    return response


class SavedIn(BaseModel):
    query: str = Field(default="", max_length=500)
    author: str = Field(default="", max_length=500)
    title: str = Field(default="", max_length=500)
    label: str = Field(default="", max_length=500)
    # passages are ~250 words; the cap stops the table becoming free storage
    text: str = Field(min_length=1, max_length=20_000)


class SavedOut(SavedIn):
    id: int
    created_at: datetime


@v1.get("/saved")
def saved(user: User = Depends(current_user)) -> list[SavedOut]:
    assert user.id is not None
    return [
        SavedOut.model_validate(s, from_attributes=True) for s in list_saved(user.id)
    ]


@v1.post("/saved")
@limiter.limit(WRITE_LIMIT)
def save(
    request: Request, body: SavedIn, user: User = Depends(current_user)
) -> SavedOut:
    assert user.id is not None
    kept = save_passage(user.id, **body.model_dump())
    return SavedOut.model_validate(kept, from_attributes=True)


@v1.delete("/saved/{saved_id}", status_code=status.HTTP_204_NO_CONTENT)
def unsave(saved_id: int, user: User = Depends(current_user)) -> None:
    assert user.id is not None
    if not delete_saved(user.id, saved_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such saved passage")


app.include_router(v1)
