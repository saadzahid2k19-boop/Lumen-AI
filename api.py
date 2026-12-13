"""Lumen AI's backend: a FastAPI web API for the personal feed, clickbait checks, headline rewrites and search.

The online demo is a static page that runs the recommender in the visitor's browser (free hosting, no server),
so this API is the "real product" version: run it on your own computer, or in Docker. Interactive docs for every
endpoint are at http://127.0.0.1:8000/docs while it runs.

Settings (environment variables, all optional):
  LUMEN_DAILY_LIMIT  most Gemini rewrites per day; 0 = no limit
  LUMEN_ORIGINS      web addresses allowed to call the API from a browser (comma-separated); the front end's
                     development server (http://localhost:5173) is always allowed

Run:  python -m uvicorn api:app --port 8000   (or "Start API.bat")
"""
import os
import time
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from lumen import gemini, monitor
from lumen.service import Lumen, Unavailable

STATE = {}


def daily_limit():
    return int(os.environ.get("LUMEN_DAILY_LIMIT", "0") or 0)


@asynccontextmanager
async def lifespan(app):
    started = time.time()
    STATE["lumen"] = Lumen()
    STATE["usage"] = {"day": str(date.today()), "rewrites": 0}
    STATE["load_seconds"] = round(time.time() - started, 2)
    yield


app = FastAPI(title="Lumen AI", version="1.0",
              description="A personal news feed from a PyTorch recommender trained on Microsoft's MIND clicks, "
                          "a fine-tuned clickbait spotter, and plain headlines rewritten by Gemini.",
              lifespan=lifespan)
origins = ["http://localhost:5173", "http://127.0.0.1:5173"] + [o.strip() for o in os.environ.get("LUMEN_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.middleware("http")
async def timing(request: Request, call_next):
    started = time.time()
    try:
        response = await call_next(request)
    except Exception as problem:
        monitor.record("request", path=request.url.path, status=500, seconds=round(time.time() - started, 3),
                       error=repr(problem)[:300])
        raise
    seconds = time.time() - started
    response.headers["X-Seconds"] = f"{seconds:.3f}"
    if request.url.path not in ("/health", "/monitoring", "/docs", "/openapi.json"):
        path = "/" + "/".join("{i}" if p.isdigit() else p for p in request.url.path.strip("/").split("/"))
        monitor.record("request", path=path, status=response.status_code, seconds=round(seconds, 3))
    return response


def _run(function, *args, **kwargs):
    """Turns the service's plain errors into proper HTTP answers."""
    try:
        return function(*args, **kwargs)
    except ValueError as problem:
        raise HTTPException(status_code=422 if "between" in str(problem) else 404, detail=str(problem))
    except Unavailable as problem:
        raise HTTPException(status_code=503, detail=str(problem))
    except gemini.GeminiError as problem:
        raise HTTPException(status_code=503, detail=str(problem))


@app.get("/health")
def health():
    lumen = STATE.get("lumen")
    return {"status": "ok" if lumen else "starting", "stories": len(lumen.articles) if lumen else None,
            "load_seconds": STATE.get("load_seconds"), "daily_limit": daily_limit() or None,
            "rewrites_today": STATE.get("usage", {}).get("rewrites")}


@app.get("/monitoring")
def monitoring(hours: int = Query(24, ge=1, le=24 * 30)):
    return monitor.summary(hours)


@app.get("/overview")
def overview():
    return STATE["lumen"].overview()


@app.get("/articles/{i}")
def article(i: int):
    return _run(STATE["lumen"].article, i)


class FeedRequest(BaseModel):
    clicks: list[int] = Field(default_factory=list, max_length=200, description="story numbers clicked, oldest first")
    explore: float = Field(0.2, ge=0, le=0.5, description="share of the feed for topics you don't usually read")
    size: int = Field(10, ge=1, le=50)
    seed: int | None = None


@app.post("/feed")
def feed(request: FeedRequest):
    return _run(STATE["lumen"].feed, request.clicks, request.explore, request.size, request.seed)


class HeadlineRequest(BaseModel):
    headline: str = Field(..., min_length=2, max_length=500)
    article_text: str = Field("", max_length=20000)


@app.post("/clickbait")
def clickbait(request: HeadlineRequest):
    return _run(STATE["lumen"].clickbait, request.headline)


@app.post("/rewrite")
def rewrite(request: HeadlineRequest):
    usage = STATE["usage"]
    if usage["day"] != str(date.today()):
        usage.update(day=str(date.today()), rewrites=0)
    if daily_limit() and usage["rewrites"] >= daily_limit():
        raise HTTPException(status_code=429, detail="Today's Gemini rewrites are used up; try again tomorrow.")
    usage["rewrites"] += 1
    started = time.time()
    try:
        result = _run(STATE["lumen"].rewrite, request.headline, request.article_text)
    finally:
        for c in gemini.last_calls:
            monitor.record("gemini", endpoint="/rewrite", **{k: v for k, v in c.items() if k != "detail"})
    monitor.record("answer", endpoint="/rewrite", seconds=round(time.time() - started, 2), ok=True)
    return result


@app.get("/search")
def search(q: str = Query(..., min_length=2, max_length=200), k: int = Query(10, ge=1, le=50)):
    return _run(STATE["lumen"].search, q, k)
