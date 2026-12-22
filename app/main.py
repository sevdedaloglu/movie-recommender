"""FastAPI service for the movie recommender."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from recsys.data import DATA_DIR, METRICS_PATH
from recsys.engine import RecommendationEngine, RecommendResult, UnknownMovie

USER_STRATEGIES = {
    "content",
    "item",
    "user",
    "popular",
    "also_liked",
    "because_recent",
    "recent",
    "two_tower",
    "hybrid",
}
MOVIE_STRATEGIES = {"content", "item", "also_liked", "same_genre"}
PAGE = (Path(__file__).resolve().parent / "index.html").read_text(encoding="utf-8")


class ItemOut(BaseModel):
    movie_id: int
    title: str
    genres: str
    score: float
    why: str


class RecOut(BaseModel):
    strategy: str
    fallback: str | None = None
    note: str | None = None
    items: list[ItemOut]


class OnboardingIn(BaseModel):
    genres: list[str] = Field(min_length=1)
    k: int = Field(default=10, ge=1, le=50)

    @field_validator("genres")
    @classmethod
    def clean_genres(cls, value: list[str]) -> list[str]:
        cleaned = [genre.strip() for genre in value if genre and genre.strip()]
        if not cleaned:
            raise ValueError("Choose at least one genre")
        return cleaned


def _dump(result: RecommendResult) -> RecOut:
    return RecOut(
        strategy=result.strategy,
        fallback=result.fallback,
        note=result.note,
        items=[
            ItemOut(
                movie_id=item.movie_id,
                title=item.title,
                genres=item.genres,
                score=item.score,
                why=item.why,
            )
            for item in result.items
        ],
    )


def build_app(*, load_on_startup: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if load_on_startup:
            engine = RecommendationEngine.from_csv_dir(DATA_DIR)
            from recsys.data import TOWER_PATH

            if TOWER_PATH.exists():
                engine.attach_tower(TOWER_PATH)
            else:
                print("Two-tower checkpoint missing. Run scripts/train_and_evaluate.py")
            app.state.engine = engine
        yield

    app = FastAPI(
        title="Movie recommender",
        version="1.0.0",
        description="Sevde Daloğlu · group 11-413a · course 413. Classic, heuristic, and two-tower movie recommendations.",
        lifespan=lifespan,
    )

    def engine_of(request: Request) -> RecommendationEngine:
        engine = getattr(request.app.state, "engine", None)
        if engine is None:
            raise HTTPException(status_code=503, detail="Recommendation engine is not loaded")
        return engine

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return PAGE

    @app.get("/health")
    def health(request: Request) -> dict:
        return engine_of(request).health()

    @app.get("/metrics")
    def metrics() -> dict:
        if not METRICS_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="metrics.json was not found. Run scripts/train_and_evaluate.py",
            )
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    @app.get("/movies/search", response_model=RecOut)
    def search_movies(request: Request, q: str = Query(min_length=1), limit: int = Query(10, ge=1, le=50)) -> RecOut:
        found = engine_of(request).search(q, limit=limit)
        return RecOut(
            strategy="search",
            items=[
                ItemOut(movie_id=item.movie_id, title=item.title, genres=item.genres, score=item.score, why=item.why)
                for item in found
            ],
        )

    @app.get("/recommend/popular", response_model=RecOut)
    def popular(request: Request, k: int = Query(10, ge=1, le=50)) -> RecOut:
        return _dump(engine_of(request).recommend_popular(k))

    @app.get("/recommend/user/{strategy}/{user_id}", response_model=RecOut)
    def recommend_user(
        request: Request,
        strategy: str,
        user_id: int,
        k: int = Query(10, ge=1, le=50),
    ) -> RecOut:
        if strategy not in USER_STRATEGIES:
            raise HTTPException(status_code=400, detail=f"Unknown strategy '{strategy}'")
        return _dump(engine_of(request).recommend_for_user(strategy, user_id, k))

    @app.get("/recommend/movie/{strategy}/{movie_id}", response_model=RecOut)
    def recommend_movie(
        request: Request,
        strategy: str,
        movie_id: int,
        k: int = Query(10, ge=1, le=50),
    ) -> RecOut:
        if strategy not in MOVIE_STRATEGIES:
            raise HTTPException(status_code=400, detail=f"Unknown strategy '{strategy}'")
        try:
            result = engine_of(request).recommend_for_movie(strategy, movie_id, k)
        except UnknownMovie:
            raise HTTPException(status_code=404, detail=f"Movie {movie_id} is not in the catalog") from None
        return _dump(result)

    @app.post("/recommend/onboarding", response_model=RecOut)
    def onboarding(request: Request, body: OnboardingIn) -> RecOut:
        return _dump(engine_of(request).recommend_onboarding(body.genres, body.k))

    return app


app = build_app()
