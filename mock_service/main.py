from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .config import settings
from .db import init_db, session_scope
from .routes import router
from .seed import seed_if_empty


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    if settings.seed_on_startup:
        with session_scope() as session:
            seed_if_empty(
                session=session,
                per_agent=settings.seed_calls_per_agent,
                days_back=settings.seed_days_back,
            )
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="Mock AI Agent Service", lifespan=lifespan)
    app.include_router(router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
