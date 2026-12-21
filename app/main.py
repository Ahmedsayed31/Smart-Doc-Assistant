"""FastAPI app factory."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from app.api.routes import ask, documents
from app.core.container import Container, build_real_container


def create_app(container:Container | None = None)-> FastAPI:
    @asynccontextmanager
    async def lifespan(app:FastAPI):
        if not hasattr(app.state,"container"):
            app.state.container = build_real_container()
        yield


    app = FastAPI(title="Smart Document Assistant", lifespan=lifespan)
    if container is not None:
        app.state.container = container

    app.include_router(documents.router)
    app.include_router(ask.router)
    return app


app = create_app()
