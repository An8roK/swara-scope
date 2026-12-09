"""SwaraScope v0.1 FastAPI Workbench application entrypoint.

Run locally with:
    .venv\\Scripts\\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import __version__ as APP_VERSION
from app.api import create_api_router
from app.config import resolve_runtime_paths
from core import __brand__

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    *,
    cache_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
    ml_model_dir: str | Path | None = None,
    annotations_path: str | Path | None = None,
    voice_overrides_path: str | Path | None = None,
    instrument_overrides_path: str | Path | None = None,
    prebuilt_clusters_dir: str | Path | None = None,
    public_demo: bool | None = None,
) -> FastAPI:
    """Create and configure the SwaraScope FastAPI workbench application."""
    paths = resolve_runtime_paths(
        REPO_ROOT,
        cache_dir=cache_dir,
        data_dir=data_dir,
        model_dir=model_dir,
        ml_model_dir=ml_model_dir,
        annotations_path=annotations_path,
        voice_overrides_path=voice_overrides_path,
        instrument_overrides_path=instrument_overrides_path,
        prebuilt_clusters_dir=prebuilt_clusters_dir,
        public_demo=public_demo,
    )

    application = FastAPI(
        title=f"{__brand__} Interactive Visual Workbench",
        version=APP_VERSION,
        description="Headless Dual-Voice Microtonal Pitch & Gamaka Analysis Workbench for Carnatic Music",
    )

    application.include_router(
        create_api_router(
            paths.cache_dir,
            paths.model_dir,
            paths.annotations_path,
            paths.voice_overrides_path,
            paths.instrument_overrides_path,
            paths.ml_model_dir,
            prebuilt_clusters_dir=paths.prebuilt_clusters_dir,
            public_demo=paths.public_demo,
        )
    )

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @application.get("/favicon.ico", include_in_schema=False)
    async def serve_favicon() -> FileResponse:
        return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
