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
from core import __brand__

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    *,
    cache_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
    ml_model_dir: str | Path | None = None,
    annotations_path: str | Path | None = None,
    voice_overrides_path: str | Path | None = None,
    instrument_overrides_path: str | Path | None = None,
) -> FastAPI:
    """Create and configure the SwaraScope FastAPI workbench application."""
    resolved_cache = Path(cache_dir) if cache_dir is not None else (REPO_ROOT / ".cache")
    resolved_models = Path(model_dir) if model_dir is not None else (REPO_ROOT / "models")
    resolved_ml_models = Path(ml_model_dir) if ml_model_dir is not None else (REPO_ROOT / "data" / "models")
    resolved_annotations = (
        Path(annotations_path)
        if annotations_path is not None
        else (REPO_ROOT / "data" / "annotations.jsonl")
    )
    resolved_voice_overrides = (
        Path(voice_overrides_path)
        if voice_overrides_path is not None
        else (REPO_ROOT / "data" / "voice_overrides.jsonl")
    )
    resolved_instrument_overrides = (
        Path(instrument_overrides_path)
        if instrument_overrides_path is not None
        else (REPO_ROOT / "data" / "instrument_overrides.jsonl")
    )

    application = FastAPI(
        title=f"{__brand__} Interactive Visual Workbench",
        version=APP_VERSION,
        description="Headless Dual-Voice Microtonal Pitch & Gamaka Analysis Workbench for Carnatic Music",
    )

    application.include_router(
        create_api_router(
            resolved_cache,
            resolved_models,
            resolved_annotations,
            resolved_voice_overrides,
            resolved_instrument_overrides,
            resolved_ml_models,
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
