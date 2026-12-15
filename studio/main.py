# -*- coding: utf-8 -*-
"""FastAPI application factory, lifecycle management, and static SPA serving."""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from studio.api import routes_audio, routes_emotions, routes_system, routes_train, routes_tts, routes_voices
from studio.config import StudioSettings
from studio.core.engine_manager import EngineBusyError, EngineManager
from studio.core.pipeline_runner import JobManager
from studio.core.process_guard import install_kill_on_close_job, register_shutdown_callback, unregister_shutdown_callback
from studio.core.voice_library import VoiceLibrary


def create_app(settings: Optional[StudioSettings] = None) -> FastAPI:
    install_kill_on_close_job()
    resolved_settings = settings or StudioSettings()
    voice_lib = VoiceLibrary(resolved_settings)
    engine_mgr = EngineManager(resolved_settings)
    job_mgr = JobManager(resolved_settings, voice_lib, engine_mgr)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        callbacks = (job_mgr.cancel_all_active, engine_mgr.shutdown)
        for callback in callbacks:
            register_shutdown_callback(callback)
        try:
            yield
        finally:
            try:
                for callback in callbacks:
                    await run_in_threadpool(callback)
            finally:
                for callback in callbacks:
                    unregister_shutdown_callback(callback)

    app = FastAPI(title="VoiceForge One-Click TTS Studio", version="1.0.0", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.settings = resolved_settings
    app.state.voice_lib = voice_lib
    app.state.engine_mgr = engine_mgr
    app.state.job_mgr = job_mgr

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError):
        # Echoing raw inputs (NaN, binary form parts) can itself fail JSON serialization.
        errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.exception_handler(EngineBusyError)
    async def engine_busy(request: Request, exc: EngineBusyError):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.middleware("http")
    async def disable_static_cache(request: Request, call_next):
        # Browser requests must originate at the local Studio, including simple multipart POSTs.
        host = request.headers.get("host", "").lower()
        origin = request.headers.get("origin")
        local_test = request.client and request.client.host == "testclient" and host == "testserver"
        if ((not local_test and host.split(":", 1)[0] not in ("127.0.0.1", "localhost"))
                or (origin is not None and origin.lower() != f"{request.url.scheme}://{host}")
                or request.headers.get("sec-fetch-site") == "cross-site"):
            return JSONResponse({"detail": "只允许本机工作台同源请求"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; "
            "img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        p = request.url.path
        if p == "/" or p.startswith("/js/") or p.startswith("/css/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
            response.headers["Pragma"] = "no-cache"
        return response

    app.include_router(routes_system.router)
    app.include_router(routes_audio.router)
    app.include_router(routes_emotions.router)
    app.include_router(routes_train.router)
    app.include_router(routes_voices.router)
    app.include_router(routes_tts.router)

    frontend_dir = resolved_settings.studio_root / "frontend"
    if (frontend_dir / "css").is_dir():
        app.mount("/css", StaticFiles(directory=str(frontend_dir / "css")), name="css")
    if (frontend_dir / "js").is_dir():
        app.mount("/js", StaticFiles(directory=str(frontend_dir / "js")), name="js")

    @app.get("/")
    def serve_index():
        index_html = frontend_dir / "index.html"
        return FileResponse(str(index_html))

    return app


app = create_app()
