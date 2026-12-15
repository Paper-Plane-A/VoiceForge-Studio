# -*- coding: utf-8 -*-
"""System preflight and configuration API routes."""

from fastapi import APIRouter, HTTPException, Request

from studio.core.env_bootstrap import detect_preflight
from studio.models import SystemConfigUpdate, SystemPreflightResponse

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health(request: Request):
    settings = request.app.state.settings
    return {
        "ok": True,
        "service": "VoiceForge Studio",
        "gsv_root": str(settings.gsv_root) if settings.gsv_root else "",
    }


@router.get("/system/preflight", response_model=SystemPreflightResponse)
def get_preflight(request: Request):
    settings = request.app.state.settings
    return detect_preflight(settings)


@router.get("/system/config")
def get_config(request: Request):
    settings = request.app.state.settings
    return {
        "gsv_root": str(settings.gsv_root) if settings.gsv_root else "",
        "studio_root": str(settings.studio_root),
        "indextts2_dir": str(settings.indextts2_dir) if settings.indextts2_dir else "",
        "studio_port": settings.studio_port,
        "gsv_api_port": settings.gsv_api_port,
        "indextts2_port": settings.indextts2_port,
        "allow_network_downloads": settings.allow_network_downloads,
    }


@router.put("/system/config")
def update_config(payload: SystemConfigUpdate, request: Request):
    settings = request.app.state.settings
    if payload.allow_network_downloads:
        raise HTTPException(status_code=400, detail="离线版不支持联网下载。")
    if payload.gsv_root is not None:
        with request.app.state.engine_mgr.exclusive():
            if request.app.state.job_mgr.get_active_job() is not None:
                raise HTTPException(status_code=409, detail="训练期间不能更换整合包。")
            old = settings.gsv_root
            try:
                ok = settings.set_gsv_root(payload.gsv_root)
            except (ValueError, OSError):
                settings.gsv_root = old
                ok = False
            if not ok:
                raise HTTPException(status_code=400, detail="指定目录不是可用的 GPT-SoVITS 整合包。")
            if settings.gsv_root != old:
                request.app.state.engine_mgr.unload_all()
    return detect_preflight(settings)
