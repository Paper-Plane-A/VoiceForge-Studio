# -*- coding: utf-8 -*-
"""Voice library management, reference audio binding, and GAG_tools integration routes."""

import re
import subprocess
import urllib.parse
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from studio.api.upload_utils import save_upload_to_tempfile
from studio.core.env_bootstrap import find_ffmpeg
from studio.core.engine_manager import EngineBusyError
from studio.models import VoiceProfile

router = APIRouter(prefix="/api/voices", tags=["voices"])


@router.get("", response_model=List[VoiceProfile])
def list_voices(request: Request):
    return request.app.state.voice_lib.list_voices()


@router.post("/scan")
def scan_existing_voices(request: Request):
    voice_lib = request.app.state.voice_lib
    with request.app.state.engine_mgr.exclusive():
        added = voice_lib.scan_existing_package()
    return {"added": added, "voices": voice_lib.list_voices()}


@router.delete("/{voice_id}")
def delete_voice(voice_id: str, request: Request):
    try:
        ok = request.app.state.voice_lib.delete_voice(voice_id)
    except OSError as exc:
        raise HTTPException(409, detail=f"音色文件仍被占用，未能完全删除：{exc}")
    if not ok:
        raise HTTPException(status_code=404, detail="找不到指定角色音色")
    return {"ok": True}


@router.post("/{voice_id}/reference", response_model=VoiceProfile)
async def update_voice_reference_endpoint(
    voice_id: str,
    request: Request,
    ref_audio: Optional[UploadFile] = File(None),
    ref_text: Optional[str] = Form(None),
    ref_lang: Optional[str] = Form(None),
):
    settings = request.app.state.settings
    voice_lib = request.app.state.voice_lib
    if await run_in_threadpool(voice_lib.get_voice, voice_id) is None:
        raise HTTPException(status_code=404, detail="找不到指定角色音色")

    tmp_path: Optional[Path] = None
    orig_name = ""
    try:
        if ref_audio is not None and (ref_audio.filename or "").strip():
            orig_name = Path(ref_audio.filename or "ref.wav").name
            suf = Path(orig_name).suffix or ".wav"
            tmp_path = await save_upload_to_tempfile(ref_audio, suffix=suf)

        updated = await run_in_threadpool(
            voice_lib.update_voice_reference,
            voice_id=voice_id,
            ref_audio_src=tmp_path,
            orig_filename=orig_name,
            ref_text=ref_text,
            ref_lang=ref_lang,
            ffmpeg_bin=find_ffmpeg(settings.gsv_root),
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="找不到指定角色音色")
        return updated
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@router.post("/{voice_id}/auto-transcribe-ref")
async def auto_transcribe_voice_reference(
    voice_id: str,
    request: Request,
    ref_audio: Optional[UploadFile] = File(None),
    lang: str = Form("auto"),
):
    voice_lib = request.app.state.voice_lib
    engine_mgr = request.app.state.engine_mgr
    voice = await run_in_threadpool(voice_lib.get_voice, voice_id)
    if voice is None:
        raise HTTPException(status_code=404, detail="找不到指定角色音色")

    tmp_path: Optional[Path] = None
    try:
        if ref_audio is not None and (ref_audio.filename or "").strip():
            suf = Path(ref_audio.filename or "ref.wav").suffix or ".wav"
            tmp_path = await save_upload_to_tempfile(ref_audio, suffix=suf)
            target_clip = tmp_path
        else:
            saved = voice_lib.resolve_voice_ref_path(voice)
            if saved is None:
                raise HTTPException(status_code=400, detail="请先选择或上传参考音频文件")
            target_clip = saved

        return await run_in_threadpool(engine_mgr.auto_transcribe_clip, target_clip, lang=lang)
    except (HTTPException, EngineBusyError):
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@router.post("/{voice_id}/sync-gag")
def sync_to_gag(voice_id: str, request: Request):
    settings = request.app.state.settings
    voice_lib = request.app.state.voice_lib
    voice = voice_lib.get_voice(voice_id)
    if voice is None:
        raise HTTPException(status_code=404, detail="找不到指定角色音色")
    if settings.gsv_root is None:
        raise HTTPException(status_code=400, detail="未检测到 GPT-SoVITS 整合包目录")
    try:
        cfg_path = voice_lib.sync_gag(voice_id)
    except (ValueError, OSError) as exc:
        raise HTTPException(409, detail=str(exc))
    return {"ok": True, "gag_config": str(cfg_path), "preset": voice.name}


@router.post("/launch-gag")
def launch_gag_exe(request: Request):
    settings = request.app.state.settings
    if settings.gsv_root is None:
        raise HTTPException(status_code=400, detail="未检测到 GPT-SoVITS 整合包目录")
    exe_candidates = [p for p in settings.gsv_root.glob("GAG*.exe")
                      if re.fullmatch(r"GAG(?:_v?\d+(?:\.\d+)*)?\.exe", p.name, re.I)
                      and p.is_file() and p.resolve().parent == settings.gsv_root.resolve()]
    if not exe_candidates:
        raise HTTPException(status_code=404, detail="整合包根目录未找到 GAG_*.exe")
    exe_path = sorted(exe_candidates)[-1]
    subprocess.Popen([str(exe_path)], cwd=str(settings.gsv_root))
    return {"ok": True, "launched": exe_path.name}


@router.get("/{voice_id}/ref-audio")
def get_ref_audio(voice_id: str, request: Request):
    voice_lib = request.app.state.voice_lib
    voice = voice_lib.get_voice(voice_id)
    if voice is None or not voice.ref_audio_path:
        raise HTTPException(status_code=404, detail="参考音频不存在")
    p = voice_lib.resolve_voice_ref_path(voice)
    if p is None:
        raise HTTPException(status_code=404, detail="参考音频文件丢失")
    encoded = urllib.parse.quote(p.name)
    headers = {"Content-Disposition": f'inline; filename="ref_audio.wav"; filename*=UTF-8\'\'{encoded}'}
    return FileResponse(str(p), media_type="audio/wav", headers=headers)


@router.get("/{voice_id}/emotion-refs/{ref_id}/audio")
def get_emotion_ref_audio(voice_id: str, ref_id: str, request: Request):
    voice_lib = request.app.state.voice_lib
    voice = voice_lib.get_voice(voice_id)
    if voice is None:
        raise HTTPException(status_code=404, detail="找不到指定角色音色")
    p = voice_lib.resolve_emotion_ref_path(voice, ref_id)
    if p is None:
        raise HTTPException(status_code=404, detail="找不到指定情绪参考音频")
    encoded = urllib.parse.quote(p.name)
    headers = {"Content-Disposition": f'inline; filename="emo_ref.wav"; filename*=UTF-8\'\'{encoded}'}
    return FileResponse(str(p), media_type="audio/wav", headers=headers)


@router.post("/{voice_id}/emotion-refs/{ref_id}/apply", response_model=VoiceProfile)
def apply_emotion_ref_endpoint(voice_id: str, ref_id: str, request: Request):
    voice_lib = request.app.state.voice_lib
    updated = voice_lib.apply_emotion_ref(voice_id, ref_id)
    if updated is None:
        raise HTTPException(status_code=404, detail="找不到指定角色或情绪参考音频")
    return updated
