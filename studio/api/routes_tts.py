# -*- coding: utf-8 -*-
"""TTS dubbing, batch ZIP export, ultra-short zero-shot cloning, and engine lifecycle routes."""

import asyncio
import json
import threading
import tempfile
import urllib.parse
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from studio.api.upload_utils import ZipResponse, save_upload_to_tempfile
from studio.core.audio_slicer import extract_audio_to_wav
from studio.core.engine_manager import EngineBusyError, SynthesisCancelled
from studio.core.env_bootstrap import find_ffmpeg
from studio.models import (
    BatchSynthesizeRequest,
    EngineStatusResponse,
    SynthesizeRequest,
)

router = APIRouter(prefix="/api", tags=["tts"])


async def _run_synthesis(request: Request, operation, *args, **kwargs):
    """After the request body has been read, stop scheduling work on disconnect."""
    cancel = threading.Event()

    async def watch_disconnect():
        while True:
            if (await request.receive())["type"] == "http.disconnect":
                cancel.set()
                return

    watcher = asyncio.create_task(watch_disconnect())
    try:
        return await run_in_threadpool(operation, *args, cancel=cancel, **kwargs)
    finally:
        cancel.set()
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


@router.post("/tts/synthesize")
async def synthesize_trained_voice(req: SynthesizeRequest, request: Request):
    voice_lib = request.app.state.voice_lib
    engine_mgr = request.app.state.engine_mgr
    voice = await run_in_threadpool(voice_lib.get_voice, req.voice_id)
    if voice is None:
        raise HTTPException(status_code=404, detail="找不到指定角色音色")
    try:
        wav_bytes = await _run_synthesis(request, engine_mgr.synthesize_with_voice, voice, req)
        return Response(content=wav_bytes, media_type="audio/wav")
    except SynthesisCancelled as exc:
        raise HTTPException(499, detail=str(exc))
    except EngineBusyError:
        raise
    except TimeoutError as exc:
        raise HTTPException(504, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/tts/batch")
async def batch_synthesize(req: BatchSynthesizeRequest, request: Request):
    voice_lib = request.app.state.voice_lib
    engine_mgr = request.app.state.engine_mgr
    voice = await run_in_threadpool(voice_lib.get_voice, req.voice_id)
    if voice is None:
        raise HTTPException(status_code=404, detail="找不到指定角色音色")
    try:
        encoded_name = urllib.parse.quote(f"dubbing_{voice.name}.zip", safe="")
        headers = {"Content-Disposition": f"attachment; filename=\"dubbing_export.zip\"; filename*=UTF-8''{encoded_name}"}
        def export(cancel):
            def build(out):
                engine_mgr.batch_synthesize_to_zip(voice, req, output=out, cancel=cancel)

            return ZipResponse(build, headers)

        return await _run_synthesis(request, export)
    except SynthesisCancelled as exc:
        raise HTTPException(499, detail=str(exc))
    except EngineBusyError:
        raise
    except TimeoutError as exc:
        raise HTTPException(504, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/tts/auto-transcribe")
async def auto_transcribe_ref(
    request: Request,
    ref_audio: UploadFile = File(...),
    lang: str = Form("auto"),
):
    engine_mgr = request.app.state.engine_mgr
    suffix = Path(ref_audio.filename or "ref.wav").suffix or ".wav"
    tmp_path = await save_upload_to_tempfile(ref_audio, suffix=suffix)
    try:
        return await run_in_threadpool(engine_mgr.auto_transcribe_clip, tmp_path, lang=lang)
    except EngineBusyError:
        raise
    except TimeoutError as exc:
        raise HTTPException(504, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/tts/zero-shot")
async def synthesize_zero_shot(
    request: Request,
    ref_audio: UploadFile = File(...),
    emo_audio: Optional[UploadFile] = File(None),
    engine: str = Form("gsv_v2pro"),  # gsv_v2pro | gsv_v2proplus | indextts2
    target_text: str = Form(...),
    target_lang: str = Form("zh"),
    prompt_text: str = Form(""),
    prompt_lang: str = Form("zh"),
    speed_factor: float = Form(1.0),
    temperature: float = Form(1.0),
    emo_mode: str = Form("same"),
    emo_alpha: float = Form(0.8),
    emo_vector_json: str = Form("[0,0,0,0,0,0,0,0]"),
    emo_text: str = Form(""),
):
    settings = request.app.state.settings
    engine_mgr = request.app.state.engine_mgr
    ffmpeg_bin = find_ffmpeg(settings.gsv_root)
    cleanup_paths: List[Path] = []
    if engine not in ("gsv_v2pro", "gsv_v2proplus", "indextts2") or not target_text.strip():
        raise HTTPException(400, detail="请选择支持的引擎并输入台词")
    if len(target_text) > 10000:
        raise HTTPException(400, detail="合成台词最多 10000 个字符")
    if not (0 < speed_factor <= 5 and 0 < temperature <= 5 and 0 <= emo_alpha <= 1):
        raise HTTPException(400, detail="语速、温度或情绪强度超出范围")
    if engine == "indextts2":
        if emo_mode not in ("same", "vector", "audio", "text"):
            raise HTTPException(400, detail="无效的情绪模式")
        if emo_mode == "audio" and not (emo_audio and emo_audio.filename):
            raise HTTPException(400, detail="请上传独立情绪参考音频")
    ref_suffix = Path(ref_audio.filename or "ref.wav").suffix or ".wav"
    ref_tmp = await save_upload_to_tempfile(ref_audio, suffix=ref_suffix)
    cleanup_paths.append(ref_tmp)

    emo_in: Optional[Path] = None
    try:
        ref_in = ref_tmp
        if not ffmpeg_bin and ref_tmp.suffix.lower() != ".wav":
            raise HTTPException(400, detail="非 WAV 参考音频需要 FFmpeg")
        if ffmpeg_bin:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_w:
                ref_wav = Path(tf_w.name)
            cleanup_paths.append(ref_wav)
            await run_in_threadpool(
                extract_audio_to_wav,
                ref_tmp,
                ref_wav,
                ffmpeg_bin=ffmpeg_bin,
                sr=32000,
                channels=1,
            )
            ref_in = ref_wav

        if engine == "indextts2" and emo_mode == "audio" and emo_audio is not None and emo_audio.filename:
            esuf = Path(emo_audio.filename).suffix or ".wav"
            emo_tmp = await save_upload_to_tempfile(emo_audio, suffix=esuf)
            cleanup_paths.append(emo_tmp)
            emo_in = emo_tmp
            if not ffmpeg_bin and emo_tmp.suffix.lower() != ".wav":
                raise HTTPException(400, detail="非 WAV 情绪音频需要 FFmpeg")
            if ffmpeg_bin:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as te_w:
                    emo_wav = Path(te_w.name)
                cleanup_paths.append(emo_wav)
                await run_in_threadpool(
                    extract_audio_to_wav,
                    emo_tmp,
                    emo_wav,
                    ffmpeg_bin=ffmpeg_bin,
                    sr=32000,
                    channels=1,
                )
                emo_in = emo_wav

        if engine == "indextts2":
            try:
                emo_vec = json.loads(emo_vector_json) if emo_vector_json else [0.0] * 8
                if (not isinstance(emo_vec, list) or len(emo_vec) != 8
                        or not all(type(v) in (float, int) and 0 <= v <= 1 for v in emo_vec)):
                    raise ValueError("应有 8 个 0 到 1 之间的数值")
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"情绪向量参数格式错误: {exc}")

            wav_bytes = await _run_synthesis(
                request, engine_mgr.synthesize_zero_shot_indextts2,
                ref_audio_path=ref_in,
                target_text=target_text,
                target_lang=target_lang,
                emo_mode=emo_mode,
                emo_audio_path=emo_in,
                emo_alpha=emo_alpha,
                emo_vector=emo_vec,
                emo_text=emo_text,
                speed_factor=speed_factor,
            )
        else:
            await run_in_threadpool(engine_mgr.validate_gsv_reference, ref_in)
            ver = "v2ProPlus" if engine == "gsv_v2proplus" else "v2Pro"
            p_text = prompt_text.strip()
            p_lang = prompt_lang
            if not p_text:
                asr_res = await run_in_threadpool(engine_mgr.auto_transcribe_clip, ref_in, lang=p_lang)
                p_text = asr_res.get("text", "").strip()
                if p_lang == "auto" and asr_res.get("lang") in ("zh", "ja", "en", "ko", "yue"):
                    p_lang = asr_res["lang"]
                if not p_text:
                    raise HTTPException(status_code=400, detail="未能自动识别参考音频台词，请手动填写参考文本。")
            wav_bytes = await _run_synthesis(
                request, engine_mgr.synthesize_zero_shot_gsv,
                version=ver,
                ref_audio_path=ref_in,
                prompt_text=p_text,
                prompt_lang=p_lang,
                target_text=target_text,
                target_lang=target_lang,
                speed_factor=speed_factor,
                temperature=temperature,
            )
        return Response(content=wav_bytes, media_type="audio/wav")
    except HTTPException:
        raise
    except SynthesisCancelled as exc:
        raise HTTPException(499, detail=str(exc))
    except EngineBusyError:
        raise
    except TimeoutError as exc:
        raise HTTPException(504, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        for cp in cleanup_paths:
            cp.unlink(missing_ok=True)


@router.get("/engines/status", response_model=EngineStatusResponse)
def get_engines_status(request: Request):
    return request.app.state.engine_mgr.status()


@router.post("/engines/unload")
def unload_engines(request: Request):
    request.app.state.engine_mgr.unload_all()
    return {"ok": True}
