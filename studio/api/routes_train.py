# -*- coding: utf-8 -*-
"""Training pipeline REST + SSE routes."""

import asyncio
import io
import json
import queue
import math
import tempfile
import time
import wave
from pathlib import Path
from typing import List, Optional, Tuple

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from studio.api.upload_utils import checked_child, checked_folder, checked_wav, safe_suffix, save_upload_to_path, save_upload_to_tempfile
from studio.core.asr_hotwords import apply_hotwords_to_text
from studio.core.audio_merger import MergeConfig, merge_audio_files
from studio.core.env_bootstrap import find_ffmpeg
from studio.core.pipeline_runner import ActiveJobConflictError
from studio.models import SrtApplyHotwordsPayload, SrtSegment, SrtUpdatePayload, TrainJobCreate, TrainJobState

router = APIRouter(prefix="/api/train", tags=["train"])


@router.post("/jobs", response_model=TrainJobState)
async def create_training_job(
    request: Request,
    media_file: Optional[UploadFile] = File(None),
    media_files: List[UploadFile] = File(default=[]),
    merged_id: Optional[str] = Form(None),
    use_merged_srt: bool = Form(False),
    srt_file: Optional[UploadFile] = File(None),
    options_json: str = Form("{}"),
):
    job_mgr = request.app.state.job_mgr
    settings = request.app.state.settings
    active = job_mgr.get_active_job()
    if active is not None:
        raise HTTPException(
            status_code=409,
            detail=f"当前已有进行中的训练任务「{active.speaker_name}」，请等待完成或先点击「中止任务」后再开启新训练。",
        )

    try:
        opts = json.loads(options_json) if options_json else {}
        params = TrainJobCreate(**opts)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"训练参数格式错误: {exc}")

    uploaded_media: List[UploadFile] = []
    for item in (media_files or []):
        if item is not None and (item.filename or "").strip():
            uploaded_media.append(item)
    if media_file is not None and (media_file.filename or "").strip():
        uploaded_media.append(media_file)

    srt_tmp: Optional[Path] = None
    media_tmp: Optional[Path] = None
    auto_cleanup_media = False
    auto_cleanup_srt = False

    try:
        if srt_file is not None and (srt_file.filename or "").strip():
            srt_tmp = await save_upload_to_tempfile(srt_file, suffix=".srt")
            auto_cleanup_srt = True

        if len(uploaded_media) == 0 and merged_id:
            merge_dir = checked_folder(checked_child(settings.outputs_dir, "merges"), merged_id)
            merged_wav = checked_wav(merge_dir, "merged.wav")
            if not merged_wav.is_file():
                raise HTTPException(status_code=404, detail="指定的已合并语音不存在，请重新整理")
            media_tmp = merged_wav
            if srt_tmp is None and use_merged_srt:
                cand_srt = checked_child(merge_dir, "timeline.srt")
                if cand_srt.is_file():
                    srt_tmp = cand_srt
        elif len(uploaded_media) == 1:
            single = uploaded_media[0]
            suffix = Path(single.filename or "audio.wav").suffix or ".wav"
            media_tmp = await save_upload_to_tempfile(single, suffix=suffix)
            auto_cleanup_media = True
        elif len(uploaded_media) >= 2:
            ffmpeg_bin = find_ffmpeg(settings.gsv_root)
            with tempfile.TemporaryDirectory() as td_raw:
                td_path = Path(td_raw)
                items: List[Tuple[Path, str]] = []
                for idx, up in enumerate(uploaded_media):
                    orig_name = Path(up.filename or f"clip_{idx}.wav").name
                    suf = safe_suffix(Path(orig_name).suffix or ".wav")
                    p = td_path / f"{idx:05d}{suf}"
                    await save_upload_to_path(up, p)
                    items.append((p, orig_name))

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_out:
                    media_tmp = Path(tf_out.name)
                    auto_cleanup_media = True

                srt_out_cand: Optional[Path] = None
                if srt_tmp is None and params.use_filename_as_srt:
                    with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as tf_s:
                        srt_out_cand = Path(tf_s.name)
                        srt_tmp = srt_out_cand
                        auto_cleanup_srt = True

                cfg = MergeConfig(
                    target_sr=32000,
                    gap_sec=max(0.0, min(5.0, float(params.merge_gap_sec))),
                    trim_silence=True,
                    normalize_loudness=True,
                    use_filename_as_srt=bool(params.use_filename_as_srt),
                )
                try:
                    await run_in_threadpool(
                        merge_audio_files,
                        input_items=items,
                        out_wav=media_tmp,
                        out_srt=srt_out_cand,
                        ffmpeg_bin=ffmpeg_bin,
                        cfg=cfg,
                        output_name=params.speaker_name,
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=f"多条语音自动整理失败: {exc}")
        else:
            raise HTTPException(status_code=400, detail="请至少上传一个音频/视频文件，或从「多条语音整理」导入音频")

        try:
            state = await run_in_threadpool(
                job_mgr.create_and_start_job,
                params=params,
                media_src_path=media_tmp,
                srt_src_path=srt_tmp,
            )
        except ActiveJobConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return state
    finally:
        if auto_cleanup_media and media_tmp is not None:
            media_tmp.unlink(missing_ok=True)
        if auto_cleanup_srt and srt_tmp is not None:
            srt_tmp.unlink(missing_ok=True)


@router.get("/jobs", response_model=List[TrainJobState])
def list_training_jobs(request: Request):
    return request.app.state.job_mgr.list_jobs()


@router.get("/jobs/{job_id}", response_model=TrainJobState)
def get_training_job(job_id: str, request: Request):
    job = request.app.state.job_mgr.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="找不到指定训练任务")
    return job


@router.get("/jobs/{job_id}/srt", response_model=List[SrtSegment])
def get_job_srt(job_id: str, request: Request):
    job_mgr = request.app.state.job_mgr
    if job_mgr.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail="找不到指定训练任务")
    return job_mgr.get_srt_segments(job_id)


@router.put("/jobs/{job_id}/srt", response_model=List[SrtSegment])
def update_job_srt(job_id: str, payload: SrtUpdatePayload, request: Request):
    job_mgr = request.app.state.job_mgr
    if job_mgr.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail="找不到指定训练任务")
    try:
        return job_mgr.update_srt_segments(job_id, payload.segments)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc))
    except ActiveJobConflictError as exc:
        raise HTTPException(409, detail=str(exc))


@router.post("/jobs/{job_id}/continue")
def continue_job(job_id: str, request: Request):
    job_mgr = request.app.state.job_mgr
    if job_mgr.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail="找不到指定训练任务")
    ok = job_mgr.continue_after_srt(job_id)
    return {"ok": ok}


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request):
    job_mgr = request.app.state.job_mgr
    if job_mgr.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail="找不到指定训练任务")
    ok = job_mgr.cancel_job(job_id)
    return {"ok": ok}


@router.get("/jobs/{job_id}/audio-clip")
def get_job_audio_clip(
    job_id: str,
    request: Request,
    start: float = 0.0,
    end: float = 5.0,
):
    settings = request.app.state.settings
    job_mgr = request.app.state.job_mgr
    if job_mgr.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail="找不到指定训练任务")

    if not all(math.isfinite(v) and 0 <= v < 3600000 for v in (start, end)) or end <= start:
        raise HTTPException(400, detail="试听时间范围无效")
    jdir = checked_folder(settings.jobs_dir, job_id)
    uvr_wav = checked_wav(jdir, "uvr5_vocal_32k.wav")
    src_wav = checked_wav(jdir, "source_32k.wav")
    wav_path = uvr_wav if uvr_wav.is_file() else src_wav
    if not wav_path.is_file():
        raise HTTPException(status_code=404, detail="原音频文件尚未生成或已被清理")

    try:
        with wave.open(str(wav_path), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()

            s_sec = max(0.0, float(start))
            e_sec = max(s_sec + 0.05, float(end))
            e_sec = min(e_sec, s_sec + 60.0)

            s_frame = min(nframes, max(0, int(round(s_sec * framerate))))
            e_frame = min(nframes, max(s_frame + int(round(0.05 * framerate)), int(round(e_sec * framerate))))
            if e_frame <= s_frame and nframes > 0:
                s_frame = max(0, nframes - max(1, int(round(0.5 * framerate))))
                e_frame = nframes

            wf.setpos(s_frame)
            pcm_bytes = wf.readframes(max(0, e_frame - s_frame))
    except (EOFError, ValueError, OSError, wave.Error):
        raise HTTPException(status_code=404, detail="原音频文件不可用或已被清理")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as out_wf:
        out_wf.setnchannels(nchannels)
        out_wf.setsampwidth(sampwidth)
        out_wf.setframerate(framerate)
        out_wf.writeframes(pcm_bytes)

    return Response(
        content=buf.getvalue(),
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@router.post("/jobs/{job_id}/srt/apply-hotwords")
def apply_job_srt_hotwords(job_id: str, payload: SrtApplyHotwordsPayload, request: Request):
    job_mgr = request.app.state.job_mgr
    if job_mgr.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail="找不到指定训练任务")

    source_segs = payload.segments if payload.segments is not None else job_mgr.get_srt_segments(job_id)
    updated: List[SrtSegment] = []
    total_hits = 0
    affected_rows = 0
    for idx, seg in enumerate(source_segs):
        new_text, hits = apply_hotwords_to_text(seg.text, payload.hotwords)
        if hits > 0:
            total_hits += hits
            affected_rows += 1
        updated.append(
            SrtSegment(
                index=idx + 1,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                text=new_text,
            )
        )
    return {
        "segments": [s.model_dump() for s in updated],
        "replaced_count": total_hits,
        "affected_rows": affected_rows,
    }


@router.get("/jobs/{job_id}/slices/{filename}")
def get_slice_audio(job_id: str, filename: str, request: Request):
    settings = request.app.state.settings
    if request.app.state.job_mgr.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail="找不到指定训练任务")
    safe_name = filename
    folder = checked_child(checked_folder(settings.jobs_dir, job_id), "slices")
    wav_path = checked_wav(folder, safe_name)
    if not wav_path.is_file():
        raise HTTPException(status_code=404, detail="音频切片不存在")
    return FileResponse(str(wav_path), media_type="audio/wav", filename=safe_name)


@router.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str, request: Request):
    job_mgr = request.app.state.job_mgr
    job = job_mgr.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="找不到指定训练任务")

    async def event_stream():
        q, job = job_mgr.subscribe_with_snapshot(job_id)
        try:
            init_payload = {
                "job_id": job.job_id,
                "status": job.status,
                "stage": job.stage,
                "progress": job.progress,
                "message": job.message,
                "error": job.error,
                "logs": job.logs[-80:],
                "srt_count": job.srt_count,
                "slice_count": job.slice_count,
                "voice_id": job.voice_id,
            }
            yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"
            if job.status in ("completed", "failed", "cancelled"):
                return
            last_keepalive = time.monotonic()
            while True:
                if await request.is_disconnected():
                    break
                drained = False
                done = False
                while True:
                    try:
                        ev = q.get_nowait()
                    except queue.Empty:
                        break
                    drained = True
                    yield f"data: {json.dumps(ev['data'], ensure_ascii=False)}\n\n"
                    st = ev["data"].get("status")
                    if st in ("completed", "failed", "cancelled"):
                        done = True
                        break
                if done:
                    break
                if not drained:
                    now = time.monotonic()
                    if now - last_keepalive >= 12.0:
                        last_keepalive = now
                        cur = job_mgr.get_job(job_id)
                        if cur and cur.status in ("completed", "failed", "cancelled"):
                            break
                        yield ": keepalive\n\n"
                    await asyncio.sleep(0.15)
        finally:
            job_mgr.unsubscribe(job_id, q)

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})
