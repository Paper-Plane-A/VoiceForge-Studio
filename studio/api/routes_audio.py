# -*- coding: utf-8 -*-
"""Multi-clip audio consolidation REST routes (/api/audio/*)."""

import json
import os
import shutil
import tempfile
import urllib.parse
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from studio.api.upload_utils import checked_child, checked_folder, checked_wav, safe_suffix, save_upload_to_path
from studio.core.audio_merger import MergeConfig, merge_audio_files
from studio.core.env_bootstrap import find_ffmpeg
from studio.models import AudioMergeOptions, AudioMergeResponse, MergedClipSegmentModel

router = APIRouter(prefix="/api/audio", tags=["audio"])


def _merges_root(request: Request) -> Path:
    settings = request.app.state.settings
    base = (settings.outputs_dir or (settings.studio_root / "studio_data" / "outputs"))
    base = checked_child(base, "merges")
    base.mkdir(parents=True, exist_ok=True)
    return base


@router.post("/merge", response_model=AudioMergeResponse)
async def merge_uploaded_clips(
    request: Request,
    files: List[UploadFile] = File(...),
    options_json: str = Form("{}"),
):
    valid_files = [f for f in files if f is not None and (f.filename or "").strip()]
    if not valid_files:
        raise HTTPException(status_code=400, detail="请至少上传一条音频或视频文件")

    try:
        opts_dict = json.loads(options_json) if options_json else {}
        opts = AudioMergeOptions(**opts_dict)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"合并参数格式错误: {exc}")

    settings = request.app.state.settings
    ffmpeg_bin = find_ffmpeg(settings.gsv_root)
    merge_id = uuid.uuid4().hex[:10]
    out_dir = _merges_root(request) / merge_id
    out_dir.mkdir(parents=True, exist_ok=False)

    try:
        out_wav = out_dir / "merged.wav"
        out_srt = out_dir / "timeline.srt"

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            input_items: List[Tuple[Path, str]] = []
            for idx, up in enumerate(valid_files):
                orig_name = Path(up.filename or f"clip_{idx}.wav").name
                suffix = safe_suffix(Path(orig_name).suffix or ".wav")
                tmp_file = td_path / f"{idx:05d}{suffix}"
                await save_upload_to_path(up, tmp_file)
                input_items.append((tmp_file, orig_name))

            cfg = MergeConfig(
                target_sr=32000,
                gap_sec=max(0.0, min(5.0, float(opts.gap_sec))),
                trim_silence=bool(opts.trim_silence),
                silence_thresh_db=float(opts.silence_thresh_db),
                normalize_loudness=bool(opts.normalize_loudness),
                target_rms_db=float(opts.target_rms_db),
                min_clip_sec=max(0.05, float(opts.min_clip_sec)),
                sort_mode=opts.sort_mode if opts.sort_mode in ("natural", "keep") else "natural",
                use_filename_as_srt=bool(opts.use_filename_as_srt),
            )
            try:
                result = await run_in_threadpool(
                    merge_audio_files,
                    input_items=input_items,
                    out_wav=out_wav,
                    out_srt=out_srt,
                    ffmpeg_bin=ffmpeg_bin,
                    cfg=cfg,
                    merge_id=merge_id,
                    output_name=opts.output_name.strip() or "merged_voice",
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"音频整理合并失败: {exc}")

        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        resp = AudioMergeResponse(
            merge_id=merge_id,
            output_name=result.output_name,
            created_at=created_at,
            total_duration=result.total_duration,
            included_count=result.included_count,
            skipped_count=result.skipped_count,
            use_filename_as_srt=result.use_filename_as_srt,
            wav_url=f"/api/audio/merges/{merge_id}/wav",
            srt_url=f"/api/audio/merges/{merge_id}/srt",
            segments=[
                MergedClipSegmentModel(
                    index=s.index,
                    source_name=s.source_name,
                    start_sec=s.start_sec,
                    end_sec=s.end_sec,
                    duration=s.duration,
                    orig_duration=s.orig_duration,
                    rms=s.rms,
                    status=s.status,
                    reason=s.reason,
                    srt_text=s.srt_text,
                )
                for s in result.segments
            ],
        )
        manifest = out_dir / "manifest.json"
        tmp_mf = out_dir / "manifest.json.tmp"
        tmp_mf.write_text(json.dumps(resp.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp_mf), str(manifest))
        return resp
    except BaseException:
        shutil.rmtree(str(out_dir), ignore_errors=True)
        raise


@router.get("/merges", response_model=List[AudioMergeResponse])
def list_merges(request: Request):
    root = _merges_root(request)
    items: List[AudioMergeResponse] = []
    for folder in root.iterdir():
        mf = folder / "manifest.json"
        if folder.is_dir() and mf.is_file():
            try:
                items.append(AudioMergeResponse(**json.loads(mf.read_text(encoding="utf-8"))))
            except Exception:
                continue
    items.sort(key=lambda x: x.created_at, reverse=True)
    return items


@router.get("/merges/{merge_id}/wav")
def download_merged_wav(merge_id: str, request: Request):
    safe_id = merge_id
    folder = checked_folder(_merges_root(request), safe_id)
    wav_path = checked_wav(folder, "merged.wav")
    if not wav_path.is_file():
        raise HTTPException(status_code=404, detail="找不到合并后的音频文件")

    dl_name = f"merged_{safe_id}.wav"
    mf = folder / "manifest.json"
    if mf.is_file():
        try:
            out_name = json.loads(mf.read_text(encoding="utf-8")).get("output_name", "")
            if out_name:
                dl_name = f"{out_name}.wav"
        except Exception:
            pass
    encoded = urllib.parse.quote(dl_name)
    headers = {"Content-Disposition": f'inline; filename="merged_audio.wav"; filename*=UTF-8\'\'{encoded}'}
    return FileResponse(str(wav_path), media_type="audio/wav", headers=headers)


@router.get("/merges/{merge_id}/srt")
def download_merged_srt(merge_id: str, request: Request):
    safe_id = merge_id
    folder = checked_folder(_merges_root(request), safe_id)
    srt_path = checked_child(folder, "timeline.srt")
    if not srt_path.is_file():
        raise HTTPException(status_code=404, detail="找不到对应时间轴 SRT 文件")

    dl_name = f"merged_{safe_id}.srt"
    mf = folder / "manifest.json"
    if mf.is_file():
        try:
            out_name = json.loads(mf.read_text(encoding="utf-8")).get("output_name", "")
            if out_name:
                dl_name = f"{out_name}.srt"
        except Exception:
            pass
    encoded = urllib.parse.quote(dl_name)
    headers = {"Content-Disposition": f'attachment; filename="timeline.srt"; filename*=UTF-8\'\'{encoded}'}
    return FileResponse(str(srt_path), media_type="text/plain; charset=utf-8", headers=headers)


@router.delete("/merges/{merge_id}")
def delete_merge(merge_id: str, request: Request):
    safe_id = merge_id
    folder = checked_folder(_merges_root(request), safe_id)
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="找不到该合并记录")
    try:
        shutil.rmtree(str(folder))
    except OSError as exc:
        raise HTTPException(409, detail=f"文件仍被占用，未能删除合并记录：{exc}")
    return {"ok": True}
