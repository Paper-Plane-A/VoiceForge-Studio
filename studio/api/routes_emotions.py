# -*- coding: utf-8 -*-
"""Emotion2Vec+ batch analysis, long-audio slicing, voice-gallery binding, and ZIP export routes."""

import json
import os
import re
import shutil
import tempfile
import urllib.parse
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from studio.api.upload_utils import ZipResponse, checked_child, checked_folder, checked_wav, safe_suffix, save_upload_to_path
from studio.core.audio_merger import clean_filename_to_text
from studio.core.audio_slicer import extract_audio_to_wav, load_wav_mono, save_wav_pcm16
from studio.core.emotion_analyzer import (
    EmotionCandidate,
    build_emotion_zip_bytes,
    measure_clip_quality,
    rank_and_select_emotion_refs,
    run_emotion_worker,
    slice_long_audio_by_energy,
)
from studio.core.engine_manager import EngineBusyError
from studio.core.env_bootstrap import find_ffmpeg
from studio.models import EmotionAnalyzeOptions, EmotionBatchItemModel, EmotionBatchResponse, VoiceProfile

router = APIRouter(prefix="/api/emotions", tags=["emotions"])


def _batches_root(request: Request) -> Path:
    settings = request.app.state.settings
    base = (settings.outputs_dir or (settings.studio_root / "studio_data" / "outputs"))
    base = checked_child(base, "emotions")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _load_job_list_texts(list_path: Path) -> Dict[str, str]:
    text_map: Dict[str, str] = {}
    if not list_path.is_file():
        return text_map
    for line in list_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split("|")
        if len(parts) >= 4:
            wav_name = Path(parts[0]).name
            text_map[wav_name] = parts[3].strip()
    return text_map


def _to_candidate_from_dict(batch_dir: Path, d: Dict[str, Any]) -> EmotionCandidate:
    return EmotionCandidate(
        item_id=str(d["item_id"]),
        filename=str(d["filename"]),
        wav_path=checked_wav(checked_child(batch_dir, "clips"), str(d["filename"])),
        emotion_key=str(d["emotion_key"]),
        emotion_zh=str(d["emotion_zh"]),
        confidence=float(d["confidence"]),
        duration=float(d["duration"]),
        quality_score=float(d["quality_score"]),
        text=str(d.get("text", "")),
        is_top_pick=bool(d.get("is_top_pick", False)),
        all_scores=dict(d.get("all_scores", {})),
    )


def _run_emotion_analyze_sync(
    settings: Any,
    voice_lib: Any,
    engine_mgr: Any,
    batch_id: str,
    batch_dir: Path,
    clips_dir: Path,
    ffmpeg_bin: Optional[str],
    source_job_id: Optional[str],
    voice_id: Optional[str],
    opts: EmotionAnalyzeOptions,
    uploaded_items: List[Tuple[int, Path, str]],
    tmp_dir: Optional[Path],
) -> EmotionBatchResponse:
    prepared: List[Dict[str, Any]] = []
    if source_job_id and source_job_id.strip():
        jdir = checked_folder(settings.jobs_dir, source_job_id)
        slices_dir = checked_child(jdir, "slices")
        if not slices_dir.is_dir():
            raise HTTPException(status_code=404, detail="指定训练任务的切片目录不存在")
        list_texts = _load_job_list_texts(jdir / "dataset.list")
        for idx, wav_src in enumerate(sorted(slices_dir.glob("*.wav")), start=1):
            wav_src = checked_wav(slices_dir, wav_src.name)
            dest = clips_dir / wav_src.name
            shutil.copy2(str(wav_src), str(dest))
            dur, q_score = measure_clip_quality(dest, text=list_texts.get(wav_src.name, ""))
            if dur < 0.8:
                dest.unlink(missing_ok=True)
                continue
            prepared.append(
                {
                    "item_id": f"c{idx:04d}",
                    "filename": dest.name,
                    "wav_path": dest,
                    "duration": dur,
                    "quality_score": q_score,
                    "text": list_texts.get(wav_src.name, ""),
                }
            )
    else:
        assert tmp_dir is not None
        for idx, raw_tmp, orig_name in uploaded_items:
            suffix = Path(orig_name).suffix.lower() or ".wav"
            wav_32k = tmp_dir / f"mono_{idx:04d}.wav"
            if suffix == ".wav":
                try:
                    samples, sr = load_wav_mono(raw_tmp)
                    if sr == 32000:
                        save_wav_pcm16(wav_32k, samples, sr)
                    elif ffmpeg_bin:
                        extract_audio_to_wav(raw_tmp, wav_32k, ffmpeg_bin=ffmpeg_bin, sr=32000, channels=1)
                    else:
                        save_wav_pcm16(wav_32k, samples, sr)
                except Exception:
                    if ffmpeg_bin:
                        extract_audio_to_wav(raw_tmp, wav_32k, ffmpeg_bin=ffmpeg_bin, sr=32000, channels=1)
                    else:
                        raise
            else:
                if not ffmpeg_bin:
                    raise HTTPException(status_code=400, detail=f"需要 FFmpeg 解码格式: {orig_name}")
                extract_audio_to_wav(raw_tmp, wav_32k, ffmpeg_bin=ffmpeg_bin, sr=32000, channels=1)

            samples, sr = load_wav_mono(wav_32k)
            dur = len(samples) / float(sr) if sr > 0 else 0.0

            del samples
            if opts.auto_slice_long and dur > 12.0:
                sliced = slice_long_audio_by_energy(
                    wav_path=wav_32k,
                    out_dir=clips_dir,
                    prefix=f"long_{idx:04d}_{Path(orig_name).stem[:24]}",
                    min_sec=2.5,
                    max_sec=9.0,
                )
                for s_path, s_dur in sliced:
                    d_sec, q_score = measure_clip_quality(s_path, duration_hint=s_dur)
                    if d_sec < 0.8:
                        continue
                    prepared.append(
                        {
                            "item_id": f"c{len(prepared)+1:04d}",
                            "filename": s_path.name,
                            "wav_path": s_path,
                            "duration": d_sec,
                            "quality_score": q_score,
                            "text": "",
                        }
                    )
            else:
                if dur < 0.8:
                    continue
                safe_stem = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "_", Path(orig_name).stem).strip("_") or f"clip_{idx}"
                dest = clips_dir / f"{idx:03d}_{safe_stem[:48]}.wav"
                shutil.copy2(str(wav_32k), str(dest))
                guess_txt = clean_filename_to_text(orig_name) if opts.use_filename_as_text else ""
                d_sec, q_score = measure_clip_quality(dest, text=guess_txt, duration_hint=dur)
                if d_sec < 0.8:
                    dest.unlink(missing_ok=True)
                    continue
                prepared.append(
                    {
                        "item_id": f"c{len(prepared)+1:04d}",
                        "filename": dest.name,
                        "wav_path": dest,
                        "duration": d_sec,
                        "quality_score": q_score,
                        "text": guess_txt,
                    }
                )

    if not prepared:
        raise HTTPException(status_code=400, detail="没有检测到可分析的有效语音片段（需至少 0.8 秒）")

    with engine_mgr.exclusive():
        engine_mgr.unload_all()
        emo_map = run_emotion_worker(
            gsv_root=settings.gsv_root,
            studio_root=settings.studio_root,
            clip_items=[(p["item_id"], p["wav_path"]) for p in prepared],
            model_size=opts.model_size,
        )

    candidates: List[EmotionCandidate] = []
    for p in prepared:
        info = emo_map.get(p["item_id"], {"emotion_key": "other", "emotion_zh": "其他", "confidence": 0.0, "all_scores": {}})
        candidates.append(
            EmotionCandidate(
                item_id=p["item_id"],
                filename=p["filename"],
                wav_path=p["wav_path"],
                emotion_key=info["emotion_key"],
                emotion_zh=info["emotion_zh"],
                confidence=info["confidence"],
                duration=p["duration"],
                quality_score=p["quality_score"],
                text=p["text"],
                all_scores=info.get("all_scores", {}),
            )
        )

    top_picks = rank_and_select_emotion_refs(candidates, top_k_per_emotion=opts.top_k_per_emotion)

    if opts.auto_asr_missing_text:
        for c in top_picks:
            if not c.text.strip():
                try:
                    asr_res = engine_mgr.auto_transcribe_clip(c.wav_path, lang="auto")
                    c.text = asr_res.get("text", "").strip()
                except Exception:
                    pass

    bound_vid: Optional[str] = None
    if voice_id and voice_id.strip() and opts.save_to_voice and top_picks:
        prof = voice_lib.attach_emotion_refs(
            voice_id=voice_id.strip(),
            candidates=[
                {
                    "wav_path": str(c.wav_path),
                    "emotion_key": c.emotion_key,
                    "emotion_zh": c.emotion_zh,
                    "confidence": c.confidence,
                    "text": c.text,
                    "duration": c.duration,
                    "quality_score": c.quality_score,
                    "all_scores": c.all_scores or {},
                }
                for c in top_picks
            ],
        )
        if prof is not None:
            bound_vid = prof.voice_id

    counts: Dict[str, int] = {}
    for c in candidates:
        counts[c.emotion_zh] = counts.get(c.emotion_zh, 0) + 1

    resp = EmotionBatchResponse(
        batch_id=batch_id,
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        model_size=opts.model_size,
        total_analyzed=len(candidates),
        counts_by_emotion=counts,
        items=[
            EmotionBatchItemModel(
                item_id=c.item_id,
                filename=c.filename,
                clip_url=f"/api/emotions/batches/{batch_id}/clips/{urllib.parse.quote(c.filename)}",
                emotion_key=c.emotion_key,
                emotion_zh=c.emotion_zh,
                confidence=c.confidence,
                duration=c.duration,
                quality_score=c.quality_score,
                text=c.text,
                is_top_pick=c.is_top_pick,
                all_scores=c.all_scores or {},
            )
            for c in candidates
        ],
        zip_url=f"/api/emotions/batches/{batch_id}/export-zip",
        bound_voice_id=bound_vid,
    )
    mf = checked_child(batch_dir, "manifest.json")
    tmp_mf = batch_dir / "manifest.json.tmp"
    tmp_mf.write_text(json.dumps(resp.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp_mf), str(mf))
    return resp


@router.post("/analyze", response_model=EmotionBatchResponse)
async def analyze_emotions(
    request: Request,
    files: List[UploadFile] = File(default=[]),
    source_job_id: Optional[str] = Form(None),
    voice_id: Optional[str] = Form(None),
    options_json: str = Form("{}"),
):
    settings = request.app.state.settings
    voice_lib = request.app.state.voice_lib
    engine_mgr = request.app.state.engine_mgr

    if settings.gsv_root is None or not settings.gsv_root.is_dir():
        raise HTTPException(status_code=400, detail="未检测到 GPT-SoVITS 整合包目录")

    try:
        opts_dict = json.loads(options_json) if options_json else {}
        opts = EmotionAnalyzeOptions(**opts_dict)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"情绪识别参数错误: {exc}")

    valid_files = [f for f in files if f is not None and (f.filename or "").strip()]
    if not valid_files and not (source_job_id or "").strip():
        raise HTTPException(status_code=400, detail="请上传音频文件，或选择一个已训练任务的处理后素材")

    batch_id = uuid.uuid4().hex[:10]
    batch_dir = _batches_root(request) / batch_id
    clips_dir = batch_dir / "clips"
    batch_dir.mkdir(parents=True, exist_ok=False)
    clips_dir.mkdir()
    ffmpeg_bin = find_ffmpeg(settings.gsv_root)

    try:
        if source_job_id and source_job_id.strip():
            checked_folder(settings.jobs_dir, source_job_id)
            if request.app.state.job_mgr.get_job(source_job_id) is None:
                raise HTTPException(404, detail="指定训练任务不存在")
            return await run_in_threadpool(
                _run_emotion_analyze_sync,
                settings,
                voice_lib,
                engine_mgr,
                batch_id,
                batch_dir,
                clips_dir,
                ffmpeg_bin,
                source_job_id,
                voice_id,
                opts,
                [],
                None,
            )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            uploaded_items: List[Tuple[int, Path, str]] = []
            for idx, up in enumerate(valid_files, start=1):
                orig_name = Path(up.filename or f"clip_{idx}.wav").name
                suffix = safe_suffix(Path(orig_name).suffix or ".wav")
                raw_tmp = td_path / f"raw_{idx:04d}{suffix}"
                await save_upload_to_path(up, raw_tmp)
                uploaded_items.append((idx, raw_tmp, orig_name))

            return await run_in_threadpool(
                _run_emotion_analyze_sync,
                settings,
                voice_lib,
                engine_mgr,
                batch_id,
                batch_dir,
                clips_dir,
                ffmpeg_bin,
                None,
                voice_id,
                opts,
                uploaded_items,
                td_path,
            )
    except (HTTPException, EngineBusyError):
        shutil.rmtree(str(batch_dir), ignore_errors=True)
        raise
    except BaseException as exc:
        shutil.rmtree(str(batch_dir), ignore_errors=True)
        if not isinstance(exc, Exception):
            raise
        raise HTTPException(status_code=400 if isinstance(exc, ValueError) else 500, detail=f"情绪识别分析失败: {exc}")


@router.get("/batches", response_model=List[EmotionBatchResponse])
def list_emotion_batches(request: Request):
    root = _batches_root(request)
    batches: List[EmotionBatchResponse] = []
    for folder in root.iterdir():
        mf = folder / "manifest.json"
        if folder.is_dir() and mf.is_file():
            try:
                batches.append(EmotionBatchResponse(**json.loads(mf.read_text(encoding="utf-8"))))
            except Exception:
                continue
    batches.sort(key=lambda b: b.created_at, reverse=True)
    return batches


@router.get("/batches/{batch_id}/clips/{filename}")
def stream_batch_clip(batch_id: str, filename: str, request: Request):
    safe_id = batch_id
    safe_name = filename
    clips_dir = checked_child(checked_folder(_batches_root(request), safe_id), "clips")
    clip_path = checked_wav(clips_dir, safe_name)
    if not clip_path.is_file():
        raise HTTPException(status_code=404, detail="找不到对应切片音频")
    encoded = urllib.parse.quote(safe_name)
    headers = {"Content-Disposition": f'inline; filename="clip.wav"; filename*=UTF-8\'\'{encoded}'}
    return FileResponse(str(clip_path), media_type="audio/wav", headers=headers)


@router.get("/batches/{batch_id}/export-zip")
def export_emotion_zip(batch_id: str, request: Request):
    safe_id = batch_id
    batch_dir = checked_folder(_batches_root(request), safe_id)
    mf = checked_child(batch_dir, "manifest.json")
    if not mf.is_file():
        raise HTTPException(status_code=404, detail="找不到该情绪分析批次")
    data = json.loads(mf.read_text(encoding="utf-8"))
    cands = [_to_candidate_from_dict(batch_dir, row) for row in data.get("items", [])]
    encoded = urllib.parse.quote(f"情绪分类参考音频_{safe_id}.zip")
    headers = {"Content-Disposition": f'attachment; filename="emotion_refs_{safe_id}.zip"; filename*=UTF-8\'\'{encoded}'}
    return ZipResponse(lambda out: build_emotion_zip_bytes(cands, output=out), headers)


@router.post("/batches/{batch_id}/bind-to-voice", response_model=VoiceProfile)
def bind_batch_to_voice(
    batch_id: str,
    request: Request,
    voice_id: str = Form(...),
    only_top_picks: bool = Form(True),
):
    safe_id = batch_id
    batch_dir = checked_folder(_batches_root(request), safe_id)
    mf = checked_child(batch_dir, "manifest.json")
    if not mf.is_file():
        raise HTTPException(status_code=404, detail="找不到该情绪分析批次")
    voice_lib = request.app.state.voice_lib
    if voice_lib.get_voice(voice_id) is None:
        raise HTTPException(status_code=404, detail="找不到指定角色音色")

    data = json.loads(mf.read_text(encoding="utf-8"))
    rows = data.get("items", [])
    selected = [r for r in rows if (not only_top_picks or r.get("is_top_pick"))]
    if not selected:
        selected = rows[:12]

    prof = voice_lib.attach_emotion_refs(
        voice_id=voice_id,
        candidates=[
            {
                "wav_path": str(checked_wav(checked_child(batch_dir, "clips"), r["filename"])),
                "emotion_key": r["emotion_key"],
                "emotion_zh": r["emotion_zh"],
                "confidence": r["confidence"],
                "text": r.get("text", ""),
                "duration": r.get("duration", 0.0),
                "quality_score": r.get("quality_score", 0.0),
                "all_scores": r.get("all_scores", {}),
            }
            for r in selected
        ],
    )
    if prof is None:
        raise HTTPException(404, detail="该角色已被删除")
    return prof
