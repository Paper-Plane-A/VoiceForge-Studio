# -*- coding: utf-8 -*-
"""Emotion analysis orchestration, long-audio energy slicing, ranking, and ZIP packaging."""

import io
import json
import math
import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from studio.core.audio_merger import db_to_linear
from studio.core.audio_slicer import SliceRecord, load_wav_mono, save_wav_pcm16
from studio.core.process_io import stream_process
from studio.core.ref_selector import score_slice_as_reference

CANONICAL_EMOTIONS: Dict[str, str] = {
    "neutral": "中立",
    "happy": "开心",
    "sad": "悲伤",
    "angry": "愤怒",
    "surprised": "惊讶",
    "fearful": "恐惧",
    "disgusted": "厌恶",
    "other": "其他",
}


@dataclass
class EmotionCandidate:
    item_id: str
    filename: str
    wav_path: Path
    emotion_key: str
    emotion_zh: str
    confidence: float
    duration: float
    quality_score: float
    text: str = ""
    is_top_pick: bool = False
    all_scores: Optional[Dict[str, float]] = None


def normalize_emotion_label(raw_label: str) -> Tuple[str, str]:
    """Normalize bilingual FunASR emotion2vec+ labels into `(emotion_key, emotion_zh)`."""
    low = (raw_label or "").strip().lower()
    if "happy" in low or "开心" in low or "高兴" in low or "喜" in low:
        key = "happy"
    elif "angry" in low or "生气" in low or "愤怒" in low or "怒" in low:
        key = "angry"
    elif "sad" in low or "难过" in low or "悲伤" in low or "哀" in low:
        key = "sad"
    elif "surprised" in low or "吃惊" in low or "惊讶" in low:
        key = "surprised"
    elif "fearful" in low or "fear" in low or "恐惧" in low or "害怕" in low:
        key = "fearful"
    elif "disgusted" in low or "disgust" in low or "厌恶" in low:
        key = "disgusted"
    elif "neutral" in low or "中立" in low or "平静" in low:
        key = "neutral"
    else:
        key = "other"
    return key, CANONICAL_EMOTIONS[key]


def slice_long_audio_by_energy(
    wav_path: Path,
    out_dir: Path,
    prefix: str = "seg",
    min_sec: float = 2.5,
    max_sec: float = 9.0,
    silence_thresh_db: float = -38.0,
    min_silence_sec: float = 0.32,
) -> List[Tuple[Path, float]]:
    """Split a long mono WAV along quiet silence gaps into candidate 2.5~9s clips."""
    out_dir.mkdir(parents=True, exist_ok=True)
    samples, sr = load_wav_mono(wav_path)
    total_samples = len(samples)
    if sr <= 0 or total_samples == 0:
        return []

    win_sec = 0.02
    win_len = max(1, int(sr * win_sec))
    n_frames = total_samples // win_len
    if n_frames == 0:
        return []

    thresh = db_to_linear(silence_thresh_db)
    frame_active: List[bool] = []
    for f in range(n_frames):
        s = f * win_len
        e = s + win_len
        sq = 0.0
        for v in samples[s:e]:
            fv = float(v)
            sq += fv * fv
        rms = math.sqrt(sq / win_len)
        frame_active.append(rms >= thresh)

    # Smooth short pauses shorter than min_silence_sec
    gap_frames_tol = max(1, int(round(min_silence_sec / win_sec)))
    smoothed = list(frame_active)
    i = 0
    while i < n_frames:
        if not smoothed[i]:
            j = i
            while j < n_frames and not smoothed[j]:
                j += 1
            if i > 0 and j < n_frames and (j - i) < gap_frames_tol:
                for k in range(i, j):
                    smoothed[k] = True
            i = j
        else:
            i += 1

    # Extract active intervals
    intervals: List[Tuple[int, int]] = []
    in_seg = False
    seg_s = 0
    for f, act in enumerate(smoothed):
        if act and not in_seg:
            in_seg = True
            seg_s = f
        elif not act and in_seg:
            in_seg = False
            intervals.append((seg_s * win_len, f * win_len))
    if in_seg:
        intervals.append((seg_s * win_len, total_samples))

    # Split intervals > max_sec and drop < min_sec
    pad_samples = int(0.08 * sr)
    if not any(frame_active):
        return []
    max_samples = int(max_sec * sr)
    if max_samples < 1 or not 0 < min_sec <= max_sec:
        raise ValueError("无效的切片时长范围")
    min_samples = int(min_sec * sr)
    final_spans: List[Tuple[int, int]] = []
    for s_idx, e_idx in intervals:
        s = max(0, s_idx - pad_samples)
        e = min(total_samples, e_idx + pad_samples)
        cur = s
        while cur < e:
            nxt = min(e, cur + max_samples)
            if (e - nxt) < min_samples and nxt < e:
                nxt = max(cur + min_samples, e - min_samples)
            if (nxt - cur) >= min_samples:
                final_spans.append((cur, nxt))
            cur = nxt

    if not final_spans and (total_samples / float(sr)) >= min_sec:
        # Whole clip fallback sliced cleanly at max_sec
        cur = 0
        while cur < total_samples:
            nxt = min(total_samples, cur + max_samples)
            if (nxt - cur) >= min_samples:
                final_spans.append((cur, nxt))
            cur = nxt

    safe_prefix = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "_", prefix).strip("_") or "seg"
    written: List[Tuple[Path, float]] = []
    for idx, (s, e) in enumerate(final_spans, start=1):
        seg_samples = samples[s:e]
        dur = round((e - s) / float(sr), 3)
        clip_path = out_dir / f"{safe_prefix}_{idx:04d}.wav"
        save_wav_pcm16(clip_path, seg_samples, sr)
        written.append((clip_path, dur))
    return written


def measure_clip_quality(wav_path: Path, text: str = "", duration_hint: float = 0.0) -> Tuple[float, float]:
    """Return `(duration_sec, acoustic_quality_score)` for ranking emotion references."""
    try:
        samples, sr = load_wav_mono(wav_path)
        n = len(samples)
        dur = n / float(sr) if sr > 0 else duration_hint
        if n == 0:
            return 0.0, 0.0
        sq = 0.0
        peak = 0.0
        sil = 0
        for v in samples:
            fv = float(v)
            sq += fv * fv
            av = abs(fv)
            if av > peak:
                peak = av
            if av < 0.015:
                sil += 1
        rms = math.sqrt(sq / n)
        if rms < 0.001:
            return 0.0, 0.0
        rec = SliceRecord(
            filename=wav_path.name,
            wav_path=wav_path,
            start_sec=0.0,
            end_sec=dur,
            duration=dur,
            text=text or "默认清晰人声文本占位",
            lang="ZH",
            rms=rms,
            peak=peak,
            silence_ratio=sil / float(n),
        )
        return round(dur, 3), score_slice_as_reference(rec)
    except Exception:
        return 0.0, 0.0


def rank_and_select_emotion_refs(
    candidates: Sequence[EmotionCandidate],
    top_k_per_emotion: int = 3,
) -> List[EmotionCandidate]:
    """Group clips by emotion, score `(0.55*confidence*100 + 0.45*quality)`, and mark Top-K picks."""
    grouped: Dict[str, List[EmotionCandidate]] = {}
    for cand in candidates:
        cand.is_top_pick = False
        grouped.setdefault(cand.emotion_key, []).append(cand)

    def _combined_score(c: EmotionCandidate) -> float:
        return (c.confidence * 100.0) * 0.55 + c.quality_score * 0.45

    top_picks: List[EmotionCandidate] = []
    for _, group in grouped.items():
        group.sort(key=_combined_score, reverse=True)
        for idx, item in enumerate(group):
            if idx < max(1, int(top_k_per_emotion)):
                item.is_top_pick = True
                top_picks.append(item)

    top_picks.sort(key=lambda c: (c.emotion_key, -_combined_score(c)))
    return top_picks


def build_emotion_zip_bytes(items: Sequence[EmotionCandidate], output=None) -> bytes:
    """Package analyzed clips into Chinese emotion subfolders (`开心/`, `中立/`, ...) + report JSON."""
    buf = output if output is not None else io.BytesIO()
    report_rows: List[Dict[str, Any]] = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, it in enumerate(items, start=1):
            if not it.wav_path.is_file():
                continue
            folder = CANONICAL_EMOTIONS.get(it.emotion_key, "其他")
            arc_name = f"{folder}/{idx:03d}_{it.wav_path.name}"
            zf.write(str(it.wav_path), arcname=arc_name)
            report_rows.append(
                {
                    "index": idx,
                    "archive_path": arc_name,
                    "emotion_key": it.emotion_key,
                    "emotion_zh": it.emotion_zh,
                    "confidence": it.confidence,
                    "duration": it.duration,
                    "quality_score": it.quality_score,
                    "text": it.text,
                    "is_top_pick": it.is_top_pick,
                }
            )
        zf.writestr("emotion_report.json", json.dumps(report_rows, ensure_ascii=False, indent=2))
    return buf.getvalue() if output is None else b""


def run_emotion_worker(
    gsv_root: Path,
    studio_root: Path,
    clip_items: Sequence[Tuple[str, Path]],
    model_size: str = "large",
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Invoke `studio/workers/emotion_worker.py` in bundled Python runtime and return `{id: score_info}`."""
    if not clip_items:
        return {}
    from studio.core.env_bootstrap import build_gsv_subprocess_env, find_runtime_python, sync_users_pth

    py_exec = find_runtime_python(gsv_root)
    if not py_exec:
        raise RuntimeError("未找到 GPT-SoVITS runtime/python.exe，无法运行情绪识别。")
    if gsv_root == studio_root:
        sync_users_pth(gsv_root)

    worker = studio_root / "studio" / "workers" / "emotion_worker.py"
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        manifest_file = td_path / "manifest.json"
        out_json = td_path / "emotions_out.json"
        payload = [{"id": cid, "path": str(cpath.resolve())} for cid, cpath in clip_items]
        manifest_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [
            py_exec,
            "-s",
            str(worker),
            "--gsv-root",
            str(gsv_root),
            "--manifest-in",
            str(manifest_file),
            "--output-json",
            str(out_json),
            "--model-size",
            "base" if model_size == "base" else "large",
        ]
        env = build_gsv_subprocess_env(gsv_root)
        env["TMP"] = env["TEMP"] = env["TMPDIR"] = str(td_path)
        proc = subprocess.Popen(
            cmd,
            cwd=str(gsv_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        tail: List[str] = []

        def collect(raw: bytes, cr: bool) -> None:
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                tail.append(line)
                del tail[:-40]
                if log_cb is not None:
                    log_cb(line)

        code = stream_process(proc, collect, timeout=max(900, 30 * len(clip_items)), idle_timeout=600)
        if code != 0 or not out_json.is_file():
            raise RuntimeError(f"情绪识别进程退出码 {code}:\n" + "\n".join(tail[-12:]))

        raw_map: Dict[str, Dict[str, Any]] = json.loads(out_json.read_text(encoding="utf-8"))
        out: Dict[str, Dict[str, Any]] = {}
        for cid, info in raw_map.items():
            key, zh = normalize_emotion_label(str(info.get("emotion_key", "other")))
            out[cid] = {
                "emotion_key": key,
                "emotion_zh": zh,
                "confidence": float(info.get("confidence", 0.0)),
                "all_scores": info.get("all_scores", {}),
            }
        return out
