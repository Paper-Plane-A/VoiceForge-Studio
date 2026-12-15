# -*- coding: utf-8 -*-
"""Streaming multi-clip audio consolidator: silence trim, loudness balance, fade, gap merge, and SRT export."""

import array
import math
import os
import re
import tempfile
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from studio.core.audio_slicer import extract_audio_to_wav, load_wav_mono
from studio.core.srt_utils import SrtEntry, format_srt, sanitize_list_text


@dataclass
class MergeConfig:
    target_sr: int = 32000
    gap_sec: float = 0.50
    trim_silence: bool = True
    silence_thresh_db: float = -40.0
    keep_edge_ms: int = 60
    normalize_loudness: bool = True
    target_rms_db: float = -18.0
    max_peak: float = 0.92
    fade_ms: int = 15
    min_clip_sec: float = 0.35
    sort_mode: str = "natural"  # natural | keep
    use_filename_as_srt: bool = False


@dataclass
class MergedClipSegment:
    index: int
    source_name: str
    start_sec: float
    end_sec: float
    duration: float
    orig_duration: float
    rms: float
    status: str  # included | skipped_silent | skipped_short | error
    reason: str = ""
    srt_text: str = ""


@dataclass
class MergeResult:
    merge_id: str
    output_name: str
    output_wav: Path
    output_srt: Optional[Path]
    total_duration: float
    included_count: int
    skipped_count: int
    use_filename_as_srt: bool
    segments: List[MergedClipSegment] = field(default_factory=list)


def natural_sort_key(name: str) -> List[object]:
    """Natural alphanumeric sort key so `vo_2.wav` precedes `vo_10.wav`."""
    parts = re.split(r"(\d+)", name.lower())
    out: List[object] = []
    for p in parts:
        if p.isdecimal() and len(p) < 256:
            out.append((0, int(p)))
        else:
            out.append((1, p))
    return out


def db_to_linear(db: float) -> float:
    return math.pow(10.0, float(db) / 20.0)


def clean_filename_to_text(filename: str) -> str:
    """Extract clean dialogue text from filename (stripping extension and optional numeric index prefix)."""
    stem = Path(filename).stem.strip()
    # Strip optional leading index like "001_" or "12-" only when followed by non-empty text
    stripped = re.sub(r"^\d{1,5}[_\-\.\s]+(?=\S)", "", stem).strip()
    return sanitize_list_text(stripped or stem)


def trim_leading_trailing_silence(
    samples: Sequence[float],
    sr: int,
    thresh_amp: float,
    keep_edge_ms: int = 60,
) -> Sequence[float]:
    """Trim leading and trailing silence frames below `thresh_amp` while leaving `keep_edge_ms` margin."""
    n = len(samples)
    if n == 0 or sr <= 0:
        return samples

    frame_len = max(1, int(sr * 0.02))  # 20ms frame
    margin = max(0, int(sr * (keep_edge_ms / 1000.0)))

    try:
        import numpy as np  # type: ignore

        arr = np.asarray(samples, dtype=np.float32)
        n_frames = arr.shape[0] // frame_len
        if n_frames == 0:
            return arr if float(np.max(np.abs(arr))) >= thresh_amp else arr[:0]
        frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_peak = np.max(np.abs(frames), axis=1)
        active = np.where(frame_peak >= thresh_amp)[0]
        if active.size == 0:
            if float(np.max(np.abs(arr))) >= thresh_amp:
                return arr
            return arr[:0]
        s_idx = max(0, int(active[0]) * frame_len - margin)
        e_idx = min(arr.shape[0], (int(active[-1]) + 1) * frame_len + margin)
        return arr[s_idx:e_idx]
    except ImportError:
        pass

    active_indices: List[int] = []
    n_frames = n // frame_len
    if n_frames == 0:
        peak = max(abs(float(x)) for x in samples)
        return list(samples) if peak >= thresh_amp else []
    for f_idx in range(n_frames):
        s = f_idx * frame_len
        e = s + frame_len
        peak = max(abs(float(x)) for x in samples[s:e])
        if peak >= thresh_amp:
            active_indices.append(f_idx)
    if not active_indices:
        return []
    s_idx = max(0, active_indices[0] * frame_len - margin)
    e_idx = min(n, (active_indices[-1] + 1) * frame_len + margin)
    return list(samples[s_idx:e_idx])


def normalize_clip_loudness(
    samples: Sequence[float],
    target_rms: float,
    max_peak: float = 0.92,
) -> Tuple[Sequence[float], float]:
    """Scale clip RMS toward `target_rms` while strictly clamping peak <= `max_peak`."""
    n = len(samples)
    if n == 0:
        return samples, 0.0

    try:
        import numpy as np  # type: ignore

        arr = np.asarray(samples, dtype=np.float32)
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        peak = float(np.max(np.abs(arr)))
        if peak <= 1e-6 or rms <= 1e-6:
            return arr, rms
        gain = target_rms / rms
        if peak * gain > max_peak:
            gain = max_peak / peak
        out = arr * gain
        out_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
        return out, out_rms
    except ImportError:
        pass

    sq = 0.0
    peak = 0.0
    vals = [float(x) for x in samples]
    for v in vals:
        sq += v * v
        av = abs(v)
        if av > peak:
            peak = av
    rms = math.sqrt(sq / n)
    if peak <= 1e-6 or rms <= 1e-6:
        return vals, rms
    gain = target_rms / rms
    if peak * gain > max_peak:
        gain = max_peak / peak
    out = [v * gain for v in vals]
    out_rms = math.sqrt(sum(x * x for x in out) / n)
    return out, out_rms


def apply_edge_fade(samples: Sequence[float], sr: int, fade_ms: int = 15) -> Sequence[float]:
    """Apply linear fade-in and fade-out to prevent boundary clicks."""
    n = len(samples)
    if n == 0 or fade_ms <= 0 or sr <= 0:
        return samples
    fade_samples = min(n // 2, int(sr * (fade_ms / 1000.0)))
    if fade_samples <= 1:
        return samples

    try:
        import numpy as np  # type: ignore

        arr = np.asarray(samples, dtype=np.float32).copy()
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        arr[:fade_samples] *= ramp
        arr[-fade_samples:] *= ramp[::-1]
        return arr
    except ImportError:
        pass

    out = [float(x) for x in samples]
    for i in range(fade_samples):
        g = i / float(fade_samples)
        out[i] *= g
        out[n - 1 - i] *= g
    return out


def _compute_rms(samples: Sequence[float]) -> float:
    n = len(samples)
    if n == 0:
        return 0.0
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(samples, dtype=np.float32)
        return float(np.sqrt(np.mean(arr * arr) + 1e-12))
    except ImportError:
        return math.sqrt(sum(float(x) * float(x) for x in samples) / n)


def _samples_to_pcm16_bytes(samples: Sequence[float]) -> bytes:
    try:
        import numpy as np  # type: ignore

        arr = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
        pcm = np.rint(arr * 32767.0).astype("<i2")
        return pcm.tobytes()
    except ImportError:
        pass

    pcm_arr = array.array("h")
    for v in samples:
        clamped = max(-1.0, min(1.0, float(v)))
        pcm_arr.append(int(round(clamped * 32767.0)))
    return pcm_arr.tobytes()


def _load_clip_at_target_sr(src_path: Path, target_sr: int, ffmpeg_bin: Optional[str], work_dir: Path, idx: int) -> Tuple[Sequence[float], int]:
    """Load audio as mono float at `target_sr`, converting via ffmpeg only when needed."""
    if src_path.suffix.lower() == ".wav":
        try:
            samples, sr = load_wav_mono(src_path)
            if sr == target_sr:
                return samples, sr
        except Exception:
            pass
    if not ffmpeg_bin:
        # Pure-python linear resample fallback if wav sample rate differs and ffmpeg is absent
        if src_path.suffix.lower() == ".wav":
            samples, sr = load_wav_mono(src_path)
            if not len(samples):
                return [], target_sr
            if sr == target_sr or sr <= 0:
                return samples, sr
            ratio = target_sr / float(sr)
            out_len = max(1, int(round(len(samples) * ratio)))
            resampled: List[float] = []
            for i in range(out_len):
                pos = i / ratio
                lo = int(pos)
                hi = min(len(samples) - 1, lo + 1)
                frac = pos - lo
                resampled.append(float(samples[lo]) * (1.0 - frac) + float(samples[hi]) * frac)
            return resampled, target_sr
        raise RuntimeError(f"需要 FFmpeg 来解码格式: {src_path.name}")

    conv_wav = work_dir / f"conv_{idx:05d}.wav"
    extract_audio_to_wav(src_path, conv_wav, ffmpeg_bin=ffmpeg_bin, sr=target_sr, channels=1)
    return load_wav_mono(conv_wav)


def merge_audio_files(
    input_items: Sequence[Tuple[Path, str]],
    out_wav: Path,
    out_srt: Optional[Path] = None,
    ffmpeg_bin: Optional[str] = None,
    cfg: Optional[MergeConfig] = None,
    merge_id: str = "",
    output_name: str = "merged",
) -> MergeResult:
    """Consolidate multiple voice clips into one clean 32kHz mono PCM16 WAV + aligned SRT timeline."""
    if cfg is None:
        cfg = MergeConfig()
    if not input_items:
        raise ValueError("请至少提供一条音频文件进行整理合并。")

    ordered = list(input_items)
    if cfg.sort_mode == "natural":
        ordered.sort(key=lambda pair: natural_sort_key(pair[1]))

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_srt is not None:
        out_srt.parent.mkdir(parents=True, exist_ok=True)

    thresh_amp = db_to_linear(cfg.silence_thresh_db)
    target_rms = db_to_linear(cfg.target_rms_db)
    gap_frames = max(0, int(round(max(0.0, cfg.gap_sec) * cfg.target_sr)))
    gap_bytes = b"\x00\x00" * gap_frames

    segments: List[MergedClipSegment] = []
    srt_entries: List[SrtEntry] = []
    included_idx = 0
    skipped_count = 0
    cursor_samples = 0

    tmp_wav = out_wav.with_suffix(".wav.tmp")
    try:
        with tempfile.TemporaryDirectory() as tmp_conv_dir:
            work_dir = Path(tmp_conv_dir)
            with wave.open(str(tmp_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(cfg.target_sr)

                for raw_idx, (src_path, display_name) in enumerate(ordered):
                    try:
                        samples, sr = _load_clip_at_target_sr(
                            src_path=src_path,
                            target_sr=cfg.target_sr,
                            ffmpeg_bin=ffmpeg_bin,
                            work_dir=work_dir,
                            idx=raw_idx,
                        )
                    except Exception as exc:
                        skipped_count += 1
                        segments.append(
                            MergedClipSegment(
                                index=len(segments) + 1,
                                source_name=display_name,
                                start_sec=0.0,
                                end_sec=0.0,
                                duration=0.0,
                                orig_duration=0.0,
                                rms=0.0,
                                status="error",
                                reason=f"解码失败: {exc}",
                            )
                        )
                        continue

                    orig_dur = len(samples) / float(cfg.target_sr)
                    cur_samples = samples
                    if cfg.trim_silence:
                        cur_samples = trim_leading_trailing_silence(
                            cur_samples,
                            sr=cfg.target_sr,
                            thresh_amp=thresh_amp,
                            keep_edge_ms=cfg.keep_edge_ms,
                        )

                    cur_dur = len(cur_samples) / float(cfg.target_sr)
                    raw_rms = _compute_rms(cur_samples)

                    if len(cur_samples) == 0 or raw_rms < 0.004:
                        skipped_count += 1
                        segments.append(
                            MergedClipSegment(
                                index=len(segments) + 1,
                                source_name=display_name,
                                start_sec=0.0,
                                end_sec=0.0,
                                duration=0.0,
                                orig_duration=round(orig_dur, 3),
                                rms=round(raw_rms, 4),
                                status="skipped_silent",
                                reason="纯静音或音量过低",
                            )
                        )
                        continue

                    if cur_dur < cfg.min_clip_sec:
                        skipped_count += 1
                        segments.append(
                            MergedClipSegment(
                                index=len(segments) + 1,
                                source_name=display_name,
                                start_sec=0.0,
                                end_sec=0.0,
                                duration=round(cur_dur, 3),
                                orig_duration=round(orig_dur, 3),
                                rms=round(raw_rms, 4),
                                status="skipped_short",
                                reason=f"有效人声过短 (<{cfg.min_clip_sec:.2f}s)",
                            )
                        )
                        continue

                    if cfg.normalize_loudness:
                        cur_samples, final_rms = normalize_clip_loudness(
                            cur_samples, target_rms=target_rms, max_peak=cfg.max_peak
                        )
                    else:
                        final_rms = raw_rms

                    cur_samples = apply_edge_fade(cur_samples, sr=cfg.target_sr, fade_ms=cfg.fade_ms)

                    if included_idx > 0 and gap_frames > 0:
                        wf.writeframes(gap_bytes)
                        cursor_samples += gap_frames

                    start_sec = cursor_samples / float(cfg.target_sr)
                    wf.writeframes(_samples_to_pcm16_bytes(cur_samples))
                    cursor_samples += len(cur_samples)
                    end_sec = cursor_samples / float(cfg.target_sr)
                    included_idx += 1

                    srt_text = (
                        clean_filename_to_text(display_name)
                        if cfg.use_filename_as_srt
                        else f"[{included_idx:03d}] {Path(display_name).stem}"
                    )
                    srt_entries.append(
                        SrtEntry(
                            index=included_idx,
                            start_sec=round(start_sec, 3),
                            end_sec=round(end_sec, 3),
                            text=srt_text,
                        )
                    )
                    segments.append(
                        MergedClipSegment(
                            index=len(segments) + 1,
                            source_name=display_name,
                            start_sec=round(start_sec, 3),
                            end_sec=round(end_sec, 3),
                            duration=round(end_sec - start_sec, 3),
                            orig_duration=round(orig_dur, 3),
                            rms=round(final_rms, 4),
                            status="included",
                            reason="",
                            srt_text=srt_text,
                        )
                    )

        if included_idx == 0:
            tmp_wav.unlink(missing_ok=True)
            raise ValueError("所有上传片段均为空白或过短无效音频，未能合并成有效语音。")

        os.replace(str(tmp_wav), str(out_wav))
        if out_srt is not None:
            out_srt.write_text(format_srt(srt_entries), encoding="utf-8")

        return MergeResult(
            merge_id=merge_id or uuid.uuid4().hex[:10],
            output_name=output_name,
            output_wav=out_wav,
            output_srt=out_srt,
            total_duration=round(cursor_samples / float(cfg.target_sr), 3),
            included_count=included_idx,
            skipped_count=skipped_count,
            use_filename_as_srt=cfg.use_filename_as_srt,
            segments=segments,
        )
    except Exception:
        tmp_wav.unlink(missing_ok=True)
        raise
