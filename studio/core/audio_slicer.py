# -*- coding: utf-8 -*-
"""Audio extraction, mono PCM16 WAV I/O (with pure-stdlib fallback), and SRT-guided audio slicing."""

import array
import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from studio.core.process_io import stream_process
from studio.core.srt_utils import SrtEntry, normalize_lang_code, sanitize_list_text


@dataclass
class SliceRecord:
    filename: str
    wav_path: Path
    start_sec: float
    end_sec: float
    duration: float
    text: str
    lang: str
    rms: float
    peak: float
    silence_ratio: float


def extract_audio_to_wav(
    input_path: Path,
    output_wav: Path,
    ffmpeg_bin: str = "ffmpeg",
    sr: int = 32000,
    channels: int = 1,
    check: Optional[Callable[[], None]] = None,
) -> Path:
    """Convert any audio or video file into mono/stereo PCM16 WAV using ffmpeg."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ac",
        str(channels),
        "-ar",
        str(sr),
        str(output_wav),
    ]
    errors = []

    def collect(raw: bytes, cr: bool) -> None:
        errors.append(raw.decode("utf-8", "replace"))
        del errors[:-5]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    code = stream_process(proc, collect, check=check, timeout=600)
    if code or not output_wav.is_file() or output_wav.stat().st_size <= 44:
        raise ValueError(f"FFmpeg 音频提取失败 ({code}): " + "\n".join(errors)[-400:])
    return output_wav


def load_wav_mono(wav_path: Path) -> Tuple[List[float], int]:
    """Load WAV file into normalized float list [-1.0, 1.0] and sample rate."""
    try:
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if sr <= 0 or not np.isfinite(data).all():
            raise ValueError("音频采样率无效或包含非有限数值")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        return data, int(sr)
    except ImportError:
        pass

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width without soundfile: {sampwidth} bytes")

    pcm = array.array("h")
    pcm.frombytes(raw)
    if n_channels == 1:
        return [v / 32768.0 for v in pcm], sr
    mono: List[float] = []
    for i in range(0, len(pcm), n_channels):
        mono.append(sum(pcm[i : i + n_channels]) / (n_channels * 32768.0))
    return mono, sr


def save_wav_pcm16(wav_path: Path, samples: Sequence[float], sr: int) -> Path:
    """Write mono float samples [-1.0, 1.0] into PCM16 WAV."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore

        arr = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
        sf.write(str(wav_path), arr, sr, subtype="PCM_16")
        return wav_path
    except ImportError:
        pass

    pcm = array.array("h")
    for v in samples:
        clamped = max(-1.0, min(1.0, float(v)))
        pcm.append(int(round(clamped * 32767.0)))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return wav_path


def _normalize_segment(seg: Sequence[float], peak_norm: float) -> Tuple[Sequence[float], float, float, float]:
    """Return (normalized_samples, rms, peak, silence_ratio)."""
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(seg, dtype=np.float32)
        if arr.size == 0:
            return arr, 0.0, 0.0, 1.0
        peak = float(np.max(np.abs(arr)))
        if peak < 0.001:
            return arr, 0.0, peak, 1.0
        if peak_norm > 0:
            arr = arr * (peak_norm / peak)
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        post_peak = float(np.max(np.abs(arr)))
        silence_ratio = float(np.mean(np.abs(arr) < 0.015))
        return arr, rms, post_peak, silence_ratio
    except ImportError:
        pass

    if not seg:
        return [], 0.0, 0.0, 1.0
    peak = max(abs(float(x)) for x in seg)
    if peak < 0.001:
        return seg, 0.0, peak, 1.0
    scale = (peak_norm / peak) if peak_norm > 0 else 1.0
    out = [float(x) * scale for x in seg]
    sq_sum = 0.0
    silent = 0
    post_peak = 0.0
    for v in out:
        av = abs(v)
        sq_sum += v * v
        if av > post_peak:
            post_peak = av
        if av < 0.015:
            silent += 1
    rms = math.sqrt(sq_sum / len(out))
    return out, rms, post_peak, silent / len(out)


def slice_audio_by_srt(
    wav_path: Path,
    entries: Sequence[SrtEntry],
    out_dir: Path,
    speaker_name: str,
    lang: str = "ZH",
    peak_norm: float = 0.90,
    min_duration: float = 0.8,
) -> List[SliceRecord]:
    """Slice WAV strictly according to SRT timestamps and export 32kHz-ready PCM16 clips."""
    out_dir.mkdir(parents=True, exist_ok=True)
    samples, sr = load_wav_mono(wav_path)
    total_samples = len(samples)
    norm_lang = normalize_lang_code(lang)
    safe_prefix = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in speaker_name[:40]).strip("_") or "spk"

    records: List[SliceRecord] = []
    for idx, entry in enumerate(entries, start=1):
        clean_txt = sanitize_list_text(entry.text)
        if not clean_txt or not math.isfinite(entry.start_sec) or not math.isfinite(entry.end_sec):
            continue
        s_idx = max(0, min(total_samples, int(round(min(entry.start_sec, total_samples / sr) * sr))))
        e_idx = max(0, min(total_samples, int(round(min(entry.end_sec, total_samples / sr) * sr))))
        if e_idx <= s_idx:
            continue
        dur = (e_idx - s_idx) / float(sr)
        if dur < min_duration:
            continue

        seg = samples[s_idx:e_idx]
        norm_seg, rms, peak, sil_ratio = _normalize_segment(seg, peak_norm)
        # Skip pure silence slices
        if rms < 0.005:
            continue

        filename = f"{safe_prefix}_{idx:04d}.wav"
        clip_path = out_dir / filename
        save_wav_pcm16(clip_path, norm_seg, sr)
        records.append(
            SliceRecord(
                filename=filename,
                wav_path=clip_path.resolve(),
                start_sec=round(s_idx / sr, 3),
                end_sec=round(e_idx / sr, 3),
                duration=round(dur, 3),
                text=clean_txt,
                lang=norm_lang,
                rms=round(rms, 4),
                peak=round(peak, 4),
                silence_ratio=round(sil_ratio, 4),
            )
        )
    return records
