# -*- coding: utf-8 -*-
"""Smart SRT optimizer: merge short segments, split overly long ones on RMS silence valleys, and clamp padding."""

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

from studio.core.srt_utils import SrtEntry, reindex_entries

_PUNCT_CHARS = set("。！？；，、,.!?;:")


@dataclass
class OptimizeConfig:
    min_sec: float = 1.8
    max_sec: float = 10.5
    max_merge_gap: float = 0.45
    pad_start_ms: int = 60
    pad_end_ms: int = 80
    drop_shorter_than: float = 0.9


def _compute_frame_rms(samples: Sequence[float], sr: int, start_sec: float, end_sec: float, win_ms: int = 30) -> List[float]:
    start_idx = max(0, int(start_sec * sr))
    end_idx = min(len(samples), int(end_sec * sr))
    step = max(1, int(sr * win_ms / 1000))
    if end_idx - start_idx <= step * 2:
        return []
    energies: List[float] = []
    for i in range(start_idx, end_idx - step + 1, step):
        frame = samples[i : i + step]
        # Works identically for python lists, memoryviews, and numpy arrays
        sq_sum = 0.0
        for v in frame:
            fv = float(v)
            sq_sum += fv * fv
        energies.append(math.sqrt(sq_sum / len(frame)))
    return energies


def find_rms_valley(
    samples: Optional[Sequence[float]],
    sr: Optional[int],
    start_sec: float,
    end_sec: float,
    min_frac: float = 0.30,
    max_frac: float = 0.72,
) -> float:
    """Locate the quietest frame between min_frac and max_frac of [start_sec, end_sec]."""
    dur = end_sec - start_sec
    if dur <= 0:
        return start_sec
    if samples is None or sr is None or sr <= 0 or len(samples) == 0:
        return round(start_sec + dur * 0.5, 3)

    # Fast vectorized path when numpy is available
    win_ms = 30
    energies = None
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(samples, dtype=np.float32)
        s_idx = max(0, int(start_sec * sr))
        e_idx = min(arr.shape[0], int(end_sec * sr))
        step = max(1, int(sr * win_ms / 1000))
        seg = arr[s_idx:e_idx]
        n_frames = seg.shape[0] // step
        if n_frames >= 4:
            frames = seg[: n_frames * step].reshape(n_frames, step)
            energies_arr = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
            lo = max(1, int(n_frames * min_frac))
            hi = min(n_frames - 1, int(n_frames * max_frac))
            if hi > lo:
                rel_min = int(np.argmin(energies_arr[lo:hi])) + lo
                split_sec = start_sec + (rel_min + 0.5) * (step / sr)
                return round(max(start_sec + 0.5, min(end_sec - 0.5, split_sec)), 3)
            return round(start_sec + dur * 0.5, 3)
    except ImportError:
        pass

    energies = _compute_frame_rms(samples, sr, start_sec, end_sec, win_ms=win_ms)
    if len(energies) < 4:
        return round(start_sec + dur * 0.5, 3)
    lo = max(1, int(len(energies) * min_frac))
    hi = min(len(energies) - 1, int(len(energies) * max_frac))
    if hi <= lo:
        return round(start_sec + dur * 0.5, 3)
    best_idx = min(range(lo, hi), key=lambda idx: energies[idx])
    step_sec = win_ms / 1000.0
    split_sec = start_sec + (best_idx + 0.5) * step_sec
    return round(max(start_sec + 0.5, min(end_sec - 0.5, split_sec)), 3)


def split_text_for_ratio(text: str, ratio: float) -> tuple:
    """Split text into two parts preferring punctuation near `ratio` (0..1)."""
    stripped = text.strip()
    if len(stripped) <= 2:
        return stripped, ""
    ratio = max(0.25, min(0.75, ratio))
    target = int(round(len(stripped) * ratio))

    best_idx = -1
    best_dist = len(stripped) + 1
    for i, ch in enumerate(stripped):
        if i < 2 or i >= len(stripped) - 2:
            continue
        if ch in _PUNCT_CHARS:
            dist = abs(i + 1 - target)
            if dist < best_dist:
                best_dist = dist
                best_idx = i + 1

    if best_idx != -1 and best_dist <= max(4, int(len(stripped) * 0.30)):
        left = stripped[:best_idx].strip()
        right = stripped[best_idx:].strip()
        if left and right:
            return left, right

    # Fallback: prefer space for English/space-delimited text
    if " " in stripped:
        space_positions = [m.start() for m in re.finditer(r"\s+", stripped) if 2 <= m.start() <= len(stripped) - 2]
        if space_positions:
            nearest = min(space_positions, key=lambda pos: abs(pos - target))
            left = stripped[:nearest].strip()
            right = stripped[nearest:].strip()
            if left and right:
                return left, right

    left = stripped[:target].strip()
    right = stripped[target:].strip()
    return left or stripped, right


def _merge_short_entries(entries: List[SrtEntry], cfg: OptimizeConfig) -> List[SrtEntry]:
    if not entries:
        return []
    merged: List[SrtEntry] = [entries[0]]
    for cur in entries[1:]:
        prev = merged[-1]
        gap = cur.start_sec - prev.end_sec
        combined_dur = cur.end_sec - prev.start_sec
        should_merge = (
            (prev.duration < cfg.min_sec or cur.duration < cfg.min_sec)
            and gap <= cfg.max_merge_gap
            and combined_dur <= cfg.max_sec
        )
        if should_merge:
            joiner = " " if (prev.text and prev.text[-1].isascii() and cur.text and cur.text[0].isascii()) else ""
            merged[-1] = SrtEntry(
                index=prev.index,
                start_sec=prev.start_sec,
                end_sec=max(prev.end_sec, cur.end_sec),
                text=(prev.text.strip() + joiner + cur.text.strip()).strip(),
            )
        else:
            merged.append(cur)
    return merged


def _split_long_entry(
    entry: SrtEntry,
    samples: Optional[Sequence[float]],
    sr: Optional[int],
    cfg: OptimizeConfig,
    depth: int = 0,
) -> List[SrtEntry]:
    if entry.duration <= cfg.max_sec or depth >= 4 or len(entry.text.strip()) < 4:
        return [entry]
    split_sec = find_rms_valley(samples, sr, entry.start_sec, entry.end_sec)
    ratio = (split_sec - entry.start_sec) / max(0.001, entry.duration)
    left_txt, right_txt = split_text_for_ratio(entry.text, ratio)
    if not right_txt:
        return [entry]
    left = SrtEntry(index=entry.index, start_sec=entry.start_sec, end_sec=split_sec, text=left_txt)
    right = SrtEntry(index=entry.index, start_sec=split_sec, end_sec=entry.end_sec, text=right_txt)
    return _split_long_entry(left, samples, sr, cfg, depth + 1) + _split_long_entry(right, samples, sr, cfg, depth + 1)


def optimize_srt_entries(
    entries: Sequence[SrtEntry],
    samples: Optional[Sequence[float]] = None,
    sr: Optional[int] = None,
    total_duration: Optional[float] = None,
    cfg: Optional[OptimizeConfig] = None,
) -> List[SrtEntry]:
    """Normalize, merge short neighbors, split >max_sec clips on quiet pauses, and apply non-overlapping padding."""
    if cfg is None:
        cfg = OptimizeConfig()
    valid = []
    for e in entries:
        if not math.isfinite(e.start_sec) or not math.isfinite(e.end_sec):
            continue
        start = max(0.0, e.start_sec)
        end = min(e.end_sec, total_duration) if total_duration is not None else e.end_sec
        if e.text.strip() and end > start:
            valid.append(SrtEntry(e.index, start, end, e.text))
    if not valid:
        return []

    valid.sort(key=lambda e: (e.start_sec, e.end_sec))
    merged = _merge_short_entries(valid, cfg)

    split_list: List[SrtEntry] = []
    for item in merged:
        split_list.extend(_split_long_entry(item, samples, sr, cfg))

    pad_s = cfg.pad_start_ms / 1000.0
    pad_e = cfg.pad_end_ms / 1000.0
    padded: List[SrtEntry] = []
    for i, item in enumerate(split_list):
        prev_end = padded[-1].end_sec if padded else 0.0
        next_start = split_list[i + 1].start_sec if i + 1 < len(split_list) else total_duration
        s = max(0.0, prev_end, item.start_sec - pad_s)
        e = item.end_sec + pad_e
        if next_start is not None:
            e = min(e, max(item.end_sec, next_start))
        if total_duration is not None:
            e = min(e, total_duration)
        if e - s >= cfg.drop_shorter_than:
            padded.append(SrtEntry(index=i + 1, start_sec=round(s, 3), end_sec=round(e, 3), text=item.text.strip()))

    return reindex_entries(padded)
