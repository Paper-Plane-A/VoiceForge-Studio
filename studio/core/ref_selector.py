# -*- coding: utf-8 -*-
"""Acoustic reference clip scorer to automatically select primary & auxiliary GPT-SoVITS reference WAVs."""

import re
from typing import List, Optional, Sequence, Tuple

from studio.core.audio_slicer import SliceRecord

_CLEAN_TEXT_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


def score_slice_as_reference(
    record: SliceRecord,
    ideal_min: float = 4.0,
    ideal_max: float = 8.5,
) -> float:
    """Compute a 0..100 acoustic + textual suitability score for a GPT-SoVITS reference clip."""
    dur = record.duration
    if dur < 1.2 or dur > 12.0:
        return 0.0

    # 1. Duration score (max 40 pts; sweet spot 5.0 - 7.8s)
    if ideal_min <= dur <= ideal_max:
        center = 6.2
        dist = abs(dur - center) / 2.5
        dur_score = max(30.0, 40.0 - dist * 8.0)
    elif dur < ideal_min:
        dur_score = max(5.0, 30.0 * (dur / ideal_min))
    else:
        dur_score = max(5.0, 30.0 * max(0.0, 1.0 - (dur - ideal_max) / 4.0))

    # 2. Loudness / dynamic energy (max 25 pts; healthy RMS ~0.08 - 0.25 after normalization)
    if record.rms < 0.02:
        rms_score = 2.0
    elif record.rms <= 0.30:
        rms_score = 10.0 + min(15.0, (record.rms / 0.16) * 15.0)
    else:
        rms_score = 18.0

    # 3. Silence ratio penalty (max 20 pts; avoid long dead air inside reference clip)
    if record.silence_ratio <= 0.35:
        sil_score = 20.0
    elif record.silence_ratio <= 0.65:
        sil_score = max(4.0, 20.0 * (1.0 - (record.silence_ratio - 0.35) / 0.35))
    else:
        sil_score = -20.0

    # 4. Clipping check (heavy penalty if peak >= 0.995)
    clip_penalty = 40.0 if record.peak >= 0.995 else 0.0

    # 5. Text clarity (max 15 pts; natural sentence length & non-symbol characters)
    txt = record.text.strip()
    valid_chars = len(_CLEAN_TEXT_RE.findall(txt))
    txt_ratio = valid_chars / max(1, len(txt))
    if 6 <= len(txt) <= 42 and txt_ratio >= 0.65:
        txt_score = 15.0
    elif valid_chars >= 3:
        txt_score = 8.0 * txt_ratio
    else:
        txt_score = 0.0

    total = dur_score + rms_score + sil_score + txt_score - clip_penalty
    return round(max(0.0, min(100.0, total)), 2)


def select_best_references(
    records: Sequence[SliceRecord],
    max_aux: int = 2,
) -> Tuple[Optional[SliceRecord], List[SliceRecord], List[Tuple[SliceRecord, float]]]:
    """Rank all slices and return `(primary_ref, aux_refs, scored_all)`."""
    if not records:
        return None, [], []

    scored: List[Tuple[SliceRecord, float]] = [
        (rec, score_slice_as_reference(rec)) for rec in records
    ]
    # GPT-SoVITS rejects primary references outside 3-10 seconds.
    scored.sort(key=lambda pair: (3.0 <= pair[0].duration <= 10.0, pair[1]), reverse=True)

    primary = scored[0][0]
    aux = [rec for rec, sc in scored[1 : 1 + max_aux] if sc >= 60.0 and rec.peak < 0.995]
    return primary, aux, scored
