# -*- coding: utf-8 -*-
"""SRT subtitle parsing, formatting, validation, and GPT-SoVITS .list export."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

_TS_RE = re.compile(r"(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})")

LANG_MAP = {
    "zh": "ZH",
    "zh-cn": "ZH",
    "cn": "ZH",
    "all_zh": "ZH",
    "ja": "JA",
    "jp": "JA",
    "all_ja": "JA",
    "en": "EN",
    "all_en": "EN",
    "ko": "KO",
    "kr": "KO",
    "all_ko": "KO",
    "yue": "YUE",
    "cantonese": "YUE",
    "all_yue": "YUE",
}


@dataclass
class SrtEntry:
    index: int
    start_sec: float
    end_sec: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


def parse_timestamp(ts: str) -> float:
    """Parse HH:MM:SS,mmm or HH:MM:SS.mmm into float seconds."""
    m = _TS_RE.fullmatch(ts.strip())
    if not m:
        raise ValueError(f"Invalid SRT timestamp: {ts!r}")
    hours, minutes, seconds, millis = m.groups()
    if int(minutes) >= 60 or int(seconds) >= 60:
        raise ValueError("无效的字幕时间")
    ms_val = int(millis.ljust(3, "0")[:3])
    return int(hours) * 3600.0 + int(minutes) * 60.0 + int(seconds) + ms_val / 1000.0


def format_timestamp(seconds: float) -> str:
    """Format seconds into canonical SRT timestamp HH:MM:SS,mmm."""
    clamped = max(0.0, float(seconds))
    total_ms = int(round(clamped * 1000.0))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minute = total_min % 60
    hour = total_min // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def read_srt(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("gb18030")


def parse_srt(content: str) -> List[SrtEntry]:
    """Parse SRT string content (UTF-8 / BOM / CRLF tolerant) into SrtEntry list."""
    cleaned = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    blocks = re.split(r"\n\s*\n", cleaned)
    entries: List[SrtEntry] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip() != ""]
        if len(lines) < 2:
            continue
        ts_idx = -1
        for i, ln in enumerate(lines[:3]):
            if "-->" in ln:
                ts_idx = i
                break
        if ts_idx < 0:
            continue
        ts_line = lines[ts_idx]
        parts = ts_line.split("-->")
        if len(parts) != 2 or not parts[1].strip():
            continue
        try:
            start_sec = parse_timestamp(parts[0])
            end_sec = parse_timestamp(parts[1].split()[0])
        except ValueError:
            continue
        if end_sec <= start_sec:
            continue
        text = " ".join(lines[ts_idx + 1 :]).strip()
        if not text:
            continue
        idx = len(entries) + 1
        entries.append(SrtEntry(index=idx, start_sec=round(start_sec, 3), end_sec=round(end_sec, 3), text=text))

    return reindex_entries(entries)


def reindex_entries(entries: Sequence[SrtEntry]) -> List[SrtEntry]:
    return [
        SrtEntry(
            index=i + 1,
            start_sec=round(max(0.0, e.start_sec), 3),
            end_sec=round(max(e.start_sec, e.end_sec), 3),
            text=e.text.strip(),
        )
        for i, e in enumerate(entries)
    ]


def format_srt(entries: Sequence[SrtEntry]) -> str:
    """Serialize SrtEntry sequence to standard SRT file text."""
    lines: List[str] = []
    for i, entry in enumerate(entries, start=1):
        lines.append(str(i))
        lines.append(f"{format_timestamp(entry.start_sec)} --> {format_timestamp(entry.end_sec)}")
        lines.append(entry.text.strip())
        lines.append("")
    return "\n".join(lines)


def sanitize_list_text(text: str) -> str:
    """Sanitize subtitle text for GPT-SoVITS `.list` lines (`path|speaker|LANG|text`)."""
    if not text:
        return ""
    cleaned = text.replace("|", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_lang_code(lang: Optional[str]) -> str:
    """Normalize language string into GPT-SoVITS training `.list` token (ZH/JA/EN/KO/YUE)."""
    if not lang:
        return "ZH"
    key = lang.strip().lower()
    if key in LANG_MAP:
        return LANG_MAP[key]
    if key == "auto":
        return "ZH"
    upper = lang.strip().upper()
    if upper in ("ZH", "JA", "EN", "KO", "YUE"):
        return upper
    return "ZH"


def to_infer_lang(lang: Optional[str]) -> str:
    """Convert short language code into api_v2.py / GAG language token."""
    if (lang or "").strip().lower() == "auto":
        return "auto"
    norm = normalize_lang_code(lang).lower()
    if norm in ("zh", "ja", "en", "ko", "yue"):
        return f"all_{norm}" if norm in ("zh", "ja", "ko", "yue") else "en"
    return "auto"


def write_gsv_list(records: Iterable[Tuple[str, str, str, str]], list_path: Path) -> Path:
    """Write `(wav_path, speaker_name, lang, text)` tuples into GPT-SoVITS `.list` file."""
    lines: List[str] = []
    for wav_path, speaker, lang, text in records:
        safe_spk = sanitize_list_text(speaker) or "speaker"
        safe_text = sanitize_list_text(text)
        if not safe_text:
            continue
        norm_lang = normalize_lang_code(lang)
        lines.append(f"{wav_path}|{safe_spk}|{norm_lang}|{safe_text}")
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return list_path
