"""Bound inference work per request and validate the actual PCM before export."""

import io
import re
import struct
import wave
from typing import Callable, List, Tuple


# Prefer complete sentences. Budget more characters for Latin text than CJK.
_ATOM = re.compile(r"<\|SPECIAL_TOKEN_\d+\|>.*?<\|SPECIAL_TOKEN_\d+\|>|[A-Za-z]+(?:['-][A-Za-z]+)*|.", re.S)
_BUDGET = 144


def split_for_inference(text: str) -> List[str]:
    """Partition in source order without dropping/repeating punctuation or words."""
    if not any(c.isalnum() for c in text):
        raise ValueError("台词中没有可朗读的文字或数字")
    atoms = []
    for match in _ATOM.finditer(text):
        token = match.group()
        if len(token) > _BUDGET:
            if token.startswith("<|"):
                raise ValueError("单个特殊标记过长，无法安全切分")
            atoms.extend(token)
        else:
            atoms.append(token)
    parts = []
    start = 0
    prefix = ""
    while start < len(atoms):
        used = 0
        strong = weak = space = None
        end = start
        while end < len(atoms):
            word = atoms[end]
            cost = len(word) if word.isascii() and not word.isdigit() else 3 * len(word)
            if end > start and used + cost > _BUDGET:
                break
            used += cost
            end += 1
            if used < _BUDGET // 3:
                continue
            if word in "。！？!?\n" or (word == "." and (end == len(atoms) or atoms[end].isspace())):
                strong = end
            elif word in "，、；：,;:":
                weak = end
            elif word.isspace():
                space = end
        if end < len(atoms):
            end = strong or weak or space or end
            # Avoid a very short final fragment after a hard cut.
            if not (strong or weak or space) and len(atoms) - end < 6 and end - start >= 12:
                end -= 6
            while end < len(atoms) and atoms[end] in "。！？，、：；.,!?:;”’」』）】 \r\n\t":
                end += 1
        chunk = prefix + "".join(atoms[start:end])
        if any(c.isalnum() for c in chunk):
            parts.append(chunk)
            prefix = ""
        elif parts:
            parts[-1] += chunk
        else:
            prefix = chunk
        start = end
    return parts


def pcm_data(data: bytes) -> Tuple[int, int, bytes]:
    """Read a complete PCM16 WAV, including an optional LIST chunk (IndexTTS)."""
    if (len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE"
            or int.from_bytes(data[4:8], "little") + 8 != len(data)):
        raise ValueError("WAV 头无效或文件被截断")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            rate, channels = wav.getframerate(), wav.getnchannels()
            if wav.getsampwidth() != 2 or rate <= 0 or channels not in (1, 2):
                raise ValueError("需要有效的单声道或双声道 PCM16 WAV")
            frames = wav.getnframes()
            raw = wav.readframes(frames + 1)
    except (wave.Error, EOFError, struct.error) as exc:
        raise ValueError("无法解析 WAV 音频") from exc
    if len(raw) != frames * channels * 2:
        raise ValueError("WAV 音频数据被截断")
    if not raw or raw.count(0) == len(raw):
        raise ValueError("推理返回空音频或全静音 WAV")
    return rate, channels, raw


def synthesize_parts(text: str, render: Callable[[str], bytes]) -> bytes:
    """Hold only one worker response plus the accumulated WAV. Fail atomically."""
    parts = split_for_inference(text)

    def checked(number: int, part: str):
        try:
            data = render(part)
            return data, pcm_data(data)
        except TimeoutError as exc:
            raise TimeoutError(f"第 {number}/{len(parts)} 段推理超时，请缩短文本或检查显卡状态") from exc
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"第 {number}/{len(parts)} 段合成失败，{exc}") from exc

    data, (rate, channels, raw) = checked(1, parts[0])
    if len(parts) == 1:
        return data
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframesraw(raw)
        for number, part in enumerate(parts[1:], 2):
            _, (next_rate, next_channels, raw) = checked(number, part)
            if (rate, channels) != (next_rate, next_channels):
                raise RuntimeError(f"第 {number} 段音频的采样率或声道数不一致")
            writer.writeframesraw(raw)
    return out.getvalue()
