# -*- coding: utf-8 -*-
"""Offline-first ASR worker that produces SRT subtitles or single-clip text JSON."""

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
import tempfile
from pathlib import Path
from typing import List, Tuple

import soundfile as sf
import torch

_STUDIO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(_STUDIO_ROOT))

from studio.core.asr_hotwords import (  # noqa: E402
    apply_hotwords_to_entries,
    apply_hotwords_to_text,
    format_whisper_hotword_args,
    parse_hotwords,
)


def _format_ts(seconds: float) -> str:
    clamped = max(0.0, float(seconds))
    total_ms = int(round(clamped * 1000.0))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minute = total_min % 60
    hour = total_min // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def _write_srt(entries: List[Tuple[float, float, str]], out_path: Path) -> None:
    lines: List[str] = []
    idx = 1
    for s, e, txt in entries:
        clean = txt.strip()
        if not clean or e <= s:
            continue
        lines.append(str(idx))
        lines.append(f"{_format_ts(s)} --> {_format_ts(e)}")
        lines.append(clean)
        lines.append("")
        idx += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _convert_16k_mono(input_path: Path, out_wav: Path) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(out_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    if proc.returncode != 0 or not out_wav.is_file():
        raise RuntimeError(f"FFmpeg 16kHz conversion failed: {proc.stderr[-300:]}")
    return out_wav


def _has_model_files(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    return any(p.is_file() and p.stat().st_size > 0 for ext in ("*.pt", "*.pb", "*.bin") for p in folder.glob(ext))


def _has_local_funasr_zh(gsv_root: Path) -> bool:
    models_root = gsv_root / "tools" / "asr" / "models"
    vad_dir = models_root / "speech_fsmn_vad_zh-cn-16k-common-pytorch"
    punc_dir = models_root / "punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
    asr_dir = models_root / "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
    return _has_model_files(vad_dir) and _has_model_files(punc_dir) and _has_model_files(asr_dir)


def _has_local_funasr_yue(gsv_root: Path) -> bool:
    asr_dir = (
        gsv_root
        / "tools"
        / "asr"
        / "models"
        / "speech_UniASR_asr_2pass-cantonese-CHS-16k-common-vocab1468-tensorflow1-online"
    )
    return _has_model_files(asr_dir)


def _is_complete_whisper_dir(cand: Path) -> bool:
    model_bin = cand / "model.bin"
    return (
        cand.is_dir()
        and model_bin.is_file()
        and model_bin.stat().st_size > 0
        and (cand / "config.json").is_file()
        and (cand / "tokenizer.json").is_file()
        and (cand / "tokenizer.json").stat().st_size > 0
    )


def _find_local_whisper_model(gsv_root: Path, model_size: str) -> str:
    studio_models = _STUDIO_ROOT / "models"
    gsv_models = gsv_root / "tools" / "asr" / "models"
    candidates = [
        studio_models / f"faster-whisper-{model_size}",
        studio_models / f"faster-distil-whisper-{model_size}",
        gsv_models / f"faster-whisper-{model_size}",
        gsv_models / f"faster-distil-whisper-{model_size}",
        studio_models / "faster-whisper-large-v3-turbo",
        gsv_models / "faster-whisper-large-v3-turbo",
    ]
    for base in (studio_models, gsv_models):
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir() and "whisper" in child.name.lower():
                    candidates.append(child)

    for cand in candidates:
        if _is_complete_whisper_dir(cand):
            return str(cand)
    return ""


def _pick_whisper_compute_type(device: str) -> str:
    if device != "cuda":
        return "int8"
    try:
        import ctranslate2  # type: ignore

        supported = set(ctranslate2.get_supported_compute_types("cuda"))
        for ct in ("float16", "bfloat16", "int8_float32", "float32"):
            if ct in supported:
                return ct
    except Exception:
        pass
    # A failed capability query does not imply native FP16 support.
    return "float32"


def resolve_auto_engine(gsv_root: Path, lang: str, model_size: str = "large-v3-turbo") -> str:
    """Choose ASR engine offline-first based on requested language and locally cached weights."""
    low = (lang or "auto").lower()
    if low == "zh":
        return "funasr"
    if low == "yue":
        if _has_local_funasr_yue(gsv_root):
            return "funasr"
        if _find_local_whisper_model(gsv_root, model_size):
            return "faster_whisper"
        return "funasr"
    if low == "auto":
        if _find_local_whisper_model(gsv_root, model_size):
            return "faster_whisper"
        if _has_local_funasr_zh(gsv_root):
            return "funasr"
        return "faster_whisper"
    return "faster_whisper"


def _resolve_funasr_paths(gsv_root: Path, lang: str) -> Tuple[str, str, str]:
    models_root = gsv_root / "tools" / "asr" / "models"
    if lang == "yue":
        asr_dir = models_root / "speech_UniASR_asr_2pass-cantonese-CHS-16k-common-vocab1468-tensorflow1-online"
        if not _has_model_files(asr_dir):
            raise FileNotFoundError(f"缺少离线粤语识别模型：{asr_dir}")
        return str(asr_dir), "", ""

    vad_dir = models_root / "speech_fsmn_vad_zh-cn-16k-common-pytorch"
    punc_dir = models_root / "punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
    asr_dir = models_root / "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"

    for folder in (asr_dir, vad_dir, punc_dir):
        if not _has_model_files(folder):
            raise FileNotFoundError(f"缺少离线中文识别模型：{folder}")
    return str(asr_dir), str(vad_dir), str(punc_dir)


def _split_long_vad_window(start_ms: int, end_ms: int, max_ms: int = 10500) -> List[Tuple[int, int]]:
    if max_ms <= 0:
        raise ValueError("VAD 时间窗必须大于零")
    if end_ms <= start_ms:
        return []
    if end_ms - start_ms <= max_ms:
        return [(start_ms, end_ms)]
    out: List[Tuple[int, int]] = []
    cur = start_ms
    while cur < end_ms:
        nxt = min(end_ms, cur + max_ms)
        if end_ms - nxt < 1800 and nxt < end_ms:
            nxt = end_ms
        out.append((cur, nxt))
        cur = nxt
    return out


def _clean_funasr_text(raw: str) -> str:
    # Remove spaces between CJK characters inserted by Paraformer while preserving English spaces
    txt = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", raw or "")
    return txt.strip()


def run_funasr(
    gsv_root: Path,
    wav_16k: Path,
    lang: str,
    single_mode: bool,
    hotwords_text: str = "",
) -> Tuple[List[Tuple[float, float, str]], str]:
    asr_dir, vad_dir, punc_dir = _resolve_funasr_paths(gsv_root, lang)
    from funasr import AutoModel  # type: ignore
    keywords, _ = parse_hotwords(hotwords_text)
    hotword_str = " ".join(keywords[:60]) if keywords else ""

    if single_mode:
        kwargs = {"model": asr_dir, "disable_update": True}
        if vad_dir:
            kwargs["vad_model"] = vad_dir
        if punc_dir:
            kwargs["punc_model"] = punc_dir
        model = AutoModel(**kwargs)
        gen_kwargs = {"input": str(wav_16k)}
        if hotword_str:
            gen_kwargs["hotword"] = hotword_str
        try:
            res = model.generate(**gen_kwargs)
        except TypeError:
            gen_kwargs.pop("hotword", None)
            res = model.generate(**gen_kwargs)
        txt = _clean_funasr_text(res[0].get("text", "") if res else "")
        if hotwords_text.strip() and txt:
            txt, hits = apply_hotwords_to_text(txt, hotwords_text)
            if hits > 0:
                print(f"[ASR] 热词纠错生效：已自动修正 {hits} 处专有名词")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return [(0.0, 0.0, txt)], txt

    # Step 1: Extract precise speech intervals via FSMN-VAD
    samples, sr = sf.read(str(wav_16k), dtype="float32")
    total_dur = len(samples) / float(sr)
    segments_ms: List[Tuple[int, int]] = []
    if vad_dir:
        vad_model = AutoModel(model=vad_dir, disable_update=True)
        vad_res = vad_model.generate(input=str(wav_16k))
        raw_vals = vad_res[0].get("value", []) if vad_res else []
        for pair in raw_vals:
            if len(pair) >= 2 and pair[1] > pair[0]:
                segments_ms.extend(_split_long_vad_window(int(pair[0]), int(pair[1])))
        del vad_model
    if not segments_ms:
        # Fixed window fallback if VAD returned nothing
        total_ms = int(total_dur * 1000)
        segments_ms = _split_long_vad_window(0, total_ms, max_ms=8000)

    # Step 2: Run Paraformer + CT-Punc on each VAD speech chunk
    asr_kwargs = {"model": asr_dir, "disable_update": True}
    if punc_dir:
        asr_kwargs["punc_model"] = punc_dir
    asr_model = AutoModel(**asr_kwargs)

    tmp_dir = Path(tempfile.mkdtemp(prefix="vad_", dir=str(wav_16k.parent)))
    entries: List[Tuple[float, float, str]] = []
    try:
        for i, (s_ms, e_ms) in enumerate(segments_ms):
            s_idx = max(0, int((s_ms / 1000.0) * sr))
            e_idx = min(len(samples), int((e_ms / 1000.0) * sr))
            if (e_idx - s_idx) < int(0.25 * sr):
                continue
            chunk_wav = tmp_dir / f"seg_{i:05d}.wav"
            sf.write(str(chunk_wav), samples[s_idx:e_idx], sr)
            gen_kwargs = {"input": str(chunk_wav)}
            if hotword_str:
                gen_kwargs["hotword"] = hotword_str
            try:
                res = asr_model.generate(**gen_kwargs)
            except TypeError:
                gen_kwargs.pop("hotword", None)
                res = asr_model.generate(**gen_kwargs)
            txt = _clean_funasr_text(res[0].get("text", "") if res else "")
            if txt:
                entries.append((round(s_ms / 1000.0, 3), round(e_ms / 1000.0, 3), txt))
    finally:
        shutil.rmtree(str(tmp_dir), ignore_errors=True)
        del asr_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if hotwords_text.strip() and entries:
        entries, hits = apply_hotwords_to_entries(entries, hotwords_text)
        if hits > 0:
            print(f"[ASR] 热词纠错生效：已自动修正 {hits} 处专有名词")

    full_text = " ".join(t for _, _, t in entries).strip()
    return entries, full_text


def run_faster_whisper(
    gsv_root: Path,
    wav_16k: Path,
    lang: str,
    model_size: str,
    single_mode: bool,
    hotwords_text: str = "",
) -> Tuple[List[Tuple[float, float, str]], str, str]:
    os.chdir(str(gsv_root))
    tools_asr_dir = str((gsv_root / "tools" / "asr").resolve())
    if str(gsv_root) not in sys.path:
        sys.path.insert(0, str(gsv_root))
    if tools_asr_dir not in sys.path:
        sys.path.insert(0, tools_asr_dir)

    model_path = _find_local_whisper_model(gsv_root, model_size)
    if not model_path or not (Path(model_path) / "tokenizer.json").is_file():
        raise FileNotFoundError("未找到完整 Faster-Whisper 离线模型及 tokenizer.json，请检查 models 目录。")
    from faster_whisper import WhisperModel  # type: ignore

    try:
        from tools.my_utils import load_cudnn  # type: ignore

        load_cudnn()
    except Exception:
        pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = _pick_whisper_compute_type(device)
    try:
        model = WhisperModel(model_path, device=device, compute_type=compute_type, local_files_only=True)
    except Exception as exc:
        if device == "cuda":
            print(f"[ASR] Faster-Whisper GPU 初始化失败 ({exc})，自动回退至 CPU int8 模式", flush=True)
            device = "cpu"
            compute_type = "int8"
            model = WhisperModel(model_path, device=device, compute_type=compute_type, local_files_only=True)
        else:
            raise
    whisper_lang = None if lang == "auto" else lang
    hw_str, init_prompt = format_whisper_hotword_args(hotwords_text)
    trans_kwargs = {
        "audio": str(wav_16k),
        "beam_size": 5,
        "vad_filter": True,
        "vad_parameters": dict(min_silence_duration_ms=450),
        "language": whisper_lang,
    }
    if hw_str:
        trans_kwargs["hotwords"] = hw_str
    if init_prompt:
        trans_kwargs["initial_prompt"] = init_prompt
    try:
        segments, info = model.transcribe(**trans_kwargs)
    except TypeError:
        trans_kwargs.pop("hotwords", None)
        trans_kwargs.pop("initial_prompt", None)
        segments, info = model.transcribe(**trans_kwargs)
    entries: List[Tuple[float, float, str]] = []
    texts: List[str] = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if txt:
            entries.append((round(float(seg.start), 3), round(float(seg.end), 3), txt))
            texts.append(txt)

    detected_lang = getattr(info, "language", lang) or lang
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if hotwords_text.strip() and entries:
        entries, hits = apply_hotwords_to_entries(entries, hotwords_text)
        if hits > 0:
            print(f"[ASR] 热词纠错生效：已自动修正 {hits} 处专有名词")
        texts = [t for _, _, t in entries]

    if single_mode and lang == "auto":
        if (detected_lang == "zh" and _has_local_funasr_zh(gsv_root)) or (
            detected_lang == "yue" and _has_local_funasr_yue(gsv_root)
        ):
            # Refine short Chinese/Cantonese clip with local FunASR for accurate punctuation
            _, zh_text = run_funasr(gsv_root, wav_16k, detected_lang, single_mode=True, hotwords_text=hotwords_text)
            if zh_text:
                return entries, zh_text, detected_lang

    return entries, " ".join(texts).strip(), detected_lang


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline-First ASR to SRT / Single-Clip Worker")
    parser.add_argument("--gsv-root", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-srt", default="")
    parser.add_argument("--engine", default="auto", choices=["auto", "funasr", "faster_whisper"])
    parser.add_argument("--lang", default="zh")
    parser.add_argument("--whisper-size", default="large-v3-turbo")
    parser.add_argument("--mode", default="srt", choices=["srt", "single"])
    parser.add_argument("--hotwords", default="")
    parser.add_argument("--hotwords-file", default="")
    args = parser.parse_args()

    hotwords_text = args.hotwords or ""
    if args.hotwords_file:
        hw_p = Path(args.hotwords_file)
        if hw_p.is_file():
            hotwords_text = hw_p.read_text(encoding="utf-8", errors="replace")

    gsv_root = Path(args.gsv_root).resolve()
    inp = Path(args.input).resolve()
    single_mode = args.mode == "single"

    os.chdir(str(gsv_root))
    work_dir = Path(tempfile.mkdtemp(prefix="vf_asr_"))
    try:
        wav_16k = _convert_16k_mono(inp, work_dir / "asr_16k.wav")
        engine = args.engine
        lang = args.lang.lower()
        if engine == "auto":
            engine = resolve_auto_engine(gsv_root, lang, args.whisper_size)

        if engine == "funasr":
            entries, full_text = run_funasr(
                gsv_root,
                wav_16k,
                lang if lang in ("zh", "yue") else "zh",
                single_mode,
                hotwords_text=hotwords_text,
            )
            detected_lang = lang if lang != "auto" else "zh"
        else:
            entries, full_text, detected_lang = run_faster_whisper(
                gsv_root, wav_16k, lang, args.whisper_size, single_mode, hotwords_text=hotwords_text
            )

        if single_mode:
            print("SINGLE_ASR_JSON:" + json.dumps({"text": full_text, "lang": detected_lang}, ensure_ascii=False))
        else:
            if not args.output_srt:
                raise ValueError("--output-srt is required in srt mode")
            _write_srt(entries, Path(args.output_srt).resolve())
            if lang == "auto":
                Path(args.output_srt).with_suffix(".lang").write_text(detected_lang, encoding="utf-8")
            print(f"[ASR] 已生成 {len(entries)} 条字幕 -> {args.output_srt}")
        return 0
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        shutil.rmtree(str(work_dir), ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
