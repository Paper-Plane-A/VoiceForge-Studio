# -*- coding: utf-8 -*-
"""Atomic GAG_config.json synchronizer and clean distribution preset generator."""

import json
import os
import shutil
import threading
from studio.core.file_safety import atomic_text
from pathlib import Path
from typing import Any, Dict, List, Optional

from studio.core.srt_utils import to_infer_lang
from studio.models import VoiceProfile


def build_default_gag_preset() -> Dict[str, Any]:
    return {
        "text_lang": "all_zh",
        "ref_audio_path": "",
        "aux_ref_audio_paths": [],
        "prompt_text": "",
        "prompt_lang": "all_zh",
        "top_k": 5,
        "top_p": 1.0,
        "temperature": 1.0,
        "text_split_method": "cut1",
        "batch_size": 1,
        "batch_threshold": 0.75,
        "split_bucket": False,
        "return_fragment": False,
        "speed_factor": 1.0,
        "streaming_mode": False,
        "seed": -1,
        "parallel_infer": False,
        "repetition_penalty": 1.35,
        "gpt_model": "",
        "sovits_model": "",
        "no_prompt": False,
        "sample_steps": 32,
        "super_sampling": False,
    }


def build_default_gag_config() -> Dict[str, Any]:
    return {
        "api_url": "http://127.0.0.1:9880",
        "python_path": "runtime\\python.exe",
        "autostart_api": True,
        "MAX_WAVE_DISPLAY_POINTS": 2500,
        "language": "auto",
        "presets": {
            "Default": build_default_gag_preset(),
        },
        "current_preset": "Default",
        "save_directory": "output/gag_tts",
        "batch_tts_save_directory": "",
        "batch_tts_segment_size": 100,
        "batch_tts_tasks": [],
        "output_format": "wav",
    }


def _portable_gsv_path(path_str: str, gsv_root: Path) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.is_absolute():
        return p.as_posix()
    try:
        rel = p.resolve().relative_to(gsv_root.resolve())
        return rel.as_posix()
    except Exception:
        return p.as_posix()


def voice_to_gag_preset(voice: VoiceProfile, gsv_root: Path, studio_root: Optional[Path] = None) -> Dict[str, Any]:
    def reference(value: str) -> str:
        if value and studio_root and not Path(value).is_absolute() and (studio_root / value).is_file():
            value = str(studio_root / value)
        return _portable_gsv_path(value, gsv_root)

    lang = to_infer_lang(voice.ref_lang or voice.language)
    aux_paths: List[str] = [reference(p) for p in (voice.aux_ref_audio_paths or []) if p]
    return {
        "gpt_model": _portable_gsv_path(voice.gpt_weight, gsv_root).replace("/", "\\"),
        "sovits_model": _portable_gsv_path(voice.sovits_weight, gsv_root).replace("/", "\\"),
        "text_lang": lang,
        "prompt_lang": lang,
        "text_split_method": "cut1",
        "ref_audio_path": reference(voice.ref_audio_path),
        "prompt_text": voice.ref_text or "",
        "no_prompt": False,
        "aux_ref_audio_paths": aux_paths,
        "top_k": 5,
        "top_p": 1.0,
        "temperature": 1.0,
        "speed_factor": 1.0,
        "repetition_penalty": 1.35,
        "seed": -1,
        "parallel_infer": False,
        "split_bucket": False,
        "super_sampling": False,
        "sample_steps": 32,
        "batch_size": 5,
        "batch_threshold": 0.75,
    }


_SYNC_LOCK = threading.Lock()


def sync_voice_to_gag(gsv_root: Path, voice: VoiceProfile, set_current: bool = True,
                      studio_root: Optional[Path] = None) -> Path:
    with _SYNC_LOCK:
        return _sync(gsv_root, voice, set_current, studio_root)


def _sync(gsv_root, voice, set_current, studio_root):
    cfg_path = gsv_root / "GAG_config.json"
    if voice.name.casefold() == "default":
        raise ValueError("Default 是 GAG 保留预设，请更换角色名。")
    if cfg_path.is_file():
        data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or not isinstance(data.get("presets", {}), dict):
            raise ValueError("GAG_config.json 格式错误，已保留原文件及备份。")
        shutil.copy2(str(cfg_path), str(gsv_root / "GAG_config.json.bak"))
    else:
        data = build_default_gag_config()
    presets = data.setdefault("presets", {})
    if "Default" not in presets:
        presets["Default"] = build_default_gag_preset()

    presets[voice.name] = voice_to_gag_preset(voice, gsv_root, studio_root)
    if set_current:
        data["current_preset"] = voice.name

    atomic_text(cfg_path, json.dumps(data, ensure_ascii=False, indent=4))
    return cfg_path


def create_clean_gag_config(output_path: Path) -> Path:
    """Write a clean, relative-path-only GAG_config.json for public distribution."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_cfg = build_default_gag_config()
    tmp_path = output_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(clean_cfg, ensure_ascii=False, indent=4), encoding="utf-8")
    os.replace(str(tmp_path), str(output_path))
    return output_path
