# -*- coding: utf-8 -*-
"""Environment bootstrap, preflight diagnostics, portable users.pth sync, and subprocess env builder."""

import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from studio.config import StudioSettings
from studio.core.file_safety import atomic_text
from studio.core.vram_guard import get_full_gpu_dict
from studio.models import GpuProfileInfo, PreflightCheckItem, SystemPreflightResponse


def has_non_ascii_or_space(path_str: str) -> bool:
    if " " in path_str:
        return True
    try:
        path_str.encode("ascii")
        return False
    except UnicodeEncodeError:
        return True


def find_ffmpeg(gsv_root: Optional[Path]) -> Optional[str]:
    if gsv_root is not None:
        bundled = gsv_root / "runtime" / "ffmpeg.exe"
        if bundled.is_file():
            return str(bundled)
        root_ff = gsv_root / "ffmpeg.exe"
        if root_ff.is_file():
            return str(root_ff)
    sys_ff = shutil.which("ffmpeg")
    return sys_ff


def find_runtime_python(gsv_root: Optional[Path]) -> Optional[str]:
    if gsv_root is not None:
        py = gsv_root / "runtime" / "python.exe"
        if py.is_file():
            return str(py)
    return shutil.which("python")


def sync_users_pth(gsv_root: Path) -> bool:
    """Rewrite runtime/Lib/site-packages/users.pth with portable relative/current paths (best-effort)."""
    if gsv_root is None or not gsv_root.exists():
        return False
    site_pkg = gsv_root / "runtime" / "Lib" / "site-packages"
    if not site_pkg.is_dir():
        return False
    pth_file = site_pkg / "users.pth"
    # Relative entries are resolved by site.py against site-packages. ASCII survives GBK locales.
    lines = ["../../..", "../../../GPT_SoVITS/BigVGAN", "../../../tools",
             "../../../tools/asr", "../../../GPT_SoVITS", "../../../tools/uvr5"]
    desired = "\n".join(lines) + "\n"
    try:
        if pth_file.is_file() and pth_file.read_text(encoding="utf-8", errors="ignore") == desired:
            return True
        atomic_text(pth_file, desired)
        return True
    except Exception:
        return False


def build_gsv_subprocess_env(
    gsv_root: Path, extra_env: Optional[Dict[str, str]] = None, *, temp_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Build clean portable subprocess environment for running any GPT-SoVITS script."""
    env = os.environ.copy()
    root_str = str(gsv_root.resolve())
    tmp_dir = temp_dir or gsv_root / "TEMP"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    python_paths = [
        root_str,
        str((gsv_root / "GPT_SoVITS").resolve()),
        str((gsv_root / "GPT_SoVITS" / "BigVGAN").resolve()),
        str((gsv_root / "tools").resolve()),
        str((gsv_root / "tools" / "asr").resolve()),
        str((gsv_root / "tools" / "uvr5").resolve()),
    ]
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        python_paths.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(python_paths)

    runtime_dir = str((gsv_root / "runtime").resolve())
    env["PATH"] = runtime_dir + os.pathsep + env.get("PATH", "")
    env["TEMP"] = str(tmp_dir.resolve())
    env["TMP"] = env["TMPDIR"] = env["TEMP"]
    env["NLTK_DATA"] = str(gsv_root.resolve() / "runtime" / "nltk_data")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    if extra_env:
        for k, v in extra_env.items():
            env[str(k)] = str(v)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", MODELSCOPE_OFFLINE="1", GRADIO_ANALYTICS_ENABLED="False",
               PYTHONDONTWRITEBYTECODE="1", NO_PROXY="localhost,127.0.0.1,::1")
    return env


def check_gsv_offline_assets(gsv_root: Path) -> None:
    """Check local files whose upstream loaders otherwise issue HTTP downloads."""
    files = (
        ("GPT_SoVITS/text/g2pw/onnx_api.py", "GPT_SoVITS/text/G2PWModel/g2pW.onnx"),
        ("GPT_SoVITS/text/LangSegmenter/langsegmenter.py", "GPT_SoVITS/pretrained_models/fast_langdetect/lid.176.bin"),
        ("tools/audio_sr.py", "tools/AP_BWE_main/models/model.py"),
        # g2p_en imports nltk.download when these exact ZIP paths cannot be found.
        ("runtime/Lib/site-packages/g2p_en/g2p.py", "runtime/nltk_data/corpora/cmudict.zip"),
        ("runtime/Lib/site-packages/g2p_en/g2p.py", "runtime/nltk_data/taggers/averaged_perceptron_tagger.zip"),
    )
    for loader, rel in files:
        if not (gsv_root / loader).is_file():
            continue
        asset = gsv_root / rel
        if not asset.is_file() or not asset.stat().st_size:
            raise ValueError(f"离线推理依赖缺失或为空，请从完整整合包恢复 {rel}")


def detect_available_versions(gsv_root: Optional[Path]) -> List[str]:
    if gsv_root is None:
        return []
    pm = gsv_root / "GPT_SoVITS" / "pretrained_models"
    versions: List[str] = []
    if (pm / "v2Pro" / "s2Gv2Pro.pth").is_file() and (pm / "s1v3.ckpt").is_file():
        versions.append("v2Pro")
    if (pm / "v2Pro" / "s2Gv2ProPlus.pth").is_file() and (pm / "s1v3.ckpt").is_file():
        versions.append("v2ProPlus")
    if (pm / "gsv-v2final-pretrained" / "s2G2333k.pth").is_file():
        versions.append("v2")
    if (pm / "gsv-v4-pretrained" / "s2Gv4.pth").is_file() and (pm / "s1v3.ckpt").is_file():
        versions.append("v4")
    return versions


def find_indextts2_python(indextts2_dir: Optional[Path]) -> Optional[Path]:
    if indextts2_dir is None or not indextts2_dir.exists():
        return None
    portable_py = indextts2_dir / "runtime" / "python.exe"
    if portable_py.is_file():
        return portable_py
    venv_py = indextts2_dir / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return venv_py
    return None


def _has_weight_file(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    return any(p.is_file() and p.stat().st_size > 0 for ext in ("*.pt", "*.bin") for p in folder.glob(ext))


def find_indextts2_model_dir(indextts2_dir: Optional[Path]) -> Optional[Path]:
    """Select the same complete local checkpoint tree for preflight and startup."""
    if indextts2_dir is None or find_indextts2_python(indextts2_dir) is None:
        return None
    required = ["config.yaml", "gpt.pth", "s2mel.pth"]
    if (indextts2_dir / "repo" / "indextts" / "infer_v2_5.py").is_file():
        required.extend([
            "codec.pth", "feat1.pt", "feat2.pt", "wav2vec2bert_stats.pt",
            "multilingual_zh_ja_yue_char_del.tiktoken", "pinyin.vocab",
            "hf_cache/campplus_cn_common.bin", "hf_cache/semantic_codec_model.safetensors",
            "hf_cache/w2v-bert-2.0/model.safetensors", "hf_cache/w2v-bert-2.0/config.json",
            "hf_cache/w2v-bert-2.0/preprocessor_config.json",
            "hf_cache/bigvgan/bigvgan_generator.pt", "hf_cache/bigvgan/config.json",
            "qwen0.6bemo4-merge/model.safetensors", "qwen0.6bemo4-merge/tokenizer.json",
            "qwen0.6bemo4-merge/config.json",
        ])
    for ckpt_dir in (indextts2_dir / "repo" / "checkpoints", indextts2_dir / "checkpoints"):
        if all((ckpt_dir / part).is_file() and (ckpt_dir / part).stat().st_size for part in required):
            return ckpt_dir
    return None


def check_indextts2_installed(indextts2_dir: Optional[Path]) -> bool:
    return find_indextts2_model_dir(indextts2_dir) is not None


def detect_preflight(settings: StudioSettings) -> SystemPreflightResponse:
    gsv = settings.gsv_root
    gpu_dict = get_full_gpu_dict()
    gpu_info = GpuProfileInfo(**gpu_dict)

    checks: List[PreflightCheckItem] = []
    py_exec = find_runtime_python(gsv) or ""
    ffmpeg_bin = find_ffmpeg(gsv)

    gsv_ok = gsv is not None and gsv.is_dir()
    checks.append(
        PreflightCheckItem(
            key="gsv_root",
            label="GPT-SoVITS 整合包核心目录",
            ok=gsv_ok,
            detail=str(gsv) if gsv else "未自动检测到整合包目录，请在下方指定路径。",
            required=True,
        )
    )
    checks.append(
        PreflightCheckItem(
            key="python_runtime",
            label="内置 Python 运行环境 (runtime/python.exe)",
            ok=bool(gsv and (gsv / "runtime" / "python.exe").is_file()),
            detail=py_exec or "未找到 runtime/python.exe",
            required=True,
        )
    )
    checks.append(
        PreflightCheckItem(
            key="ffmpeg",
            label="FFmpeg 音视频解码器",
            ok=bool(ffmpeg_bin),
            detail=ffmpeg_bin or "未检测到 ffmpeg.exe",
            required=True,
        )
    )

    versions = detect_available_versions(gsv)
    checks.append(
        PreflightCheckItem(
            key="pretrained_v2pro",
            label="v2Pro / v2ProPlus 预训练底模与声纹模型",
            ok=bool(
                gsv
                and ("v2Pro" in versions or "v2ProPlus" in versions)
                and (gsv / "GPT_SoVITS" / "pretrained_models" / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt").is_file()
                and (gsv / "GPT_SoVITS" / "pretrained_models" / "chinese-hubert-base").is_dir()
                and (gsv / "GPT_SoVITS" / "pretrained_models" / "chinese-roberta-wwm-ext-large").is_dir()
            ),
            detail=f"可用训练版本: {', '.join(versions)}" if versions else "缺少预训练底模",
            required=True,
        )
    )

    funasr_ok = bool(gsv and all(
        _has_weight_file(gsv / "tools" / "asr" / "models" / name)
        for name in ("speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                     "speech_fsmn_vad_zh-cn-16k-common-pytorch",
                     "punc_ct-transformer_zh-cn-common-vocab272727-pytorch")
    ))
    checks.append(
        PreflightCheckItem(
            key="funasr_offline",
            label="中文离线自动字幕模型 (FunASR Paraformer + VAD)",
            ok=funasr_ok,
            detail="已内置，可离线直接识别生成 SRT" if funasr_ok else "请补齐本地 Paraformer、VAD 和标点模型",
            required=False,
        )
    )

    fw_dirs: List[Path] = []
    for base in (settings.studio_root / "models", (gsv / "tools" / "asr" / "models") if gsv else None):
        if base is not None and base.is_dir():
            for child in base.iterdir():
                if (
                    child.is_dir()
                    and "whisper" in child.name.lower()
                    and (child / "model.bin").is_file()
                    and (child / "model.bin").stat().st_size > 0
                    and (child / "config.json").is_file()
                    and (child / "tokenizer.json").is_file()
                    and (child / "tokenizer.json").stat().st_size > 0
                ):
                    fw_dirs.append(child)
    fw_ok = bool(fw_dirs)
    checks.append(
        PreflightCheckItem(
            key="faster_whisper_offline",
            label="多语种离线自动字幕模型 (Faster-Whisper large-v3-turbo)",
            ok=fw_ok,
            detail="已内置，支持日/英/粤/多语种纯离线识别生成 SRT" if fw_ok else "请补齐本地 Faster-Whisper 模型及 tokenizer.json",
            required=False,
        )
    )

    emo_ok = bool(
        _has_weight_file(settings.studio_root / "models" / "emotion2vec_plus_large")
        or _has_weight_file(settings.studio_root / "models" / "emotion2vec_plus_base")
        or (
            gsv
            and (
                _has_weight_file(gsv / "tools" / "asr" / "models" / "emotion2vec_plus_large")
                or _has_weight_file(gsv / "tools" / "asr" / "models" / "emotion2vec_plus_base")
            )
        )
    )
    checks.append(
        PreflightCheckItem(
            key="emotion2vec",
            label="AI 语音情绪识别模型 (FunASR emotion2vec+)",
            ok=emo_ok,
            detail="已内置本地缓存，可直接秒级分析喜怒哀乐" if emo_ok else "未本地缓存，请检查 models/emotion2vec_plus_large 目录",
            required=False,
        )
    )

    uvr5_ok = bool(gsv and (gsv / "tools" / "uvr5" / "uvr5_weights").is_dir() and any((gsv / "tools" / "uvr5" / "uvr5_weights").glob("*.pth")) or (gsv and any((gsv / "tools" / "uvr5" / "uvr5_weights").glob("*.ckpt"))))
    checks.append(
        PreflightCheckItem(
            key="uvr5",
            label="UVR5 人声伴奏分离/去混响权重",
            ok=uvr5_ok,
            detail="已内置 RoFormer / HP5 / DeEcho 模型" if uvr5_ok else "未找到 UVR5 权重，可跳过分离直接用干声",
            required=False,
        )
    )

    gag_ok = bool(gsv and ((gsv / "GAG_v0.4.3.exe").is_file() or (gsv / "GAG_config.json").is_file()))
    checks.append(
        PreflightCheckItem(
            key="gag_tools",
            label="GAG_tools 推理预设联动",
            ok=gag_ok,
            detail="已检测到 GAG_config.json / GAG_v0.4.3.exe" if gag_ok else "训练完成后将自动生成兼容 GAG_config.json",
            required=False,
        )
    )

    idx_ok = check_indextts2_installed(settings.indextts2_dir)
    checks.append(
        PreflightCheckItem(
            key="indextts2",
            label="IndexTTS-2 / 2.5 一句话极短克隆与情绪引擎",
            ok=idx_ok,
            detail="内置便携离线环境与 2.5 权重已就绪，可直接运行" if idx_ok else "未检测到完整内置引擎权重（请检查 engines/indextts2 目录）",
            required=False,
        )
    )

    target_for_path = str(gsv or settings.studio_root)
    bad_path = has_non_ascii_or_space(target_for_path)
    path_warn = (
        f"当前路径包含中文或空格（{target_for_path}），虽已内置路径兼容处理，仍建议分享给他人时放在纯英文短路径以减少第三方依赖的路径兼容问题。"
        if bad_path
        else ""
    )

    return SystemPreflightResponse(
        gsv_root=str(gsv) if gsv else "",
        gsv_ready=all(c.ok for c in checks if c.required),
        python_exec=py_exec,
        ffmpeg_ok=bool(ffmpeg_bin),
        path_has_non_ascii_or_space=bad_path,
        path_warning=path_warn,
        gpu=gpu_info,
        checks=checks,
        available_versions=versions,
        indextts2_installed=idx_ok,
        gag_available=gag_ok,
    )
