"""Copy curated, offline distribution inputs into a new directory. Never modify sources."""

import argparse
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Iterator, Optional, Tuple

BASE_DIRS = ("runtime", "GPT_SoVITS", "tools")
BASE_FILES = ("api_v2.py", "api.py", "config.py", "webui.py", "batch_inference.py", "go-webui.bat",
              "go-webui.ps1", "LICENSE", "GAG_v0.4.3.exe", "ffmpeg.exe", "ffprobe.exe")
STUDIO_DIRS = ("studio", "scripts", "frontend", "models", "engines")
STUDIO_FILES = ("一键启动_TTS工坊.bat", "清理个人数据并打包发布.bat", "README_使用指南.md", "LICENSE_开源声明.txt")
GENERATED = {"gag_config.json", "gpt_sovits/configs/tts_infer.yaml", "runtime/lib/site-packages/users.pth"}
SKIP_DIRS = {
    "__pycache__", ".git", ".venv", ".cache", "._____temp", ".pytest_cache", ".locks",
    "studio_data", "logs", "output", "outputs", "temp", "tmp", "jobs", "voices", "emotion_refs",
    "slices", "wandb", "lightning_logs", ".ipynb_checkpoints", ".idea", ".vscode",
}
SKIP_FILES = {
    "profile.json", "job.json", "manifest.json", "studio_config.json", "weight.json", "direct_url.json",
    ".ds_store", ".mdl", ".msc", ".mv", "users.pth", "thumbs.db", "desktop.ini", "hotwords.txt",
}
SKIP_EXT = set((".log .bak .tmp .temp .part .incomplete .lock .old .orig .lnk .pyc .pyo .srt .list "
                ".wav .aac .mp3 .flac .ogg .opus .mp4 .m4a .webm .mkv .wma .avi .mov .dmp .7z .rar "
                ".sqlite .sqlite3 .jsonl .tempfile .backup .log1 .lora .weights").split())
MODEL_EXT = {".pth", ".ckpt", ".pt", ".safetensors", ".bin", ".onnx"}
# Explicit model paths prevent unrelated checkpoints even inside an allowed directory.
MODELS = set("""
gpt_sovits/pretrained_models/s1v3.ckpt
gpt_sovits/pretrained_models/s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt
gpt_sovits/pretrained_models/s2g488k.pth
gpt_sovits/pretrained_models/s2d488k.pth
gpt_sovits/pretrained_models/s2gv3.pth
gpt_sovits/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt
gpt_sovits/pretrained_models/gsv-v2final-pretrained/s2g2333k.pth
gpt_sovits/pretrained_models/gsv-v2final-pretrained/s2d2333k.pth
gpt_sovits/pretrained_models/gsv-v4-pretrained/s2gv4.pth
gpt_sovits/pretrained_models/gsv-v4-pretrained/vocoder.pth
gpt_sovits/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt
gpt_sovits/pretrained_models/chinese-hubert-base/pytorch_model.bin
gpt_sovits/pretrained_models/chinese-roberta-wwm-ext-large/pytorch_model.bin
gpt_sovits/pretrained_models/fast_langdetect/lid.176.bin
gpt_sovits/pretrained_models/models--nvidia--bigvgan_v2_24khz_100band_256x/bigvgan_generator.pt
gpt_sovits/text/g2pwmodel/g2pw.onnx
tools/asr/models/speech_fsmn_vad_zh-cn-16k-common-pytorch/model.pt
tools/asr/models/punc_ct-transformer_zh-cn-common-vocab272727-pytorch/model.pt
tools/asr/models/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch/model.pt
tools/uvr5/uvr5_weights/onnx_dereverb_by_foxjoy/vocals.onnx
tools/uvr5/uvr5_weights/model_bs_roformer_ep_317_sdr_12.9755.ckpt
models/emotion2vec_plus_large/model.pt
models/emotion2vec_plus_base/model.pt
models/faster-whisper-large-v3-turbo/model.bin
engines/indextts2/repo/indextts/utils/maskgct/models/tts/maskgct/ckpt/wav2vec2bert_stats.pt
""".split())
MODELS.update(f"gpt_sovits/pretrained_models/v2pro/s2{kind}v2pro{suffix}.pth"
              for kind in ("d", "g") for suffix in ("", "plus"))
MODELS.update("tools/uvr5/uvr5_weights/" + name + ".pth" for name in (
    "hp2_all_vocals", "hp5_only_main_vocal", "vr-deechoaggressive", "vr-deechodereverb", "vr-deechonormal"))
IDX = "engines/indextts2/"
CKPT = IDX + "repo/checkpoints/"
MODELS.update(CKPT + name for name in (
    "gpt.pth", "s2mel.pth", "codec.pth", "feat1.pt", "feat2.pt", "wav2vec2bert_stats.pt",
    "hf_cache/w2v-bert-2.0/model.safetensors", "hf_cache/semantic_codec_model.safetensors",
    "hf_cache/campplus_cn_common.bin", "hf_cache/bigvgan/bigvgan_generator.pt",
    "qwen0.6bemo4-merge/model.safetensors"))
RUNTIME_DATA = re.compile(
    r"(?:coloredlogs|distutils-precedence|easy-install|pywin32|[\w.-]+-nspkg)\.pth"
    r"|torchmetrics/functional/image/lpips_models/(?:vgg|squeeze|alex)\.pth"
    r"|faster_whisper/assets/silero_(?:en|de)coder_v5\.onnx"
    r"|(?:eunjeon/data|ipadic/dicdir|mecab_ko_dic/dic\w+|pyopenjtalk/open_jtalk_dic_[^/]+|unidic_lite/dicdir)/(?:char|model|matrix)\.bin"
    r"|sentencepiece/package_data/(?:nmt_)?nfkc(?:_cf)?\.bin"
)


def allowed(rel: Path) -> bool:
    key = rel.as_posix().lower()
    name = rel.name.lower()
    ext = rel.suffix.lower()
    if any(skip_directory(x) for x in rel.parts[:-1]):
        return False
    if (name in SKIP_FILES or ext in SKIP_EXT or name.endswith("~") or key in GENERATED
            or name.startswith(("gag_config.", "tts_infer", "events.out.tfevents", ".env", "studio_s1_", "studio_s2_"))):
        return False
    if re.search(r"\.(?:log|tmp|temp|bak|part|old|orig|backup|ckpt|pth|safetensors|pt)\.", name):
        return False
    if key.startswith("gpt_sovits/configs/"):
        return len(rel.parts) == 3 and name in {
            "s1.yaml", "s1big.yaml", "s1big2.yaml", "s1longer-v2.yaml", "s1longer.yaml", "s1mq.yaml",
            "s2.json", "s2v2pro.json", "s2v2proplus.json",
        }
    if (ext == ".zip" and key != "runtime/python39.zip" and "/lib/site-packages/" not in key
            and "/nltk_data/" not in key):
        return False
    if len(rel.parts) == 1:
        return rel.name in BASE_FILES + STUDIO_FILES
    if rel.parts[0].lower() not in {n.lower() for n in BASE_DIRS + STUDIO_DIRS}:
        return False
    if key.startswith("studio/"):
        return ext == ".py"
    if key.startswith("scripts/"):
        return name in {"launch_studio.py", "build_release_package.ps1", "release_privacy.py", "deploy_to_package.ps1"}
    if key.startswith("frontend/"):
        return ext in {".js", ".css", ".html"}
    if key.startswith("models/") and not key.startswith((
            "models/emotion2vec_plus_large/", "models/emotion2vec_plus_base/", "models/faster-whisper-large-v3-turbo/")):
        return False
    if key.startswith("engines/") and not (key.startswith((IDX + "runtime/", IDX + "repo/indextts/", CKPT))
            or key in {IDX + n for n in ("worker_server.py", "install_manifest.json", "repo/license",
                                         "repo/license_zh.txt", "repo/disclaimer")}):
        return False
    if key.startswith(("runtime/scripts/", IDX + "runtime/scripts/")):
        return False
    if ext in MODEL_EXT or ".ckpt." in name or ".pth." in name:
        for prefix in ("runtime/lib/site-packages/", IDX + "runtime/lib/site-packages/"):
            if key.startswith(prefix):
                return bool(RUNTIME_DATA.fullmatch(key[len(prefix):]))
        return key in MODELS
    return True


def skip_directory(name: str) -> bool:
    return name.lower() in SKIP_DIRS or name.lower().startswith(("gpt_weights", "sovits_weights", "logs_s1", "logs_s2"))


def is_link(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & 0x400)


def validate_targets(base: Path, studio: Path, output: Path, archive: Optional[Path]) -> None:
    roots = [base.resolve(), studio.resolve()]
    for target in (output, archive):
        if target is None:
            continue
        resolved = target.resolve()
        if target.exists() or target.is_symlink():
            raise ValueError(f"目标必须为新路径，已存在：{target}")
        if any(resolved.is_relative_to(root) or root.is_relative_to(resolved) for root in roots):
            raise ValueError("输出路径与源目录重叠")
        if any(p.exists() and is_link(p) for p in target.parents):
            raise ValueError("输出路径不能经过目录联接或符号链接")
    if archive and (archive.suffix.lower() != ".7z" or archive.resolve().is_relative_to(output.resolve())
                    or output.resolve().is_relative_to(archive.resolve())):
        raise ValueError("压缩包须为输出目录外的新 .7z 文件")


def _raise(error):
    raise error


def inventory(root: Path, folders: tuple, files: tuple) -> Iterator[Tuple[Path, Path]]:
    for name in files:
        src = root / name
        if src.is_file() and not is_link(src):
            yield src, Path(name)
    for folder in folders:
        top = root / folder
        if not top.is_dir() or is_link(top):
            raise ValueError(f"目录缺失或无法安全读取：{top}")
        for parent, dirs, names in os.walk(str(top), onerror=_raise):
            current = Path(parent)
            dirs[:] = [d for d in dirs if not skip_directory(d) and not is_link(current / d)]
            for name in names:
                src = current / name
                rel = src.relative_to(root)
                if allowed(rel) and not is_link(src):
                    yield src, rel


def check_local_paths(path: Path, roots: tuple, rel: Optional[Path] = None) -> None:
    # Inspect text and UTF-16 config files. Do not rewrite opaque model or executable bytes.
    if path.suffix.lower() not in {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".cfg", ".ini",
                                   ".ps1", ".bat", ".toml", ".js", ".html", ".pth", "._pth"}:
        return
    if path.suffix.lower() == ".pth" and path.stat().st_size > 65536:
        return
    relative = (rel or Path(path.name)).as_posix().lower()
    config = (path.suffix.lower() in {".yaml", ".yml", ".json", ".ini", ".toml", ".cfg", ".pth", "._pth"}
              and not relative.startswith(("runtime/lib/", IDX + "runtime/lib/")))
    patterns = set()
    for root in roots:
        if root is not None:
            raw = str(root).replace("\\", "/")
            patterns.update((raw, raw.replace("/", "\\"), raw.replace("/", "\\\\")))
    needles = [value.encode(enc).lower() for value in patterns for enc in ("utf-8", "utf-16-le", "gb18030")]
    with path.open("rb") as stream:
        tail = b""
        while True:
            data = stream.read(512 * 1024)
            if not data:
                return
            chunk = tail + data.lower()
            config_bytes = chunk.replace(b"\0", b"") if config else b""
            # Upstream i18n lookup keys contain the same public path example in every language.
            if relative.startswith("tools/i18n/locale/"):
                config_bytes = config_bytes.replace(rb"e:\\codes\\py39\\vits_vc_gpu\\", b"")
            if config and re.search(rb"(?<![a-z0-9])[a-z]:[\\/]", config_bytes):
                raise ValueError(f"配置包含绝对盘符路径，停止分发：{path}")
            if any(n in chunk for n in needles):
                raise ValueError(f"文件包含本机路径，停止分发：{path}")
            tail = chunk[-2048:]


def copy_release(base: Path, studio: Path, output: Path, archive: Optional[Path]) -> None:
    validate_targets(base, studio, output, archive)
    output.mkdir(parents=True, exist_ok=False)
    roots = (base, studio, output, Path.home())
    for root, folders, files in ((base, BASE_DIRS, BASE_FILES), (studio, STUDIO_DIRS, STUDIO_FILES)):
        for src, rel in inventory(root, folders, files):
            dest = output / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as source, dest.open("xb") as target:
                shutil.copyfileobj(source, target, 4 * 1024 * 1024)
            check_local_paths(dest, roots, rel)
    for rel in ("runtime/python.exe", "api_v2.py", "studio/main.py", "frontend/index.html",
                "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth", "GPT_SoVITS/pretrained_models/s1v3.ckpt",
                "scripts/launch_studio.py", IDX + "runtime/python.exe", IDX + "worker_server.py",
                CKPT + "config.yaml", "models/faster-whisper-large-v3-turbo/tokenizer.json"):
        if not (output / rel).is_file():
            raise ValueError(f"缺少运行文件：{rel}")
    for rel in MODELS:
        if rel.startswith((CKPT, "models/")) and "plus_base/" not in rel:
            if not (output / rel).is_file() or not (output / rel).stat().st_size:
                raise ValueError(f"离线模型不完整：{rel}")
    # Import only after the portable site path is installed. Never use a personal YAML as a template.
    site = output / "runtime" / "Lib" / "site-packages"
    (site / "users.pth").write_text(
        "../../..\n../../../GPT_SoVITS/BigVGAN\n../../../tools\n../../../tools/asr\n"
        "../../../GPT_SoVITS\n../../../tools/uvr5\n", encoding="ascii")
    sys.path.insert(0, str(studio))
    from studio.core.gag_sync import create_clean_gag_config
    from studio.core.env_bootstrap import check_indextts2_installed
    from studio.core.training_builder import PRETRAINED_GPT_REL, PRETRAINED_SOVITS_REL
    from studio.core.voice_library import generate_tts_infer_yaml
    from studio.models import VoiceProfile

    if not check_indextts2_installed(output / IDX):
        raise ValueError("IndexTTS 离线模型不完整")
    create_clean_gag_config(output / "GAG_config.json")
    default = VoiceProfile(voice_id="base", name="Default", gpt_weight=PRETRAINED_GPT_REL["v2Pro"],
                           sovits_weight=PRETRAINED_SOVITS_REL["v2Pro"])
    generate_tts_infer_yaml(output, default, output_path=output / "GPT_SoVITS/configs/tts_infer.yaml")
    for folder in ("logs", "TEMP", "output"):
        (output / folder).mkdir(exist_ok=True)
    for version in ("", "_v2", "_v2Pro", "_v2ProPlus", "_v3", "_v4"):
        for prefix in ("GPT_weights", "SoVITS_weights"):
            (output / (prefix + version)).mkdir(exist_ok=True)
    for parent, dirs, files in os.walk(str(output), onerror=_raise):
        for name in dirs + files:
            if is_link(Path(parent) / name):
                raise ValueError("输出目录含链接，禁止归档")
        for name in files:
            rel = (Path(parent) / name).relative_to(output)
            if rel.as_posix().lower() not in GENERATED and not allowed(rel):
                raise ValueError(f"发现未授权的分发文件：{rel}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("studio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    copy_release(args.base.resolve(), args.studio.resolve(), args.output, args.archive)
