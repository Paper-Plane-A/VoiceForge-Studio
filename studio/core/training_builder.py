# -*- coding: utf-8 -*-
"""Exact GPT-SoVITS v2 / v2Pro / v2ProPlus / v4 dataset prep & training command/config builder."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PRETRAINED_SOVITS_REL = {
    "v2": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
    "v2Pro": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth",
    "v2ProPlus": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
    "v4": "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth",
}

PRETRAINED_GPT_REL = {
    "v2": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
    "v2Pro": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
    "v2ProPlus": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
    "v4": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
}

SOVITS_WEIGHT_DIR_REL = {
    "v2": "SoVITS_weights_v2",
    "v2Pro": "SoVITS_weights_v2Pro",
    "v2ProPlus": "SoVITS_weights_v2ProPlus",
    "v4": "SoVITS_weights_v4",
}

GPT_WEIGHT_DIR_REL = {
    "v2": "GPT_weights_v2",
    "v2Pro": "GPT_weights_v2Pro",
    "v2ProPlus": "GPT_weights_v2ProPlus",
    "v4": "GPT_weights_v4",
}

BERT_REL = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
HUBERT_REL = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
SV_REL = "GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt"

# SoVITS prints "start training from epoch N" before loading its first batch.
_S2_EPOCH_RE = re.compile(r"Train\s+Epoch:\s*(\d+)\s*\[(\d+)%\]|=+>\s*Epoch:\s*(\d+)", re.I)
_S1_EPOCH_RE = re.compile(r"\bEpoch\s+(\d+):\s*(\d+(?:\.\d+)?)%|GPT-e(\d+)", re.I)


@dataclass
class GsvTrainingSpec:
    job_id: str
    gsv_root: Path
    exp_name: str
    version: str
    inp_text_list: Path
    inp_wav_dir: Path
    batch_size_sovits: int = 8
    batch_size_gpt: int = 8
    sovits_epochs: int = 8
    gpt_epochs: int = 15
    save_every_epoch: int = 4
    is_half: bool = True
    grad_ckpt: bool = False
    gpu_ids: str = "0"
    if_save_latest: bool = True
    if_save_every_weights: bool = True
    text_low_lr_rate: float = 0.4
    lora_rank: str = "32"
    if_dpo: bool = False


@dataclass
class SubprocessStep:
    name: str
    cmd: List[str]
    env: Dict[str, str]
    cwd: Path


def get_s2_base_config_rel(version: str) -> str:
    if version in ("v2Pro", "v2ProPlus"):
        return f"GPT_SoVITS/configs/s2{version}.json"
    return "GPT_SoVITS/configs/s2.json"


def _opt_dir(spec: GsvTrainingSpec) -> Path:
    return spec.gsv_root / "logs" / spec.exp_name


def _python_exec(gsv_root: Path) -> str:
    py = gsv_root / "runtime" / "python.exe"
    return str(py) if py.is_file() else "python"


def build_step_1a(spec: GsvTrainingSpec) -> SubprocessStep:
    """Dataset step 1A: text phoneme & BERT feature extraction."""
    opt_dir = _opt_dir(spec)
    opt_dir.mkdir(parents=True, exist_ok=True)
    gpu = spec.gpu_ids.split("-")[0]
    env = {
        "inp_text": str(spec.inp_text_list),
        "inp_wav_dir": str(spec.inp_wav_dir),
        "exp_name": spec.exp_name,
        "opt_dir": str(opt_dir),
        "bert_pretrained_dir": BERT_REL,
        "is_half": str(spec.is_half),
        "version": spec.version,
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": str(gpu),
    }
    return SubprocessStep(
        name="1A-文本与BERT提取",
        cmd=[_python_exec(spec.gsv_root), "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"],
        env=env,
        cwd=spec.gsv_root,
    )


def merge_1a_outputs(opt_dir: Path, all_parts: int = 1) -> Path:
    opt: List[str] = []
    for i_part in range(all_parts):
        part_file = opt_dir / f"2-name2text-{i_part}.txt"
        if part_file.is_file():
            content = part_file.read_text(encoding="utf-8").strip("\n")
            if content:
                opt.extend(content.split("\n"))
            part_file.unlink()
    merged = opt_dir / "2-name2text.txt"
    merged.write_text("\n".join(opt) + "\n", encoding="utf-8")
    if not opt:
        raise RuntimeError(f"1A step produced empty phoneme list at {merged}")
    return merged


def build_step_1b_hubert(spec: GsvTrainingSpec) -> SubprocessStep:
    """Dataset step 1B-1: HuBERT & 32kHz WAV extraction."""
    opt_dir = _opt_dir(spec)
    gpu = spec.gpu_ids.split("-")[0]
    env = {
        "inp_text": str(spec.inp_text_list),
        "inp_wav_dir": str(spec.inp_wav_dir),
        "exp_name": spec.exp_name,
        "opt_dir": str(opt_dir),
        "cnhubert_base_dir": HUBERT_REL,
        "sv_path": SV_REL,
        "is_half": str(spec.is_half),
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": str(gpu),
    }
    return SubprocessStep(
        name="1B-HuBERT声学特征提取",
        cmd=[_python_exec(spec.gsv_root), "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"],
        env=env,
        cwd=spec.gsv_root,
    )


def build_step_1b_sv(spec: GsvTrainingSpec) -> Optional[SubprocessStep]:
    """Dataset step 1B-2: ERes2NetV2 speaker embedding extraction (MANDATORY for v2Pro / v2ProPlus)."""
    if "Pro" not in spec.version:
        return None
    opt_dir = _opt_dir(spec)
    gpu = spec.gpu_ids.split("-")[0]
    env = {
        "inp_text": str(spec.inp_text_list),
        "inp_wav_dir": str(spec.inp_wav_dir),
        "exp_name": spec.exp_name,
        "opt_dir": str(opt_dir),
        "sv_path": SV_REL,
        "is_half": str(spec.is_half),
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": str(gpu),
    }
    return SubprocessStep(
        name="1B-Pro声纹嵌入提取(2-get-sv)",
        cmd=[_python_exec(spec.gsv_root), "-s", "GPT_SoVITS/prepare_datasets/2-get-sv.py"],
        env=env,
        cwd=spec.gsv_root,
    )


def build_step_1c(spec: GsvTrainingSpec) -> SubprocessStep:
    """Dataset step 1C: VQ semantic token extraction."""
    opt_dir = _opt_dir(spec)
    gpu = spec.gpu_ids.split("-")[0]
    env = {
        "inp_text": str(spec.inp_text_list),
        "exp_name": spec.exp_name,
        "opt_dir": str(opt_dir),
        "pretrained_s2G": PRETRAINED_SOVITS_REL[spec.version],
        "s2config_path": get_s2_base_config_rel(spec.version),
        "is_half": str(spec.is_half),
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": str(gpu),
    }
    return SubprocessStep(
        name="1C-语义Token提取",
        cmd=[_python_exec(spec.gsv_root), "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"],
        env=env,
        cwd=spec.gsv_root,
    )


def merge_1c_outputs(opt_dir: Path, all_parts: int = 1) -> Path:
    """Merge 6-name2semantic-*.tsv with mandatory header `item_name\\tsemantic_audio`."""
    rows: List[str] = ["item_name\tsemantic_audio"]
    for i_part in range(all_parts):
        part_file = opt_dir / f"6-name2semantic-{i_part}.tsv"
        if part_file.is_file():
            content = part_file.read_text(encoding="utf-8").strip("\n")
            if content:
                rows.extend(content.split("\n"))
            part_file.unlink()
    merged = opt_dir / "6-name2semantic.tsv"
    merged.write_text("\n".join(rows) + "\n", encoding="utf-8")
    if len(rows) <= 1:
        raise RuntimeError(f"1C step produced empty semantic tokens at {merged}")
    return merged


def _save_interval(epochs: int, requested: int) -> int:
    # Both upstream trainers export only on exact multiples of this interval.
    return next(n for n in range(min(epochs, requested), 0, -1) if epochs % n == 0)


def prepare_s2_config_and_cmd(spec: GsvTrainingSpec) -> SubprocessStep:
    """Generate exact Stage-2 SoVITS JSON config and s2_train.py command."""
    base_cfg_path = spec.gsv_root / get_s2_base_config_rel(spec.version)
    data: Dict[str, Any] = json.loads(base_cfg_path.read_text(encoding="utf-8"))

    opt_dir = _opt_dir(spec)
    logs_s2_dir = opt_dir / f"logs_s2_{spec.version}"
    logs_s2_dir.mkdir(parents=True, exist_ok=True)
    save_weight_rel = SOVITS_WEIGHT_DIR_REL.get(spec.version, f"SoVITS_weights_{spec.version}")
    (spec.gsv_root / save_weight_rel).mkdir(parents=True, exist_ok=True)

    batch_size = spec.batch_size_sovits if spec.is_half else max(1, spec.batch_size_sovits // 2)
    pretrained_s2g = PRETRAINED_SOVITS_REL[spec.version]
    pretrained_s2d = pretrained_s2g.replace("s2G", "s2D")

    data["train"]["fp16_run"] = bool(spec.is_half)
    data["train"]["batch_size"] = int(batch_size)
    data["train"]["epochs"] = int(spec.sovits_epochs)
    data["train"]["text_low_lr_rate"] = float(spec.text_low_lr_rate)
    data["train"]["pretrained_s2G"] = pretrained_s2g
    data["train"]["pretrained_s2D"] = pretrained_s2d
    data["train"]["if_save_latest"] = bool(spec.if_save_latest)
    data["train"]["if_save_every_weights"] = bool(spec.if_save_every_weights)
    data["train"]["save_every_epoch"] = _save_interval(spec.sovits_epochs, spec.save_every_epoch)
    data["train"]["gpu_numbers"] = spec.gpu_ids
    data["train"]["grad_ckpt"] = bool(spec.grad_ckpt)
    data["train"]["lora_rank"] = str(spec.lora_rank)
    data["model"]["version"] = spec.version
    data["data"]["exp_dir"] = str(opt_dir)
    data["s2_ckpt_dir"] = str(opt_dir)
    data["save_weight_dir"] = save_weight_rel
    data["name"] = spec.exp_name
    data["version"] = spec.version

    tmp_dir = spec.gsv_root / "TEMP"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_cfg = tmp_dir / f"studio_s2_{spec.job_id}.json"
    tmp_cfg.write_text(json.dumps(data, ensure_ascii=True, indent=2), encoding="utf-8")

    train_script = (
        "GPT_SoVITS/s2_train.py"
        if spec.version in ("v1", "v2", "v2Pro", "v2ProPlus")
        else "GPT_SoVITS/s2_train_v3_lora.py"
    )
    return SubprocessStep(
        name=f"SoVITS-{spec.version} 声学训练",
        cmd=[_python_exec(spec.gsv_root), "-s", train_script, "--config", str(tmp_cfg)],
        env={},
        cwd=spec.gsv_root,
    )


def _dump_yaml_safe(data: Dict[str, Any]) -> str:
    try:
        import yaml  # type: ignore

        return yaml.safe_dump(data, allow_unicode=False, default_flow_style=False, sort_keys=False)
    except ImportError:
        # JSON is valid YAML 1.2 if PyYAML is absent in lightweight unit-test envs
        return json.dumps(data, ensure_ascii=True, indent=2)


def _load_yaml_safe(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except ImportError:
        # Minimal YAML fallback for tests without PyYAML
        return json.loads(text) if text.lstrip().startswith("{") else {}


def prepare_s1_config_and_cmd(spec: GsvTrainingSpec) -> SubprocessStep:
    """Generate exact Stage-1 GPT YAML config and s1_train.py command."""
    base_yaml = spec.gsv_root / (
        "GPT_SoVITS/configs/s1longer.yaml" if spec.version == "v1" else "GPT_SoVITS/configs/s1longer-v2.yaml"
    )
    data = _load_yaml_safe(base_yaml)
    if not data:
        data = {
            "train": {"seed": 1234, "epochs": 15, "batch_size": 8, "save_every_n_epoch": 4, "precision": "16-mixed", "gradient_clip": 1.0},
            "optimizer": {"lr": 0.01, "lr_init": 0.00001, "lr_end": 0.0001, "warmup_steps": 2000, "decay_steps": 40000},
            "data": {"max_eval_sample": 8, "max_sec": 54, "num_workers": 4, "pad_val": 1024},
            "model": {"vocab_size": 1025, "phoneme_vocab_size": 732, "embedding_dim": 512, "hidden_dim": 512, "head": 16, "linear_units": 2048, "n_layer": 24, "dropout": 0, "EOS": 1024, "random_bert": 0},
            "inference": {"top_k": 15},
        }

    opt_dir = _opt_dir(spec)
    logs_s1_dir = opt_dir / f"logs_s1_{spec.version}"
    logs_s1_dir.mkdir(parents=True, exist_ok=True)
    save_weight_rel = GPT_WEIGHT_DIR_REL.get(spec.version, f"GPT_weights_{spec.version}")
    (spec.gsv_root / save_weight_rel).mkdir(parents=True, exist_ok=True)

    batch_size = spec.batch_size_gpt if spec.is_half else max(1, spec.batch_size_gpt // 2)
    data["train"]["precision"] = "16-mixed" if spec.is_half else "32"
    data["train"]["batch_size"] = int(batch_size)
    data["train"]["epochs"] = int(spec.gpt_epochs)
    data["train"]["save_every_n_epoch"] = _save_interval(spec.gpt_epochs, spec.save_every_epoch)
    data["train"]["if_save_every_weights"] = bool(spec.if_save_every_weights)
    data["train"]["if_save_latest"] = bool(spec.if_save_latest)
    data["train"]["if_dpo"] = bool(spec.if_dpo)
    data["train"]["half_weights_save_dir"] = save_weight_rel
    data["train"]["exp_name"] = spec.exp_name
    data["pretrained_s1"] = PRETRAINED_GPT_REL[spec.version]
    data["train_semantic_path"] = str(opt_dir / "6-name2semantic.tsv")
    data["train_phoneme_path"] = str(opt_dir / "2-name2text.txt")
    data["output_dir"] = str(logs_s1_dir)

    tmp_dir = spec.gsv_root / "TEMP"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_cfg = tmp_dir / f"studio_s1_{spec.job_id}.yaml"
    tmp_cfg.write_text(_dump_yaml_safe(data), encoding="utf-8")

    env = {
        "_CUDA_VISIBLE_DEVICES": spec.gpu_ids.replace("-", ","),
        "hz": "25hz",
    }
    return SubprocessStep(
        name=f"GPT-{spec.version} 语义自回归训练",
        cmd=[_python_exec(spec.gsv_root), "-s", "GPT_SoVITS/s1_train.py", "--config_file", str(tmp_cfg)],
        env=env,
        cwd=spec.gsv_root,
    )


def find_latest_trained_weights(gsv_root: Path, exp_name: str, version: str) -> Tuple[Optional[str], Optional[str]]:
    """Locate exported `(gpt_ckpt_rel, sovits_pth_rel)` for exp_name & version."""
    gpt_dir = gsv_root / GPT_WEIGHT_DIR_REL.get(version, f"GPT_weights_{version}")
    sovits_dir = gsv_root / SOVITS_WEIGHT_DIR_REL.get(version, f"SoVITS_weights_{version}")

    def _epoch_num(name: str) -> int:
        m = re.search(r"[-_]e(\d+)(?:_s\d+)?(?:_l\d+)?\.(?:ckpt|pth)$", name)
        return int(m.group(1)) if m else -1

    gpt_rel: Optional[str] = None
    if gpt_dir.is_dir():
        g_matches = [p for p in gpt_dir.glob(f"{exp_name}-e*.ckpt")
                     if p.is_file() and re.fullmatch(re.escape(exp_name) + r"-e\d+\.ckpt", p.name)]
        if g_matches:
            g_matches.sort(key=lambda p: (_epoch_num(p.name), p.stat().st_mtime), reverse=True)
            gpt_rel = g_matches[0].relative_to(gsv_root).as_posix()

    sovits_rel: Optional[str] = None
    if sovits_dir.is_dir():
        s_matches = [p for p in sovits_dir.glob(f"{exp_name}_e*.pth")
                     if p.is_file() and re.fullmatch(re.escape(exp_name) + r"_e\d+(?:_s\d+)?(?:_l\d+)?\.pth", p.name)]
        if s_matches:
            s_matches.sort(key=lambda p: (_epoch_num(p.name), p.stat().st_mtime), reverse=True)
            sovits_rel = s_matches[0].relative_to(gsv_root).as_posix()

    return gpt_rel, sovits_rel


def parse_training_progress(line: str, stage: str, total_epochs: int) -> Optional[float]:
    """Parse stage local progress [0.0..1.0] from s2_train.py or s1_train.py stdout."""
    if total_epochs <= 0:
        return None
    if stage == "train_sovits":
        match = _S2_EPOCH_RE.search(line)
        first_epoch = 1
    elif stage == "train_gpt":
        match = _S1_EPOCH_RE.search(line)
        first_epoch = 0  # Lightning numbers epochs from zero.
    else:
        return None
    if not match:
        return None
    epoch, percent, completed = match.groups()
    if completed is not None:
        progress = int(completed)
    else:
        progress = int(epoch) - first_epoch + float(percent) / 100.0
    return min(1.0, max(0.0, progress / total_epochs))
