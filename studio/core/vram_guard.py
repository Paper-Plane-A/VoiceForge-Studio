# -*- coding: utf-8 -*-
"""GPU hardware probe and safe VRAM training profile recommender."""

import re
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional


_GPU_CACHE_LOCK = threading.Lock()
_GPU_CACHE_VALUE: Optional["GpuHardwareInfo"] = None
_GPU_CACHE_TS: float = 0.0
_GPU_CACHE_TTL_SEC: float = 60.0


@dataclass
class GpuHardwareInfo:
    has_gpu: bool
    gpu_name: str
    vram_gb: float
    sm_version: float = 0.0


@dataclass
class TrainingRecommendProfile:
    batch_size_sovits: int
    batch_size_gpt: int
    is_half: bool
    grad_ckpt: bool
    tier_label: str
    warning: str = ""


def parse_nvidia_smi_output(raw_output: str) -> Optional[GpuHardwareInfo]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits`."""
    if not raw_output:
        return None
    for line in raw_output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        try:
            mem_mib = float(parts[1])
        except ValueError:
            mem_mib = 0.0
        sm = 0.0
        if len(parts) >= 3:
            try:
                sm = float(parts[2])
            except ValueError:
                sm = 0.0
        if mem_mib <= 0:
            continue
        if sm == 0.0 and name:
            # Reasonable fallback inference for common RTX cards
            if re.search(r"RTX\s*50\d{2}", name, re.I):
                sm = 12.0
            elif re.search(r"RTX\s*40\d{2}", name, re.I):
                sm = 8.9
            elif re.search(r"RTX\s*30\d{2}", name, re.I):
                sm = 8.6
            elif re.search(r"RTX\s*20\d{2}", name, re.I):
                sm = 7.5
            elif re.search(r"GTX\s*16\d{2}", name, re.I):
                sm = 7.5
            elif re.search(r"GTX\s*10\d{2}", name, re.I):
                sm = 6.1
        return GpuHardwareInfo(
            has_gpu=True,
            gpu_name=name,
            vram_gb=round(mem_mib / 1024.0, 2),
            sm_version=sm,
        )
    return None


def clear_gpu_probe_cache() -> None:
    """Clear the cached GPU hardware probe result."""
    global _GPU_CACHE_VALUE, _GPU_CACHE_TS
    with _GPU_CACHE_LOCK:
        _GPU_CACHE_VALUE = None
        _GPU_CACHE_TS = 0.0


def probe_gpu_fast(force_refresh: bool = False) -> GpuHardwareInfo:
    """Fast GPU probe via nvidia-smi (cached for 60s) without importing torch inside the web process."""
    global _GPU_CACHE_VALUE, _GPU_CACHE_TS
    now = time.monotonic()
    with _GPU_CACHE_LOCK:
        if (
            not force_refresh
            and _GPU_CACHE_VALUE is not None
            and (now - _GPU_CACHE_TS) < _GPU_CACHE_TTL_SEC
        ):
            return _GPU_CACHE_VALUE

    result = GpuHardwareInfo(has_gpu=False, gpu_name="CPU (No CUDA GPU detected)", vram_gb=0.0, sm_version=0.0)
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
        )
        if proc.returncode != 0:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=4)
        if proc.returncode == 0:
            parsed = parse_nvidia_smi_output(proc.stdout)
            if parsed is not None:
                result = parsed
    except Exception:
        pass

    with _GPU_CACHE_LOCK:
        _GPU_CACHE_VALUE = result
        _GPU_CACHE_TS = time.monotonic()
    return result


def recommend_profile(vram_gb: float, sm_version: float = 8.6, gpu_name: str = "") -> TrainingRecommendProfile:
    """Recommend safe batch sizes & precision matching GPT-SoVITS config.py rules."""
    if vram_gb <= 0.0:
        return TrainingRecommendProfile(
            batch_size_sovits=2,
            batch_size_gpt=2,
            is_half=False,
            grad_ckpt=True,
            tier_label="CPU Fallback",
            warning="未检测到 NVIDIA 显卡，将回退至 CPU 模式，训练速度会较慢。",
        )

    is_16_series = bool(re.search(r"16\d{2}", gpu_name)) and (abs(sm_version - 7.5) < 0.05)
    no_half = (sm_version > 0.0 and sm_version <= 6.1) or is_16_series
    is_half = not no_half and sm_version > 0

    if vram_gb < 4.5:
        return TrainingRecommendProfile(
            batch_size_sovits=1,
            batch_size_gpt=1,
            is_half=False,
            grad_ckpt=True,
            tier_label="<4.5GB Ultra-Low VRAM",
            warning="显存小于 4.5GB，建议仅使用「一句话免训练克隆」或降低 batch_size。",
        )
    if vram_gb <= 6.5:
        return TrainingRecommendProfile(
            batch_size_sovits=2,
            batch_size_gpt=2,
            is_half=is_half,
            grad_ckpt=True,
            tier_label="6GB Entry",
            warning="已自动开启梯度检查点(grad_ckpt)与小批次防爆显存配置。",
        )
    if vram_gb <= 8.5:
        return TrainingRecommendProfile(
            batch_size_sovits=4,
            batch_size_gpt=4,
            is_half=is_half,
            grad_ckpt=True if no_half else False,
            tier_label="8GB Standard",
            warning="GTX 16 系/旧架构已自动切换 FP32 防 NaN。" if no_half else "",
        )
    if vram_gb <= 12.5:
        return TrainingRecommendProfile(
            batch_size_sovits=6,
            batch_size_gpt=6,
            is_half=is_half,
            grad_ckpt=False,
            tier_label="12GB Sweet-Spot",
        )
    if vram_gb <= 16.5:
        return TrainingRecommendProfile(
            batch_size_sovits=8,
            batch_size_gpt=8,
            is_half=is_half,
            grad_ckpt=False,
            tier_label="16GB High-Performance",
        )
    return TrainingRecommendProfile(
        batch_size_sovits=12,
        batch_size_gpt=12,
        is_half=is_half,
        grad_ckpt=False,
        tier_label="24GB+ Workstation",
    )


def get_full_gpu_dict() -> Dict[str, Any]:
    hw = probe_gpu_fast()
    rec = recommend_profile(hw.vram_gb, hw.sm_version, hw.gpu_name)
    return {
        "has_gpu": hw.has_gpu,
        "gpu_name": hw.gpu_name,
        "vram_gb": hw.vram_gb,
        "sm_version": hw.sm_version,
        "tier_label": rec.tier_label,
        "batch_size_sovits": rec.batch_size_sovits,
        "batch_size_gpt": rec.batch_size_gpt,
        "is_half": rec.is_half,
        "grad_ckpt": rec.grad_ckpt,
        "warning": rec.warning,
    }
