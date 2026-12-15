# -*- coding: utf-8 -*-
"""Headless UVR5 vocal separation and de-reverb worker executed inside GPT-SoVITS runtime."""

import argparse
import gc
import os
import shutil
import subprocess
import sys
import traceback
import tempfile
import re
from pathlib import Path
from typing import Optional

import torch


def _setup_sys_path(gsv_root: Path) -> None:
    for rel in ("", "tools", "tools/uvr5"):
        p = str((gsv_root / rel).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)


def _ensure_stereo_44k(input_path: Path, tmp_wav: Path) -> Path:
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
        "2",
        "-ar",
        "44100",
        str(tmp_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    if proc.returncode != 0 or not tmp_wav.is_file():
        raise RuntimeError(f"FFmpeg 44.1kHz conversion failed: {proc.stderr[-300:]}")
    return tmp_wav


def _pick_latest_audio(folder: Path, exclude_names: Optional[set] = None) -> Optional[Path]:
    exclude = exclude_names or set()
    candidates = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in (".wav", ".flac", ".mp3") and p.name not in exclude
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _run_uvr_step(
    model_name: str,
    input_wav: Path,
    vocal_dir: Path,
    ins_dir: Path,
    weight_root: Path,
    device: str,
    is_half: bool,
    agg: int = 10,
) -> Path:
    from bsroformer import Roformer_Loader  # type: ignore
    from mdxnet import MDXNetDereverb  # type: ignore
    from vr import AudioPre, AudioPreDeEcho  # type: ignore

    vocal_dir.mkdir(parents=True, exist_ok=True)
    ins_dir.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in vocal_dir.iterdir() if p.is_file()}

    is_hp3 = "HP3" in model_name
    pre_fun = None
    try:
        if model_name == "onnx_dereverb_By_FoxJoy":
            pre_fun = MDXNetDereverb(15)
        elif "roformer" in model_name.lower():
            ckpt = weight_root / f"{model_name}.ckpt"
            cfg = weight_root / f"{model_name}.yaml"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing RoFormer checkpoint: {ckpt}")
            pre_fun = Roformer_Loader(
                model_path=str(ckpt),
                config_path=str(cfg),
                device=device,
                is_half=is_half,
            )
        else:
            pth = weight_root / f"{model_name}.pth"
            if not pth.is_file():
                raise FileNotFoundError(f"Missing UVR5 weight: {pth}")
            cls = AudioPreDeEcho if "DeEcho" in model_name else AudioPre
            pre_fun = cls(
                agg=int(agg),
                model_path=str(pth),
                device=device,
                is_half=is_half,
            )

        pre_fun._path_audio_(str(input_wav), str(ins_dir), str(vocal_dir), "wav", is_hp3)
        out = _pick_latest_audio(vocal_dir, exclude_names=before) or _pick_latest_audio(vocal_dir)
        if out is None:
            raise RuntimeError(f"UVR5 step {model_name} produced no output file in {vocal_dir}")
        return out
    finally:
        try:
            if pre_fun is not None:
                if model_name == "onnx_dereverb_By_FoxJoy":
                    del pre_fun.pred.model
                    del pre_fun.pred.model_
                else:
                    del pre_fun.model
                del pre_fun
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_uvr5(
    gsv_root: Path,
    input_path: Path,
    output_wav: Path,
    vocal_model: str = "model_bs_roformer_ep_317_sdr_12.9755",
    dereverb_model: str = "",
    device: str = "auto",
    is_half: bool = True,
) -> Path:
    for model in (vocal_model, dereverb_model):
        if model and not re.fullmatch(r"[\w-][\w .-]{0,119}", model):
            raise ValueError("无效的 UVR5 模型名称")
    os.chdir(str(gsv_root))
    _setup_sys_path(gsv_root)
    weight_root = gsv_root / "tools" / "uvr5" / "uvr5_weights"

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        is_half = False

    # The bundled Roformer_Loader supplies defaults for known model families.
    if "roformer" in vocal_model.lower():
        ckpt = weight_root / f"{vocal_model}.ckpt"
        yaml_cfg = weight_root / f"{vocal_model}.yaml"
        known = any(tag in vocal_model.lower() for tag in (
            "bs_roformer", "bsroformer", "mel_band_roformer", "melbandroformer"))
        if not ckpt.is_file() or (not known and not yaml_cfg.is_file()):
            for fallback in ("HP5_only_main_vocal", "HP2_all_vocals"):
                if (weight_root / f"{fallback}.pth").is_file():
                    print(f"[UVR5] {vocal_model} 缺少配置或权重，自动平滑切换为 {fallback}")
                    vocal_model = fallback
                    break

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="vf_uvr_", dir=str(output_wav.parent)))
    try:
        stereo_in = _ensure_stereo_44k(input_path, work_dir / "input_44k.wav")
        vocal_step1 = _run_uvr_step(
            model_name=vocal_model,
            input_wav=stereo_in,
            vocal_dir=work_dir / "step1_vocal",
            ins_dir=work_dir / "step1_ins",
            weight_root=weight_root,
            device=device,
            is_half=is_half,
        )
        final_src = vocal_step1
        if dereverb_model:
            reformatted = _ensure_stereo_44k(vocal_step1, work_dir / "step2_in.wav")
            final_src = _run_uvr_step(
                model_name=dereverb_model,
                input_wav=reformatted,
                vocal_dir=work_dir / "step2_vocal",
                ins_dir=work_dir / "step2_ins",
                weight_root=weight_root,
                device=device,
                is_half=is_half,
            )

        output_wav.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file",
            "-i",
            str(final_src),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            "32000",
            str(output_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        if proc.returncode != 0 or not output_wav.is_file():
            raise RuntimeError(f"FFmpeg 32kHz final export failed: {proc.stderr[-300:]}")
        print(f"[UVR5] 干声分离完成 -> {output_wav}")
        return output_wav
    finally:
        shutil.rmtree(str(work_dir), ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Headless UVR5 Worker")
    parser.add_argument("--gsv-root", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-wav", required=True)
    parser.add_argument("--vocal-model", default="model_bs_roformer_ep_317_sdr_12.9755")
    parser.add_argument("--dereverb-model", default="")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--is-half", default="true")
    args = parser.parse_args()

    try:
        run_uvr5(
            gsv_root=Path(args.gsv_root).resolve(),
            input_path=Path(args.input).resolve(),
            output_wav=Path(args.output_wav).resolve(),
            vocal_model=args.vocal_model,
            dereverb_model=args.dereverb_model,
            device=args.device,
            is_half=args.is_half.lower() in ("1", "true", "yes"),
        )
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
