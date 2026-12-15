# -*- coding: utf-8 -*-
"""Offline-first FunASR emotion2vec+ worker executed inside GPT-SoVITS runtime."""

import argparse
import gc
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

import torch


def _has_emotion_model(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    return any(p.is_file() and p.stat().st_size > 0 for ext in ("*.pt", "*.bin") for p in folder.glob(ext))


def _resolve_emotion_model_dir(gsv_root: Path, model_size: str) -> str:
    size = "base" if model_size == "base" else "large"
    studio_models = Path(__file__).resolve().parent.parent.parent / "models"
    studio_dir = studio_models / f"emotion2vec_plus_{size}"
    if _has_emotion_model(studio_dir):
        return str(studio_dir)

    gsv_dir = gsv_root / "tools" / "asr" / "models" / f"emotion2vec_plus_{size}"
    if _has_emotion_model(gsv_dir):
        return str(gsv_dir)

    # Prefer local offline large model even if base was requested, to avoid unexpected downloads
    if size == "base":
        studio_large = studio_models / "emotion2vec_plus_large"
        if _has_emotion_model(studio_large):
            return str(studio_large)
        gsv_large = gsv_root / "tools" / "asr" / "models" / "emotion2vec_plus_large"
        if _has_emotion_model(gsv_large):
            return str(gsv_large)

    raise FileNotFoundError(f"未找到离线 emotion2vec+ 权重，请检查 {studio_dir}")


def _normalize_label(raw_label: str) -> str:
    low = (raw_label or "").strip().lower()
    if "happy" in low or "开心" in low or "高兴" in low or "喜" in low:
        return "happy"
    if "angry" in low or "生气" in low or "愤怒" in low or "怒" in low:
        return "angry"
    if "sad" in low or "难过" in low or "悲伤" in low or "哀" in low:
        return "sad"
    if "surprised" in low or "吃惊" in low or "惊讶" in low:
        return "surprised"
    if "fearful" in low or "fear" in low or "恐惧" in low or "害怕" in low:
        return "fearful"
    if "disgusted" in low or "disgust" in low or "厌恶" in low:
        return "disgusted"
    if "neutral" in low or "中立" in low or "平静" in low:
        return "neutral"
    return "other"


def analyze_manifest(
    gsv_root: Path,
    manifest_in: Path,
    output_json: Path,
    model_size: str = "large",
    device: str = "auto",
) -> None:
    os.chdir(str(gsv_root))
    items: List[Dict[str, str]] = json.loads(manifest_in.read_text(encoding="utf-8"))
    if not items:
        output_json.write_text("{}", encoding="utf-8")
        return

    from funasr import AutoModel  # type: ignore

    model_dir = _resolve_emotion_model_dir(gsv_root, model_size)
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(f"[Emotion] 加载 emotion2vec+ ({model_size}) 于 {device}...", flush=True)
    model = AutoModel(model=model_dir, device=device, disable_update=True)
    results: Dict[str, Dict[str, Any]] = {}
    try:
        total = len(items)
        for idx, item in enumerate(items, start=1):
            item_id = str(item["id"])
            wav_path = str(item["path"])
            try:
                res = model.generate(
                    input=wav_path,
                    granularity="utterance",
                    extract_embedding=False,
                )
                if not res:
                    continue
                labels = res[0].get("labels", [])
                scores = res[0].get("scores", [])
                score_map: Dict[str, float] = {}
                for lb, sc in zip(labels, scores):
                    norm_k = _normalize_label(str(lb))
                    val = float(sc)
                    if norm_k not in score_map or val > score_map[norm_k]:
                        score_map[norm_k] = round(val, 4)

                # Ignore <unk>/other if a concrete emotion is very close, otherwise pick argmax
                best_k = "other"
                best_s = -1.0
                for k, s in score_map.items():
                    if s > best_s:
                        best_k = k
                        best_s = s
                results[item_id] = {
                    "emotion_key": best_k,
                    "confidence": round(max(0.0, best_s), 4),
                    "all_scores": score_map,
                }
            except Exception as exc:
                print(f"[Emotion] 片段 {item_id} 分析失败: {exc}", flush=True)
            if idx % 20 == 0 or idx == total:
                print(f"[Emotion] 情绪识别进度: {idx}/{total}", flush=True)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not results:
        raise RuntimeError("所有片段情绪识别失败，请检查模型和音频。")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Emotion] 已完成 {len(results)}/{len(items)} 条语音情绪识别", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="FunASR emotion2vec+ Offline Worker")
    parser.add_argument("--gsv-root", required=True)
    parser.add_argument("--manifest-in", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--model-size", default="large", choices=["large", "base"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    try:
        analyze_manifest(
            gsv_root=Path(args.gsv_root).resolve(),
            manifest_in=Path(args.manifest_in).resolve(),
            output_json=Path(args.output_json).resolve(),
            model_size=args.model_size,
            device=args.device,
        )
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
