# -*- coding: utf-8 -*-
"""Isolated FastAPI micro-worker for IndexTTS-2 / IndexTTS-2.5 on port 9882."""

import argparse
import gc
import importlib
import inspect
import os
import sys
import tempfile
import threading
import traceback
import warnings
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["MODELSCOPE_OFFLINE"] = "1"
APP = FastAPI(title="VoiceForge IndexTTS-2 Worker", docs_url=None, redoc_url=None)


@APP.middleware("http")
async def internal_only(request, call_next):
    host = request.headers.get("host", "").lower()
    local_test = request.client and request.client.host == "testclient" and host == "testserver"
    if request.headers.get("origin") or (not local_test and host.split(":")[0] not in ("127.0.0.1", "localhost")):
        return JSONResponse(status_code=403, content={"message": "仅供本机引擎调用"})
    return await call_next(request)


_INFER_LOCK = threading.Lock()
_TTS_INSTANCE = None
_MODEL_DIR: Optional[Path] = None
_REPO_DIR: Optional[Path] = None


class IndexTTSRequest(BaseModel):
    spk_audio_prompt: str
    text: str
    lang: str = "ZH"
    emo_mode: str = "same"  # same | audio | vector | text
    emo_audio_prompt: Optional[str] = None
    emo_alpha: float = 0.8
    emo_vector: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    emo_text: str = ""
    speed_factor: float = 1.0


def _index_module():
    """Keep a broken 2.5 dependency from silently selecting the 2.0 downloader."""
    try:
        return importlib.import_module("indextts.infer_v2_5")
    except ModuleNotFoundError as exc:
        if exc.name != "indextts.infer_v2_5":
            raise
        return importlib.import_module("indextts.infer_v2")


def _ensure_loaded():
    global _TTS_INSTANCE
    if _TTS_INSTANCE is not None:
        return _TTS_INSTANCE
    if _REPO_DIR is not None and str(_REPO_DIR) not in sys.path:
        sys.path.insert(0, str(_REPO_DIR))
    if _MODEL_DIR is None:
        raise RuntimeError("IndexTTS-2 model_dir is not configured")

    # The 2.5 loader can call ensure_models_available if these resources disappear
    # between preflight and the lazy first request, or the worker is run directly.
    if _REPO_DIR is not None and (_REPO_DIR / "indextts" / "infer_v2_5.py").is_file():
        for rel in ("w2v-bert-2.0/model.safetensors", "campplus_cn_common.bin",
                    "bigvgan/bigvgan_generator.pt"):
            asset = _MODEL_DIR / "hf_cache" / rel
            if not asset.is_file() or not asset.stat().st_size:
                raise FileNotFoundError(f"IndexTTS-2.5 缺少离线文件 hf_cache/{rel}")

    import torch  # type: ignore

    use_cuda = torch.cuda.is_available()
    use_bf16 = bool(use_cuda and torch.cuda.get_device_capability()[0] >= 8
                    and torch.cuda.is_bf16_supported())
    cls = _index_module().IndexTTS2

    cfg_path = str(_MODEL_DIR / "config.yaml")
    params = inspect.signature(cls).parameters
    options = {"use_bf16": use_bf16, "use_cuda_kernel": False, "use_qwen_emo": False}
    if "use_bf16" not in params:
        options["use_fp16"] = bool(use_cuda and torch.cuda.get_device_capability()[0] >= 8)
    _TTS_INSTANCE = cls(cfg_path=cfg_path, model_dir=str(_MODEL_DIR),
                        **{k: v for k, v in options.items() if k in params})
    return _TTS_INSTANCE


def _ensure_qwen_emo(tts) -> None:
    if getattr(tts, "qwen_emo", None) is not None:
        return
    QwenEmotion = _index_module().QwenEmotion

    qwen_dir = os.path.join(tts.model_dir, tts.cfg.qwen_emo_path)
    if not Path(qwen_dir).is_dir():
        raise FileNotFoundError("缺少本地 Qwen 情绪模型")
    tts.qwen_emo = QwenEmotion(qwen_dir)


def _release_unused_emotion_model(tts) -> None:
    """Drop the optional text classifier on the first request for a different mode."""
    if getattr(tts, "qwen_emo", None) is None:
        return
    tts.qwen_emo = None
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@APP.get("/health")
def health():
    return {
        "ok": True,
        "loaded": _TTS_INSTANCE is not None,
        "model_dir": str(_MODEL_DIR) if _MODEL_DIR else "",
    }


@APP.post("/unload")
def unload():
    global _TTS_INSTANCE
    with _INFER_LOCK:
        if _TTS_INSTANCE is not None:
            _TTS_INSTANCE = None
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return {"ok": True}


@APP.post("/synthesize")
def synthesize(req: IndexTTSRequest):
    if (not req.text.strip() or req.emo_mode not in ("same", "audio", "vector", "text")
            or not 0 < req.speed_factor <= 5 or not 0 <= req.emo_alpha <= 1
            or len(req.emo_vector) != 8 or not all(0 <= x <= 1 for x in req.emo_vector)
            or (req.emo_mode == "audio" and not req.emo_audio_prompt)):
        return JSONResponse(status_code=400, content={"message": "无效的台词、语速或情绪参数"})
    out_wav: Optional[str] = None
    try:
        with _INFER_LOCK:
            tts = _ensure_loaded()
            if req.emo_mode != "text":
                _release_unused_emotion_model(tts)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                out_wav = tf.name

            kwargs = {
                "spk_audio_prompt": req.spk_audio_prompt,
                "text": req.text,
                "output_path": out_wav,
            }
            # 2.5 requires a language even when the caller requests automatic mode.
            kwargs["lang"] = req.lang.upper() if req.lang and req.lang.lower() != "auto" else "ZH"

            if req.emo_mode == "audio" and req.emo_audio_prompt:
                kwargs["emo_audio_prompt"] = req.emo_audio_prompt
                kwargs["emo_alpha"] = float(req.emo_alpha)
            elif req.emo_mode == "vector" and req.emo_vector:
                kwargs["emo_vector"] = [float(x) for x in req.emo_vector[:8]]
                kwargs["emo_alpha"] = float(req.emo_alpha)
            elif req.emo_mode == "text":
                _ensure_qwen_emo(tts)
                kwargs["use_emo_text"] = True
                if req.emo_text:
                    kwargs["emo_text"] = req.emo_text
                kwargs["emo_alpha"] = float(req.emo_alpha)

            if req.speed_factor > 0 and abs(req.speed_factor - 1.0) > 1e-3:
                kwargs["duration_factor"] = round(max(0.5, min(2.0, 1.0 / float(req.speed_factor))), 3)

            params = inspect.signature(tts.infer).parameters
            for key in ("duration_factor", "lang"):
                if key not in params:
                    kwargs.pop(key, None)
            import torch
            with torch.no_grad(), warnings.catch_warnings():
                # Upstream otherwise returns a truncated file as a successful request.
                warnings.filterwarnings("error", message=".*generation stopped due to exceeding .*max_mel_tokens",
                                        category=RuntimeWarning)
                try:
                    tts.infer(**kwargs)
                except RuntimeWarning as exc:
                    if "max_mel_tokens" not in str(exc):
                        raise
                    raise RuntimeError("IndexTTS 达到生成长度上限，请缩短当前语句后重试") from exc
            data = Path(out_wav).read_bytes()
            if len(data) <= 44 or data[:4] != b"RIFF":
                raise RuntimeError("IndexTTS 未生成有效的 WAV 音频")
        return Response(content=data, media_type="audio/wav")
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": str(exc)})
    finally:
        if out_wav:
            Path(out_wav).unlink(missing_ok=True)


def main() -> None:
    global _MODEL_DIR, _REPO_DIR
    parser = argparse.ArgumentParser(description="IndexTTS-2 Worker Server")
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost"])
    parser.add_argument("--port", type=int, default=9882)
    args = parser.parse_args()

    _REPO_DIR = Path(args.repo_dir).resolve()
    _MODEL_DIR = Path(args.model_dir).resolve()
    os.chdir(str(_REPO_DIR))
    uvicorn.run(APP, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
