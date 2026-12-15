# -*- coding: utf-8 -*-
"""Unified inference engine lifecycle manager (GPT-SoVITS api_v2 + IndexTTS-2) & batch ZIP exporter."""

import io
import json
import os
import re
import subprocess
import tempfile
import threading
import socket
from contextlib import contextmanager
from functools import wraps
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from studio.config import StudioSettings, resolve_portable_path
from studio.core.env_bootstrap import (
    build_gsv_subprocess_env,
    check_indextts2_installed,
    check_gsv_offline_assets,
    find_indextts2_model_dir,
    find_indextts2_python,
    find_runtime_python,
    sync_users_pth,
)
from studio.core.srt_utils import SrtEntry, format_srt, normalize_lang_code, to_infer_lang
from studio.core.synthesis_audio import pcm_data, synthesize_parts
from studio.core.training_builder import PRETRAINED_GPT_REL, PRETRAINED_SOVITS_REL
from studio.core.vram_guard import get_full_gpu_dict
from studio.core.voice_library import generate_tts_infer_yaml
from studio.core.process_io import stop_process, stream_process
from studio.models import BatchSynthesizeRequest, EngineStatusResponse, SynthesizeRequest, VoiceProfile


class SynthesisCancelled(Exception):
    pass


def _check_cancelled(cancel: Optional[threading.Event]) -> None:
    if cancel is not None and cancel.is_set():
        raise SynthesisCancelled("客户端已断开，停止生成后续音频。")


class EngineBusyError(RuntimeError):
    pass


def _serialized(fn):
    @wraps(fn)
    def run(self, *args, **kwargs):
        with self.exclusive():
            return fn(self, *args, **kwargs)
    return run


class _LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _LocalOnly())


def _extract_http_error_detail(body: bytes) -> str:
    txt = body.decode("utf-8", errors="replace").strip()
    if not txt:
        return ""
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            msg = parsed.get("message") or parsed.get("detail") or parsed.get("error")
            if msg:
                return str(msg)[:400]
    except Exception:
        pass
    return txt[:400]


def _http_get_json(url: str, timeout: float = 3.0) -> Tuple[int, bytes]:
    req = urllib.request.Request(url, method="GET")
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except Exception:
            body = str(exc).encode("utf-8", errors="replace")
        return exc.code, body


def _http_post_json(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> Tuple[int, bytes]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    deadline = time.monotonic() + timeout
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            # A socket timeout is per read. Do not let a trickling response
            # extend a single fragment indefinitely or allocate an unbounded blob.
            out = io.BytesIO()
            while True:
                chunk = resp.read1(256 * 1024)
                if time.monotonic() >= deadline:
                    raise TimeoutError("推理超时")
                if not chunk:
                    return resp.status, out.getvalue()
                if out.tell() + len(chunk) > 64 * 1024 * 1024:
                    raise RuntimeError("推理服务返回的单段音频异常过大")
                out.write(chunk)
    except urllib.error.HTTPError as exc:
        with exc:
            try:
                err_body = exc.read(65536)
            except Exception:
                err_body = str(exc).encode("utf-8", errors="replace")
        return exc.code, err_body
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (socket.timeout, TimeoutError)):
            raise TimeoutError("连接推理服务超时") from exc
        raise RuntimeError(f"无法连接推理服务，{exc.reason}") from exc
    except socket.timeout as exc:
        # In Python 3.9 socket.timeout is distinct from TimeoutError.
        raise TimeoutError("等待推理服务响应超时") from exc


class EngineManager:
    """Orchestrates mutually exclusive GPT-SoVITS api_v2 and IndexTTS-2 inference workers."""

    def __init__(self, settings: StudioSettings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._gsv_proc: Optional[subprocess.Popen] = None
        self._gsv_temp = None
        self._loaded_voice_key: str = ""
        self._loaded_gpt_rel: str = ""
        self._loaded_sovits_rel: str = ""

        self._idx_proc: Optional[subprocess.Popen] = None
        self._idx_temp = None

    @contextmanager
    def exclusive(self):
        # Do not occupy all HTTP worker threads waiting for an hours-long training job.
        if not self._lock.acquire(blocking=False):
            raise EngineBusyError("训练、推理或识别任务正在使用引擎，请稍后重试。")
        try:
            yield
        finally:
            self._lock.release()

    @staticmethod
    def _check_port(port: int) -> None:
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                raise EngineBusyError(f"端口 {port} 正被其他程序占用，请检查已有服务。") from exc

    def _prepare_worker_port(self, port: int, other_port: int, stop_other: Callable[[], None]) -> None:
        # Do not evict a healthy model when the destination port is occupied.
        # Deliberately shared ports can only be probed after the other worker exits.
        if port != other_port:
            self._check_port(port)
        stop_other()
        if port == other_port:
            self._check_port(port)

    def _is_gsv_alive(self) -> bool:
        try:
            # api_v2 returns 400 on /control without command, or 200 on openapi.json
            code, _ = _http_get_json(f"http://127.0.0.1:{self.settings.gsv_api_port}/openapi.json", timeout=1.5)
            return code == 200
        except Exception:
            return False

    def _is_indextts_alive(self) -> bool:
        try:
            code, _ = _http_get_json(f"http://127.0.0.1:{self.settings.indextts2_port}/health", timeout=1.5)
            return code == 200
        except Exception:
            return False

    def status(self) -> EngineStatusResponse:
        gsv, idx = self._gsv_proc, self._idx_proc
        gsv_up = bool(gsv and gsv.poll() is None and self._is_gsv_alive())
        idx_installed = check_indextts2_installed(self.settings.indextts2_dir)
        idx_up = bool(idx and idx.poll() is None and self._is_indextts_alive())
        active = "none"
        if gsv_up and idx_up:
            active = "both"
        elif gsv_up:
            active = "gsv"
        elif idx_up:
            active = "indextts2"

        model_ver = ""
        if self.settings.indextts2_dir:
            mf = self.settings.indextts2_dir / "install_manifest.json"
            if mf.is_file():
                try:
                    model_ver = json.loads(mf.read_text(encoding="utf-8")).get("model_version", "")
                except Exception:
                    pass

        return EngineStatusResponse(
            active_engine=active,
            gsv_running=gsv_up,
            gsv_port=self.settings.gsv_api_port,
            gsv_loaded_voice=self._loaded_voice_key if gsv_up else "",
            indextts2_installed=idx_installed,
            indextts2_running=idx_up,
            indextts2_port=self.settings.indextts2_port,
            indextts2_model_version=model_ver,
            indextts2_source_dir=str(self.settings.indextts2_dir or ""),
        )

    @_serialized
    def stop_gsv(self) -> None:
        if self._gsv_proc is not None:
            stop_process(self._gsv_proc)
            self._gsv_proc = None
        self._loaded_voice_key = ""
        self._loaded_gpt_rel = ""
        self._loaded_sovits_rel = ""
        if self._gsv_temp is not None:
            self._gsv_temp.cleanup()
            self._gsv_temp = None

    @_serialized
    def stop_indextts2(self) -> None:
        if self._idx_proc is not None:
            stop_process(self._idx_proc)
            self._idx_proc = None
        if self._idx_temp is not None:
            self._idx_temp.cleanup()
            self._idx_temp = None

    @_serialized
    def unload_all(self) -> None:
        try:
            self.stop_gsv()
        finally:
            self.stop_indextts2()

    def shutdown(self) -> None:
        # A cancelled runner may still be reaping its last child when lifespan ends.
        if self._lock.acquire(timeout=5):
            try:
                self.unload_all()
            finally:
                self._lock.release()

    def _wait_ready(self, proc, ready, log_path, timeout, label):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                with log_path.open("rb") as log:
                    log.seek(max(0, log_path.stat().st_size - 4000))
                    tail = log.read().decode("utf-8", "replace")[-1200:]
                raise RuntimeError(f"{label} 启动失败:\n{tail}")
            if ready() and proc.poll() is None:
                return
            time.sleep(0.5)
        raise TimeoutError(f"等待 {label} 就绪超时 ({timeout}s)。")

    def _ensure_gsv_worker(self, voice: VoiceProfile) -> None:
        gsv = self.settings.gsv_root
        if gsv is None or not gsv.is_dir():
            raise RuntimeError("未检测到 GPT-SoVITS 整合包目录，无法启动推理服务。")

        # Upstream substitutes a default model if a configured path is missing.
        # Reject that case before unloading a working engine or caching the voice.
        for key in (voice.gpt_weight, voice.sovits_weight):
            path = resolve_portable_path(key, gsv)
            if not key or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"指定的音色权重缺失或为空：{key}")
        check_gsv_offline_assets(gsv)
        if self._gsv_proc is not None:
            if self._gsv_proc.poll() is None and self._is_gsv_alive():
                self.stop_indextts2()
                return
            self.stop_gsv()
        if not (gsv / "api_v2.py").is_file():
            raise RuntimeError("未找到 GPT-SoVITS 推理入口 api_v2.py。")
        py_exec = find_runtime_python(gsv)
        if not py_exec:
            raise RuntimeError("未找到 GPT-SoVITS Python 运行时。")
        self._prepare_worker_port(self.settings.gsv_api_port, self.settings.indextts2_port, self.stop_indextts2)

        # Fresh worker process has no custom weights loaded yet
        self._loaded_voice_key = ""
        self._loaded_gpt_rel = ""
        self._loaded_sovits_rel = ""

        if gsv == self.settings.studio_root:
            sync_users_pth(gsv)

        # api_v2 saves its current weights back into this file on every switch.
        gpu = get_full_gpu_dict()
        self._gsv_temp = tempfile.TemporaryDirectory(prefix="vf_gsv_")
        try:
            cfg_rel = str(generate_tts_infer_yaml(
                gsv, voice, has_gpu=gpu["has_gpu"], is_half=gpu["is_half"],
                output_path=Path(self._gsv_temp.name) / "tts_infer.yaml"))

            cmd = [
                py_exec,
                "-B", "-u", "-s",
                "api_v2.py",
                "-c",
                cfg_rel,
                "-a",
                "127.0.0.1",
                "-p",
                str(self.settings.gsv_api_port),
            ]
            env = build_gsv_subprocess_env(gsv, temp_dir=Path(self._gsv_temp.name))
            log_path = (self.settings.data_dir or self.settings.studio_root) / "gsv_api_worker.log"
            with open(log_path, "w", encoding="utf-8", errors="replace") as log_fh:
                self._gsv_proc = subprocess.Popen(
                    cmd,
                    cwd=str(gsv),
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )

            self._wait_ready(self._gsv_proc, self._is_gsv_alive, log_path, 150, "GPT-SoVITS api_v2.py")
            # api_v2 initializes both weights from the custom YAML before serving.
            # Reposting them on the first request loads a second copy on the GPU.
            self._loaded_gpt_rel = voice.gpt_weight
            self._loaded_sovits_rel = voice.sovits_weight
        except BaseException:
            self.stop_gsv()
            raise

    def _switch_gsv_weights(self, gpt_weight: str, sovits_weight: str) -> None:
        base_url = f"http://127.0.0.1:{self.settings.gsv_api_port}"
        if gpt_weight and gpt_weight != self._loaded_gpt_rel:
            q = urllib.parse.urlencode({"weights_path": gpt_weight})
            code, body = _http_get_json(f"{base_url}/set_gpt_weights?{q}", timeout=60.0)
            if code != 200:
                detail = _extract_http_error_detail(body)
                raise RuntimeError(f"切换 GPT 权重失败 (HTTP {code}): {detail}")
            self._loaded_gpt_rel = gpt_weight
        if sovits_weight and sovits_weight != self._loaded_sovits_rel:
            q = urllib.parse.urlencode({"weights_path": sovits_weight})
            code, body = _http_get_json(f"{base_url}/set_sovits_weights?{q}", timeout=60.0)
            if code != 200:
                detail = _extract_http_error_detail(body)
                raise RuntimeError(f"切换 SoVITS 权重失败 (HTTP {code}): {detail}")
            self._loaded_sovits_rel = sovits_weight

    @staticmethod
    def validate_gsv_reference(ref_path: Path) -> None:
        import soundfile as sf
        try:
            info = sf.info(str(ref_path))
        except Exception as exc:
            raise ValueError("无法读取参考音频，请检查文件格式") from exc
        if not 3 <= info.duration <= 10:
            raise ValueError(f"GPT-SoVITS 参考音频须为 3 至 10 秒，当前 {info.duration:.2f} 秒。")

    def synthesize_with_voice(self, voice: VoiceProfile, req: SynthesizeRequest,
                              cancel: Optional[threading.Event] = None) -> bytes:
        """Synthesize a single line using a trained/registered GPT-SoVITS voice."""
        gsv = self.settings.gsv_root
        if gsv is None:
            raise RuntimeError("未配置 GPT-SoVITS 整合包目录。")

        with self.exclusive():
            _check_cancelled(cancel)
            ref_path = resolve_portable_path(voice.ref_audio_path, self.settings.studio_root)
            if not ref_path.is_file():
                cand = gsv / voice.ref_audio_path
                if cand.is_file():
                    ref_path = cand
            if not ref_path.is_file():
                raise FileNotFoundError(f"找不到参考音频: {voice.ref_audio_path}")

            self.validate_gsv_reference(ref_path)
            if not voice.gpt_weight or not voice.sovits_weight:
                raise ValueError("音色缺少配对的 GPT / SoVITS 权重，请重新扫描或训练。")
            self._ensure_gsv_worker(voice)
            try:
                self._switch_gsv_weights(voice.gpt_weight, voice.sovits_weight)
            except Exception:
                self.stop_gsv()
                raise
            self._loaded_voice_key = voice.name
            aux_list: List[str] = []
            for p in voice.aux_ref_audio_paths:
                ap = resolve_portable_path(p, self.settings.studio_root)
                if not ap.is_file():
                    ap = resolve_portable_path(p, gsv)
                if ap.is_file():
                    aux_list.append(str(ap))

            prompt_lang = to_infer_lang(voice.ref_lang or voice.language)
            text_lang = req.text_lang if req.text_lang != "auto" else prompt_lang
            if text_lang in ("zh", "ja", "ko", "yue"):
                text_lang = to_infer_lang(text_lang)

            payload: Dict[str, Any] = {
                "text": req.text,
                "text_lang": text_lang,
                "ref_audio_path": str(ref_path),
                "aux_ref_audio_paths": aux_list,
                "prompt_text": voice.ref_text or "",
                "prompt_lang": prompt_lang,
                "top_k": req.top_k,
                "top_p": req.top_p,
                "temperature": req.temperature,
                "text_split_method": req.text_split_method,
                "batch_size": 1,
                "speed_factor": req.speed_factor,
                "repetition_penalty": req.repetition_penalty,
                "seed": req.seed,
                "parallel_infer": True,
                "split_bucket": True,
                "media_type": "wav",
                "streaming_mode": False,
            }
            return self._render_wav(f"http://127.0.0.1:{self.settings.gsv_api_port}/tts",
                                    payload, self.stop_gsv, cancel)

    @staticmethod
    def _render_wav(url: str, payload: Dict[str, Any], stop: Callable[[], None],
                    cancel: Optional[threading.Event] = None) -> bytes:
        def render(text: str) -> bytes:
            _check_cancelled(cancel)
            code, body = _http_post_json(url, dict(payload, text=text), timeout=180.0)
            if code != 200:
                detail = _extract_http_error_detail(body or b"")
                raise RuntimeError(f"推理服务返回 HTTP {code}，{detail}")
            return body

        try:
            return synthesize_parts(payload["text"], render)
        except (ValueError, SynthesisCancelled):
            # Invalid text or a cooperative stop does not invalidate the worker.
            raise
        except Exception:
            stop()
            raise

    @_serialized
    def batch_synthesize_to_zip(
        self,
        voice: VoiceProfile,
        req: BatchSynthesizeRequest,
        synth_fn: Optional[Callable[[VoiceProfile, SynthesizeRequest], bytes]] = None,
        output=None,
        cancel: Optional[threading.Event] = None,
    ) -> Tuple[bytes, List[Dict[str, Any]]]:
        """One complete WAV per nonempty input row, plus a contiguous subtitle timeline."""
        lines = [re.sub(r"[\r\n\t]+", " ", ln).strip() for ln in req.lines if ln.strip()]
        if not lines:
            raise ValueError("批量配音台词列表为空。")
        for number, line in enumerate(lines, 1):
            if len(line) > 10000 or not any(c.isalnum() for c in line):
                raise ValueError(f"第 {number} 句需要可朗读的文字，且不能超过 10000 个字符")

        reference = None
        if req.engine == "indextts2" and synth_fn is None:
            if not voice.ref_audio_path:
                raise ValueError("当前角色没有可用的参考音频")
            reference = resolve_portable_path(voice.ref_audio_path, self.settings.studio_root)
            if not reference.is_file() and self.settings.gsv_root:
                reference = resolve_portable_path(voice.ref_audio_path, self.settings.gsv_root)
            if not reference.is_file():
                raise ValueError("当前角色没有可用的参考音频")
        width = max(3, len(str(len(lines))))
        zip_buf = output if output is not None else io.BytesIO()
        manifest_rows: List[str] = []
        srt_entries: List[SrtEntry] = []
        items_meta: List[Dict[str, Any]] = []
        cursor_frames = 0
        audio_format = None

        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, line in enumerate(lines, start=1):
                _check_cancelled(cancel)
                single_req = SynthesizeRequest(
                    voice_id=req.voice_id,
                    text=line,
                    text_lang=req.text_lang,
                    speed_factor=req.speed_factor,
                    top_k=req.top_k,
                    top_p=req.top_p,
                    temperature=req.temperature,
                    repetition_penalty=req.repetition_penalty,
                    text_split_method=req.text_split_method,
                    seed=req.seed,
                )
                try:
                    if synth_fn is not None:
                        wav_bytes = synth_fn(voice, single_req)
                    elif reference is not None:
                        lang = voice.language if req.text_lang == "auto" else req.text_lang
                        wav_bytes = self.synthesize_zero_shot_indextts2(
                            reference, line, normalize_lang_code(lang), speed_factor=req.speed_factor, cancel=cancel,
                        )
                    else:
                        wav_bytes = self.synthesize_with_voice(voice, single_req, cancel=cancel)
                    _check_cancelled(cancel)
                    rate, channels, pcm = pcm_data(wav_bytes)
                    if audio_format is not None and audio_format != (rate, channels):
                        raise ValueError("采样率或声道数与前一句不一致")
                    audio_format = (rate, channels)
                except (SynthesisCancelled, EngineBusyError):
                    raise
                except TimeoutError as exc:
                    raise TimeoutError(f"第 {idx} 句处理超时，{exc}") from exc
                except ValueError as exc:
                    raise ValueError(f"第 {idx} 句处理失败，{exc}") from exc
                except RuntimeError as exc:
                    raise RuntimeError(f"第 {idx} 句处理失败，{exc}") from exc

                safe_snip = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "_", line)[:18].strip("_") or "line"
                wav_name = f"{idx:0{width}d}_{safe_snip}.wav"
                zf.writestr(wav_name, wav_bytes)
                frames = len(pcm) // (2 * channels)
                del pcm, wav_bytes
                dur = frames / rate
                end_frame = cursor_frames + frames
                srt_entries.append(SrtEntry(index=idx, start_sec=cursor_frames / rate,
                                            end_sec=end_frame / rate, text=line))
                cursor_frames = end_frame
                manifest_rows.append(f"{wav_name}\t{line}\t{dur:.3f}s")
                items_meta.append({"index": idx, "filename": wav_name, "text": line, "duration": round(dur, 2)})

            zf.writestr("manifest.txt", "\n".join(manifest_rows) + "\n")
            zf.writestr("dubbing_subtitles.srt", format_srt(srt_entries))

        return (zip_buf.getvalue() if output is None else b""), items_meta

    def synthesize_zero_shot_gsv(
        self,
        version: str,
        ref_audio_path: Path,
        prompt_text: str,
        prompt_lang: str,
        target_text: str,
        target_lang: str,
        speed_factor: float = 1.0,
        temperature: float = 1.0,
        cancel: Optional[threading.Event] = None,
    ) -> bytes:
        """Ultra-short zero-shot cloning via built-in GPT-SoVITS v2Pro / v2ProPlus pretrained weights."""
        if version not in PRETRAINED_SOVITS_REL:
            version = "v2Pro"
        pseudo_voice = VoiceProfile(
            voice_id=f"zeroshot_{version}",
            name=f"ZeroShot-{version}",
            version=version,
            language=prompt_lang,
            gpt_weight=PRETRAINED_GPT_REL[version],
            sovits_weight=PRETRAINED_SOVITS_REL[version],
            ref_audio_path=str(ref_audio_path),
            ref_text=prompt_text,
            ref_lang=prompt_lang,
        )
        req = SynthesizeRequest(
            voice_id=pseudo_voice.voice_id,
            text=target_text,
            text_lang=target_lang,
            speed_factor=speed_factor,
            temperature=temperature,
        )
        return self.synthesize_with_voice(pseudo_voice, req, cancel=cancel)

    def _ensure_indextts2_worker(self) -> None:
        idx_dir = self.settings.indextts2_dir
        ckpt_dir = find_indextts2_model_dir(idx_dir)
        if not idx_dir or ckpt_dir is None:
            raise RuntimeError("未检测到完整的 IndexTTS-2.5 内置离线引擎或权重，请检查 engines/indextts2 目录。")
        if self._idx_proc is not None:
            if self._idx_proc.poll() is None and self._is_indextts_alive():
                self.stop_gsv()
                return
            self.stop_indextts2()

        py_bin = find_indextts2_python(idx_dir)
        if py_bin is None:
            raise RuntimeError("未找到 IndexTTS-2 独立 Python 运行时。")
        worker_script = self.settings.studio_root / "engines" / "indextts2" / "worker_server.py"
        repo_dir = idx_dir / "repo"
        if not worker_script.is_file() or not repo_dir.is_dir():
            raise RuntimeError("缺少 IndexTTS-2 推理入口 worker_server.py 或 repo 目录。")
        self._prepare_worker_port(self.settings.indextts2_port, self.settings.gsv_api_port, self.stop_gsv)

        cmd = [
            str(py_bin),
            "-B", "-u", "-s",
            str(worker_script),
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(ckpt_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.settings.indextts2_port),
        ]
        log_path = (self.settings.data_dir or self.settings.studio_root) / "indextts2_worker.log"
        env = os.environ.copy()
        if self.settings.gsv_root is not None:
            rt_dir = self.settings.gsv_root / "runtime"
            if rt_dir.is_dir():
                env["PATH"] = str(rt_dir.resolve()) + os.pathsep + env.get("PATH", "")
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        env["MODELSCOPE_OFFLINE"] = "1"
        env["GRADIO_ANALYTICS_ENABLED"] = "False"
        env["NO_PROXY"] = "127.0.0.1,localhost,::1"
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env["PATH"] = str(py_bin.parent) + os.pathsep + env.get("PATH", "")
        self._idx_temp = tempfile.TemporaryDirectory(prefix="vf_idx_")
        env["TMP"] = env["TEMP"] = env["TMPDIR"] = self._idx_temp.name
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            with open(log_path, "w", encoding="utf-8", errors="replace") as log_fh:
                self._idx_proc = subprocess.Popen(cmd, cwd=str(repo_dir), env=env, stdout=log_fh, stderr=subprocess.STDOUT)
            self._wait_ready(self._idx_proc, self._is_indextts_alive, log_path, 60, "IndexTTS-2")
        except BaseException:
            self.stop_indextts2()
            raise

    def synthesize_zero_shot_indextts2(
        self,
        ref_audio_path: Path,
        target_text: str,
        target_lang: str = "zh",
        emo_mode: str = "same",
        emo_audio_path: Optional[Path] = None,
        emo_alpha: float = 0.8,
        emo_vector: Optional[List[float]] = None,
        emo_text: str = "",
        speed_factor: float = 1.0,
        cancel: Optional[threading.Event] = None,
    ) -> bytes:
        with self.exclusive():
            _check_cancelled(cancel)
            self._ensure_indextts2_worker()
            payload = {
                "spk_audio_prompt": str(ref_audio_path.resolve()),
                "text": target_text,
                "lang": target_lang.upper() if target_lang != "auto" else "ZH",
                "emo_mode": emo_mode,
                "emo_audio_prompt": str(emo_audio_path.resolve()) if emo_audio_path else None,
                "emo_alpha": float(emo_alpha),
                "emo_vector": emo_vector or [0.0] * 8,
                "emo_text": emo_text,
                "speed_factor": float(speed_factor),
            }
            return self._render_wav(f"http://127.0.0.1:{self.settings.indextts2_port}/synthesize",
                                    payload, self.stop_indextts2, cancel)

    @_serialized
    def auto_transcribe_clip(self, clip_path: Path, lang: str = "auto") -> Dict[str, str]:
        """Run lightweight single-clip ASR via asr_srt_worker.py so zero-shot users don't type prompt_text."""
        gsv = self.settings.gsv_root
        if gsv is None:
            raise RuntimeError("未检测到 GPT-SoVITS 整合包目录。")
        self.unload_all()
        py_exec = find_runtime_python(gsv)
        if not py_exec:
            raise RuntimeError("未找到 GPT-SoVITS runtime/python.exe")
        if gsv == self.settings.studio_root:
            sync_users_pth(gsv)

        worker = self.settings.studio_root / "studio" / "workers" / "asr_srt_worker.py"
        cmd = [
            py_exec,
            "-s",
            str(worker),
            "--gsv-root",
            str(gsv),
            "--input",
            str(clip_path.resolve()),
            "--engine",
            "auto" if lang in ("zh", "yue", "auto") else "faster_whisper",
            "--lang",
            lang,
            "--mode",
            "single",
        ]
        env = build_gsv_subprocess_env(gsv)
        tail: List[str] = []
        result = {}

        def collect(raw: bytes, cr: bool) -> None:
            line = raw.decode("utf-8", "replace")
            if line.startswith("SINGLE_ASR_JSON:"):
                result.update(json.loads(line.split(":", 1)[1]))
            tail.append(line)
            del tail[:-12]

        with tempfile.TemporaryDirectory(prefix="vf_asr_host_") as temp:
            env["TMP"] = env["TEMP"] = env["TMPDIR"] = temp
            proc = subprocess.Popen(cmd, cwd=str(gsv), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            code = stream_process(proc, collect, timeout=300)
        if code != 0 or not result:
            raise RuntimeError("自动识别参考音频失败:\n" + "\n".join(tail)[-600:])
        return result
