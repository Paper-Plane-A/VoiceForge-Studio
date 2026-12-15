# -*- coding: utf-8 -*-
"""Background job state machine & SSE event bus for end-to-end one-click SRT -> GPT-SoVITS training."""

import json
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from studio.config import StudioSettings
from studio.core.audio_slicer import extract_audio_to_wav, load_wav_mono, slice_audio_by_srt
from studio.core.emotion_analyzer import EmotionCandidate, rank_and_select_emotion_refs, run_emotion_worker
from studio.core.engine_manager import EngineManager
from studio.core.file_safety import atomic_text, child_path, remove_private_tree, valid_id
from studio.core.process_io import stream_process
from studio.core.env_bootstrap import build_gsv_subprocess_env, find_ffmpeg, find_runtime_python, sync_users_pth
from studio.core.gag_sync import sync_voice_to_gag
from studio.core.ref_selector import select_best_references
from studio.core.srt_optimizer import optimize_srt_entries
from studio.core.srt_utils import SrtEntry, format_srt, normalize_lang_code, parse_srt, read_srt, write_gsv_list
from studio.core.training_builder import (
    GPT_WEIGHT_DIR_REL,
    SOVITS_WEIGHT_DIR_REL,
    GsvTrainingSpec,
    SubprocessStep,
    build_step_1a,
    build_step_1b_hubert,
    build_step_1b_sv,
    build_step_1c,
    find_latest_trained_weights,
    merge_1a_outputs,
    merge_1c_outputs,
    parse_training_progress,
    prepare_s1_config_and_cmd,
    prepare_s2_config_and_cmd,
)
from studio.core.voice_library import VoiceLibrary, generate_tts_infer_yaml
from studio.core.vram_guard import get_full_gpu_dict
from studio.models import SliceSummary, SrtSegment, TrainJobCreate, TrainJobState


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _safe_exp_name(speaker_name: str, job_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "_", speaker_name).strip("_") or "character"
    return f"{cleaned[:40]}_{job_id}"


def _decode_subprocess_line(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("gbk", errors="replace")


class JobCancelledError(RuntimeError):
    pass


class ActiveJobConflictError(RuntimeError):
    pass


class JobManager:
    """Thread-safe one-click training job runner with SRT pause/edit/resume and live SSE events."""

    def __init__(
        self,
        settings: StudioSettings,
        voice_lib: VoiceLibrary,
        engine_mgr: EngineManager,
    ) -> None:
        self.settings = settings
        self.voice_lib = voice_lib
        self.engine_mgr = engine_mgr
        assert self.settings.jobs_dir is not None
        self.jobs_dir: Path = self.settings.jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._save_lock = threading.Lock()
        self._srt_lock = threading.Lock()
        self._running = set()
        self._committing = set()
        self._job_roots: Dict[str, Path] = {}
        self._revision: Dict[str, int] = {}
        self._saved_revision: Dict[str, int] = {}
        self._last_save_ts: Dict[str, float] = {}
        self._jobs: Dict[str, TrainJobState] = {}
        self._active_procs: Dict[str, subprocess.Popen] = {}
        self._cancel_flags: Dict[str, threading.Event] = {}
        self._continue_events: Dict[str, threading.Event] = {}
        self._subscribers: Dict[str, List[queue.Queue]] = {}
        self._load_persisted_jobs()

    def _job_dir(self, job_id: str) -> Path:
        folder = child_path(self.jobs_dir, job_id) if valid_id(job_id) else None
        if folder is None:
            raise ValueError("无效的训练任务 ID")
        return folder

    def _job_file(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "job.json"

    def _srt_file(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "subtitles.srt"

    def _load_persisted_jobs(self) -> None:
        for folder in sorted(self.jobs_dir.iterdir()):
            if not valid_id(folder.name) or not child_path(self.jobs_dir, folder.name):
                continue
            jfile = folder / "job.json"
            if folder.is_dir() and jfile.is_file():
                try:
                    state = TrainJobState(**json.loads(jfile.read_text(encoding="utf-8")))
                    if state.job_id != folder.name:
                        continue
                    # Mark interrupted active jobs cleanly on restart
                    if state.status in ("queued", "running", "awaiting_srt_review"):
                        state.status = "failed"
                        state.error = "服务在上次运行期间关闭，请重新创建任务继续。"
                    self._jobs[state.job_id] = state
                except Exception:
                    continue

    def _build_job_snapshot(self, state: TrainJobState) -> Dict[str, Any]:
        data = state.model_dump()
        self._revision[state.job_id] = self._revision.get(state.job_id, 0) + 1
        data["_revision"] = self._revision[state.job_id]
        data["logs"] = list(data.get("logs") or [])[-400:]
        return data

    def _write_job_snapshot(self, job_id: str, data: Dict[str, Any], best_effort: bool = False) -> None:
        jdir = self._job_dir(job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        jfile = self._job_file(job_id)
        revision = data.get("_revision", 0)
        text = json.dumps(data, ensure_ascii=False, indent=2)
        with self._save_lock:
            if revision < self._saved_revision.get(job_id, 0):
                return
            last_exc: Optional[Exception] = None
            for attempt in range(3):
                try:
                    atomic_text(jfile, text)
                    self._saved_revision[job_id] = revision
                    return
                except OSError as exc:
                    last_exc = exc
                    if attempt < 2:
                        time.sleep(0.05)
            if not best_effort and last_exc is not None:
                raise last_exc

    def _emit_event_locked(self, job_id: str, payload: Dict[str, Any]) -> None:
        for q in self._subscribers.get(job_id, []):
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            q.put_nowait({"type": "state", "data": payload})

    def subscribe(self, job_id: str) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        with self._lock:
            self._subscribers.setdefault(job_id, []).append(q)
        return q

    def subscribe_with_snapshot(self, job_id: str):
        q = queue.Queue(maxsize=500)
        with self._lock:
            snapshot = self._jobs[job_id].model_copy(deep=True)
            self._subscribers.setdefault(job_id, []).append(q)
            return q, snapshot

    def unsubscribe(self, job_id: str, q: queue.Queue) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id, [])
            if q in subs:
                subs.remove(q)
                if not subs:
                    self._subscribers.pop(job_id, None)

    def list_jobs(self) -> List[TrainJobState]:
        with self._lock:
            jobs = [j.model_copy(deep=True) for j in self._jobs.values()]
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    def get_job(self, job_id: str) -> Optional[TrainJobState]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job is not None else None

    def get_active_job(self) -> Optional[TrainJobState]:
        """Return an active (queued/running/awaiting_srt_review) training job, if any."""
        with self._lock:
            for st in self._jobs.values():
                if st.status in ("queued", "running", "awaiting_srt_review"):
                    return st.model_copy(deep=True)
        return None

    def _update_state(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        log_line: Optional[str] = None,
        error: Optional[str] = None,
        force_save: bool = False,
        **extra: Any,
    ) -> None:
        is_critical = force_save or any(v is not None for v in (status, stage, error)) or bool(extra)
        snapshot_data: Optional[Dict[str, Any]] = None
        with self._lock:
            state = self._jobs[job_id]
            if state.status in ("completed", "failed", "cancelled"):
                return
            if status != "cancelled" and job_id not in self._committing:
                self._check_cancelled(job_id)
            if status is not None:
                state.status = status
            if stage is not None:
                state.stage = stage
            if progress is not None:
                state.progress = round(min(100.0, max(0.0, progress)), 2)
            if message is not None:
                state.message = message
            if error is not None:
                state.error = error
            if log_line is not None:
                state.logs.append(log_line)
                if len(state.logs) > 800:
                    state.logs = state.logs[-600:]
            for k, v in extra.items():
                setattr(state, k, v)
            state.updated_at = _now_str()

            now = time.monotonic()
            if is_critical or (now - self._last_save_ts.get(job_id, 0.0) >= 2.0):
                self._last_save_ts[job_id] = now
                snapshot_data = self._build_job_snapshot(state)

            payload = {
                "job_id": job_id,
                "status": state.status,
                "stage": state.stage,
                "progress": state.progress,
                "message": state.message,
                "error": state.error,
                "log_line": log_line or "",
                "srt_count": state.srt_count,
                "slice_count": state.slice_count,
                "voice_id": state.voice_id,
            }
            self._emit_event_locked(job_id, payload)
        if snapshot_data is not None:
            self._write_job_snapshot(job_id, snapshot_data, best_effort=not is_critical)

    def create_and_start_job(
        self,
        params: TrainJobCreate,
        media_src_path: Path,
        srt_src_path: Optional[Path] = None,
        auto_start: bool = True,
    ) -> TrainJobState:
        if auto_start:
            active = self.get_active_job()
            if active is not None:
                raise ActiveJobConflictError(
                    f"当前已有进行中的训练任务「{active.speaker_name}」，请等待完成或先点击「中止任务」后再开启新训练。"
                )

        job_id = uuid.uuid4().hex[:10]
        jdir = self._job_dir(job_id)
        jdir.mkdir(parents=True, exist_ok=False)
        try:
            return self._prepare_job(job_id, jdir, params, media_src_path, srt_src_path, auto_start)
        except BaseException:
            with self._lock:
                for mapping in (self._jobs, self._cancel_flags, self._continue_events, self._last_save_ts,
                                self._job_roots, self._revision, self._saved_revision):
                    mapping.pop(job_id, None)
            remove_private_tree(jdir)
            raise

    def _prepare_job(self, job_id, jdir, params, media_src_path, srt_src_path, auto_start):
        media_dest = jdir / f"input_media{media_src_path.suffix.lower() or '.wav'}"
        shutil.copy2(str(media_src_path), str(media_dest))

        srt_dest_str = ""
        if srt_src_path and srt_src_path.is_file():
            srt_dest = self._srt_file(job_id)
            shutil.copy2(str(srt_src_path), str(srt_dest))
            srt_dest_str = str(srt_dest)

        now = _now_str()
        state = TrainJobState(
            job_id=job_id,
            speaker_name=params.speaker_name.strip() or f"character_{job_id[:4]}",
            version=params.version,
            language=params.language,
            status="queued",
            stage="queued",
            progress=0.0,
            message="任务已创建，准备进入处理流水线",
            created_at=now,
            updated_at=now,
            input_media_path=str(media_dest),
            input_srt_path=srt_dest_str,
            pause_for_srt_review=params.pause_for_srt_review,
            config=params.model_dump(),
        )
        with self._lock:
            if auto_start:
                for st in self._jobs.values():
                    if st.status in ("queued", "running", "awaiting_srt_review"):
                        raise ActiveJobConflictError(
                            f"当前已有进行中的训练任务「{st.speaker_name}」，请等待完成或先点击「中止任务」后再开启新训练。"
                        )
            self._jobs[job_id] = state
            if self.settings.gsv_root:
                self._job_roots[job_id] = self.settings.gsv_root
            self._cancel_flags[job_id] = threading.Event()
            self._continue_events[job_id] = threading.Event()
            self._last_save_ts[job_id] = time.monotonic()
            snapshot_data = self._build_job_snapshot(state)
        self._write_job_snapshot(job_id, snapshot_data, best_effort=False)

        if auto_start:
            th = threading.Thread(target=self._run_pipeline, args=(job_id,), daemon=True)
            th.start()
        return self.get_job(job_id)

    def get_srt_segments(self, job_id: str) -> List[SrtSegment]:
        srt_path = self._srt_file(job_id)
        if not srt_path.is_file():
            return []
        entries = parse_srt(read_srt(srt_path))
        return [
            SrtSegment(index=e.index, start_sec=e.start_sec, end_sec=e.end_sec, text=e.text)
            for e in entries
        ]

    def update_srt_segments(self, job_id: str, segments: List[SrtSegment]) -> List[SrtSegment]:
        entries = []
        for seg in segments:
            start, end = round(seg.start_sec, 3), round(seg.end_sec, 3)
            text = " ".join(seg.text.splitlines()).strip()
            if not text or end <= start:
                raise ValueError("字幕有空白行或结束时间不晚于开始时间，请检查后再保存。")
            entries.append(SrtEntry(len(entries) + 1, start, end, text))
        if not entries:
            raise ValueError("字幕不能为空，原字幕已保留。")
        with self._srt_lock:
            with self._lock:
                state = self._jobs.get(job_id)
                if (not state or state.status not in ("queued", "awaiting_srt_review")
                        or self._continue_events[job_id].is_set()
                        or (state.status == "queued" and job_id in self._running)):
                    raise ActiveJobConflictError("任务已离开字幕校对阶段，无法再修改。")
            atomic_text(self._srt_file(job_id), format_srt(entries))
            self._update_state(job_id, srt_count=len(entries), log_line=f"[SRT] 已保存人工微调后的 {len(entries)} 条字幕")
        return [SrtSegment(**vars(e)) for e in entries]

    def continue_after_srt(self, job_id: str) -> bool:
        with self._srt_lock, self._lock:
            state = self._jobs.get(job_id)
            ev = self._continue_events.get(job_id)
            if not state or not ev or ev.is_set() or not state.pause_for_srt_review:
                return False
            # A queued job may already have manually reviewed, uploaded subtitles.
            if state.status != "awaiting_srt_review" and not (
                state.status == "queued" and job_id not in self._running and state.srt_count > 0
            ):
                return False
            ev.set()
            return True

    def cleanup_job_artifacts(self, job_id: str, keep_job_json: bool = True) -> int:
        """Delete temporary audio, slices, logs, TEMP configs, and partial weights for a job."""
        job = self.get_job(job_id)
        if job is None or job.voice_id or job.status == "completed":
            return 0
        freed_bytes = 0
        failures: List[str] = []

        def _dir_size(path: Path) -> int:
            total = 0
            try:
                for p in path.rglob("*"):
                    if p.is_file():
                        total += p.stat().st_size
            except Exception:
                pass
            return total

        def _remove_path(path: Path) -> None:
            nonlocal freed_bytes
            try:
                if path.is_file() or path.is_symlink():
                    sz = path.stat().st_size
                    path.unlink(missing_ok=True)
                    freed_bytes += sz
                elif path.is_dir():
                    sz = _dir_size(path)
                    remove_private_tree(path)
                    freed_bytes += sz
            except (OSError, ValueError):
                failures.append(path.name)

        jdir = self._job_dir(job_id)
        if jdir.is_dir():
            if keep_job_json:
                for child in list(jdir.iterdir()):
                    if child.name in ("job.json", "job.json.tmp"):
                        continue
                    _remove_path(child)
            else:
                _remove_path(jdir)

        gsv = self._job_roots.get(job_id)
        if gsv and gsv.is_dir():
            exp_name = _safe_exp_name(job.speaker_name, job_id)
            logs = child_path(gsv, "logs")
            log_dir = child_path(logs, exp_name) if logs else None
            if log_dir and log_dir.exists():
                _remove_path(log_dir)
            temp_dir = child_path(gsv, "TEMP")
            if temp_dir and temp_dir.is_dir():
                for suffix in (f"s1_{job_id}.yaml", f"s2_{job_id}.json"):
                    _remove_path(temp_dir / ("studio_" + suffix))
            for weight_dirs, pattern in (
                (GPT_WEIGHT_DIR_REL, r"-e\d+\.ckpt"),
                (SOVITS_WEIGHT_DIR_REL, r"_e\d+(?:_s\d+)?(?:_l\d+)?\.pth"),
            ):
                name = weight_dirs.get(job.version)
                w_dir = child_path(gsv, name) if name else None
                if w_dir and w_dir.is_dir():
                    for wf in w_dir.glob(f"{exp_name}*"):
                        if wf.is_file() and re.fullmatch(re.escape(exp_name) + pattern, wf.name):
                            _remove_path(wf)
        if failures:
            raise OSError("未能删除 " + "、".join(failures[:5]))
        return freed_bytes

    def cancel_job(self, job_id: str) -> bool:
        with self._srt_lock, self._lock:
            state = self._jobs.get(job_id)
            flag = self._cancel_flags.get(job_id)
            if (not state or not flag or flag.is_set() or state.voice_id or job_id in self._committing
                    or state.status not in ("queued", "running", "awaiting_srt_review")):
                return False
            flag.set()
            self._continue_events[job_id].set()
            running = job_id in self._running
        # The runner owns its files until its last writer and subprocess have exited.
        if not running:
            self._finish_cancel(job_id)
            self._release_job(job_id)
        return True

    def _finish_cancel(self, job_id: str) -> None:
        try:
            freed = self.cleanup_job_artifacts(job_id)
            msg = f"任务已取消，已清理 {freed / 1048576:.1f} MB 临时文件。"
        except (OSError, ValueError) as exc:
            msg = f"任务已取消，部分文件清理失败：{exc}"
        self._update_state(job_id, status="cancelled", stage="cancelled", message=msg, log_line=msg)

    def cancel_all_active(self) -> None:
        with self._lock:
            for job_id, flag in self._cancel_flags.items():
                if job_id not in self._committing:
                    flag.set()
                    self._continue_events[job_id].set()

    def _check_cancelled(self, job_id: str) -> None:
        flag = self._cancel_flags.get(job_id)
        if flag and flag.is_set():
            raise JobCancelledError("任务已取消")

    def _run_subprocess(
        self,
        job_id: str,
        step: SubprocessStep,
        gsv_root: Path,
        base_progress: float,
        span_progress: float,
        stage_name: str,
        total_epochs: int = 0,
    ) -> None:
        self._check_cancelled(job_id)
        env = build_gsv_subprocess_env(gsv_root, step.env)
        if stage_name == "asr":
            # If cancellation kills the worker, its scratch directory belongs to this job.
            env["TMP"] = env["TEMP"] = env["TMPDIR"] = str(self._job_dir(job_id))
        self._update_state(
            job_id,
            stage=stage_name,
            progress=base_progress,
            message=f"正在执行: {step.name}",
            log_line=f"\n=== [{step.name}] ===",
        )
        proc = subprocess.Popen(
            step.cmd,
            cwd=str(step.cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        with self._lock:
            self._active_procs[job_id] = proc

        last_cr_log_ts = 0.0

        def _handle_segment(raw_seg: bytes, is_cr_only: bool) -> None:
            nonlocal last_cr_log_ts
            line = _decode_subprocess_line(raw_seg).rstrip()
            if not line:
                return
            local_prog = parse_training_progress(line, stage_name, total_epochs)
            if is_cr_only:
                now_ts = time.monotonic()
                emit_log = (now_ts - last_cr_log_ts) >= 0.5
                if emit_log:
                    last_cr_log_ts = now_ts
                if local_prog is not None:
                    self._update_state(
                        job_id,
                        progress=base_progress + local_prog * span_progress,
                        log_line=line if emit_log else None,
                    )
                elif emit_log:
                    self._update_state(job_id, log_line=line)
            else:
                if local_prog is not None:
                    self._update_state(
                        job_id,
                        progress=base_progress + local_prog * span_progress,
                        log_line=line,
                    )
                else:
                    self._update_state(job_id, log_line=line)

        try:
            code = stream_process(proc, _handle_segment, check=lambda: self._check_cancelled(job_id),
                                  timeout=48 * 3600, idle_timeout=3600)
        finally:
            with self._lock:
                self._active_procs.pop(job_id, None)
        self._check_cancelled(job_id)
        if code != 0:
            raise RuntimeError(f"阶段 [{step.name}] 执行失败 (退出码 {code})，请查看日志排查。")
        self._update_state(job_id, force_save=True)

    def _run_pipeline(self, job_id: str) -> None:
        with self._srt_lock, self._lock:
            if (job_id in self._running or job_id not in self._jobs or self._jobs[job_id].status != "queued"
                    or self._cancel_flags[job_id].is_set()):
                return
            self._running.add(job_id)
        try:
            try:
                with self.engine_mgr.exclusive():
                    self._check_cancelled(job_id)
                    self._execute_pipeline(job_id)
            except JobCancelledError:
                self._finish_cancel(job_id)
            except Exception as exc:
                try:
                    self._update_state(job_id, status="failed", stage="failed", message=f"训练出错: {exc}",
                                       error=str(exc), log_line=f"[ERROR] {exc}")
                except JobCancelledError:
                    self._finish_cancel(job_id)
        finally:
            self._release_job(job_id)

    def _release_job(self, job_id: str) -> None:
        with self._lock:
            self._running.discard(job_id)
            self._committing.discard(job_id)
            self._cancel_flags.pop(job_id, None)
            self._continue_events.pop(job_id, None)
            self._job_roots.pop(job_id, None)

    def _execute_pipeline(self, job_id: str) -> None:
        job = self.get_job(job_id)
        assert job is not None
        params = TrainJobCreate(**job.config)
        gsv = self._job_roots.get(job_id)
        if gsv is None or not gsv.is_dir():
            raise RuntimeError("未检测到 GPT-SoVITS 整合包目录，请先在「环境体检与引擎中心」指定路径。")

        py_exec = find_runtime_python(gsv)
        ffmpeg_bin = find_ffmpeg(gsv)
        if not py_exec or not ffmpeg_bin:
            raise RuntimeError("缺少 runtime/python.exe 或 ffmpeg.exe，无法运行训练流水线。")
        if gsv == self.settings.studio_root:
            sync_users_pth(gsv)

        # Unload any active TTS workers to guarantee clean GPU VRAM
        self.engine_mgr.unload_all()

        jdir = self._job_dir(job_id)
        media_path = Path(job.input_media_path)
        raw_wav = jdir / "source_32k.wav"

        # 1. Extract / normalize 32kHz mono WAV
        self._update_state(job_id, status="running", stage="extracting", progress=3.0, message="正在转码提取标准 32kHz 音频...")
        extract_audio_to_wav(media_path, raw_wav, ffmpeg_bin=ffmpeg_bin, sr=32000, channels=1,
                             check=lambda: self._check_cancelled(job_id))
        self._check_cancelled(job_id)
        working_wav = raw_wav

        # 2. Optional UVR5 vocal separation & de-reverb
        if params.enable_uvr5:
            uvr_out = jdir / "uvr5_vocal_32k.wav"
            uvr_worker = self.settings.studio_root / "studio" / "workers" / "uvr5_worker.py"
            gpu_info = get_full_gpu_dict()
            step = SubprocessStep(
                name="UVR5 人声提取与去混响",
                cmd=[
                    py_exec,
                    "-s",
                    str(uvr_worker),
                    "--gsv-root",
                    str(gsv),
                    "--input",
                    str(raw_wav),
                    "--output-wav",
                    str(uvr_out),
                    "--vocal-model",
                    params.uvr5_vocal_model,
                    "--dereverb-model",
                    params.uvr5_dereverb_model,
                    "--is-half",
                    str(gpu_info["is_half"]).lower(),
                ],
                env={},
                cwd=gsv,
            )
            self._run_subprocess(job_id, step, gsv, base_progress=6.0, span_progress=10.0, stage_name="uvr5")
            working_wav = uvr_out
        else:
            self._update_state(job_id, progress=16.0, log_line="[UVR5] 已跳过人声分离，直接处理原干声")

        # 3. ASR -> SRT (or reuse uploaded SRT)
        srt_file = self._srt_file(job_id)
        if not srt_file.is_file():
            asr_worker = self.settings.studio_root / "studio" / "workers" / "asr_srt_worker.py"
            asr_cmd = [
                py_exec,
                "-s",
                str(asr_worker),
                "--gsv-root",
                str(gsv),
                "--input",
                str(working_wav),
                "--output-srt",
                str(srt_file),
                "--engine",
                params.asr_engine,
                "--lang",
                params.language,
                "--whisper-size",
                params.whisper_size,
                "--mode",
                "srt",
            ]
            if (params.asr_hotwords or "").strip():
                hw_file = jdir / "hotwords.txt"
                hw_file.write_text(params.asr_hotwords.strip(), encoding="utf-8")
                asr_cmd.extend(["--hotwords-file", str(hw_file)])
            step = SubprocessStep(
                name="ASR 智能字幕生成 (.srt)",
                cmd=asr_cmd,
                env={},
                cwd=gsv,
            )
            self._run_subprocess(job_id, step, gsv, base_progress=16.0, span_progress=14.0, stage_name="asr")
            lang_file = srt_file.with_suffix(".lang")
            if params.language == "auto" and lang_file.is_file():
                detected = lang_file.read_text(encoding="utf-8").strip().lower()
                if detected in ("en", "ja", "zh", "ko", "yue"):
                    params.language = detected
                    self._update_state(job_id, language=detected, log_line=f"[ASR] 已识别主要语种：{detected}")
        else:
            self._update_state(job_id, progress=30.0, log_line="[SRT] 检测到用户上传了现有 SRT 字幕，跳过 ASR 识别")

        entries = parse_srt(read_srt(srt_file))
        if not entries:
            raise RuntimeError("未能解析出有效 SRT 字幕，请检查音频是否含清晰人声或上传有效 .srt 文件。")

        if params.auto_optimize_srt:
            samples, sr = load_wav_mono(working_wav)
            total_dur = len(samples) / float(sr)
            entries = optimize_srt_entries(entries, samples=samples, sr=sr, total_duration=total_dur)
            del samples
            if not entries:
                raise RuntimeError("优化后无有效字幕，请检查音频时长和字幕时间轴。")
            atomic_text(srt_file, format_srt(entries))

        self._update_state(
            job_id,
            srt_count=len(entries),
            progress=32.0,
            log_line=f"[SRT] 字幕准备就绪，共 {len(entries)} 句有效对白",
        )

        # 4. Optional pause for interactive SRT review
        if params.pause_for_srt_review:
            ev = self._continue_events[job_id]
            self._check_cancelled(job_id)
            self._update_state(
                job_id,
                status="awaiting_srt_review",
                stage="awaiting_srt_review",
                progress=34.0,
                message="SRT 字幕已生成！请确认或微调文本与时间轴后点击「继续一键训练」",
            )
            self._check_cancelled(job_id)
            ev.wait()
            self._check_cancelled(job_id)
            entries = parse_srt(read_srt(srt_file))
            if not entries:
                raise RuntimeError("校对后的 SRT 字幕为空，无法继续切分。")
            self._update_state(job_id, status="running", stage="slicing", srt_count=len(entries))

        # 5. Precision SRT audio slicing + .list export + Best Reference Selection
        self._update_state(job_id, stage="slicing", progress=36.0, message="正在按 SRT 时间轴精准切分音频并挑选最佳参考音频...")
        slices_dir = jdir / "slices"
        norm_lang = normalize_lang_code(params.language)
        records = slice_audio_by_srt(
            wav_path=working_wav,
            entries=entries,
            out_dir=slices_dir,
            speaker_name=params.speaker_name,
            lang=norm_lang,
        )
        self._check_cancelled(job_id)
        if not records:
            raise RuntimeError("按字幕切分后没有得到有效音频切片，请确认字幕时间戳与音频是否匹配。")
        if len(records) < 2:
            raise RuntimeError(
                f"有效语音切片不足 2 条（当前仅 {len(records)} 条），无法启动模型训练；"
                "请提供 30 秒以上清晰音频，或改用「一句话极速克隆」功能。"
            )

        primary_ref, aux_refs, scored = select_best_references(records)
        assert primary_ref is not None
        score_map = {rec.filename: sc for rec, sc in scored}

        if not 3 <= primary_ref.duration <= 10:
            self._update_state(job_id, log_line="[参考音频] 没有 3 至 10 秒切片，训练后请另绑定合适的参考音频。")
        list_path = jdir / "dataset.list"
        write_gsv_list([(str(r.wav_path), params.speaker_name, r.lang, r.text) for r in records], list_path)

        summaries = [
            SliceSummary(
                filename=r.filename,
                duration=r.duration,
                text=r.text,
                lang=r.lang,
                score=score_map.get(r.filename, 0.0),
                is_primary_ref=(r.filename == primary_ref.filename),
            )
            for r in records
        ]
        self._update_state(
            job_id,
            slice_count=len(records),
            slices=summaries,
            ref_audio_path=str(primary_ref.wav_path),
            ref_text=primary_ref.text,
            progress=42.0,
            log_line=f"[切分完成] 共切出 {len(records)} 条高质量片段；自动选中最佳参考音频: {primary_ref.filename} ({primary_ref.duration:.2f}s, {primary_ref.text})",
        )

        # 6. Prepare training spec with GPU VRAM Guard
        gpu_info = get_full_gpu_dict()
        raw_bs_s2 = int(params.batch_size_sovits or gpu_info["batch_size_sovits"])
        raw_bs_s1 = int(params.batch_size_gpt or gpu_info["batch_size_gpt"])
        max_safe_bs = max(1, len(records))
        bs_sovits = max(1, min(raw_bs_s2, max_safe_bs))
        bs_gpt = max(1, min(raw_bs_s1, max_safe_bs))
        if bs_sovits < raw_bs_s2 or bs_gpt < raw_bs_s1:
            self._update_state(
                job_id,
                log_line=f"[批次保护] 切片数较少({len(records)}条)，已自动将批大小调整为 SoVITS={bs_sovits}, GPT={bs_gpt}",
            )
        exp_name = _safe_exp_name(params.speaker_name, job_id)

        spec = GsvTrainingSpec(
            job_id=job_id,
            gsv_root=gsv,
            exp_name=exp_name,
            version=params.version,
            inp_text_list=list_path,
            inp_wav_dir=slices_dir,
            batch_size_sovits=bs_sovits,
            batch_size_gpt=bs_gpt,
            sovits_epochs=params.sovits_epochs,
            gpt_epochs=params.gpt_epochs,
            save_every_epoch=params.save_every_epoch,
            is_half=bool(gpu_info["is_half"]),
            grad_ckpt=bool(gpu_info["grad_ckpt"]),
        )
        opt_dir = gsv / "logs" / exp_name
        opt_dir.mkdir(parents=True, exist_ok=False)

        # 7. Dataset Prep 1a / 1b / 1b-sv / 1c
        step_1a = build_step_1a(spec)
        self._run_subprocess(job_id, step_1a, gsv, base_progress=43.0, span_progress=5.0, stage_name="prep_1abc")
        merge_1a_outputs(opt_dir, all_parts=1)

        step_1b_hub = build_step_1b_hubert(spec)
        self._run_subprocess(job_id, step_1b_hub, gsv, base_progress=48.0, span_progress=5.0, stage_name="prep_1abc")

        step_1b_sv = build_step_1b_sv(spec)
        if step_1b_sv is not None:
            self._run_subprocess(job_id, step_1b_sv, gsv, base_progress=53.0, span_progress=4.0, stage_name="prep_1abc")

        step_1c = build_step_1c(spec)
        self._run_subprocess(job_id, step_1c, gsv, base_progress=57.0, span_progress=5.0, stage_name="prep_1abc")
        merge_1c_outputs(opt_dir, all_parts=1)

        # 8. Stage 2 SoVITS training
        step_s2 = prepare_s2_config_and_cmd(spec)
        self._run_subprocess(
            job_id,
            step_s2,
            gsv,
            base_progress=62.0,
            span_progress=18.0,
            stage_name="train_sovits",
            total_epochs=params.sovits_epochs,
        )

        # 9. Stage 1 GPT training
        step_s1 = prepare_s1_config_and_cmd(spec)
        self._run_subprocess(
            job_id,
            step_s1,
            gsv,
            base_progress=80.0,
            span_progress=16.0,
            stage_name="train_gpt",
            total_epochs=params.gpt_epochs,
        )

        # 10. Finalize: collect weights, register voice profile, yaml, & GAG sync
        self._update_state(job_id, stage="finalizing", progress=97.0, message="正在归档模型权重并同步 GAG_config.json...")
        gpt_rel, sovits_rel = find_latest_trained_weights(gsv, exp_name, params.version)
        if (not gpt_rel or not sovits_rel
                or not Path(gpt_rel).stem.endswith(f"-e{params.gpt_epochs}")
                or not re.search(rf"_e{params.sovits_epochs}(?:_s\d+)?(?:_l\d+)?$", Path(sovits_rel).stem)):
            raise RuntimeError(f"训练过程完成但未找到末轮导出的权重 ({exp_name}, {params.version})，请检查日志。")

        with self._lock:
            self._check_cancelled(job_id)
            self._committing.add(job_id)
        with self.voice_lib.transaction():
            voice = self.voice_lib.register_trained_voice(
                name=params.speaker_name,
                version=params.version,
                language=params.language,
                gpt_weight=gpt_rel,
                sovits_weight=sovits_rel,
                ref_audio_src=primary_ref.wav_path,
                aux_ref_srcs=[a.wav_path for a in aux_refs],
                ref_text=primary_ref.text,
                gag_synced=False,
            )

            self._update_state(job_id, voice_id=voice.voice_id, gpt_weight=gpt_rel, sovits_weight=sovits_rel)
            yaml_path = generate_tts_infer_yaml(gsv, voice, has_gpu=bool(gpu_info["has_gpu"]),
                                                is_half=bool(gpu_info["is_half"]))
            voice.tts_infer_yaml = yaml_path.relative_to(gsv).as_posix()

            if params.sync_gag:
                try:
                    sync_voice_to_gag(gsv, voice, set_current=True, studio_root=self.settings.studio_root)
                    voice.gag_synced = True
                except (ValueError, OSError) as exc:
                    self._update_state(job_id, log_line=f"[GAG] 同步失败，已保留音色：{exc}")

            self.voice_lib.save_voice(voice)

        # 11. Optional post-training Emotion2Vec+ analysis of clean slices (non-fatal)
        emo_counts: Dict[str, int] = {}
        if params.auto_analyze_emotions:
            self._update_state(job_id, stage="finalizing", progress=98.5, message="正在用 emotion2vec+ 自动分析切片情绪以供挑选...")
            try:
                clean_recs = [r for r in records if 2.0 <= r.duration <= 10.5] or list(records[:30])
                clip_inputs = [(r.filename, r.wav_path) for r in clean_recs[:120]]
                emo_map = run_emotion_worker(
                    gsv_root=gsv,
                    studio_root=self.settings.studio_root,
                    clip_items=clip_inputs,
                    model_size=params.emotion_model_size,
                    log_cb=lambda ln: self._update_state(job_id, log_line=ln),
                )
                cands: List[EmotionCandidate] = []
                for r in clean_recs[:120]:
                    info = emo_map.get(r.filename)
                    if not info:
                        continue
                    cands.append(
                        EmotionCandidate(
                            item_id=r.filename,
                            filename=r.filename,
                            wav_path=r.wav_path,
                            emotion_key=info["emotion_key"],
                            emotion_zh=info["emotion_zh"],
                            confidence=info["confidence"],
                            duration=r.duration,
                            quality_score=score_map.get(r.filename, 60.0),
                            text=r.text,
                            all_scores=info.get("all_scores", {}),
                        )
                    )
                for c in cands:
                    emo_counts[c.emotion_zh] = emo_counts.get(c.emotion_zh, 0) + 1
                top_picks = rank_and_select_emotion_refs(cands, top_k_per_emotion=3)
                if top_picks:
                    self.voice_lib.attach_emotion_refs(
                        voice.voice_id,
                        [
                            {
                                "wav_path": str(c.wav_path),
                                "emotion_key": c.emotion_key,
                                "emotion_zh": c.emotion_zh,
                                "confidence": c.confidence,
                                "text": c.text,
                                "duration": c.duration,
                                "quality_score": c.quality_score,
                                "all_scores": c.all_scores or {},
                            }
                            for c in top_picks
                        ],
                    )
                    self._update_state(
                        job_id,
                        log_line=f"[情绪分析完成] 已入库 {len(top_picks)} 条情绪参考音频，分布: {emo_counts}",
                    )
            except Exception as emo_exc:
                self._update_state(job_id, log_line=f"[情绪分析跳过] {emo_exc}（不影响主模型使用）")

        self._update_state(
            job_id,
            status="completed",
            stage="completed",
            progress=100.0,
            message=f"大功告成！角色「{voice.name}」训练与自动入库全部完成！",
            voice_id=voice.voice_id,
            gpt_weight=gpt_rel,
            sovits_weight=sovits_rel,
            gag_synced=voice.gag_synced,
            emotion_counts=emo_counts,
            log_line=f"[完成] GPT={gpt_rel} | SoVITS={sovits_rel} | GAG同步={'是' if voice.gag_synced else '否'}",
        )
