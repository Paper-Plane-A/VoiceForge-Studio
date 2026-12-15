"""Exercise cancellation, subprocess cleanup and GPU admission without running any model."""

import json
import subprocess
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio.config import StudioSettings
from studio.core.engine_manager import EngineBusyError, EngineManager
from studio.core.pipeline_runner import ActiveJobConflictError, JobCancelledError, JobManager, _safe_exp_name
from studio.core.process_io import stream_process
from studio.core.training_builder import SubprocessStep
from studio.core.voice_library import VoiceLibrary
from studio.models import SrtSegment, TrainJobCreate, VoiceProfile, SynthesizeRequest


class TestRunner(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.gsv = self.root / "基础 包"
        self.gsv.mkdir()
        settings = StudioSettings(studio_root=self.root / "工作 台", gsv_root=self.gsv)
        self.engine = EngineManager(settings)
        self.jobs = JobManager(settings, VoiceLibrary(settings), self.engine)
        self.media = self.root / "输入.wav"
        self.media.write_bytes(b"test")
        self.params = TrainJobCreate(speaker_name="小星", pause_for_srt_review=True)

    def create(self):
        return self.jobs.create_and_start_job(self.params, self.media, auto_start=False).job_id

    def test_training_pause_to_publication_with_isolated_synthetic_stage_outputs(self):
        from studio.core.audio_slicer import save_wav_pcm16
        from studio.models import GpuProfileInfo
        configs = self.gsv / "GPT_SoVITS/configs"
        configs.mkdir(parents=True)
        (configs / "s2v2Pro.json").write_text('{"train":{},"model":{},"data":{}}', encoding="utf-8")
        (configs / "s1longer-v2.yaml").write_text('{"train":{}}', encoding="utf-8")
        for file in ("python.exe", "ffmpeg.exe"):
            (self.gsv / "runtime").mkdir(exist_ok=True)
            (self.gsv / "runtime" / file).touch()
        save_wav_pcm16(self.media, [0.2, -0.2] * 128000, 32000)
        self.params.auto_analyze_emotions = False
        self.params.auto_optimize_srt = False
        self.params.language = "auto"
        jid = self.create()
        exp = _safe_exp_name(self.params.speaker_name, jid)
        pause = threading.Event()
        stages = []
        old_update = self.jobs._update_state

        def update(*args, **kwargs):
            old_update(*args, **kwargs)
            if kwargs.get("status") == "awaiting_srt_review":
                pause.set()

        def stage(job_id, step, root, stage_name, **kw):
            stages.append(stage_name)
            if stage_name == "asr":
                srt = self.jobs._srt_file(jid)
                srt.write_text("1\n00:00:00,000 --> 00:00:04,000\nA\n\n"
                               "2\n00:00:04,000 --> 00:00:08,000\nB\n", encoding="utf-8")
                srt.with_suffix(".lang").write_text("ja", encoding="utf-8")
            elif stage_name == "prep_1abc":
                i = stages.count("prep_1abc")
                if i in (1, 4):
                    name = "2-name2text-0.txt" if i == 1 else "6-name2semantic-0.tsv"
                    (root / "logs" / exp / name).write_text("clip\twords\n", encoding="utf-8")
            elif stage_name == "train_sovits":
                (root / "SoVITS_weights_v2Pro" / (exp + "_e8_s42.pth")).write_bytes(b"x")
            elif stage_name == "train_gpt":
                (root / "GPT_weights_v2Pro" / (exp + "-e15.ckpt")).write_bytes(b"x")

        with patch("studio.core.pipeline_runner.get_full_gpu_dict", return_value=GpuProfileInfo().model_dump()), \
             patch("studio.core.pipeline_runner.sync_users_pth") as sync, \
             patch("studio.core.pipeline_runner.extract_audio_to_wav",
                   side_effect=lambda src, dst, **kw: shutil.copyfile(src, dst)), \
             patch.object(self.jobs, "_run_subprocess", side_effect=stage), \
             patch.object(self.jobs, "_update_state", side_effect=update):
            th = threading.Thread(target=self.jobs._run_pipeline, args=(jid,), daemon=True)
            th.start()
            try:
                self.assertTrue(pause.wait(5), self.jobs.get_job(jid).error)
                with self.assertRaises(EngineBusyError):
                    self.engine.unload_all()
                lines = self.jobs.get_srt_segments(jid)
                lines[0].text = "台词校订"
                self.jobs.update_srt_segments(jid, lines)
                self.assertTrue(self.jobs.continue_after_srt(jid))
                self.assertFalse(self.jobs.continue_after_srt(jid))
                th.join(6)
                self.assertFalse(th.is_alive(), "training failed to leave review/finalization")
            finally:
                if th.is_alive():
                    self.jobs.cancel_job(jid)
                    th.join(3)
            sync.assert_not_called()
        state = self.jobs.get_job(jid)
        self.assertEqual(state.status, "completed", state.error)
        self.assertEqual(state.language, "ja")
        self.assertEqual(stages, ["asr"] + ["prep_1abc"] * 4 + ["train_sovits", "train_gpt"])
        self.assertTrue(state.gag_synced)
        self.assertTrue((self.gsv / "GAG_config.json").exists())
        self.assertEqual(self.jobs.voice_lib.get_voice(state.voice_id).language, "ja")
        self.assertIn("|JA|台词校订", (self.jobs._job_dir(jid) / "dataset.list").read_text(encoding="utf-8"))
        self.assertFalse(self.jobs.cancel_job(jid))

    def test_cancel_retries_windows_directory_busy_and_reports_permanent_errors(self):
        jid = self.create()
        folder = self.jobs._job_dir(jid) / "slices"
        folder.mkdir()
        busy = OSError("directory still in use")
        busy.winerror = 145
        real = shutil.rmtree

        def retry(path):
            if remove.call_count == 1:
                raise busy
            return real(path)

        with patch("studio.core.file_safety.shutil.rmtree", side_effect=retry) as remove:
            self.assertTrue(self.jobs.cancel_job(jid))
            self.assertEqual(remove.call_count, 2)
        self.assertFalse(folder.exists())
        jid = self.create()
        (self.jobs._job_dir(jid) / "slices").mkdir()
        with patch("studio.core.file_safety.shutil.rmtree", side_effect=OSError("denied")):
            self.assertTrue(self.jobs.cancel_job(jid))
        self.assertIn("部分文件清理失败", self.jobs.get_job(jid).message)
        self.assertEqual(self.jobs.get_job(jid).status, "cancelled")

    def test_job_creation_rolls_back_partial_copy_and_releases_admission(self):
        with patch("studio.core.pipeline_runner.shutil.copy2", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                self.create()
        with patch.object(self.jobs, "_write_job_snapshot", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                self.create()
        with patch("threading.Thread.start", side_effect=RuntimeError("no thread")):
            with self.assertRaises(RuntimeError):
                self.jobs.create_and_start_job(self.params, self.media)
        self.assertEqual(list(self.jobs.jobs_dir.iterdir()), [])
        self.assertIsNone(self.jobs.get_active_job())

    def test_cancel_waits_for_writer_and_blocks_new_admission(self):
        jid = self.create()
        entered, finish = threading.Event(), threading.Event()
        media_path = Path(self.jobs.get_job(jid).input_media_path)

        def running(job_id):
            entered.set()
            finish.wait(4)
            self.jobs._update_state(job_id, status="running")

        with patch.object(self.jobs, "_execute_pipeline", side_effect=running):
            thread = threading.Thread(target=self.jobs._run_pipeline, args=(jid,))
            thread.start()
            try:
                self.assertTrue(entered.wait(3))
                self.assertTrue(self.jobs.cancel_job(jid))
                self.assertTrue(media_path.exists())
                with self.assertRaises(ActiveJobConflictError):
                    self.jobs.create_and_start_job(self.params, self.media)
                self.assertFalse(self.jobs.cancel_job(jid))
            finally:
                finish.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertFalse(media_path.exists())
        self.assertEqual(self.jobs.get_job(jid).status, "cancelled")
        self.assertNotIn(jid, self.jobs._active_procs)
        self.jobs._update_state(jid, status="running")
        self.assertEqual(self.jobs.get_job(jid).status, "cancelled")

    def test_cancel_during_voice_commit_and_after_failure_is_refused(self):
        jid = self.create()
        self.jobs._committing.add(jid)
        self.assertFalse(self.jobs.cancel_job(jid))
        self.jobs._committing.clear()
        self.jobs._update_state(jid, status="failed")
        self.assertFalse(self.jobs.cancel_job(jid))
        self.assertTrue(Path(self.jobs.get_job(jid).input_media_path).exists())

    def test_cleanup_preserves_similarly_named_weights_and_other_package(self):
        jid = self.create()
        exp = _safe_exp_name("小星", jid)
        weights = self.gsv / "GPT_weights_v2Pro"
        weights.mkdir()
        for suffix in ("-e12.ckpt", "_backup-e12.ckpt", "-e1.ckpt.bak"):
            (weights / (exp + suffix)).touch()
        self.jobs.settings.gsv_root = self.root
        self.assertTrue(self.jobs.cancel_job(jid))
        self.assertFalse((weights / (exp + "-e12.ckpt")).exists())
        self.assertTrue((weights / (exp + "_backup-e12.ckpt")).exists())
        self.assertTrue((weights / (exp + "-e1.ckpt.bak")).exists())
        self.assertEqual(self.jobs.cleanup_job_artifacts("..", False), 0)

    def test_invalid_job_json_cannot_alias_another_directory(self):
        jid = self.create()
        path = self.jobs._job_file(jid)
        data = json.loads(path.read_text(encoding="utf-8"))
        for invalid in ("..", "a:b", "other", "C:\\", "\\bad", "a/../b"):
            data["job_id"] = invalid
            path.write_text(json.dumps(data), encoding="utf-8")
            manager = JobManager(self.jobs.settings, self.jobs.voice_lib, self.engine)
            self.assertEqual(manager.list_jobs(), [])
        with self.assertRaises(ValueError):
            self.jobs._job_dir("..")

    def test_review_atomicity_and_duplicate_continue(self):
        jid = self.create()
        self.assertFalse(self.jobs.continue_after_srt(jid))
        self.jobs._update_state(jid, status="awaiting_srt_review")
        row = SrtSegment(index=1, start_sec=0, end_sec=1.3, text="你好")
        self.jobs.update_srt_segments(jid, [row])
        for invalid in ([], [row.model_copy(update={"text": ""})], [row.model_copy(update={"end_sec": 0.0001})]):
            with self.assertRaises(ValueError):
                self.jobs.update_srt_segments(jid, invalid)
        self.assertEqual(self.jobs.get_srt_segments(jid), [row])
        self.assertTrue(self.jobs.continue_after_srt(jid))
        self.assertFalse(self.jobs.continue_after_srt(jid))
        with self.assertRaises(ActiveJobConflictError):
            self.jobs.update_srt_segments(jid, [row])

    def test_paused_job_is_woken_by_cancel_without_reopening(self):
        jid = self.create()
        started = threading.Event()

        def pause(job_id):
            self.jobs._update_state(job_id, status="awaiting_srt_review")
            started.set()
            self.jobs._continue_events[job_id].wait(timeout=4)
            self.jobs._check_cancelled(job_id)

        with patch.object(self.jobs, "_execute_pipeline", side_effect=pause):
            thread = threading.Thread(target=self.jobs._run_pipeline, args=(jid,))
            thread.start()
            self.assertTrue(started.wait(2))
            self.assertTrue(self.jobs.cancel_job(jid))
            thread.join(3)
            self.assertFalse(thread.is_alive())
        self.assertEqual(self.jobs.get_job(jid).status, "cancelled")
        self.assertFalse(self.jobs.continue_after_srt(jid))

    def test_stale_snapshot_and_external_mutation_cannot_revert_terminal_state(self):
        jid = self.create()
        stale = self.jobs._build_job_snapshot(self.jobs.get_job(jid))
        self.jobs._update_state(jid, status="completed", progress=100)
        self.jobs._write_job_snapshot(jid, stale)
        self.assertEqual(json.loads(self.jobs._job_file(jid).read_text(encoding="utf-8"))["status"], "completed")
        self.jobs.get_job(jid).logs.append("incorrect")
        self.assertEqual(self.jobs.list_jobs()[0].logs, [])

    def test_full_sse_queue_delivers_final_state(self):
        jid = self.create()
        q, initial = self.jobs.subscribe_with_snapshot(jid)
        for i in range(520):
            self.jobs._update_state(jid, log_line=str(i))
        self.jobs._update_state(jid, status="failed")
        self.assertEqual(initial.status, "queued")
        self.assertEqual(q.qsize(), 500)
        self.assertEqual(list(q.queue)[-1]["data"]["status"], "failed")
        self.jobs.unsubscribe(jid, q)
        self.assertNotIn(jid, self.jobs._subscribers)

    def test_silent_child_cancelled_after_spawn_is_reaped(self):
        jid = self.create()
        step = SubprocessStep("test", [sys.executable, "-B", "-c", "import time; time.sleep(30)"], {}, self.root)
        popen = subprocess.Popen
        processes = []

        def spawn(*args, **kwargs):
            proc = popen(*args, **kwargs)
            processes.append(proc)
            self.jobs._cancel_flags[jid].set()
            return proc

        with patch("studio.core.pipeline_runner.subprocess.Popen", side_effect=spawn):
            with self.assertRaises(JobCancelledError):
                self.jobs._run_subprocess(jid, step, self.gsv, 0, 2, "test")
        self.assertIsNotNone(processes[0].poll())
        self.assertNotIn(jid, self.jobs._active_procs)

    def test_stream_deadline_and_callback_failure_reap_process(self):
        for code, error in (("import time; time.sleep(30)", TimeoutError),
                            ("import time; print('ok',flush=True); time.sleep(30)", ArithmeticError)):
            proc = subprocess.Popen([sys.executable, "-B", "-c", code], stdout=subprocess.PIPE)

            def fail(*args):
                raise ArithmeticError("callback")

            with self.assertRaises(error):
                stream_process(proc, fail, timeout=0.25 if error == TimeoutError else 5)
            self.assertIsNotNone(proc.poll())
            self.assertTrue(proc.stdout.closed)

    def test_stream_drains_long_lines_and_carriage_returns(self):
        script = r"import sys;sys.stdout.buffer.write(b'x'*1048576+b'\rstage\r\nend')"
        proc = subprocess.Popen([sys.executable, "-B", "-c", script], stdout=subprocess.PIPE)
        lines = []
        self.assertEqual(stream_process(proc, lambda data, cr: lines.append((data, cr)), timeout=10), 0)
        self.assertLessEqual(len(lines[0][0]), 16384)
        self.assertTrue(lines[0][1])
        self.assertEqual(lines[-1], (b"end", False))
        self.assertIn((b"stage", False), lines)

    def test_engine_lock_reentrant_for_owner_but_other_threads_do_not_wait(self):
        errors = []

        def use_engine():
            try:
                self.engine.auto_transcribe_clip(self.media)
            except Exception as exc:
                errors.append(exc)

        with self.engine.exclusive():
            self.engine.unload_all()
            thread = threading.Thread(target=use_engine)
            thread.start()
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertIsInstance(errors[0], EngineBusyError)

    def test_unload_does_not_touch_unowned_or_exited_workers(self):
        self.engine._idx_proc = MagicMock()
        self.engine._idx_proc.poll.return_value = 1
        with patch("studio.core.engine_manager._http_post_json") as post, \
             patch("studio.core.engine_manager._http_get_json") as get, \
             patch("studio.core.process_io.kill_proc_tree") as kill:
            self.engine.unload_all()
            self.engine.status()
            post.assert_not_called()
            get.assert_not_called()
            kill.assert_not_called()

    def test_index_timeout_forces_cleanup_and_releases_lock(self):
        with patch.object(self.engine, "_ensure_indextts2_worker"), \
             patch("studio.core.engine_manager._http_post_json", side_effect=TimeoutError()), \
             patch.object(self.engine, "stop_indextts2") as stop:
            with self.assertRaises(TimeoutError):
                self.engine.synthesize_zero_shot_indextts2(self.media, "测试")
            stop.assert_called_once()
        self.engine.unload_all()

    def test_bad_reference_rejected_before_launch_and_switch_failure_resets_cache(self):
        from studio.core.audio_slicer import save_wav_pcm16
        ref = self.root / "参考.wav"
        voice = VoiceProfile(voice_id="v", name="v", ref_audio_path=str(ref), gpt_weight="x", sovits_weight="y")
        req = SynthesizeRequest(voice_id="v", text="台词")
        save_wav_pcm16(ref, [0.2, -0.2] * 4000, 8000)
        with patch.object(self.engine, "_ensure_gsv_worker") as launch:
            with self.assertRaises(ValueError):
                self.engine.synthesize_with_voice(voice, req)
            launch.assert_not_called()
            save_wav_pcm16(ref, [0.2, -0.2] * 16000, 8000)
            with patch("studio.core.engine_manager._http_get_json", side_effect=[(200, b""), (500, b"error")]):
                with self.assertRaises(RuntimeError):
                    self.engine.synthesize_with_voice(voice, req)
            self.assertEqual(self.engine._loaded_gpt_rel, "")
            self.assertEqual(self.engine._loaded_sovits_rel, "")
