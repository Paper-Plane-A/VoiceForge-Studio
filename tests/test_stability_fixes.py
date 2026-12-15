# -*- coding: utf-8 -*-
"""Regression tests for proxy bypass, memory WAV duration, ASCII YAML, VRAM cache, slice guards, and worker locks."""

import io
import shutil
import sys
import tempfile
import unittest
import urllib.request
import wave
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio.config import StudioSettings
from studio.core.audio_slicer import SliceRecord, save_wav_pcm16
from studio.core.engine_manager import _NO_PROXY_OPENER, EngineManager
from studio.core.pipeline_runner import JobManager
from studio.core.voice_library import VoiceLibrary, generate_tts_infer_yaml
from studio.core.vram_guard import clear_gpu_probe_cache, probe_gpu_fast
from studio.models import BatchSynthesizeRequest, TrainJobCreate, VoiceProfile


def _make_wav_bytes(duration_sec: float = 1.0, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    n = int(round(duration_sec * sr))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x01\x00" * n)
    return buf.getvalue()


class TestStabilityFixes(unittest.TestCase):
    def test_no_proxy_opener_has_empty_proxy_handler(self):
        handlers = [h for h in _NO_PROXY_OPENER.handlers if isinstance(h, urllib.request.ProxyHandler)]
        self.assertEqual(len(handlers), 0)
        self.assertNotIn("http_proxy", _NO_PROXY_OPENER.handle_open)

    def test_batch_synthesize_computes_duration_in_memory_without_tmp_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            settings = StudioSettings(studio_root=root, gsv_root=root)
            mgr = EngineManager(settings)
            voice = VoiceProfile(
                voice_id="v1",
                name="测试角色",
                version="v2Pro",
                language="zh",
                gpt_weight="g.ckpt",
                sovits_weight="s.pth",
                ref_audio_path="ref.wav",
            )
            wav_15s = _make_wav_bytes(duration_sec=1.5, sr=32000)
            req = BatchSynthesizeRequest(voice_id="v1", lines=["台词一", "台词二"])
            zip_bytes, meta = mgr.batch_synthesize_to_zip(
                voice,
                req,
                synth_fn=lambda v, r: wav_15s,
            )
            self.assertEqual(len(meta), 2)
            self.assertAlmostEqual(meta[0]["duration"], 1.5, places=2)
            leftover = list(settings.outputs_dir.glob("_tmp_dur_*.wav"))
            self.assertEqual(leftover, [])
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                self.assertIn("dubbing_subtitles.srt", zf.namelist())

    def test_generate_tts_infer_yaml_outputs_pure_ascii(self):
        with tempfile.TemporaryDirectory() as td:
            gsv = Path(td) / "gsv"
            (gsv / "GPT_SoVITS" / "configs").mkdir(parents=True)
            voice = VoiceProfile(
                voice_id="示例角色_1234",
                name="示例角色",
                version="v2Pro",
                language="zh",
                gpt_weight="GPT_weights_v2Pro/示例角色-e15.ckpt",
                sovits_weight="SoVITS_weights_v2Pro/示例角色_e8_s100.pth",
            )
            out_yaml = generate_tts_infer_yaml(gsv, voice, has_gpu=True)
            raw_bytes = out_yaml.read_bytes()
            # Must decode strictly as ASCII without throwing UnicodeDecodeError
            decoded = raw_bytes.decode("ascii")
            self.assertIn("v2Pro", decoded)

    def test_vram_probe_cache_reuse_and_force_refresh(self):
        clear_gpu_probe_cache()
        fake_proc = MagicMock()
        fake_proc.returncode = 0
        fake_proc.stdout = "NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12288, 12.0\n"

        with patch("studio.core.vram_guard.subprocess.run", return_value=fake_proc) as mock_run:
            g1 = probe_gpu_fast()
            g2 = probe_gpu_fast()
            self.assertTrue(g1.has_gpu)
            self.assertEqual(g1.gpu_name, g2.gpu_name)
            self.assertEqual(mock_run.call_count, 1)

            probe_gpu_fast(force_refresh=True)
            self.assertEqual(mock_run.call_count, 2)

            clear_gpu_probe_cache()
            probe_gpu_fast()
            self.assertEqual(mock_run.call_count, 3)

    def test_pipeline_rejects_fewer_than_2_slices_and_clamps_batch_size(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gsv = root / "gsv"
            (gsv / "runtime").mkdir(parents=True)
            (gsv / "runtime" / "python.exe").write_text("", encoding="utf-8")
            (gsv / "runtime" / "ffmpeg.exe").write_text("", encoding="utf-8")
            (gsv / "GPT_SoVITS" / "configs").mkdir(parents=True)

            settings = StudioSettings(studio_root=root / "studio", gsv_root=gsv)
            voice_lib = VoiceLibrary(settings)
            engine_mgr = EngineManager(settings)
            job_mgr = JobManager(settings, voice_lib, engine_mgr)
            # Never touch a real engine worker on 127.0.0.1 while the user's studio may be running
            engine_mgr.unload_all = MagicMock()

            wav_path = root / "src.wav"
            save_wav_pcm16(wav_path, [0.2, -0.2] * 32000, 32000)
            srt_path = root / "src.srt"
            srt_path.write_text("1\n00:00:00,000 --> 00:00:01,500\n只有一句字幕。\n", encoding="utf-8")

            # Case 1: Only 1 slice -> fails cleanly with clear Chinese error
            job1 = job_mgr.create_and_start_job(
                params=TrainJobCreate(speaker_name="单句测试", enable_uvr5=False, pause_for_srt_review=False),
                media_src_path=wav_path,
                srt_src_path=srt_path,
                auto_start=False,
            )
            single_rec = SliceRecord(
                filename="c1.wav",
                wav_path=wav_path,
                start_sec=0.0,
                end_sec=1.5,
                duration=1.5,
                text="只有一句",
                lang="ZH",
                rms=0.2,
                peak=0.3,
                silence_ratio=0.1,
            )
            with patch(
                "studio.core.pipeline_runner.extract_audio_to_wav",
                side_effect=lambda inp, out, **kw: Path(shutil.copy2(str(inp), str(out))),
            ), patch("studio.core.pipeline_runner.slice_audio_by_srt", return_value=[single_rec]):
                job_mgr._run_pipeline(job1.job_id)

            res1 = job_mgr.get_job(job1.job_id)
            self.assertEqual(res1.status, "failed")
            self.assertIn("不足 2 条", res1.error)

            # Case 2: 3 slices with requested batch_size=8 -> clamped to 3 before building configs
            srt_path.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n第一句。\n\n"
                "2\n00:00:01,000 --> 00:00:02,000\n第二句。\n\n"
                "3\n00:00:02,000 --> 00:00:03,000\n第三句。\n",
                encoding="utf-8",
            )
            job2 = job_mgr.create_and_start_job(
                params=TrainJobCreate(
                    speaker_name="三句保护测试",
                    enable_uvr5=False,
                    pause_for_srt_review=False,
                    batch_size_sovits=8,
                    batch_size_gpt=8,
                ),
                media_src_path=wav_path,
                srt_src_path=srt_path,
                auto_start=False,
            )
            three_recs = [
                SliceRecord(
                    filename=f"c{i}.wav",
                    wav_path=wav_path,
                    start_sec=float(i - 1),
                    end_sec=float(i),
                    duration=1.0,
                    text=f"第{i}句",
                    lang="ZH",
                    rms=0.2,
                    peak=0.3,
                    silence_ratio=0.1,
                )
                for i in (1, 2, 3)
            ]
            captured_bs = {}

            def _stop_at_step_1a(spec):
                captured_bs["s2"] = spec.batch_size_sovits
                captured_bs["s1"] = spec.batch_size_gpt
                raise RuntimeError("stop-early-for-test")

            with patch(
                "studio.core.pipeline_runner.extract_audio_to_wav",
                side_effect=lambda inp, out, **kw: Path(shutil.copy2(str(inp), str(out))),
            ), patch(
                "studio.core.pipeline_runner.slice_audio_by_srt", return_value=three_recs
            ), patch("studio.core.pipeline_runner.build_step_1a", side_effect=_stop_at_step_1a):
                job_mgr._run_pipeline(job2.job_id)

            self.assertEqual(captured_bs["s2"], 3)
            self.assertEqual(captured_bs["s1"], 3)

    def _make_job_mgr(self, root: Path):
        gsv = root / "gsv"
        (gsv / "runtime").mkdir(parents=True)
        (gsv / "runtime" / "python.exe").write_text("", encoding="utf-8")
        (gsv / "runtime" / "ffmpeg.exe").write_text("", encoding="utf-8")
        settings = StudioSettings(studio_root=root / "studio", gsv_root=gsv)
        engine_mgr = EngineManager(settings)
        engine_mgr.unload_all = MagicMock()
        return JobManager(settings, VoiceLibrary(settings), engine_mgr)

    def test_cancel_refused_after_voice_registered_or_completed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_mgr = self._make_job_mgr(root)
            media = root / "a.wav"
            media.write_bytes(b"RIFF0000WAVE")
            st = job_mgr.create_and_start_job(TrainJobCreate(speaker_name="已入库"), media, auto_start=False)
            jdir = job_mgr._job_dir(st.job_id)
            (jdir / "slices").mkdir()
            (jdir / "slices" / "x.wav").write_bytes(b"0" * 64)

            job_mgr._update_state(st.job_id, status="running", voice_id="voice_abc")
            self.assertFalse(job_mgr.cancel_job(st.job_id))
            self.assertTrue((jdir / "slices" / "x.wav").is_file())
            self.assertEqual(job_mgr.get_job(st.job_id).status, "running")

            job_mgr._update_state(st.job_id, status="completed")
            self.assertFalse(job_mgr.cancel_job(st.job_id))
            self.assertEqual(job_mgr.get_job(st.job_id).status, "completed")

    def test_error_after_cancel_keeps_cancelled_status(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_mgr = self._make_job_mgr(root)
            media = root / "a.wav"
            save_wav_pcm16(media, [0.2, -0.2] * 16000, 32000)
            st = job_mgr.create_and_start_job(
                TrainJobCreate(speaker_name="中途取消", enable_uvr5=False), media, auto_start=False
            )

            def _extract_then_user_cancels(inp, out, **kw):
                # Simulate the user pressing cancel while FFmpeg is running, then FFmpeg failing
                job_mgr._cancel_flags[st.job_id].set()
                raise RuntimeError("FFmpeg 音频提取失败: file vanished")

            with patch("studio.core.pipeline_runner.extract_audio_to_wav", side_effect=_extract_then_user_cancels):
                job_mgr._run_pipeline(st.job_id)
            self.assertEqual(job_mgr.get_job(st.job_id).status, "cancelled")

    def test_worker_server_has_infer_lock_and_finally_cleanup(self):
        worker_src = (STUDIO_ROOT / "engines" / "indextts2" / "worker_server.py").read_text(encoding="utf-8")
        self.assertIn("_INFER_LOCK = threading.Lock()", worker_src)
        self.assertIn("with _INFER_LOCK:", worker_src)
        self.assertIn("finally:", worker_src)
        self.assertIn("Path(out_wav).unlink(missing_ok=True)", worker_src)

    def test_offline_asr_resolution_and_preflight_and_indextts2_offline_env(self):
        from studio.core.env_bootstrap import detect_preflight
        from studio.workers import asr_srt_worker

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gsv = root / "gsv"
            studio_dir = root / "studio"
            (gsv / "GPT_SoVITS" / "pretrained_models").mkdir(parents=True)
            (gsv / "tools" / "asr" / "models" / "speech_fsmn_vad_zh-cn-16k-common-pytorch").mkdir(parents=True)
            (gsv / "tools" / "asr" / "models" / "punc_ct-transformer_zh-cn-common-vocab272727-pytorch").mkdir(
                parents=True
            )
            (gsv / "tools" / "asr" / "models" / "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch").mkdir(
                parents=True
            )
            (
                gsv
                / "tools"
                / "asr"
                / "models"
                / "speech_fsmn_vad_zh-cn-16k-common-pytorch"
                / "model.pt"
            ).write_text("x", encoding="utf-8")
            (
                gsv
                / "tools"
                / "asr"
                / "models"
                / "punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
                / "model.pt"
            ).write_text("x", encoding="utf-8")
            (
                gsv
                / "tools"
                / "asr"
                / "models"
                / "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
                / "model.pt"
            ).write_text("x", encoding="utf-8")
            (gsv / "runtime").mkdir(parents=True)
            (gsv / "runtime" / "python.exe").write_text("", encoding="utf-8")

            fake_models = studio_dir / "models"
            fake_models.mkdir(parents=True)

            with patch.object(asr_srt_worker, "_STUDIO_ROOT", studio_dir):
                # Without Whisper locally, auto falls back to bundled Chinese FunASR (offline safety)
                self.assertEqual(asr_srt_worker._find_local_whisper_model(gsv, "large-v3-turbo"), "")
                self.assertEqual(asr_srt_worker.resolve_auto_engine(gsv, "auto", "large-v3-turbo"), "funasr")

                settings_no_fw = StudioSettings(studio_root=studio_dir, gsv_root=gsv)
                pf1 = {c.key: c for c in detect_preflight(settings_no_fw).checks}
                self.assertIn("faster_whisper_offline", pf1)
                self.assertFalse(pf1["faster_whisper_offline"].ok)

                # Incomplete folder (0-byte model.bin or missing config.json) must be rejected
                fw_dir = fake_models / "faster-whisper-large-v3-turbo"
                fw_dir.mkdir()
                (fw_dir / "model.bin").write_bytes(b"")
                self.assertEqual(asr_srt_worker._find_local_whisper_model(gsv, "large-v3-turbo"), "")
                self.assertFalse({c.key: c for c in detect_preflight(settings_no_fw).checks}["faster_whisper_offline"].ok)

                # With bundled faster-whisper-large-v3-turbo complete under studio/models, auto & yue pick faster_whisper locally
                (fw_dir / "model.bin").write_text("x", encoding="utf-8")
                (fw_dir / "config.json").write_text("{}", encoding="utf-8")
                self.assertEqual(asr_srt_worker._find_local_whisper_model(gsv, "large-v3-turbo"), "")
                self.assertFalse({c.key: c for c in detect_preflight(settings_no_fw).checks}["faster_whisper_offline"].ok)
                (fw_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

                self.assertEqual(asr_srt_worker._find_local_whisper_model(gsv, "large-v3-turbo"), str(fw_dir))
                self.assertEqual(asr_srt_worker.resolve_auto_engine(gsv, "auto", "large-v3-turbo"), "faster_whisper")
                self.assertEqual(asr_srt_worker.resolve_auto_engine(gsv, "yue", "large-v3-turbo"), "faster_whisper")
                self.assertEqual(asr_srt_worker.resolve_auto_engine(gsv, "zh", "large-v3-turbo"), "funasr")

                pf2 = {c.key: c for c in detect_preflight(settings_no_fw).checks}
                self.assertTrue(pf2["faster_whisper_offline"].ok)

        # Older GTX GPUs without FP16 must select float32 cleanly rather than crashing
        with patch("ctranslate2.get_supported_compute_types", return_value={"float32", "int8_float32"}):
            self.assertEqual(asr_srt_worker._pick_whisper_compute_type("cuda"), "int8_float32")
        self.assertEqual(asr_srt_worker._pick_whisper_compute_type("cpu"), "int8")

        em_src = (STUDIO_ROOT / "studio" / "core" / "engine_manager.py").read_text(encoding="utf-8")
        self.assertIn('env["HF_HUB_OFFLINE"] = "1"', em_src)
        self.assertIn('env["TRANSFORMERS_OFFLINE"] = "1"', em_src)

    def test_voice_library_path_traversal_and_scan_deduplication(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gsv = root / "gsv"
            (gsv / "GPT_weights_v2Pro").mkdir(parents=True)
            (gsv / "SoVITS_weights_v2Pro").mkdir(parents=True)
            (gsv / "runtime").mkdir(parents=True)
            (gsv / "runtime" / "python.exe").write_text("", encoding="utf-8")
            (gsv / "GPT_SoVITS").mkdir(parents=True)
            (gsv / "tools").mkdir(parents=True)
            for ep in (4, 8, 12):
                (gsv / "GPT_weights_v2Pro" / f"Hero-e{ep}.ckpt").write_text("g", encoding="utf-8")
                (gsv / "SoVITS_weights_v2Pro" / f"Hero_e{ep}_s100.pth").write_text("s", encoding="utf-8")

            lib = VoiceLibrary(StudioSettings(studio_root=root / "studio", gsv_root=gsv))
            for bad_id in ("../escape", "..", "a/b", "a\\b", ""):
                self.assertIsNone(lib.get_voice(bad_id))
                self.assertFalse(lib.delete_voice(bad_id))
                with self.assertRaises(ValueError):
                    lib.save_voice(VoiceProfile(voice_id=bad_id, name="bad"))

            added = lib.scan_existing_package()
            self.assertEqual(added, 1)
            voices = lib.list_voices()
            self.assertEqual(len(voices), 1)
            self.assertIn("Hero-e12.ckpt", voices[0].gpt_weight)
            self.assertIn("Hero_e12_s100.pth", voices[0].sovits_weight)

            # Second scan must add 0 duplicate cards
            self.assertEqual(lib.scan_existing_package(), 0)

    def test_http_error_detail_surfacing_and_epochs_bounds(self):
        import urllib.error
        from pydantic import ValidationError
        from studio.core.engine_manager import _extract_http_error_detail, _http_post_json

        self.assertEqual(_extract_http_error_detail(b'{"message": "ref audio too short"}'), "ref audio too short")
        self.assertEqual(_extract_http_error_detail(b'{"detail": "bad input"}'), "bad input")

        http_err = urllib.error.HTTPError(
            url="http://127.0.0.1:9882/synthesize",
            code=500,
            msg="Internal Server Error",
            hdrs=None,
            fp=io.BytesIO(b'{"message": "CUDA OOM"}'),
        )
        with patch("studio.core.engine_manager._NO_PROXY_OPENER.open", side_effect=http_err):
            code, body = _http_post_json("http://127.0.0.1:9882/synthesize", {"text": "hi"})
        self.assertEqual(code, 500)
        self.assertEqual(_extract_http_error_detail(body), "CUDA OOM")

        with self.assertRaises(ValidationError):
            TrainJobCreate(speaker_name="bad", sovits_epochs=0)
        with self.assertRaises(ValidationError):
            TrainJobCreate(speaker_name="bad", gpt_epochs=0)

        em_src = (STUDIO_ROOT / "studio" / "core" / "engine_manager.py").read_text(encoding="utf-8")
        self.assertIn('self.settings.gsv_root / "runtime"', em_src)


if __name__ == "__main__":
    unittest.main()
