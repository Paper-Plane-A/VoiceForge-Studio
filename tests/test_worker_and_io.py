"""Worker, file publication and download lifetime regressions. Uses isolated, fake models."""

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from studio.api.upload_utils import ZipResponse
from studio.config import StudioSettings
from studio.core import process_guard
from studio.core.engine_manager import EngineManager
from studio.core.training_builder import find_latest_trained_weights
from studio.core.voice_library import VoiceLibrary
from studio.main import create_app
from studio.models import BatchSynthesizeRequest, VoiceProfile


class TestWorkersAndIO(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gsv = self.root / "离线测试"
        self.gsv.mkdir()
        self.settings = StudioSettings(studio_root=self.root / "工作台", gsv_root=self.gsv)
        self.addCleanup(os.chdir, os.getcwd())
        self.voice = VoiceProfile(voice_id="v1", name="语音")

    def test_config_recovers_from_invalid_paths_and_bom(self):
        self.settings.config_file.write_text(json.dumps({
            "data_dir": None, "indextts2_dir": [], "studio_port": "bad", "indextts2_port": 100000,
            "allow_network_downloads": True, "gsv_api_port": 9879,
        }), encoding="utf-8-sig")
        s = StudioSettings(studio_root=self.settings.studio_root, gsv_root=self.gsv)
        self.assertEqual((s.studio_port, s.indextts2_port, s.gsv_api_port), (9876, 9882, 9879))
        self.assertEqual(s.data_dir, self.settings.data_dir)
        self.assertEqual(s.indextts2_dir, self.settings.indextts2_dir)
        self.assertFalse(s.allow_network_downloads)

    def test_lifecycle_unregisters_and_json_nan_fails_without_500(self):
        before = list(process_guard._CALLBACKS)
        app = create_app(self.settings)
        with TestClient(app) as client:
            self.assertEqual(len(process_guard._CALLBACKS), len(before) + 2)
            r = client.post("/api/tts/synthesize", headers={"content-type": "application/json"},
                            content=b'{"voice_id":"v","text":"T","speed_factor":NaN}')
            self.assertEqual(r.status_code, 422)
        self.assertEqual(process_guard._CALLBACKS, before)

    def test_gag_launch_filters_unrelated_executables(self):
        app = create_app(self.settings)
        client = TestClient(app)
        (self.gsv / "GAG_unrelated.exe").touch()
        with patch("studio.api.routes_voices.subprocess.Popen") as start:
            self.assertEqual(client.post("/api/voices/launch-gag").status_code, 404)
            start.assert_not_called()
            (self.gsv / "GAG_v0.4.3.exe").touch()
            self.assertEqual(client.post("/api/voices/launch-gag").status_code, 200)
            self.assertEqual(start.call_args.args[0][0], str(self.gsv / "GAG_v0.4.3.exe"))

    def test_v4_lora_export_and_nearby_stem(self):
        for directory, names in [
            ("GPT_weights_v4", ["A-e4.ckpt", "A-e9.ckpt", "A-evil-e99.ckpt"]),
            ("SoVITS_weights_v4", ["A_e4_s300_l32.pth", "A_e8_s600_l32.pth", "A_extra_e99_s90.pth"]),
        ]:
            folder = self.gsv / directory
            folder.mkdir()
            for file in names:
                (folder / file).touch()
        weights = find_latest_trained_weights(self.gsv, "A", "v4")
        self.assertEqual(weights, ("GPT_weights_v4/A-e9.ckpt", "SoVITS_weights_v4/A_e8_s600_l32.pth"))
        lib = VoiceLibrary(self.settings)
        self.assertEqual(lib.scan_existing_package(), 1)
        self.assertEqual(lib.list_voices()[0].sovits_weight, weights[1])
        self.assertEqual(lib.scan_existing_package(), 0)

    def test_reference_conversion_does_not_block_delete_or_restore_deleted_profile(self):
        lib = VoiceLibrary(self.settings)
        lib.save_voice(self.voice)
        source = self.root / "input.flac"
        source.touch()
        deleted = threading.Event()

        def remove():
            if lib.delete_voice("v1"):
                deleted.set()

        th = threading.Thread(target=remove, daemon=True)

        def convert(src, dest, **kwargs):
            th.start()
            self.assertTrue(deleted.wait(2))
            dest.write_bytes(b"wav")

        with patch("studio.core.voice_library.extract_audio_to_wav", side_effect=convert):
            self.assertIsNone(lib.update_voice_reference("v1", source, ffmpeg_bin="mock"))
        th.join(2)
        self.assertFalse(list(lib.voices_dir.iterdir()))

    def test_index_worker_internal_type_error_not_retried_and_output_unlinked(self):
        spec = importlib.util.spec_from_file_location("vf_index_worker", ROOT / "engines/indextts2/worker_server.py")
        worker = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ):
            spec.loader.exec_module(worker)
        calls = []

        class FakeTTS:
            def infer(self, spk_audio_prompt, text, output_path, lang):
                calls.append(Path(output_path))
                raise TypeError("inside model")

        with patch.object(worker, "_ensure_loaded", return_value=FakeTTS()), \
             patch.dict(sys.modules, {"torch": MagicMock()}), patch.object(worker.traceback, "print_exc"):
            req = worker.IndexTTSRequest(spk_audio_prompt="x", text="话", speed_factor=1.2)
            self.assertEqual(worker.synthesize(req).status_code, 500)
            self.assertEqual(len(calls), 1)
            self.assertFalse(calls[0].exists())
            req.emo_vector = [float("nan")] * 8
            self.assertEqual(worker.synthesize(req).status_code, 400)
            self.assertEqual(len(calls), 1)
            client = TestClient(worker.APP)
            self.assertEqual(client.get("/health", headers={"Origin": "https://example.invalid"}).status_code, 403)

    def test_asr_retains_detected_language_and_rejects_missing_tokenizer(self):
        from studio.workers import asr_srt_worker as asr
        target = self.root / "台词.srt"
        source = self.root / "a.wav"
        source.touch()
        with patch.object(sys, "path", list(sys.path)), patch.object(asr, "_find_local_whisper_model",
                                                                   return_value=str(self.gsv)):
            with self.assertRaises(FileNotFoundError):
                asr.run_faster_whisper(self.gsv, source, "auto", "large-v3-turbo", False)
        args = ["worker", "--gsv-root", str(self.gsv), "--input", str(source), "--output-srt", str(target),
                "--lang", "auto", "--engine", "faster_whisper"]
        with patch.object(sys, "argv", args), patch.object(asr, "_convert_16k_mono", return_value=source), \
             patch.object(asr, "run_faster_whisper", return_value=([(0, 4, "你好")], "你好", "yue")), \
             patch("builtins.print"):
            self.assertEqual(asr.main(), 0)
        self.assertEqual(target.with_suffix(".lang").read_text(encoding="utf-8"), "yue")

    def test_roformer_with_embedded_config_and_private_temp_cleanup(self):
        from studio.workers import uvr5_worker as uvr
        weights = self.gsv / "tools/uvr5/uvr5_weights"
        weights.mkdir(parents=True)
        model = "model_bs_roformer_ep_317_sdr_12.9755"
        (weights / (model + ".ckpt")).touch()
        (weights / "HP5_only_main_vocal.pth").touch()
        with patch.object(uvr, "_setup_sys_path"), patch.object(uvr, "_ensure_stereo_44k"), \
             patch.object(uvr, "_run_uvr_step", side_effect=RuntimeError("test")) as step:
            with self.assertRaisesRegex(RuntimeError, "test"):
                uvr.run_uvr5(self.gsv, self.root / "a.wav", self.root / "out.wav", device="cpu")
            self.assertEqual(step.call_args.kwargs["model_name"], model)
            self.assertFalse(step.call_args.kwargs["is_half"])
            self.assertFalse(step.call_args.kwargs["vocal_dir"].parent.exists())

    def test_bad_batch_wav_rejected_and_failed_spool_closed(self):
        manager = EngineManager(self.settings)
        req = BatchSynthesizeRequest(voice_id="v1", lines=["台词"])
        files = []

        def build(out):
            files.append(out)
            manager.batch_synthesize_to_zip(self.voice, req, lambda voice, r: b"invalid", output=out)

        with self.assertRaises(ValueError):
            ZipResponse(build, {})
        self.assertTrue(files[0].closed)

    def test_zip_spool_rollover_and_disconnect(self):
        resp = ZipResponse(lambda out: out.write(b"x" * (9 * 1024 ** 2)), {})
        self.assertTrue(resp.spool._rolled)
        self.assertEqual(int(resp.headers["Content-Length"]), 9 * 1024 ** 2)
        self.assertLessEqual(len(next(resp._chunks())), 256 * 1024)

        async def receive():
            return {"type": "http.disconnect"}

        async def send(event):
            await asyncio.sleep(0)

        asyncio.run(resp({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send))
        self.assertTrue(resp.spool.closed)

    def test_worker_temp_reclaimed_on_startup_failure_or_asr_timeout(self):
        engine = EngineManager(self.settings)
        (self.settings.indextts2_dir / "repo").mkdir()
        (self.settings.indextts2_dir / "worker_server.py").touch()
        with patch("studio.core.engine_manager.find_indextts2_model_dir", return_value=self.root), \
             patch("studio.core.engine_manager.find_indextts2_python", return_value=Path(sys.executable)), \
             patch.object(engine, "_check_port"), \
             patch("studio.core.engine_manager.subprocess.Popen", side_effect=OSError("test")) as create:
            with self.assertRaises(OSError):
                engine._ensure_indextts2_worker()
            self.assertFalse(Path(create.call_args.kwargs["env"]["TEMP"]).exists())
            self.assertIsNone(engine._idx_temp)
        with patch("studio.core.engine_manager.find_runtime_python", return_value=sys.executable), \
             patch("studio.core.engine_manager.subprocess.Popen") as create, \
             patch("studio.core.engine_manager.stream_process", side_effect=TimeoutError()):
            with self.assertRaises(TimeoutError):
                engine.auto_transcribe_clip(self.root / "x.wav")
            self.assertFalse(Path(create.call_args.kwargs["env"]["TEMP"]).exists())

    def test_gsv_duration_checked_before_asr_and_detected_language_propagated(self):
        from studio.core.audio_slicer import save_wav_pcm16
        from studio.core.srt_utils import to_infer_lang
        self.assertEqual(to_infer_lang("auto"), "auto")
        app = create_app(self.settings)
        client = TestClient(app)
        wav = self.root / "test.wav"

        def send(seconds):
            save_wav_pcm16(wav, [0.2, -0.2] * (4000 * seconds), 8000)
            return client.post("/api/tts/zero-shot", files={"ref_audio": ("v.wav", wav.read_bytes())},
                               data={"target_text": "hello", "prompt_lang": "auto"})

        with patch("studio.api.routes_tts.find_ffmpeg", return_value=None), \
             patch.object(app.state.engine_mgr, "auto_transcribe_clip", return_value={"lang": "en", "text": "A"}) as asr, \
             patch.object(app.state.engine_mgr, "synthesize_zero_shot_gsv", return_value=b"RIFF") as synth:
            self.assertEqual(send(1).status_code, 400)
            asr.assert_not_called()
            self.assertEqual(send(4).status_code, 200)
            self.assertEqual(synth.call_args.kwargs["prompt_lang"], "en")

    def test_rejects_unsafe_emotion_suffix_and_invalid_training_controls(self):
        from studio.models import TrainJobCreate
        client = TestClient(create_app(self.settings))
        response = client.post("/api/emotions/analyze", files={"files": ("file.wav:stream", b"audio")})
        self.assertEqual(response.status_code, 400)
        self.assertFalse(list((self.settings.outputs_dir / "emotions").iterdir()))
        for opts in ({"merge_gap_sec": float("nan")}, {"asr_engine": "unknown"}):
            with self.assertRaises(ValueError):
                TrainJobCreate(speaker_name="A", **opts)
