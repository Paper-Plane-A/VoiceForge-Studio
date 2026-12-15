"""Regression cases found by the isolated CUDA inference runs."""

import importlib.util
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.config import StudioSettings
from studio.core.engine_manager import EngineBusyError, EngineManager
from studio.core.env_bootstrap import check_gsv_offline_assets, find_indextts2_model_dir
from studio.models import VoiceProfile


class TestInferenceLifecycle(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.gsv = self.root / "引擎"
        self.gsv.mkdir()
        self.settings = StudioSettings(studio_root=self.root / "界面", gsv_root=self.gsv)
        self.engine = EngineManager(self.settings)
        self.voice = VoiceProfile(voice_id="abc", name="语音", gpt_weight="A.ckpt", sovits_weight="A.pth")
        (self.gsv / "api_v2.py").write_bytes(b"test")
        self.idx_script = self.settings.studio_root / "engines/indextts2/worker_server.py"
        self.idx_script.write_bytes(b"test")
        for name in ("A.ckpt", "A.pth", "B.pth"):
            (self.gsv / name).write_bytes(b"test")

    def test_initial_weights_are_loaded_once_then_only_changed_weights_switch(self):
        with patch("studio.core.engine_manager.get_full_gpu_dict", return_value={"has_gpu": True, "is_half": True}), \
             patch("studio.core.engine_manager.find_runtime_python", return_value=sys.executable), \
             patch("studio.core.engine_manager.subprocess.Popen") as create, \
             patch.object(self.engine, "_wait_ready"), patch.object(self.engine, "_check_port"), \
             patch("studio.core.engine_manager._http_get_json", return_value=(200, b"")) as get, \
             patch("studio.core.engine_manager.stop_process"):
            try:
                self.engine._ensure_gsv_worker(self.voice)
                cmd = create.call_args.args[0]
                cfg = Path(cmd[cmd.index("-c") + 1])
                self.assertTrue(cfg.is_file())
                self.assertNotIn(self.gsv, cfg.parents)
                self.assertIn("A.ckpt", cfg.read_text(encoding="utf-8"))
                env = create.call_args.kwargs["env"]
                for key in ("TEMP", "TMP", "TMPDIR"):
                    self.assertEqual(str(cfg.parent), env[key])
                self.assertFalse((self.gsv / "TEMP").exists())
                self.assertEqual(self.gsv / "runtime" / "nltk_data", Path(env["NLTK_DATA"]))
                self.engine._switch_gsv_weights("A.ckpt", "A.pth")
                get.assert_not_called()
                self.engine._switch_gsv_weights("A.ckpt", "B.pth")
                get.assert_called_once()
                self.assertIn("/set_sovits_weights?weights_path=B.pth", get.call_args.args[0])
            finally:
                self.engine.unload_all()
            self.assertFalse(cfg.parent.exists())
            self.assertFalse(self.engine._loaded_gpt_rel)
            self.assertFalse(self.engine._loaded_sovits_rel)
            self.assertIsNone(self.engine._gsv_temp)

    def test_failed_cold_start_does_not_publish_cache_or_leave_config(self):
        with patch.object(self.engine, "_check_port"), \
             patch("studio.core.engine_manager.get_full_gpu_dict", return_value={"has_gpu": True, "is_half": True}), \
             patch("studio.core.engine_manager.find_runtime_python", return_value=sys.executable), \
             patch("studio.core.engine_manager.subprocess.Popen") as create, \
             patch.object(self.engine, "_wait_ready", side_effect=TimeoutError()), \
             patch("studio.core.engine_manager.stop_process") as stop:
            with self.assertRaises(TimeoutError):
                self.engine._ensure_gsv_worker(self.voice)
            stop.assert_called_once_with(create.return_value)
            self.assertIsNone(self.engine._gsv_proc)
            self.assertIsNone(self.engine._gsv_temp)
            self.assertFalse(self.engine._loaded_gpt_rel)
            self.assertFalse(self.engine._loaded_sovits_rel)
            self.assertFalse(Path(create.call_args.kwargs["env"]["TEMP"]).exists())

    def test_missing_weights_never_fall_back_or_disrupt_loaded_engine(self):
        old = self.engine._idx_proc = MagicMock()
        with patch("studio.core.engine_manager.stop_process") as stop, \
             patch("studio.core.engine_manager.subprocess.Popen") as create:
            for name in ("A.ckpt", "A.pth"):
                p = self.gsv / name
                p.unlink()
                with self.assertRaises(ValueError):
                    self.engine._ensure_gsv_worker(self.voice)
                p.touch()
                with self.assertRaises(ValueError):
                    self.engine._ensure_gsv_worker(self.voice)
                p.write_bytes(b"test")
            self.assertIs(self.engine._idx_proc, old)
            stop.assert_not_called()
            create.assert_not_called()

    def test_missing_index_preserves_current_gsv_worker(self):
        old = self.engine._gsv_proc = MagicMock()
        with patch("studio.core.engine_manager.stop_process") as stop:
            with self.assertRaises(RuntimeError):
                self.engine._ensure_indextts2_worker()
            self.assertIs(self.engine._gsv_proc, old)
            stop.assert_not_called()

    def test_missing_gsv_dependency_detected_before_implicit_download_or_import(self):
        for loader, asset in (
            ("GPT_SoVITS/text/g2pw/onnx_api.py", "GPT_SoVITS/text/G2PWModel/g2pW.onnx"),
            ("GPT_SoVITS/text/LangSegmenter/langsegmenter.py", "GPT_SoVITS/pretrained_models/fast_langdetect/lid.176.bin"),
            ("tools/audio_sr.py", "tools/AP_BWE_main/models/model.py"),
        ):
            script, model = self.gsv / loader, self.gsv / asset
            script.parent.mkdir(parents=True, exist_ok=True)
            script.touch()
            with patch("studio.core.engine_manager.subprocess.Popen") as start, \
                 patch.object(self.engine, "stop_indextts2") as stop:
                with self.assertRaisesRegex(ValueError, model.name):
                    self.engine._ensure_gsv_worker(self.voice)
                start.assert_not_called()
                stop.assert_not_called()
            model.parent.mkdir(parents=True, exist_ok=True)
            model.touch()
            with self.assertRaises(ValueError):
                check_gsv_offline_assets(self.gsv)
            model.write_bytes(b"x")
            check_gsv_offline_assets(self.gsv)

    def test_nltk_download_dependencies_both_checked_in_portable_runtime(self):
        loader = self.gsv / "runtime/Lib/site-packages/g2p_en/g2p.py"
        loader.parent.mkdir(parents=True)
        loader.touch()
        nltk = self.gsv / "runtime/nltk_data"
        for rel in ("corpora/cmudict.zip", "taggers/averaged_perceptron_tagger.zip"):
            asset = nltk / rel
            with self.assertRaisesRegex(ValueError, asset.name):
                check_gsv_offline_assets(self.gsv)
            asset.parent.mkdir(parents=True)
            asset.write_bytes(b"x")
        check_gsv_offline_assets(self.gsv)

    def test_worker_uses_exactly_the_complete_tree_selected_at_preflight(self):
        idx = self.settings.indextts2_dir
        (idx / "runtime").mkdir(parents=True)
        (idx / "runtime/python.exe").touch()
        first = idx / "repo/checkpoints"
        backup = idx / "checkpoints"
        first.mkdir(parents=True)
        backup.mkdir()
        (first / "config.yaml").write_bytes(b"x")
        for rel in ("config.yaml", "gpt.pth", "s2mel.pth"):
            (backup / rel).write_bytes(b"x")
        self.assertEqual(find_indextts2_model_dir(idx), backup)
        with patch.object(self.engine, "_wait_ready"), patch.object(self.engine, "_check_port"), \
             patch("studio.core.engine_manager.subprocess.Popen") as create, \
             patch("studio.core.engine_manager.stop_process"):
            try:
                self.engine._ensure_indextts2_worker()
                cmd = create.call_args.args[0]
                self.assertEqual(Path(cmd[cmd.index("--model-dir") + 1]), backup)
                env = create.call_args.kwargs["env"]
                for key in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "TRANSFORMERS_OFFLINE",
                            "MODELSCOPE_OFFLINE", "HF_DATASETS_OFFLINE"):
                    self.assertEqual(env[key], "1")
            finally:
                self.engine.unload_all()
        for rel in ("gpt.pth", "s2mel.pth"):
            (first / rel).write_bytes(b"x")
        self.assertEqual(find_indextts2_model_dir(idx), first)
        # Neither of these partial trees would be valid for 2.5.
        (idx / "repo/indextts").mkdir()
        (idx / "repo/indextts/infer_v2_5.py").touch()
        self.assertIsNone(find_indextts2_model_dir(idx))

    def _worker(self):
        spec = importlib.util.spec_from_file_location("vf_lifecycle", ROOT / "engines/indextts2/worker_server.py")
        worker = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ):
            spec.loader.exec_module(worker)
        return worker

    def test_lazy_load_rechecks_download_prone_index_assets(self):
        worker = self._worker()
        worker._REPO_DIR = self.root / "repo"
        worker._MODEL_DIR = worker._REPO_DIR / "checkpoints"
        script = worker._REPO_DIR / "indextts/infer_v2_5.py"
        script.parent.mkdir(parents=True)
        script.touch()
        with patch.object(sys, "path", sys.path[:]):
            for rel in ("w2v-bert-2.0/model.safetensors", "campplus_cn_common.bin",
                        "bigvgan/bigvgan_generator.pt"):
                asset = worker._MODEL_DIR / "hf_cache" / rel
                with self.assertRaisesRegex(FileNotFoundError, asset.name):
                    worker._ensure_loaded()
                asset.parent.mkdir(parents=True, exist_ok=True)
                asset.touch()
                with self.assertRaisesRegex(FileNotFoundError, asset.name):
                    worker._ensure_loaded()
                asset.write_bytes(b"x")

    def test_text_mode_reuses_qwen_and_reclaims_it_on_other_modes(self):
        worker = self._worker()
        calls = []

        class FakeTTS:
            qwen_emo = None

            def infer(self, spk_audio_prompt, text, output_path, lang, **kwargs):
                calls.append((self.qwen_emo, lang, worker._INFER_LOCK.locked()))
                Path(output_path).write_bytes(b"RIFF" + b"x" * 64)

        tts = FakeTTS()
        tts.model_dir = str(self.root)
        tts.cfg = MagicMock(qwen_emo_path="qwen")
        (self.root / "qwen").mkdir()
        worker._TTS_INSTANCE = tts
        torch, models = MagicMock(), MagicMock()
        torch.cuda.is_available.return_value = True
        models.QwenEmotion.side_effect = [object(), object()]
        with patch.dict(sys.modules, {"torch": torch, "indextts.infer_v2_5": models}), \
             patch.object(worker.gc, "collect") as collect:
            for mode in ("text", "text", "same", "vector", "text", "audio"):
                req = worker.IndexTTSRequest(text="你好", spk_audio_prompt="a.wav",
                                             emo_mode=mode, emo_audio_prompt="e.wav", lang="auto")
                self.assertEqual(worker.synthesize(req).status_code, 200)
            self.assertEqual(models.QwenEmotion.call_count, 2)
            self.assertEqual(collect.call_count, 2)
            self.assertEqual(torch.cuda.empty_cache.call_count, 2)
            self.assertIsNotNone(calls[0][0])
            self.assertIs(calls[0][0], calls[1][0])
            self.assertIsNot(calls[0][0], calls[4][0])
            self.assertIsNotNone(calls[4][0])
            for i in (2, 3, 5):
                self.assertIsNone(calls[i][0])
            self.assertTrue(all(lang == "ZH" and locked for _, lang, locked in calls))

    def test_language_argument_and_cpu_only_cleanup(self):
        worker = self._worker()
        seen = []

        class FakeTTS:
            qwen_emo = object()

            def infer(self, spk_audio_prompt, text, output_path, lang):
                seen.append(lang)
                Path(output_path).write_bytes(b"RIFF" + b"x" * 64)

        worker._TTS_INSTANCE = FakeTTS()
        torch = MagicMock()
        torch.cuda.is_available.return_value = False
        with patch.dict(sys.modules, {"torch": torch}):
            for lang in ("", "auto", "en", "ja"):
                req = worker.IndexTTSRequest(text="Test", spk_audio_prompt="a.wav", lang=lang)
                self.assertEqual(worker.synthesize(req).status_code, 200)
            self.assertEqual(seen, ["ZH", "ZH", "EN", "JA"])
            self.assertIsNone(worker._TTS_INSTANCE.qwen_emo)
            torch.cuda.empty_cache.assert_not_called()

    def test_busy_port_or_missing_entry_point_preserves_other_engine(self):
        idx = self.settings.indextts2_dir
        (idx / "repo").mkdir()
        with socket.socket() as taken, \
             patch("studio.core.engine_manager.find_indextts2_model_dir", return_value=idx), \
             patch("studio.core.engine_manager.find_indextts2_python", return_value=Path(sys.executable)), \
             patch("studio.core.engine_manager.find_runtime_python", return_value=sys.executable), \
             patch("studio.core.engine_manager.stop_process") as stop, \
             patch("studio.core.engine_manager.subprocess.Popen") as create:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            port = taken.getsockname()[1]
            for attr, script, target, launch in (
                ("_gsv_proc", self.idx_script, "indextts2_port", self.engine._ensure_indextts2_worker),
                ("_idx_proc", self.gsv / "api_v2.py", "gsv_api_port", lambda: self.engine._ensure_gsv_worker(self.voice)),
            ):
                with self.subTest(target=target), patch.object(self.settings, target, port), \
                     patch.object(self.engine, attr, MagicMock()) as old:
                    with self.assertRaisesRegex(EngineBusyError, str(port)):
                        launch()
                    self.assertIs(getattr(self.engine, attr), old)
                    script.unlink()
                    with self.assertRaisesRegex(RuntimeError, script.name):
                        launch()
                    self.assertIs(getattr(self.engine, attr), old)
            stop.assert_not_called()
            create.assert_not_called()

    def test_missing_dependency_of_25_does_not_start_older_downloader(self):
        worker = self._worker()
        for failure in (ModuleNotFoundError(name="modelscope"), ImportError("incompatible dependency")):
            with patch.object(worker.importlib, "import_module", side_effect=failure) as load:
                with self.assertRaises(ImportError):
                    worker._index_module()
                load.assert_called_once_with("indextts.infer_v2_5")
        legacy = object()
        missing = ModuleNotFoundError(name="indextts.infer_v2_5")
        with patch.object(worker.importlib, "import_module", side_effect=[missing, legacy]) as load:
            self.assertIs(worker._index_module(), legacy)
            self.assertEqual(load.call_args.args[0], "indextts.infer_v2")

    def test_intentionally_shared_port_checked_after_stopping_other_worker(self):
        order = []
        with patch.object(self.engine, "_check_port", side_effect=lambda port: order.append(port)):
            self.engine._prepare_worker_port(9880, 9880, lambda: order.append("stop"))
        self.assertEqual(order, ["stop", 9880])
