"""Exercise precision selection without pretending to emulate GPU kernels."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.core.vram_guard import parse_nvidia_smi_output, recommend_profile
from studio.workers.asr_srt_worker import _pick_whisper_compute_type


class TestGpuCompatibility(unittest.TestCase):
    def test_precision_matrix(self):
        spec = importlib.util.spec_from_file_location("vf_gpu", ROOT / "engines/indextts2/worker_server.py")
        worker = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ):
            spec.loader.exec_module(worker)
        worker._MODEL_DIR = ROOT

        def fake_model(cfg_path, model_dir, use_bf16, use_cuda_kernel):
            return use_bf16, use_cuda_kernel

        worker._index_module = lambda: SimpleNamespace(IndexTTS2=fake_model)
        for name, ram, sm, gsv_half, index_bf16 in (
            ("GTX 1060", 6, 6.1, False, False),
            ("GTX 1080 Ti", 11, 6.1, False, False),
            ("GTX 1650", 4, 7.5, False, False),
            ("GTX 1660 SUPER", 6, 7.5, False, False),
            ("RTX 2060", 6, 7.5, True, False),
            ("RTX 3060", 12, 8.6, True, True),
            ("RTX 4060", 8, 8.9, True, True),
            ("RTX 5070 Ti Laptop GPU", 12, 12.0, True, True),
            ("RTX 5090", 32, 12.0, True, True),
            ("CPU", 0, 0, False, False),
        ):
            with self.subTest(name=name):
                if ram:
                    hw = parse_nvidia_smi_output(f"NVIDIA GeForce {name}, {ram * 1024}, N/A")
                    self.assertEqual((hw.sm_version, hw.vram_gb), (sm, ram))
                self.assertEqual(recommend_profile(ram, sm, name).is_half, gsv_half)
                torch = MagicMock()
                torch.cuda.is_available.return_value = bool(ram)
                torch.cuda.get_device_capability.return_value = divmod(round(sm * 10), 10)
                with patch.dict(sys.modules, {"torch": torch}):
                    for supported in (False, True):
                        worker._TTS_INSTANCE = None
                        torch.cuda.is_bf16_supported.return_value = supported
                        self.assertEqual(worker._ensure_loaded(), (index_bf16 and supported, False))
                if sm < 8:
                    torch.cuda.is_bf16_supported.assert_not_called()

    def test_whisper_never_assumes_half_precision_after_failed_probe(self):
        ct = MagicMock()
        with patch.dict(sys.modules, {"ctranslate2": ct}):
            ct.get_supported_compute_types.side_effect = RuntimeError("probe failed")
            self.assertEqual(_pick_whisper_compute_type("cuda"), "float32")
            ct.get_supported_compute_types.side_effect = None
            for supported, expected in ((set(), "float32"), ({"float16", "float32"}, "float16"),
                                        ({"int8_float32", "float32"}, "int8_float32")):
                ct.get_supported_compute_types.return_value = supported
                self.assertEqual(_pick_whisper_compute_type("cuda"), expected)
