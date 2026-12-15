# -*- coding: utf-8 -*-
"""Tests for atomic GAG_config.json sync, distribution sanitization, and VoiceLibrary."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import pydantic  # noqa: F401
    from studio.config import StudioSettings
    from studio.core.gag_sync import create_clean_gag_config, sync_voice_to_gag
    from studio.core.voice_library import VoiceLibrary, generate_tts_infer_yaml
    from studio.models import VoiceProfile

    HAS_PYDANTIC = True
except ImportError:
    HAS_PYDANTIC = False


@unittest.skipUnless(HAS_PYDANTIC, "pydantic is not installed in this Python interpreter")
class TestGagAndVoices(unittest.TestCase):
    def test_atomic_gag_sync_preserves_existing_and_backs_up(self):
        with tempfile.TemporaryDirectory() as td:
            gsv = Path(td)
            orig = {
                "api_url": "http://127.0.0.1:9880",
                "presets": {"Default": {"gpt_model": ""}, "Existing": {"gpt_model": "a.ckpt"}},
                "current_preset": "Existing",
            }
            (gsv / "GAG_config.json").write_text(json.dumps(orig), encoding="utf-8")
            ref_wav = gsv / "studio_data" / "voices" / "v1" / "ref.wav"
            ref_wav.parent.mkdir(parents=True)
            ref_wav.write_bytes(b"RIFF")

            voice = VoiceProfile(
                voice_id="v1",
                name="新角色小星",
                version="v2Pro",
                language="zh",
                gpt_weight="GPT_weights_v2Pro/新角色-e15.ckpt",
                sovits_weight="SoVITS_weights_v2Pro/新角色_e8_s200.pth",
                ref_audio_path=str(ref_wav),
                ref_text="测试台词",
                ref_lang="zh",
            )
            cfg_path = sync_voice_to_gag(gsv, voice, set_current=True)
            self.assertTrue((gsv / "GAG_config.json.bak").is_file())
            updated = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertIn("Existing", updated["presets"])
            self.assertIn("新角色小星", updated["presets"])
            self.assertEqual(updated["current_preset"], "新角色小星")
            self.assertEqual(updated["presets"]["新角色小星"]["prompt_lang"], "all_zh")

            clean_p = gsv / "clean_GAG_config.json"
            create_clean_gag_config(clean_p)
            clean_data = json.loads(clean_p.read_text(encoding="utf-8"))
            self.assertEqual(list(clean_data["presets"].keys()), ["Default"])
            self.assertEqual(clean_data["current_preset"], "Default")

    def test_voice_library_register_scan_and_yaml(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gsv = root / "gsv"
            (gsv / "GPT_SoVITS" / "configs").mkdir(parents=True)
            (gsv / "tools").mkdir(parents=True)
            (gsv / "webui.py").write_text("", encoding="utf-8")
            (gsv / "GPT_weights_v2Pro").mkdir(parents=True)
            (gsv / "SoVITS_weights_v2Pro").mkdir(parents=True)
            (gsv / "GPT_weights_v2Pro" / "Dania-e15.ckpt").write_text("g", encoding="utf-8")
            (gsv / "SoVITS_weights_v2Pro" / "Dania_e8_s300.pth").write_text("s", encoding="utf-8")

            settings = StudioSettings(studio_root=root / "studio", gsv_root=gsv)
            lib = VoiceLibrary(settings)

            ref_src = root / "ref_clip.wav"
            ref_src.write_bytes(b"RIFF0000WAVE")
            prof = lib.register_trained_voice(
                name="测试角色",
                version="v2Pro",
                language="zh",
                gpt_weight="GPT_weights_v2Pro/Test-e15.ckpt",
                sovits_weight="SoVITS_weights_v2Pro/Test_e8_s100.pth",
                ref_audio_src=ref_src,
                aux_ref_srcs=[],
                ref_text="你好呀",
            )
            yml = generate_tts_infer_yaml(gsv, prof, has_gpu=True)
            self.assertTrue(yml.is_file())
            self.assertIn("v2Pro", yml.read_text(encoding="utf-8"))

            added = lib.scan_existing_package()
            self.assertEqual(added, 1)
            all_voices = lib.list_voices()
            self.assertEqual(len(all_voices), 2)
            self.assertTrue(lib.delete_voice(prof.voice_id))
            self.assertEqual(len(lib.list_voices()), 1)


if __name__ == "__main__":
    unittest.main()
