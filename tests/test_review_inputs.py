"""Regression cases for local-only routes, Windows file handling, audio and subtitles."""

import asyncio
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from studio.api.upload_utils import save_upload_to_path, safe_suffix
from studio.config import StudioSettings
from studio.core.asr_hotwords import apply_hotwords_to_text
from studio.core.audio_merger import _load_clip_at_target_sr, natural_sort_key
from studio.core.audio_slicer import extract_audio_to_wav, load_wav_mono, save_wav_pcm16, slice_audio_by_srt, SliceRecord
from studio.core.emotion_analyzer import slice_long_audio_by_energy
from studio.core.env_bootstrap import build_gsv_subprocess_env, check_indextts2_installed, sync_users_pth
from studio.core.file_safety import valid_name
from studio.core.gag_sync import sync_voice_to_gag
from studio.core.ref_selector import select_best_references
from studio.core.srt_optimizer import optimize_srt_entries
from studio.core.srt_utils import SrtEntry, parse_srt, read_srt
from studio.core.training_builder import GsvTrainingSpec, prepare_s1_config_and_cmd, prepare_s2_config_and_cmd
from studio.core.voice_library import VoiceLibrary, generate_tts_infer_yaml
from studio.core.vram_guard import parse_nvidia_smi_output, probe_gpu_fast, clear_gpu_probe_cache, recommend_profile
from studio.main import create_app
from studio.models import SynthesizeRequest, TrainJobCreate, VoiceProfile


class TestLocalFiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.gsv = self.root / "引擎 & 工具"
        self.gsv.mkdir()
        self.settings = StudioSettings(studio_root=self.root / "测试 Studio", gsv_root=self.gsv)
        self.lib = VoiceLibrary(self.settings)
        self.voice = VoiceProfile(voice_id="角色_abc", name="角色", gpt_weight="A.ckpt", sovits_weight="A.pth")

    def test_windows_single_component_and_model_names(self):
        for name in ("NUL", "Con.txt", "com1", "LPT¹", "file:stream", "v.", "v ", "..\\bad", ".",
                     "D:slot", "nul.wav", "a\x00b", "bad*", "x/y", "\\\\server\\name"):
            self.assertFalse(valid_name(name), name)
            self.assertFalse(self.lib.delete_voice(name))
            with self.assertRaises(ValidationError):
                TrainJobCreate(speaker_name="A", uvr5_vocal_model=name)
        self.assertTrue(valid_name("中文 角色_10"))
        with self.assertRaises(ValidationError):
            TrainJobCreate(speaker_name="A", version="../../abc")

    def test_corrupt_or_mismatched_voice_archive_cannot_be_deleted(self):
        self.lib.save_voice(self.voice)
        pfile = self.lib._profile_path(self.voice.voice_id)
        pfile.write_text(json.dumps({"voice_id": "other", "name": "x"}), encoding="utf-8")
        self.assertEqual(self.lib.list_voices(), [])
        self.assertFalse(self.lib.delete_voice(self.voice.voice_id))
        self.assertTrue(pfile.exists())

    def test_reference_and_emotion_mutations_do_not_lose_updates(self):
        self.lib.save_voice(self.voice)
        clip = save_wav_pcm16(self.root / "测试.wav", [0.2] * 8000, 8000)
        gate = threading.Barrier(2)
        failures = []

        def update(fn, *args, **kwargs):
            try:
                gate.wait(timeout=3)
                fn(*args, **kwargs)
            except Exception as exc:
                failures.append(exc)

        threads = [
            threading.Thread(target=update, args=(self.lib.update_voice_reference, self.voice.voice_id),
                             kwargs={"ref_text": "台词"}),
            threading.Thread(target=update, args=(self.lib.attach_emotion_refs, self.voice.voice_id,
                                                  [{"wav_path": clip, "emotion_key": "happy"}])),
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(4)
            self.assertFalse(th.is_alive())
        self.assertFalse(failures)
        saved = self.lib.get_voice(self.voice.voice_id)
        self.assertEqual(saved.ref_text, "台词")
        self.assertEqual(len(saved.emotion_refs), 1)
        updated = self.lib.apply_emotion_ref(saved.voice_id, saved.emotion_refs[0].ref_id)
        self.assertEqual(updated.ref_text, "")
        with self.assertRaises(ValueError):
            self.lib.attach_emotion_refs(saved.voice_id, [{"wav_path": clip, "emotion_key": "../unsafe"}])

    def test_invalid_reference_cannot_be_masqueraded_as_wav(self):
        self.lib.save_voice(self.voice)
        raw = self.root / "raw.mp4"
        raw.write_bytes(b"not audio")
        with self.assertRaises(ValueError):
            self.lib.update_voice_reference(self.voice.voice_id, raw, ffmpeg_bin=None)
        with patch("studio.core.voice_library.extract_audio_to_wav", side_effect=OSError()):
            with self.assertRaises(ValueError):
                self.lib.update_voice_reference(self.voice.voice_id, raw, ffmpeg_bin="unused")
        self.assertFalse(self.lib.get_voice(self.voice.voice_id).ref_audio_path)

    def test_scan_deduplicates_absolute_gag_entry_and_epoch_like_name(self):
        gpt = self.gsv / "GPT_weights_v2Pro"
        sovits = self.gsv / "SoVITS_weights_v2Pro"
        gpt.mkdir()
        sovits.mkdir()
        for ep in (2, 12):
            (gpt / f"Hero-e4-role-e{ep}.ckpt").touch()
            (sovits / f"Hero-e4-role_e{ep}_s100.pth").touch()
        preset = {"gpt_model": str(gpt / "Hero-e4-role-e2.ckpt"),
                  "sovits_model": str(sovits / "Hero-e4-role_e2_s100.pth")}
        (self.gsv / "GAG_config.json").write_text(json.dumps({"presets": {"A": preset}}), encoding="utf-8")
        self.assertEqual(self.lib.scan_existing_package(), 1)
        self.assertEqual(self.lib.scan_existing_package(), 0)

    def test_gag_preserves_malformed_config_and_existing_backup(self):
        cfg = self.gsv / "GAG_config.json"
        bak = self.gsv / "GAG_config.json.bak"
        bak.write_bytes(b"original")
        for content in (b"broken", b'{"presets": []}'):
            cfg.write_bytes(content)
            with self.assertRaises(ValueError):
                sync_voice_to_gag(self.gsv, self.voice)
            self.assertEqual(cfg.read_bytes(), content)
            self.assertEqual(bak.read_bytes(), b"original")

    def test_gag_uses_actual_studio_root_and_survives_parallel_sync(self):
        from concurrent.futures import ThreadPoolExecutor
        ref = self.settings.studio_root / "source.wav"
        ref.touch()
        self.voice.ref_audio_path = ref.name

        def sync(i):
            v = self.voice.model_copy(update={"name": str(i)})
            sync_voice_to_gag(self.gsv, v, studio_root=self.settings.studio_root)

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(sync, range(8)))
        presets = json.loads((self.gsv / "GAG_config.json").read_text(encoding="utf-8"))["presets"]
        self.assertEqual(len(presets), 9)
        self.assertEqual(Path(presets["1"]["ref_audio_path"]), ref)

    def test_gbk_bom_and_broken_srt(self):
        path = self.root / "字幕.srt"
        raw = "1\r\n00:00:00,000 --> 00:00:03,000\r\n中文角色台词\r\n"
        for encoding in ("gbk", "utf-16", "utf-8-sig"):
            path.write_bytes(raw.encode(encoding))
            self.assertEqual(parse_srt(read_srt(path))[0].text, "中文角色台词")
        for bad in ("00:00:00,000 -->", "00:70:00,000 --> 01:59:00,000", "1 --> 3"):
            self.assertFalse(parse_srt("1\n" + bad + "\ntest"))

    def test_nested_subtitles_keep_outer_end_and_clamp_to_audio(self):
        entries = [SrtEntry(1, 0, 6, "长句"), SrtEntry(2, 1, 1.5, "短句"), SrtEntry(3, 99, 100, "越界")]
        result = optimize_srt_entries(entries, total_duration=5)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].end_sec, 5)
        self.assertEqual(result[0].text, "长句短句")

    def test_hotwords_explicit_rules_do_not_cascade_or_overwrite_exact_phrases(self):
        self.assertEqual(apply_hotwords_to_text("甲乙", "甲=>乙,乙=>丙"), ("乙丙", 2))
        self.assertEqual(apply_hotwords_to_text("明石", "铭石、明石"), ("明石", 0))
        self.assertEqual(apply_hotwords_to_text("名石", "铭石、明石"), ("名石", 0))
        self.assertEqual(apply_hotwords_to_text("风印", "封印、风印"), ("风印", 0))

    def test_short_empty_and_near_silent_audio(self):
        empty = save_wav_pcm16(self.root / "空.wav", [], 8000)
        result, sr = _load_clip_at_target_sr(empty, 32000, None, self.root, 0)
        self.assertEqual(len(result), 0)
        self.assertEqual(sr, 32000)
        quiet = save_wav_pcm16(self.root / "静音.wav", [0.00005] * 32000, 8000)
        self.assertEqual(slice_audio_by_srt(quiet, [SrtEntry(1, 0, 3, "字")], self.root, "人"), [])
        self.assertEqual(slice_long_audio_by_energy(quiet, self.root), [])
        self.assertTrue(natural_sort_key("².wav"))
        normal = save_wav_pcm16(self.root / "普通.wav", [0.2] * 32000, 8000)
        with self.assertRaises(ValueError):
            slice_long_audio_by_energy(normal, self.root, max_sec=0)
        slices = slice_audio_by_srt(normal, [SrtEntry(1, -2, 42, "测试")], self.root, "人" * 300)
        self.assertEqual((slices[0].start_sec, slices[0].end_sec), (0, 4))

    def test_reference_selection_prefers_gsv_compatible_duration(self):
        def record(duration, rms):
            return SliceRecord("abc.wav", self.root, 0, duration, duration, "清晰的角色配音", "ZH", rms, 0.9, 0.1)
        self.assertEqual(select_best_references([record(2.8, 0.2), record(3.2, 0.01)])[0].duration, 3.2)

    def test_ffmpeg_real_offline_conversion_on_unicode_path(self):
        ffmpeg = Path(sys.executable).parent / "ffmpeg.exe"
        if not ffmpeg.is_file():
            self.skipTest("需要整合包内置 FFmpeg")
        import soundfile as sf
        src = self.gsv / "样本.flac"
        sf.write(str(src), [0.25, -0.25] * 4000, 8000)
        dest = extract_audio_to_wav(src, self.root / "已转换.wav", str(ffmpeg))
        data, sr = load_wav_mono(dest)
        self.assertEqual((len(data), sr), (32000, 32000))

    def test_zero_and_nonfinite_sampling_parameters(self):
        for kw in ({"speed_factor": 0}, {"top_p": float("nan")}, {"temperature": float("inf")}):
            with self.assertRaises(ValidationError):
                SynthesizeRequest(voice_id="v", text="测试", **kw)
        with self.assertRaises(ValidationError):
            SynthesizeRequest(voice_id="v", text="  ")

    def test_portable_pth_and_offline_environment(self):
        site = self.gsv / "runtime/Lib/site-packages"
        site.mkdir(parents=True)
        self.assertTrue(sync_users_pth(self.gsv))
        lines = (site / "users.pth").read_text(encoding="ascii").splitlines()
        self.assertEqual((site / lines[0]).resolve(), self.gsv)
        self.assertTrue(all(not Path(item).is_absolute() for item in lines))
        env = build_gsv_subprocess_env(self.gsv, {"HF_HUB_OFFLINE": "0"})
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "MODELSCOPE_OFFLINE"):
            self.assertEqual(env[key], "1")
        self.assertFalse(self.settings.allow_network_downloads)

    def test_missing_local_models_fail_before_download(self):
        from studio.workers import asr_srt_worker as asr, emotion_worker
        for lang in ("zh", "yue"):
            with self.assertRaises(FileNotFoundError):
                asr._resolve_funasr_paths(self.gsv, lang)
        with patch.object(emotion_worker, "_has_emotion_model", return_value=False):
            with self.assertRaises(FileNotFoundError):
                emotion_worker._resolve_emotion_model_dir(self.gsv, "large")
        for worker in (asr, emotion_worker):
            src = Path(worker.__file__).read_text(encoding="utf-8")
            self.assertNotIn("snapshot_download(", src)
            self.assertNotIn("download_model(", src)

    def test_asr_private_temp_path_keeps_preexisting_files(self):
        from studio.workers import asr_srt_worker as asr
        old = self.root / "_asr_tmp"
        old.mkdir()
        keep = old / "keep"
        keep.touch()
        inp = self.root / "a.wav"
        inp.touch()
        original = os.getcwd()
        try:
            with patch.object(sys, "argv", ["worker", "--gsv-root", str(self.gsv), "--input", str(inp),
                                            "--engine", "funasr", "--mode", "single"]), \
                 patch.object(asr, "_convert_16k_mono", return_value=inp) as convert, \
                 patch.object(asr, "run_funasr", return_value=([], "ok")), patch("builtins.print"):
                self.assertEqual(asr.main(), 0)
                self.assertFalse(convert.call_args.args[1].parent.exists())
                self.assertTrue(keep.exists())
        finally:
            os.chdir(original)

    def test_indextts25_incomplete_hf_cache_fails_preflight(self):
        idx = self.settings.indextts2_dir
        for name in ("runtime/python.exe", "repo/indextts/infer_v2_5.py", "repo/checkpoints/config.yaml",
                     "repo/checkpoints/gpt.pth", "repo/checkpoints/s2mel.pth"):
            p = idx / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
        self.assertFalse(check_indextts2_installed(idx))

    def test_save_interval_is_independent_for_two_training_stages(self):
        import yaml
        cfg = self.gsv / "GPT_SoVITS/configs"
        cfg.mkdir(parents=True)
        (cfg / "s1longer-v2.yaml").write_text('{"train":{}}', encoding="utf-8")
        (cfg / "s2v2Pro.json").write_text('{"train":{},"model":{},"data":{}}', encoding="utf-8")
        spec = GsvTrainingSpec("x", self.gsv, "角色", "v2Pro", self.root, self.root)
        for s1, s2 in ((15, 8), (1, 7), (2, 3)):
            spec.gpt_epochs, spec.sovits_epochs = s1, s2
            cfg1 = yaml.safe_load(Path(prepare_s1_config_and_cmd(spec).cmd[-1]).read_text(encoding="ascii"))
            cfg2 = json.loads(Path(prepare_s2_config_and_cmd(spec).cmd[-1]).read_text(encoding="ascii"))
            self.assertEqual(s1 % cfg1["train"]["save_every_n_epoch"], 0)
            self.assertEqual(s2 % cfg2["train"]["save_every_epoch"], 0)

    def test_legacy_gpu_query_fallback_and_fp32_yaml(self):
        import yaml
        self.addCleanup(clear_gpu_probe_cache)
        for name in ("GTX 1060", "GTX 1660 Ti", "RTX 5090"):
            hw = parse_nvidia_smi_output("NVIDIA " + name + ", 8192")
            self.assertEqual(recommend_profile(8, hw.sm_version, hw.gpu_name).is_half, name.startswith("RTX"))
        with patch("studio.core.vram_guard.subprocess.run", side_effect=[
            MagicMock(returncode=1), MagicMock(returncode=0, stdout="NVIDIA GTX 1660, 6144")
        ]):
            self.assertEqual(probe_gpu_fast(True).sm_version, 7.5)
        yml = generate_tts_infer_yaml(self.gsv, self.voice, has_gpu=True, is_half=False,
                                      output_path=self.root / "inference.yaml")
        info = yaml.safe_load(yml.read_text(encoding="ascii"))["custom"]
        self.assertEqual(info["device"], "cuda")
        self.assertFalse(info["is_half"])


class TestLocalRoutes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = StudioSettings(studio_root=self.root / "studio", gsv_root=self.root)
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def test_cross_origin_and_foreign_host_rejected(self):
        for headers in ({"Origin": "https://outside.invalid"}, {"Origin": "null"},
                        {"Host": "outside.invalid"}, {"Sec-Fetch-Site": "cross-site"}):
            self.assertEqual(self.client.post("/api/engines/unload", headers=headers).status_code, 403)
        self.assertEqual(self.client.get("/api/health", headers={"Origin": "http://testserver"}).status_code, 200)
        self.assertEqual(self.client.get("/docs").status_code, 404)
        self.assertEqual(self.client.put("/api/system/config", json={"allow_network_downloads": True}).status_code, 400)

    def test_invalid_merge_id_does_not_alias_real_record(self):
        folder = self.settings.outputs_dir / "merges" / "a1"
        folder.mkdir(parents=True)
        self.assertEqual(self.client.delete("/api/audio/merges/a%211").status_code, 400)
        self.assertTrue(folder.is_dir())
        self.assertEqual(self.client.get("/api/emotions/batches/a%211/export-zip").status_code, 400)
        self.assertEqual(self.client.get("/api/emotions/batches/a1/clips/a%5Cb.wav").status_code, 400)
        r = self.client.post("/api/train/jobs", data={"merged_id": "a!1", "options_json": '{"speaker_name":"x"}'})
        self.assertEqual(r.status_code, 400)

    def test_sse_terminal_snapshot_returns_and_unsubscribes(self):
        manager = self.app.state.job_mgr
        source = self.root / "a.wav"
        source.touch()
        jid = manager.create_and_start_job(TrainJobCreate(speaker_name="x"), source, auto_start=False).job_id
        manager.cancel_job(jid)
        r = self.client.get(f"/api/train/jobs/{jid}/events")
        self.assertIn('"status": "cancelled"', r.text)
        self.assertNotIn(jid, manager._subscribers)
        self.assertEqual(self.client.get(f"/api/train/jobs/{jid}/audio-clip?start=inf").status_code, 400)
        self.assertEqual(self.client.get(f"/api/train/jobs/{jid}/slices/a%5Cb.wav").status_code, 400)

    def test_empty_upload_does_not_leave_a_merge_directory(self):
        r = self.client.post("/api/audio/merge", files={"files": ("empty.wav", b"", "audio/wav")})
        self.assertEqual(r.status_code, 400)
        self.assertFalse(list((self.settings.outputs_dir / "merges").iterdir()))

    def test_cancelled_upload_and_limit_cleanup(self):
        for error in ("cancel", "limit"):
            dest = self.root / (error + ".wav")
            upload = AsyncMock()
            upload.read.side_effect = [b"abc", asyncio.CancelledError()]
            with patch("studio.api.upload_utils.MEDIA_LIMIT", 2 if error == "limit" else 4):
                with self.assertRaises(HTTPException if error == "limit" else asyncio.CancelledError):
                    asyncio.run(save_upload_to_path(upload, dest))
            self.assertFalse(dest.exists())
        with self.assertRaises(HTTPException):
            safe_suffix(".wav:stream")

    def test_invalid_zero_shot_controls_rejected_without_loading_worker(self):
        files = {"ref_audio": ("ref.wav", b"RIFF", "audio/wav")}
        with patch("studio.api.routes_tts.find_ffmpeg", return_value=None):
            for extra in ({"emo_mode": "audio"}, {"emo_vector_json": "[1]"}, {"emo_vector_json": "[0,0,0,0,0,0,0,NaN]"},
                          {"speed_factor": "inf"}, {"target_text": "   "}, {"engine": "invalid"}):
                r = self.client.post("/api/tts/zero-shot", files=files, data={
                    "engine": "indextts2", "target_text": "abc", **extra})
                self.assertEqual(r.status_code, 400, r.text)

    def test_busy_engine_returns_conflict_for_concurrent_routes(self):
        with self.app.state.engine_mgr.exclusive():
            self.assertEqual(self.client.post("/api/engines/unload").status_code, 409)
            self.assertEqual(self.client.put("/api/system/config", json={"gsv_root": "anything"}).status_code, 409)
