# -*- coding: utf-8 -*-
"""FastAPI TestClient tests (requires fastapi + pydantic from runtime or test environment)."""

import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from fastapi.testclient import TestClient  # type: ignore

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "FastAPI TestClient is not installed in this Python interpreter")
class TestFastApiEndpoints(unittest.TestCase):
    def _build_temp_app(self, root: Path):
        from studio.config import StudioSettings
        from studio.main import create_app

        gsv = root / "gsv"
        (gsv / "GPT_SoVITS" / "pretrained_models" / "v2Pro").mkdir(parents=True)
        (gsv / "GPT_SoVITS" / "pretrained_models" / "sv").mkdir(parents=True)
        (gsv / "GPT_SoVITS" / "pretrained_models" / "chinese-hubert-base").mkdir(parents=True)
        (gsv / "GPT_SoVITS" / "pretrained_models" / "chinese-roberta-wwm-ext-large").mkdir(parents=True)
        (gsv / "tools" / "asr" / "models").mkdir(parents=True)
        (gsv / "tools" / "uvr5" / "uvr5_weights").mkdir(parents=True)
        (gsv / "runtime").mkdir(parents=True)
        (gsv / "runtime" / "python.exe").write_text("", encoding="utf-8")
        (gsv / "runtime" / "ffmpeg.exe").write_text("", encoding="utf-8")
        (gsv / "GPT_SoVITS" / "pretrained_models" / "v2Pro" / "s2Gv2Pro.pth").write_text("x", encoding="utf-8")
        (gsv / "GPT_SoVITS" / "pretrained_models" / "s1v3.ckpt").write_text("x", encoding="utf-8")
        (gsv / "GPT_SoVITS" / "pretrained_models" / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt").write_text(
            "x", encoding="utf-8"
        )

        settings = StudioSettings(studio_root=root / "studio", gsv_root=gsv)
        (settings.studio_root / "frontend" / "css").mkdir(parents=True)
        (settings.studio_root / "frontend" / "js").mkdir(parents=True)
        (settings.studio_root / "frontend" / "index.html").write_text("<html>VoiceForge</html>", encoding="utf-8")
        return create_app(settings)

    def test_health_preflight_engines_and_voices_flow(self):
        with tempfile.TemporaryDirectory() as td:
            app = self._build_temp_app(Path(td))
            client = TestClient(app)

            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertTrue(r_health.json()["ok"])

            r_pf = client.get("/api/system/preflight")
            self.assertEqual(r_pf.status_code, 200)
            self.assertTrue(r_pf.json()["gsv_ready"])
            self.assertIn("v2Pro", r_pf.json()["available_versions"])

            r_eng = client.get("/api/engines/status")
            self.assertEqual(r_eng.status_code, 200)
            self.assertFalse(r_eng.json()["indextts2_installed"])

            # Register a mock voice & test batch ZIP synthesis
            ref_wav = Path(td) / "ref.wav"
            from studio.core.audio_slicer import save_wav_pcm16

            save_wav_pcm16(ref_wav, [0.1, -0.1] * 8000, 16000)
            prof = app.state.voice_lib.register_trained_voice(
                name="测试角色A",
                version="v2Pro",
                language="zh",
                gpt_weight="GPT_weights_v2Pro/A-e10.ckpt",
                sovits_weight="SoVITS_weights_v2Pro/A_e8_s100.pth",
                ref_audio_src=ref_wav,
                aux_ref_srcs=[],
                ref_text="你好",
            )
            fake_wav = ref_wav.read_bytes()
            with patch.object(app.state.engine_mgr, "synthesize_with_voice", return_value=fake_wav):
                r_batch = client.post(
                    "/api/tts/batch",
                    json={"voice_id": prof.voice_id, "lines": ["第一句台词", "第二句台词"]},
                )
                self.assertEqual(r_batch.status_code, 200)
                zf = zipfile.ZipFile(io.BytesIO(r_batch.content))
                names = zf.namelist()
                self.assertIn("manifest.txt", names)
                self.assertIn("dubbing_subtitles.srt", names)
                self.assertTrue(any(n.startswith("001_") and n.endswith(".wav") for n in names))

            # Sync voice to GAG via endpoint
            r_gag = client.post(f"/api/voices/{prof.voice_id}/sync-gag")
            self.assertEqual(r_gag.status_code, 200)
            self.assertEqual(r_gag.json()["preset"], "测试角色A")

    def test_job_upload_and_srt_edit_endpoints(self):
        with tempfile.TemporaryDirectory() as td:
            app = self._build_temp_app(Path(td))
            client = TestClient(app)

            with patch.object(app.state.job_mgr, "_run_pipeline"):
                resp = client.post(
                    "/api/train/jobs",
                    files={
                        "media_file": ("demo.wav", b"RIFF0000WAVE", "audio/wav"),
                        "srt_file": ("demo.srt", b"1\n00:00:00,000 --> 00:00:02,000\n\xe4\xbd\xa0\xe5\xa5\xbd\n", "text/plain"),
                    },
                    data={"options_json": json.dumps({"speaker_name": "苏米娜", "pause_for_srt_review": True})},
                )
                self.assertEqual(resp.status_code, 200)
                jid = resp.json()["job_id"]

                srt_get = client.get(f"/api/train/jobs/{jid}/srt")
                self.assertEqual(srt_get.status_code, 200)
                self.assertEqual(len(srt_get.json()), 1)

                srt_put = client.put(
                    f"/api/train/jobs/{jid}/srt",
                    json={"segments": [{"index": 1, "start_sec": 0.1, "end_sec": 2.4, "text": "修改后的台词"}]},
                )
                self.assertEqual(srt_put.status_code, 200)
                self.assertEqual(srt_put.json()[0]["text"], "修改后的台词")

                r_cont = client.post(f"/api/train/jobs/{jid}/continue")
                self.assertEqual(r_cont.status_code, 200)
                self.assertTrue(r_cont.json()["ok"])

    def test_audio_merge_and_train_handoff_endpoints(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = self._build_temp_app(root)
            client = TestClient(app)

            from studio.core.audio_slicer import save_wav_pcm16

            w1 = root / "001_早上好呀.wav"
            w2 = root / "002_今天天气真不错.wav"
            w_sil = root / "003_静音废片.wav"
            save_wav_pcm16(w1, [0.25, -0.25] * 24000, 32000)
            save_wav_pcm16(w2, [0.10, -0.10] * 32000, 32000)
            save_wav_pcm16(w_sil, [0.0] * 32000, 32000)

            r_merge = client.post(
                "/api/audio/merge",
                files=[
                    ("files", (w1.name, w1.read_bytes(), "audio/wav")),
                    ("files", (w2.name, w2.read_bytes(), "audio/wav")),
                    ("files", (w_sil.name, w_sil.read_bytes(), "audio/wav")),
                ],
                data={"options_json": json.dumps({"output_name": "示例角色整理合集", "use_filename_as_srt": True})},
            )
            self.assertEqual(r_merge.status_code, 200)
            mdata = r_merge.json()
            self.assertEqual(mdata["included_count"], 2)
            self.assertEqual(mdata["skipped_count"], 1)
            mid = mdata["merge_id"]

            r_wav = client.get(mdata["wav_url"])
            self.assertEqual(r_wav.status_code, 200)
            self.assertTrue(r_wav.content.startswith(b"RIFF"))

            r_srt = client.get(mdata["srt_url"])
            self.assertEqual(r_srt.status_code, 200)
            self.assertIn("早上好呀", r_srt.text)

            r_list = client.get("/api/audio/merges")
            self.assertEqual(r_list.status_code, 200)
            self.assertEqual(len(r_list.json()), 1)

            # 1. Handoff from merged_id into training job
            with patch.object(app.state.job_mgr, "_run_pipeline"):
                r_handoff = client.post(
                    "/api/train/jobs",
                    data={
                        "merged_id": mid,
                        "use_merged_srt": "true",
                        "options_json": json.dumps({"speaker_name": "苏米娜"}),
                    },
                )
                self.assertEqual(r_handoff.status_code, 200)
                self.assertTrue(Path(r_handoff.json()["input_srt_path"]).is_file())

                # Cancel job 1 before submitting another concurrent training job
                r_cancel = client.post(f"/api/train/jobs/{r_handoff.json()['job_id']}/cancel")
                self.assertEqual(r_cancel.status_code, 200)

                # 2. Direct multi-file upload into training job
                r_multi = client.post(
                    "/api/train/jobs",
                    files=[
                        ("media_files", (w1.name, w1.read_bytes(), "audio/wav")),
                        ("media_files", (w2.name, w2.read_bytes(), "audio/wav")),
                    ],
                    data={"options_json": json.dumps({"speaker_name": "多文件直接开练", "use_filename_as_srt": True})},
                )
                self.assertEqual(r_multi.status_code, 200)
                self.assertTrue(Path(r_multi.json()["input_srt_path"]).is_file())

    def test_concurrent_training_job_returns_409_and_recovers_after_cancel(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = self._build_temp_app(root)
            client = TestClient(app)

            with patch.object(app.state.job_mgr, "_run_pipeline"):
                r1 = client.post(
                    "/api/train/jobs",
                    files={"media_file": ("a.wav", b"RIFF0000WAVE", "audio/wav")},
                    data={"options_json": json.dumps({"speaker_name": "任务一"})},
                )
                self.assertEqual(r1.status_code, 200)
                jid1 = r1.json()["job_id"]

                r2 = client.post(
                    "/api/train/jobs",
                    files={"media_file": ("b.wav", b"RIFF0000WAVE", "audio/wav")},
                    data={"options_json": json.dumps({"speaker_name": "任务二"})},
                )
                self.assertEqual(r2.status_code, 409)
                self.assertIn("任务一", r2.json()["detail"])

                r_cancel = client.post(f"/api/train/jobs/{jid1}/cancel")
                self.assertEqual(r_cancel.status_code, 200)

                r3 = client.post(
                    "/api/train/jobs",
                    files={"media_file": ("b.wav", b"RIFF0000WAVE", "audio/wav")},
                    data={"options_json": json.dumps({"speaker_name": "任务二"})},
                )
                self.assertEqual(r3.status_code, 200)

    def test_bind_and_transcribe_reference_audio_for_existing_voice(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = self._build_temp_app(root)
            client = TestClient(app)

            from studio.core.audio_slicer import save_wav_pcm16
            from studio.models import VoiceProfile

            legacy = VoiceProfile(
                voice_id="legacy_dania",
                name="达妮娅 (旧权重无参考音频)",
                version="v2Pro",
                language="zh",
                gpt_weight="GPT_weights_v2Pro/Dania-e15.ckpt",
                sovits_weight="SoVITS_weights_v2Pro/Dania_e8_s300.pth",
                ref_audio_path="",
                ref_text="",
                source="scanned",
            )
            app.state.voice_lib.save_voice(legacy)

            ref_wav = root / "想要拯救的越多.wav"
            save_wav_pcm16(ref_wav, [0.2, -0.2] * 16000, 32000)

            r_upd = client.post(
                f"/api/voices/{legacy.voice_id}/reference",
                files={"ref_audio": ("想要拯救的越多.wav", ref_wav.read_bytes(), "audio/wav")},
                data={"ref_text": "想要拯救的越多，付出的代价就越大。", "ref_lang": "zh"},
            )
            self.assertEqual(r_upd.status_code, 200)
            body = r_upd.json()
            self.assertTrue(body["ref_audio_path"])
            self.assertEqual(body["ref_text"], "想要拯救的越多，付出的代价就越大。")

            # Saved ref audio should stream back cleanly even if filename had Chinese characters
            r_audio = client.get(f"/api/voices/{legacy.voice_id}/ref-audio")
            self.assertEqual(r_audio.status_code, 200)
            self.assertTrue(r_audio.content.startswith(b"RIFF"))

            with patch.object(
                app.state.engine_mgr,
                "auto_transcribe_clip",
                return_value={"text": "自动识别出来的台词", "lang": "zh"},
            ):
                r_asr_saved = client.post(
                    f"/api/voices/{legacy.voice_id}/auto-transcribe-ref",
                    data={"lang": "zh"},
                )
                self.assertEqual(r_asr_saved.status_code, 200)
                self.assertEqual(r_asr_saved.json()["text"], "自动识别出来的台词")

                r_asr_up = client.post(
                    f"/api/voices/{legacy.voice_id}/auto-transcribe-ref",
                    files={"ref_audio": ("new.wav", ref_wav.read_bytes(), "audio/wav")},
                    data={"lang": "zh"},
                )
                self.assertEqual(r_asr_up.status_code, 200)
                self.assertEqual(r_asr_up.json()["text"], "自动识别出来的台词")

    def test_emotion_analyze_bind_apply_and_zip_endpoints(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = self._build_temp_app(root)
            client = TestClient(app)

            from studio.core.audio_slicer import save_wav_pcm16
            from studio.models import VoiceProfile

            voice = VoiceProfile(
                voice_id="emo_voice_1",
                name="情绪测试角色",
                version="v2Pro",
                language="zh",
                gpt_weight="GPT_weights_v2Pro/E-e10.ckpt",
                sovits_weight="SoVITS_weights_v2Pro/E_e8_s100.pth",
                ref_audio_path="",
                ref_text="",
            )
            app.state.voice_lib.save_voice(voice)

            w_happy = root / "001_太好啦成功了.wav"
            w_sad = root / "002_没关系我没事.wav"
            save_wav_pcm16(w_happy, [0.25, -0.25] * 48000, 32000)  # 3.0s
            save_wav_pcm16(w_sad, [0.2, -0.2] * 48000, 32000)     # 3.0s

            def _fake_worker(gsv_root, studio_root, clip_items, model_size="large", log_cb=None):
                out = {}
                for cid, cp in clip_items:
                    if "太好啦" in cp.name:
                        out[cid] = {"emotion_key": "happy", "emotion_zh": "开心", "confidence": 0.93, "all_scores": {"happy": 0.93}}
                    else:
                        out[cid] = {"emotion_key": "sad", "emotion_zh": "悲伤", "confidence": 0.89, "all_scores": {"sad": 0.89}}
                return out

            with patch("studio.api.routes_emotions.run_emotion_worker", side_effect=_fake_worker), patch.object(
                app.state.engine_mgr, "unload_all"
            ):
                r_ana = client.post(
                    "/api/emotions/analyze",
                    files=[
                        ("files", (w_happy.name, w_happy.read_bytes(), "audio/wav")),
                        ("files", (w_sad.name, w_sad.read_bytes(), "audio/wav")),
                    ],
                    data={
                        "voice_id": voice.voice_id,
                        "options_json": json.dumps({"save_to_voice": True, "use_filename_as_text": True}),
                    },
                )
                self.assertEqual(r_ana.status_code, 200)
                body = r_ana.json()
                self.assertEqual(body["total_analyzed"], 2)
                self.assertEqual(body["counts_by_emotion"].get("开心"), 1)
                self.assertEqual(body["counts_by_emotion"].get("悲伤"), 1)
                self.assertEqual(body["bound_voice_id"], voice.voice_id)

                # Stream clip & export emotion ZIP
                r_clip = client.get(body["items"][0]["clip_url"])
                self.assertEqual(r_clip.status_code, 200)
                self.assertTrue(r_clip.content.startswith(b"RIFF"))

                r_zip = client.get(body["zip_url"])
                self.assertEqual(r_zip.status_code, 200)
                zf = zipfile.ZipFile(io.BytesIO(r_zip.content))
                self.assertIn("emotion_report.json", zf.namelist())
                self.assertTrue(any(n.startswith("开心/") for n in zf.namelist()))

            # Check stored emotion refs on voice & apply one as active reference
            v_after = client.get("/api/voices").json()[0]
            self.assertEqual(len(v_after["emotion_refs"]), 2)
            sad_ref = next(r for r in v_after["emotion_refs"] if r["emotion_key"] == "sad")

            r_emo_wav = client.get(f"/api/voices/{voice.voice_id}/emotion-refs/{sad_ref['ref_id']}/audio")
            self.assertEqual(r_emo_wav.status_code, 200)
            self.assertTrue(r_emo_wav.content.startswith(b"RIFF"))

            r_apply = client.post(f"/api/voices/{voice.voice_id}/emotion-refs/{sad_ref['ref_id']}/apply")
            self.assertEqual(r_apply.status_code, 200)
            applied_voice = r_apply.json()
            self.assertEqual(applied_voice["ref_text"], "没关系我没事")
            self.assertIn("sad", applied_voice["ref_audio_path"])

    def test_offline_preflight_portable_indextts2_and_nocache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = self._build_temp_app(root)
            (app.state.settings.studio_root / "frontend" / "js" / "system_view.js").write_text(
                "console.log('ok');", encoding="utf-8"
            )
            client = TestClient(app)

            # Online installer endpoints are removed
            r_inst = client.post(
                "/api/engines/indextts2/install",
                json={"source": "modelscope", "model_version": "2.5", "cuda_mode": "auto"},
            )
            self.assertEqual(r_inst.status_code, 404)

            # Verify no-store cache headers on / and /js/system_view.js
            r_idx = client.get("/")
            self.assertEqual(r_idx.status_code, 200)
            self.assertIn("no-store", r_idx.headers.get("cache-control", ""))

            r_js = client.get("/js/system_view.js")
            self.assertEqual(r_js.status_code, 200)
            self.assertIn("no-store", r_js.headers.get("cache-control", ""))

            from studio.core.env_bootstrap import check_indextts2_installed

            idx_dir = app.state.settings.indextts2_dir
            ckpt_dir = idx_dir / "repo" / "checkpoints"
            (idx_dir / "runtime").mkdir(parents=True, exist_ok=True)
            (idx_dir / "runtime" / "python.exe").write_text("", encoding="utf-8")
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            (ckpt_dir / "config.yaml").write_text("version: 2.5\n", encoding="utf-8")
            # Partial weights (missing gpt.pth / s2mel.pth) must be rejected
            self.assertFalse(check_indextts2_installed(idx_dir))

            (ckpt_dir / "gpt.pth").write_text("x", encoding="utf-8")
            (ckpt_dir / "s2mel.pth").write_text("x", encoding="utf-8")
            self.assertTrue(check_indextts2_installed(idx_dir))

            # Emotion model inside studio_root/models/emotion2vec_plus_large/model.pt -> preflight ok
            emo_dir = app.state.settings.studio_root / "models" / "emotion2vec_plus_large"
            emo_dir.mkdir(parents=True, exist_ok=True)
            (emo_dir / "model.pt").write_text("x", encoding="utf-8")

            r_pf = client.get("/api/system/preflight")
            self.assertEqual(r_pf.status_code, 200)
            pf_data = r_pf.json()
            self.assertTrue(pf_data["indextts2_installed"])
            checks_map = {c["key"]: c for c in pf_data["checks"]}
            self.assertTrue(checks_map["emotion2vec"]["ok"])
            self.assertTrue(checks_map["indextts2"]["ok"])

    def test_job_manager_nonblocking_lock_throttled_save_and_gbk_decode(self):
        from studio.core.pipeline_runner import _decode_subprocess_line
        from studio.models import TrainJobCreate

        sample = "尝试2333_测试"
        self.assertEqual(_decode_subprocess_line(sample.encode("utf-8")), sample)
        self.assertEqual(_decode_subprocess_line(sample.encode("gbk")), sample)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = self._build_temp_app(root)
            job_mgr = app.state.job_mgr
            media = root / "clip.wav"
            media.write_bytes(b"RIFF0000WAVE")
            state = job_mgr.create_and_start_job(
                params=TrainJobCreate(speaker_name="尝试2333"),
                media_src_path=media,
                auto_start=False,
            )

            orig_write = job_mgr._write_job_snapshot
            write_calls = []

            def spy_write(job_id, data, best_effort=False):
                # Must be able to acquire JobManager._lock inside disk write (no lock held!)
                fetched = job_mgr.get_job(job_id)
                self.assertIsNotNone(fetched)
                write_calls.append((best_effort, data.get("status")))
                return orig_write(job_id, data, best_effort=best_effort)

            with patch.object(job_mgr, "_write_job_snapshot", side_effect=spy_write):
                for i in range(10):
                    job_mgr._update_state(state.job_id, log_line=f"step log {i}")
                throttled_count = len(write_calls)
                self.assertLessEqual(throttled_count, 2)

                job_mgr._update_state(state.job_id, status="completed", progress=100.0)
                self.assertEqual(len(write_calls), throttled_count + 1)
                self.assertFalse(write_calls[-1][0])
                self.assertEqual(write_calls[-1][1], "completed")

    def test_srt_audio_clip_audition_and_apply_hotwords_endpoints(self):
        import wave
        from studio.core.audio_slicer import save_wav_pcm16
        from studio.models import SrtSegment, TrainJobCreate

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = self._build_temp_app(root)
            client = TestClient(app)
            job_mgr = app.state.job_mgr

            media = root / "clip.wav"
            # 1.5s mono 32kHz WAV
            save_wav_pcm16(media, [0.15, -0.15] * 24000, 32000)
            state = job_mgr.create_and_start_job(
                params=TrainJobCreate(speaker_name="苏米娜", asr_hotwords="青岚学院、苏米娜"),
                media_src_path=media,
                auto_start=False,
            )
            jdir = app.state.settings.jobs_dir / state.job_id
            save_wav_pcm16(jdir / "source_32k.wav", [0.2, -0.2] * 24000, 32000)
            job_mgr.update_srt_segments(
                state.job_id,
                [
                    SrtSegment(index=1, start_sec=0.2, end_sec=0.8, text="我是青岚学圆的苏妮娜"),
                    SrtSegment(index=2, start_sec=0.9, end_sec=1.3, text="今天天气真好"),
                ],
            )

            r_clip = client.get(f"/api/train/jobs/{state.job_id}/audio-clip?start=0.2&end=0.8")
            self.assertEqual(r_clip.status_code, 200)
            self.assertIn("audio/wav", r_clip.headers.get("content-type", ""))
            with wave.open(io.BytesIO(r_clip.content), "rb") as wf:
                self.assertEqual(wf.getframerate(), 32000)
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getnframes(), 19200)

            r_hw = client.post(
                f"/api/train/jobs/{state.job_id}/srt/apply-hotwords",
                json={"hotwords": "青岚学院、苏米娜"},
            )
            self.assertEqual(r_hw.status_code, 200)
            hw_data = r_hw.json()
            self.assertEqual(hw_data["replaced_count"], 2)
            self.assertEqual(hw_data["affected_rows"], 1)
            self.assertEqual(hw_data["segments"][0]["text"], "我是青岚学院的苏米娜")
            self.assertEqual(hw_data["segments"][1]["text"], "今天天气真好")

    def test_cancel_job_cleans_up_temp_audio_logs_and_temp_configs(self):
        from studio.core.pipeline_runner import _safe_exp_name
        from studio.models import TrainJobCreate

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = self._build_temp_app(root)
            client = TestClient(app)
            job_mgr = app.state.job_mgr
            gsv = app.state.settings.gsv_root

            media = root / "clip.wav"
            media.write_bytes(b"RIFF0000WAVE")
            state = job_mgr.create_and_start_job(
                params=TrainJobCreate(speaker_name="测试取消", version="v2Pro"),
                media_src_path=media,
                auto_start=False,
            )
            jid = state.job_id
            jdir = app.state.settings.jobs_dir / jid
            (jdir / "source_32k.wav").write_bytes(b"0" * 4096)
            (jdir / "slices").mkdir(parents=True, exist_ok=True)
            (jdir / "slices" / "a.wav").write_bytes(b"0" * 2048)

            exp_name = _safe_exp_name("测试取消", jid)
            (gsv / "logs" / exp_name).mkdir(parents=True, exist_ok=True)
            (gsv / "logs" / exp_name / "f.pt").write_bytes(b"1" * 2048)
            (gsv / "TEMP").mkdir(parents=True, exist_ok=True)
            (gsv / "TEMP" / f"studio_s2_{jid}.json").write_text("{}", encoding="utf-8")
            (gsv / "SoVITS_weights_v2Pro").mkdir(parents=True, exist_ok=True)
            (gsv / "SoVITS_weights_v2Pro" / f"{exp_name}_e4.pth").write_bytes(b"2" * 1024)

            resp = client.post(f"/api/train/jobs/{jid}/cancel")
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.json()["ok"])

            self.assertTrue((jdir / "job.json").is_file())
            self.assertEqual(job_mgr.get_job(jid).status, "cancelled")
            self.assertFalse(Path(state.input_media_path).exists())
            self.assertFalse((jdir / "source_32k.wav").exists())
            self.assertFalse((jdir / "slices").exists())
            self.assertFalse((gsv / "logs" / exp_name).exists())
            self.assertFalse((gsv / "TEMP" / f"studio_s2_{jid}.json").exists())
            self.assertFalse((gsv / "SoVITS_weights_v2Pro" / f"{exp_name}_e4.pth").exists())

            r_bad_slice = client.get("/api/train/jobs/nonexistent_job/slices/a.wav")
            self.assertEqual(r_bad_slice.status_code, 404)


if __name__ == "__main__":
    unittest.main()
