"""Long-text, transport and dubbing ZIP regressions. No installed model required."""

import asyncio
import importlib.util
import io
import os
import socket
import sys
import tempfile
import threading
import unittest
import urllib.error
import warnings
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from studio.api.routes_tts import batch_synthesize
from studio.config import StudioSettings
from studio.core.engine_manager import EngineManager, SynthesisCancelled, _http_post_json
from studio.core.srt_utils import parse_srt
from studio.core.synthesis_audio import pcm_data, split_for_inference, synthesize_parts
from studio.main import create_app
from studio.models import BatchSynthesizeRequest, VoiceProfile


def clip(frames=100, rate=22050, value=721, channels=1):
    data = io.BytesIO()
    with wave.open(data, "wb") as wf:
        wf.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        wf.writeframes(value.to_bytes(2, "little", signed=True) * (frames * channels))
    return data.getvalue()


class TestLongInference(unittest.TestCase):
    def test_no_character_dropped_or_duplicated_at_a_cut(self):
        for text in ("没有标点的长句" * 41, "甲" * 10000, "前半句，另一句话！\n还有一个问题？" * 40,
                     "  早上好！The price is 3.14 today. Fine, isn't it? " * 14,
                     "开头" + "，" * 500 + "结尾", "a" * 560, "啊" * 49):
            parts = split_for_inference(text)
            self.assertEqual("".join(parts), text)
            self.assertTrue(all(any(c.isalnum() for c in p) for p in parts))
        self.assertLessEqual(max(map(len, split_for_inference("人" * 10000))), 48)
        self.assertGreaterEqual(len(split_for_inference("人" * 49)[-1]), 6)
        with self.assertRaises(ValueError):
            split_for_inference("  ……？！ ")

    def test_split_prefers_sentences_and_keeps_special_tokens(self):
        sentence = "他从车站走到了码头然后搭上了最后一班渡船。"
        parts = split_for_inference(sentence * 4)
        self.assertEqual(parts, [sentence * 2, sentence * 2])
        marker = "<|SPECIAL_TOKEN_2|>音标<|SPECIAL_TOKEN_3|>"
        text = "甲" * 36 + marker + "乙" * 40
        self.assertEqual(sum(marker in p for p in split_for_inference(text)), 1)
        with self.assertRaises(ValueError):
            split_for_inference(marker.replace("音标", "x" * 200))

    def test_join_is_frame_exact_and_in_order(self):
        text = "甲" * 48 + "乙" * 48 + "丙" * 12
        pieces = []

        def render(part):
            pieces.append(part)
            return clip(len(part) * 71, value=len(pieces), channels=2)

        rate, channels, pcm = pcm_data(synthesize_parts(text, render))
        self.assertEqual("".join(pieces), text)
        self.assertEqual((rate, channels), (22050, 2))
        self.assertEqual(pcm, b"".join((i + 1).to_bytes(2, "little") * (len(p) * 142)
                                     for i, p in enumerate(pieces)))
        one = clip()
        self.assertEqual(synthesize_parts("短句", lambda t: one), one)

    def test_no_silent_or_truncated_worker_response(self):
        original = clip()
        # Both a truncated RIFF and a forged outer length with missing PCM.
        shorter = original[:4] + (len(original) - 14).to_bytes(4, "little") + original[8:-6]
        unaligned = bytearray(original[:-1])
        unaligned[4:8] = (len(unaligned) - 8).to_bytes(4, "little")
        unaligned[40:44] = (len(unaligned) - 44).to_bytes(4, "little")
        for bad in (b"RIFF", original[:-4], shorter, bytes(unaligned), clip(0), clip(16000, 16000, 0)):
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                pcm_data(bad)
        with self.assertRaisesRegex(RuntimeError, "第 2 段"):
            synthesize_parts("一" * 80, MagicMock(side_effect=[clip(), clip(rate=32000)]))

    def test_timeout_or_broken_second_fragment_stops_instead_of_returning_prefix(self):
        payload = {"text": "早上好" * 48, "speed_factor": 1.2}
        for fault, expected in ((TimeoutError(), TimeoutError), ((200, clip()[:-2]), RuntimeError),
                                ((500, b'{"detail":"stopped"}'), RuntimeError)):
            stop = MagicMock()
            with patch("studio.core.engine_manager._http_post_json", side_effect=[(200, clip()), fault]) as post:
                with self.assertRaisesRegex(expected, "第 2/3 段"):
                    EngineManager._render_wav("http://127.0.0.1/tts", payload, stop)
                self.assertEqual(post.call_count, 2)
                self.assertTrue(all(c.kwargs["timeout"] == 180 and c.args[1]["speed_factor"] == 1.2
                                    for c in post.call_args_list))
                stop.assert_called_once()
        self.assertEqual(payload["text"], "早上好" * 48)

    def test_cancel_between_fragments_never_returns_a_partial_wav(self):
        cancel = threading.Event()
        stop = MagicMock()

        def first(*args, **kwargs):
            cancel.set()
            return 200, clip()

        with patch("studio.core.engine_manager._http_post_json", side_effect=first) as post:
            with self.assertRaises(SynthesisCancelled):
                EngineManager._render_wav("http://127.0.0.1/tts", {"text": "字" * 400}, stop, cancel)
            post.assert_called_once()
            stop.assert_not_called()

    def test_socket_timeout_and_slow_drip_have_a_per_fragment_deadline(self):
        url = "http://127.0.0.1:9882/synthesize"
        for fault in (socket.timeout(), urllib.error.URLError(socket.timeout())):
            with patch("studio.core.engine_manager._NO_PROXY_OPENER.open", side_effect=fault):
                with self.assertRaises(TimeoutError):
                    _http_post_json(url, {})
        with patch("studio.core.engine_manager._NO_PROXY_OPENER.open") as opener, \
             patch("studio.core.engine_manager.time.monotonic", side_effect=[10, 11, 16]):
            resp = opener.return_value.__enter__.return_value
            resp.read1.side_effect = [b"some", b"more", b""]
            with self.assertRaises(TimeoutError):
                _http_post_json(url, {}, timeout=5)
            self.assertEqual(resp.read1.call_count, 2)
            opener.return_value.__exit__.assert_called_once()

    def test_index_token_ceiling_warning_fails_instead_of_exporting_truncated_wav(self):
        spec = importlib.util.spec_from_file_location("vf_cut_worker", ROOT / "engines/indextts2/worker_server.py")
        worker = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ):
            spec.loader.exec_module(worker)
        files = []

        class TTS:
            def infer(self, spk_audio_prompt, text, output_path, lang):
                files.append(Path(output_path))
                files[-1].write_bytes(clip())
                warnings.warn("WARN: generation stopped due to exceeding 'max_mel_tokens' (1500).", RuntimeWarning)

        with patch.dict(sys.modules, {"torch": MagicMock()}), patch.object(worker.traceback, "print_exc"):
            worker._TTS_INSTANCE = TTS()
            result = worker.synthesize(worker.IndexTTSRequest(text="长文", spk_audio_prompt="r.wav"))
        self.assertEqual(result.status_code, 500)
        self.assertIn("长度上限", result.body.decode("utf-8"))
        self.assertFalse(files[0].exists())


class TestDubbingArchive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = StudioSettings(studio_root=self.root / "工作室", gsv_root=self.root)
        self.engine = EngineManager(self.settings)
        self.ref = self.root / "测试参考.wav"
        self.ref.write_bytes(clip(32000, 8000))
        self.voice = VoiceProfile(voice_id="sample", name="角色", language="ja", ref_audio_path=str(self.ref))

    def test_zip_sorted_at_1000_items_and_subtitles_have_no_cumulative_gap(self):
        req = BatchSynthesizeRequest(voice_id="sample", lines=["重复的一句"] * 999 + ["最后|结束"])
        wav = clip(1007)
        body, meta = self.engine.batch_synthesize_to_zip(self.voice, req, lambda _v, _r: wav)
        self.assertEqual(len(meta), 1000)
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            self.assertIsNone(archive.testzip())
            names = [x for x in archive.namelist() if x.endswith(".wav")]
            self.assertEqual(names, sorted(set(names)))
            self.assertEqual(len(names), 1000)
            self.assertTrue(names[0].startswith("0001_"))
            self.assertTrue(names[-1].startswith("1000_"))
            manifest = archive.read("manifest.txt").decode().splitlines()
            cues = parse_srt(archive.read("dubbing_subtitles.srt").decode())
            self.assertEqual(len(cues), 1000)
            self.assertEqual(len(manifest), 1000)
            for i, (cue, row, name) in enumerate(zip(cues, manifest, names)):
                self.assertEqual(row.split("\t")[:2], [name, req.lines[i]])
                self.assertEqual(cue.text, req.lines[i])
                self.assertAlmostEqual(cue.start_sec, i * 1007 / 22050, delta=.000501)
                self.assertAlmostEqual(cue.end_sec, (i + 1) * 1007 / 22050, delta=.000501)

    def test_zip_tabs_linebreaks_and_duplicate_names_preserve_file_correspondence(self):
        req = BatchSynthesizeRequest(voice_id="sample", lines=[" ", "报到\t第一行\n\n第二行", "报到 第一行 第二行", "x|y"])
        seen = []

        def synth(_voice, single):
            seen.append(single.text)
            return clip(value=len(seen))

        body, _ = self.engine.batch_synthesize_to_zip(self.voice, req, synth)
        self.assertEqual(seen, ["报到 第一行 第二行"] * 2 + ["x|y"])
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            rows = archive.read("manifest.txt").decode().splitlines()
            cues = parse_srt(archive.read("dubbing_subtitles.srt").decode())
            self.assertEqual([cue.text for cue in cues], seen)
            for i, row in enumerate(rows):
                name, text, _ = row.split("\t")
                self.assertEqual(text, seen[i])
                self.assertEqual(archive.read(name), clip(value=i + 1))

    def test_zip_rejects_empty_invalid_or_mixed_rows_before_publishing(self):
        runner = MagicMock()
        for lines in ([], ["第一行", "..."], ["台词", "甲" * 10001]):
            with self.assertRaises(ValueError):
                self.engine.batch_synthesize_to_zip(
                    self.voice, BatchSynthesizeRequest(voice_id="v", lines=lines), runner)
        runner.assert_not_called()
        req = BatchSynthesizeRequest(voice_id="v", lines=["开始", "中间", "末尾"])
        for bad in (clip(value=0), clip()[:-4], clip(rate=32000), clip(channels=2)):
            runner = MagicMock(side_effect=[clip(), bad])
            with self.assertRaisesRegex(ValueError, "第 2 句"):
                self.engine.batch_synthesize_to_zip(self.voice, req, runner)
            self.assertEqual(runner.call_count, 2)
        with self.engine.exclusive():
            self.assertIsNone(self.engine._gsv_proc)

    def test_engine_selection_and_language_mapping_are_explicit(self):
        with self.assertRaises(ValidationError):
            BatchSynthesizeRequest(engine="unknown", voice_id="v", lines=["a"])
        with patch.object(self.engine, "synthesize_with_voice", return_value=clip()) as gsv, \
             patch.object(self.engine, "synthesize_zero_shot_indextts2", return_value=clip()) as index:
            for text_lang, expected in (("auto", "JA"), ("all_zh", "ZH"), ("en", "EN"), ("all_yue", "YUE")):
                req = BatchSynthesizeRequest(engine="indextts2", voice_id="v", lines=["你好"],
                                             text_lang=text_lang, speed_factor=1.15)
                self.engine.batch_synthesize_to_zip(self.voice, req)
                self.assertEqual(index.call_args.args, (self.ref, "你好", expected))
                self.assertEqual(index.call_args.kwargs["speed_factor"], 1.15)
            gsv.assert_not_called()
            self.engine.batch_synthesize_to_zip(self.voice, BatchSynthesizeRequest(voice_id="v", lines=["你好"]))
            gsv.assert_called_once()
            self.ref.unlink()
            with self.assertRaisesRegex(ValueError, "参考音频"):
                self.engine.batch_synthesize_to_zip(self.voice, req)
            self.assertEqual(index.call_count, 4)

    def test_api_returns_504_on_mid_batch_timeout_and_allows_a_new_request(self):
        app = create_app(self.settings)
        voice = app.state.voice_lib.register_trained_voice(
            name="中文音色", version="v2Pro", language="zh", gpt_weight="x", sovits_weight="y",
            ref_audio_src=self.ref, aux_ref_srcs=[], ref_text="参考")
        data = {"engine": "indextts2", "voice_id": voice.voice_id, "lines": ["第一句", "第二句"]}
        with TestClient(app) as client, \
             patch.object(app.state.engine_mgr, "synthesize_zero_shot_indextts2",
                          side_effect=[clip(), TimeoutError("超时"), clip(), clip()]) as synth:
            failed = client.post("/api/tts/batch", json=data)
            self.assertEqual(failed.status_code, 504)
            self.assertIn("第 2 句", failed.json()["detail"])
            self.assertNotIn("content-disposition", failed.headers)
            good = client.post("/api/tts/batch", json=data)
            self.assertEqual(good.status_code, 200)
            self.assertEqual(len(good.content), int(good.headers["content-length"]))
            self.assertEqual(synth.call_count, 4)
            with zipfile.ZipFile(io.BytesIO(good.content)) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(len(archive.namelist()), 4)

    def test_disconnect_during_export_cancels_pending_rows_and_releases_lock(self):
        started = threading.Event()
        calls = []

        def work(voice, single, cancel):
            calls.append(single.text)
            started.set()
            self.assertTrue(cancel.wait(3))
            return clip()

        async def receive():
            while not started.is_set():
                await asyncio.sleep(.005)
            return {"type": "http.disconnect"}

        state = SimpleNamespace(engine_mgr=self.engine, voice_lib=MagicMock())
        state.voice_lib.get_voice.return_value = self.voice
        request = SimpleNamespace(app=SimpleNamespace(state=state), receive=receive)
        req = BatchSynthesizeRequest(voice_id="sample", lines=["第一句", "第二句"])
        with patch.object(self.engine, "synthesize_with_voice", side_effect=work):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(batch_synthesize(req, request))
        self.assertEqual(error.exception.status_code, 499)
        self.assertEqual(calls, ["第一句"])
        self.engine.unload_all()

    def test_frontend_batch_engine_matches_api(self):
        html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
        script = (ROOT / "frontend/js/studio_view.js").read_text(encoding="utf-8")
        self.assertEqual(html.count('id="st-batch-engine"'), 1)
        selector = html.split('<select id="st-batch-engine">')[1].split("</select>")[0]
        self.assertIn('value="gsv" selected', selector)
        self.assertIn('value="indextts2"', selector)
        self.assertIn('getElementById("st-batch-engine").value', script)
        self.assertIn("engine,", script.split("VoiceForgeAPI.batchSynthesizeZip({")[1].split("});")[0])

    def test_cancelled_request_never_loads_either_engine(self):
        cancel = threading.Event()
        cancel.set()
        with patch.object(self.engine, "_ensure_gsv_worker") as gsv, \
             patch.object(self.engine, "_ensure_indextts2_worker") as idx:
            with self.assertRaises(SynthesisCancelled):
                self.engine.synthesize_zero_shot_gsv(
                    "v2Pro", self.ref, "参考", "zh", "台词", "zh", cancel=cancel)
            with self.assertRaises(SynthesisCancelled):
                self.engine.synthesize_zero_shot_indextts2(self.ref, "台词", cancel=cancel)
            gsv.assert_not_called()
            idx.assert_not_called()

    def test_single_and_clone_requests_forward_live_cancel_signal(self):
        app = create_app(self.settings)
        voice = app.state.voice_lib.register_trained_voice(
            name="语音", version="v2Pro", language="zh", gpt_weight="x", sovits_weight="y",
            ref_audio_src=self.ref, aux_ref_srcs=[], ref_text="参考")
        seen = []

        def render(*args, **kwargs):
            seen.append(kwargs["cancel"])
            self.assertFalse(seen[-1].is_set())
            return clip()

        with TestClient(app) as client, \
             patch.object(app.state.engine_mgr, "synthesize_with_voice", side_effect=render), \
             patch.object(app.state.engine_mgr, "synthesize_zero_shot_gsv", side_effect=render), \
             patch.object(app.state.engine_mgr, "synthesize_zero_shot_indextts2", side_effect=render), \
             patch("studio.api.routes_tts.find_ffmpeg", return_value=None):
            self.assertEqual(client.post("/api/tts/synthesize", json={
                "voice_id": voice.voice_id, "text": "早上好"}).status_code, 200)
            for engine in ("indextts2", "gsv_v2pro"):
                result = client.post("/api/tts/zero-shot", data={
                    "engine": engine, "target_text": "测试", "prompt_text": "参考"},
                    files={"ref_audio": ("ref.wav", self.ref.read_bytes(), "audio/wav")})
                self.assertEqual(result.status_code, 200)
        self.assertEqual(len(set(seen)), 3)
        self.assertTrue(all(cancel.is_set() for cancel in seen))

    def test_cold_start_has_a_finite_deadline_and_no_spurious_success(self):
        proc = MagicMock()
        proc.poll.return_value = None
        with patch("studio.core.engine_manager.time.monotonic", side_effect=[0, 0, 151]), \
             patch("studio.core.engine_manager.time.sleep"):
            with self.assertRaisesRegex(TimeoutError, "150"):
                self.engine._wait_ready(proc, lambda: False, self.root / "log", 150, "GPT-SoVITS")
