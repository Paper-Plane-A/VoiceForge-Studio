# -*- coding: utf-8 -*-
"""Tests for SRT parsing, RMS valley splitting, short-segment merge, WAV slicing, and .list export."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio.core.audio_slicer import load_wav_mono, save_wav_pcm16, slice_audio_by_srt
from studio.core.srt_optimizer import OptimizeConfig, find_rms_valley, optimize_srt_entries
from studio.core.srt_utils import SrtEntry, format_srt, parse_srt, sanitize_list_text, write_gsv_list


def _sine(freq: float, dur: float, sr: int = 32000, amp: float = 0.4):
    n = int(dur * sr)
    return [amp * math.sin(2.0 * math.pi * freq * (i / sr)) for i in range(n)]


class TestSrtAndSlicer(unittest.TestCase):
    def test_srt_roundtrip_and_list_sanitization(self):
        raw = "\ufeff1\r\n00:00:00,500 --> 00:00:03,200\r\n你好|旅人\n今天开心吗\r\n\r\n2\r\n00:00:04,000 --> 00:00:07,500\r\n欢迎来到海边小屋。\r\n"
        entries = parse_srt(raw)
        self.assertEqual(len(entries), 2)
        self.assertAlmostEqual(entries[0].start_sec, 0.5)
        self.assertAlmostEqual(entries[0].end_sec, 3.2)

        formatted = format_srt(entries)
        reparsed = parse_srt(formatted)
        self.assertEqual(len(reparsed), 2)
        self.assertEqual(sanitize_list_text("你好|世界\n第一行\t第二行"), "你好 世界 第一行 第二行")

        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "test.list"
            write_gsv_list([("a.wav", "小|星", "zh", "你|好\n世 界")], lp)
            line = lp.read_text(encoding="utf-8").strip()
            parts = line.split("|")
            self.assertEqual(len(parts), 4)
            self.assertEqual(parts[1], "小 星")
            self.assertEqual(parts[2], "ZH")
            self.assertEqual(parts[3], "你 好 世 界")

    def test_rms_valley_and_optimizer(self):
        sr = 8000
        # Loud 4s -> 1.5s near-silence valley -> loud 7.5s = 13s total
        samples = _sine(440, 4.0, sr, 0.5) + [0.001] * int(1.5 * sr) + _sine(440, 7.5, sr, 0.5)
        valley = find_rms_valley(samples, sr, 0.0, 13.0)
        self.assertGreaterEqual(valley, 3.9)
        self.assertLessEqual(valley, 5.6)

        entries = [
            SrtEntry(1, 0.2, 0.9, "哎呀"),
            SrtEntry(2, 1.1, 2.5, "太短了合并吧"),
            SrtEntry(3, 3.0, 16.0, "第一句话在这里结束。第二句话在很后面，应该会被拆成两段训练切片！"),
        ]
        samples_16 = _sine(330, 8.5, sr, 0.4) + [0.0] * int(1.2 * sr) + _sine(330, 7.0, sr, 0.4)
        opt = optimize_srt_entries(
            entries,
            samples=samples_16,
            sr=sr,
            total_duration=16.7,
            cfg=OptimizeConfig(min_sec=1.8, max_sec=10.0),
        )
        # Entry 1+2 merged, Entry 3 split into 2
        self.assertGreaterEqual(len(opt), 3)
        self.assertIn("哎呀", opt[0].text)
        self.assertIn("太短了合并吧", opt[0].text)
        for i in range(1, len(opt)):
            self.assertGreaterEqual(opt[i].start_sec, opt[i - 1].end_sec)
            self.assertLessEqual(opt[i].duration, 10.6)

    def test_slice_audio_by_srt(self):
        sr = 32000
        # 2s tone + 0.5s silence + 3s tone
        audio = _sine(440, 2.0, sr, 0.4) + [0.0] * int(0.5 * sr) + _sine(520, 3.0, sr, 0.4)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src_wav = td_path / "src.wav"
            save_wav_pcm16(src_wav, audio, sr)

            entries = [
                SrtEntry(1, 0.0, 2.0, "第一句台词测试"),
                SrtEntry(2, 2.5, 5.5, "第二句稍微长一点的台词测试"),
            ]
            recs = slice_audio_by_srt(src_wav, entries, td_path / "slices", "示例角色", "zh")
            self.assertEqual(len(recs), 2)
            self.assertTrue(recs[0].wav_path.is_file())
            loaded, loaded_sr = load_wav_mono(recs[1].wav_path)
            self.assertEqual(loaded_sr, 32000)
            self.assertAlmostEqual(len(loaded) / loaded_sr, 3.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
