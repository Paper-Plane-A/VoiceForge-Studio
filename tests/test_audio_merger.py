# -*- coding: utf-8 -*-
"""Tests for multi-clip audio consolidation: natural sort, silence trim, RMS balance, streaming WAV + SRT."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from studio.core.audio_merger import (
    MergeConfig,
    clean_filename_to_text,
    merge_audio_files,
    natural_sort_key,
    normalize_clip_loudness,
    trim_leading_trailing_silence,
)
from studio.core.audio_slicer import load_wav_mono, save_wav_pcm16
from studio.core.srt_utils import parse_srt


def _sine(freq: float, dur: float, sr: int = 32000, amp: float = 0.35):
    n = int(dur * sr)
    return [amp * math.sin(2.0 * math.pi * freq * (i / sr)) for i in range(n)]


class TestAudioMerger(unittest.TestCase):
    def test_natural_sort_and_clean_filename(self):
        names = ["vo_10.wav", "vo_2.wav", "vo_1.wav"]
        ordered = sorted(names, key=natural_sort_key)
        self.assertEqual(ordered, ["vo_1.wav", "vo_2.wav", "vo_10.wav"])
        self.assertEqual(clean_filename_to_text("001_幽灵不会痛啦.wav"), "幽灵不会痛啦")
        self.assertEqual(clean_filename_to_text("hello|world.wav"), "hello world")

    def test_trim_silence_and_normalize_loudness(self):
        sr = 16000
        padded = [0.0] * sr + _sine(440, 1.5, sr, 0.25) + [0.0] * sr
        trimmed = trim_leading_trailing_silence(padded, sr, thresh_amp=0.01, keep_edge_ms=50)
        trimmed_dur = len(trimmed) / float(sr)
        self.assertGreaterEqual(trimmed_dur, 1.48)
        self.assertLessEqual(trimmed_dur, 1.65)

        quiet = _sine(440, 1.0, sr, 0.04)
        boosted, new_rms = normalize_clip_loudness(quiet, target_rms=0.14, max_peak=0.92)
        self.assertGreater(new_rms, 0.10)
        self.assertLessEqual(max(abs(float(x)) for x in boosted), 0.9201)

    def test_merge_audio_files_filters_silent_and_short_and_writes_srt(self):
        sr = 32000
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1: 1.0s silence + 1.5s tone + 1.0s silence
            f1 = root / "001_第一句你好呀.wav"
            save_wav_pcm16(f1, [0.0] * sr + _sine(440, 1.5, sr, 0.5) + [0.0] * sr, sr)
            # 2: quiet 2.0s tone
            f2 = root / "002_第二句也很清晰.wav"
            save_wav_pcm16(f2, _sine(520, 2.0, sr, 0.05), sr)
            # 3: pure silence (should skip)
            f3 = root / "003_blank.wav"
            save_wav_pcm16(f3, [0.0] * (sr * 2), sr)
            # 4: ultra short 0.1s burst (should skip)
            f4 = root / "004_click.wav"
            save_wav_pcm16(f4, _sine(600, 0.1, sr, 0.4), sr)

            out_wav = root / "merged.wav"
            out_srt = root / "merged.srt"
            cfg = MergeConfig(gap_sec=0.5, min_clip_sec=0.35, use_filename_as_srt=True)
            res = merge_audio_files(
                input_items=[(f2, f2.name), (f4, f4.name), (f1, f1.name), (f3, f3.name)],
                out_wav=out_wav,
                out_srt=out_srt,
                cfg=cfg,
                merge_id="m1",
                output_name="示例角色整理",
            )
            self.assertEqual(res.included_count, 2)
            self.assertEqual(res.skipped_count, 2)
            self.assertTrue(out_wav.is_file())
            self.assertTrue(out_srt.is_file())

            samples, out_sr = load_wav_mono(out_wav)
            self.assertEqual(out_sr, 32000)
            dur = len(samples) / float(out_sr)
            # ~1.6s + 0.5s gap + 2.0s = ~4.1s
            self.assertGreater(dur, 3.8)
            self.assertLess(dur, 4.5)

            srt_entries = parse_srt(out_srt.read_text(encoding="utf-8"))
            self.assertEqual(len(srt_entries), 2)
            self.assertEqual(srt_entries[0].text, "第一句你好呀")
            self.assertEqual(srt_entries[1].text, "第二句也很清晰")


if __name__ == "__main__":
    unittest.main()
