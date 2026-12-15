# -*- coding: utf-8 -*-
"""Tests for acoustic reference clip scoring and ranking."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio.core.audio_slicer import SliceRecord
from studio.core.ref_selector import select_best_references


class TestRefSelector(unittest.TestCase):
    def test_prefers_clean_medium_duration_clip(self):
        too_short = SliceRecord(
            filename="short.wav",
            wav_path=Path("short.wav"),
            start_sec=0.0,
            end_sec=1.3,
            duration=1.3,
            text="嗯？",
            lang="ZH",
            rms=0.18,
            peak=0.85,
            silence_ratio=0.10,
        )
        clipped_noisy = SliceRecord(
            filename="clipped.wav",
            wav_path=Path("clipped.wav"),
            start_sec=2.0,
            end_sec=8.0,
            duration=6.0,
            text="这段声音破音了而且中间几乎都是空白静音。",
            lang="ZH",
            rms=0.25,
            peak=1.0,
            silence_ratio=0.72,
        )
        ideal_clip = SliceRecord(
            filename="ideal.wav",
            wav_path=Path("ideal.wav"),
            start_sec=9.0,
            end_sec=15.2,
            duration=6.2,
            text="想要拯救的越多，付出的代价就越大，但有些事必须去做。",
            lang="ZH",
            rms=0.17,
            peak=0.89,
            silence_ratio=0.15,
        )
        good_aux = SliceRecord(
            filename="aux.wav",
            wav_path=Path("aux.wav"),
            start_sec=16.0,
            end_sec=20.8,
            duration=4.8,
            text="没关系，我没事，幽灵不会痛啦。",
            lang="ZH",
            rms=0.15,
            peak=0.88,
            silence_ratio=0.20,
        )

        primary, aux, scored = select_best_references([too_short, clipped_noisy, ideal_clip, good_aux])
        self.assertIsNotNone(primary)
        self.assertEqual(primary.filename, "ideal.wav")
        self.assertEqual([a.filename for a in aux], ["aux.wav"])
        self.assertGreater(scored[0][1], 85.0)


if __name__ == "__main__":
    unittest.main()
