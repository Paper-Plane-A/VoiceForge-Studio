# -*- coding: utf-8 -*-
"""Tests for Emotion2Vec+ normalization, long-audio slicing, Top-K ranking, and ZIP packaging."""

import io
import json
import math
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from studio.core.audio_slicer import save_wav_pcm16
from studio.core.emotion_analyzer import (
    EmotionCandidate,
    build_emotion_zip_bytes,
    normalize_emotion_label,
    rank_and_select_emotion_refs,
    slice_long_audio_by_energy,
)


def _sine(freq: float, dur: float, sr: int = 32000, amp: float = 0.35):
    n = int(dur * sr)
    return [amp * math.sin(2.0 * math.pi * freq * (i / sr)) for i in range(n)]


class TestEmotionAnalyzer(unittest.TestCase):
    def test_normalize_emotion_labels(self):
        self.assertEqual(normalize_emotion_label("开心/happy"), ("happy", "开心"))
        self.assertEqual(normalize_emotion_label("生气/angry"), ("angry", "愤怒"))
        self.assertEqual(normalize_emotion_label("难过/sad"), ("sad", "悲伤"))
        self.assertEqual(normalize_emotion_label("吃惊/surprised"), ("surprised", "惊讶"))
        self.assertEqual(normalize_emotion_label("中立/neutral"), ("neutral", "中立"))
        self.assertEqual(normalize_emotion_label("<unk>"), ("other", "其他"))

    def test_slice_long_audio_by_energy(self):
        sr = 32000
        # 3 bursts (~3.2s each) separated by 0.8s silence gaps => ~11.2s+
        samples = (
            _sine(440, 3.2, sr, 0.35)
            + [0.0] * int(0.8 * sr)
            + _sine(500, 3.2, sr, 0.35)
            + [0.0] * int(0.8 * sr)
            + _sine(560, 3.2, sr, 0.35)
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            long_wav = root / "long.wav"
            save_wav_pcm16(long_wav, samples, sr)
            slices = slice_long_audio_by_energy(long_wav, root / "out", prefix="demo", min_sec=2.0, max_sec=9.0)
            self.assertEqual(len(slices), 3)
            for p, dur in slices:
                self.assertTrue(p.is_file())
                self.assertGreaterEqual(dur, 2.5)
                self.assertLessEqual(dur, 4.0)

    def test_rank_and_zip_emotion_refs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cands = []
            for i in range(5):
                p = root / f"h_{i}.wav"
                save_wav_pcm16(p, _sine(440, 4.0, 32000, 0.3), 32000)
                cands.append(
                    EmotionCandidate(
                        item_id=f"h{i}",
                        filename=p.name,
                        wav_path=p,
                        emotion_key="happy",
                        emotion_zh="开心",
                        confidence=0.5 + i * 0.1,
                        duration=4.0,
                        quality_score=70.0 + i * 2.0,
                        text=f"开心台词{i}",
                    )
                )
            p_sad = root / "sad_0.wav"
            save_wav_pcm16(p_sad, _sine(330, 5.0, 32000, 0.25), 32000)
            cands.append(
                EmotionCandidate(
                    item_id="s0",
                    filename=p_sad.name,
                    wav_path=p_sad,
                    emotion_key="sad",
                    emotion_zh="悲伤",
                    confidence=0.91,
                    duration=5.0,
                    quality_score=88.0,
                    text="难过台词",
                )
            )

            top_picks = rank_and_select_emotion_refs(cands, top_k_per_emotion=2)
            # 2 happy + 1 sad = 3 top picks
            self.assertEqual(len(top_picks), 3)
            happy_picks = [c for c in top_picks if c.emotion_key == "happy"]
            self.assertEqual([c.item_id for c in happy_picks], ["h4", "h3"])

            zip_bytes = build_emotion_zip_bytes(cands)
            zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
            names = zf.namelist()
            self.assertIn("emotion_report.json", names)
            self.assertTrue(any(n.startswith("开心/") for n in names))
            self.assertTrue(any(n.startswith("悲伤/") for n in names))
            report = json.loads(zf.read("emotion_report.json").decode("utf-8"))
            self.assertEqual(len(report), 6)


if __name__ == "__main__":
    unittest.main()
