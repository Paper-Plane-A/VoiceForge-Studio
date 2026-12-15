# -*- coding: utf-8 -*-
"""Tests for offline ASR hotword parsing, prompt formatting, and Mandarin pinyin correction."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from studio.core.asr_hotwords import (
    apply_hotwords_to_entries,
    apply_hotwords_to_text,
    format_whisper_hotword_args,
    parse_hotwords,
)


class TestAsrHotwords(unittest.TestCase):
    def test_parse_hotwords_delimiters_and_replacements(self):
        kws, reps = parse_hotwords("苏米娜、青岚学院, 封印\n铭石; 星者=>星主 旅行者 星海湾")
        self.assertIn("苏米娜", kws)
        self.assertIn("青岚学院", kws)
        self.assertIn("封印", kws)
        self.assertIn("铭石", kws)
        self.assertIn("星主", kws)
        self.assertIn("旅行者", kws)
        self.assertIn("星海湾", kws)
        self.assertEqual(reps, [("星者", "星主")])

    def test_corrects_screenshot_sentences_and_avoids_false_positives(self):
        fixed1, hits1 = apply_hotwords_to_text("而后星者举起剑风印明石", "封印、铭石、星者=>星主")
        self.assertEqual(fixed1, "而后星主举起剑封印铭石")
        self.assertEqual(hits1, 3)

        fixed2, hits2 = apply_hotwords_to_text("我是青岚学圆的苏妮娜和你一样", "青岚学院、苏米娜")
        self.assertEqual(fixed2, "我是青岚学院的苏米娜和你一样")
        self.assertEqual(hits2, 2)

        unrelated = "今天天气真好，我们去公园散步"
        fixed_none, hits_none = apply_hotwords_to_text(unrelated, "苏米娜、星主、铭石、青岚学院")
        self.assertEqual(fixed_none, unrelated)
        self.assertEqual(hits_none, 0)

    def test_english_case_and_entries_and_whisper_args(self):
        fixed_en, hits_en = apply_hotwords_to_text("hello alice and alice!", "Alice")
        self.assertEqual(fixed_en, "hello Alice and Alice!")
        self.assertEqual(hits_en, 2)

        entries = [
            (1.23, 4.9, "而后星者举起剑风印明石"),
            (14.05, 17.56, "我是青岚学圆的苏妮娜和你一样"),
        ]
        out_entries, total = apply_hotwords_to_entries(entries, "封印、铭石、星者=>星主、青岚学院、苏米娜")
        self.assertEqual(total, 5)
        self.assertEqual(out_entries[0][2], "而后星主举起剑封印铭石")
        self.assertEqual(out_entries[1][2], "我是青岚学院的苏米娜和你一样")

        hw_str, init_prompt = format_whisper_hotword_args("苏米娜、星主")
        self.assertIn("苏米娜", hw_str)
        self.assertIn("专有名词", init_prompt)

    def test_exact_long_hotword_protected_from_shorter_near_homophone(self):
        fixed, hits = apply_hotwords_to_text("苏米娜你好", "苏米娜、苏妮")
        self.assertEqual(fixed, "苏米娜你好")
        self.assertEqual(hits, 0)


if __name__ == "__main__":
    unittest.main()
