# -*- coding: utf-8 -*-
"""Tests for GPT-SoVITS v2Pro / v2 training command/config builder and VRAM guard."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio.core.training_builder import (
    GsvTrainingSpec,
    build_step_1a,
    build_step_1b_hubert,
    build_step_1b_sv,
    build_step_1c,
    find_latest_trained_weights,
    merge_1a_outputs,
    merge_1c_outputs,
    parse_training_progress,
    prepare_s1_config_and_cmd,
    prepare_s2_config_and_cmd,
)
from studio.core.vram_guard import parse_nvidia_smi_output, recommend_profile


class TestTrainingBuilderAndVramGuard(unittest.TestCase):
    def _make_fake_gsv(self, root: Path) -> None:
        (root / "runtime").mkdir(parents=True)
        (root / "runtime" / "python.exe").write_text("", encoding="utf-8")
        (root / "GPT_SoVITS" / "configs").mkdir(parents=True)
        (root / "TEMP").mkdir(parents=True)
        s2_base = {
            "train": {"batch_size": 32, "epochs": 100, "fp16_run": True, "text_low_lr_rate": 0.4, "grad_ckpt": False},
            "data": {"sampling_rate": 32000},
            "model": {"gin_channels": 1024},
            "s2_ckpt_dir": "logs/x",
        }
        (root / "GPT_SoVITS" / "configs" / "s2v2Pro.json").write_text(json.dumps(s2_base), encoding="utf-8")
        (root / "GPT_SoVITS" / "configs" / "s2.json").write_text(json.dumps(s2_base), encoding="utf-8")
        s1_base = {
            "train": {"epochs": 20, "batch_size": 8, "precision": "16-mixed", "save_every_n_epoch": 1},
            "data": {"max_sec": 54},
        }
        (root / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml").write_text(json.dumps(s1_base), encoding="utf-8")

    def test_v2pro_requires_2_get_sv_while_v2_skips_it(self):
        with tempfile.TemporaryDirectory() as td:
            gsv = Path(td)
            self._make_fake_gsv(gsv)
            list_p = gsv / "dataset.list"
            list_p.write_text("a.wav|spk|ZH|hello\n", encoding="utf-8")

            spec_pro = GsvTrainingSpec(
                job_id="job1",
                gsv_root=gsv,
                exp_name="ams_test",
                version="v2Pro",
                inp_text_list=list_p,
                inp_wav_dir=gsv,
                batch_size_sovits=6,
                batch_size_gpt=6,
                sovits_epochs=8,
                gpt_epochs=15,
            )
            step1a = build_step_1a(spec_pro)
            self.assertIn("1-get-text.py", " ".join(step1a.cmd))
            step1b = build_step_1b_hubert(spec_pro)
            self.assertIn("2-get-hubert-wav32k.py", " ".join(step1b.cmd))
            step_sv = build_step_1b_sv(spec_pro)
            self.assertIsNotNone(step_sv)
            self.assertIn("2-get-sv.py", " ".join(step_sv.cmd))
            step1c = build_step_1c(spec_pro)
            self.assertEqual(step1c.env["s2config_path"], "GPT_SoVITS/configs/s2v2Pro.json")

            s2_step = prepare_s2_config_and_cmd(spec_pro)
            self.assertIn("s2_train.py", " ".join(s2_step.cmd))
            s2_cfg = json.loads((gsv / "TEMP" / "studio_s2_job1.json").read_text(encoding="utf-8"))
            self.assertEqual(s2_cfg["model"]["version"], "v2Pro")
            self.assertEqual(s2_cfg["save_weight_dir"], "SoVITS_weights_v2Pro")

            s1_step = prepare_s1_config_and_cmd(spec_pro)
            self.assertIn("s1_train.py", " ".join(s1_step.cmd))
            self.assertEqual(s1_step.env["hz"], "25hz")

            spec_v2 = GsvTrainingSpec(
                job_id="job2",
                gsv_root=gsv,
                exp_name="v2_test",
                version="v2",
                inp_text_list=list_p,
                inp_wav_dir=gsv,
            )
            self.assertIsNone(build_step_1b_sv(spec_v2))

    def test_merge_1a_and_1c_and_find_weights(self):
        with tempfile.TemporaryDirectory() as td:
            gsv = Path(td)
            opt_dir = gsv / "logs" / "ams"
            opt_dir.mkdir(parents=True)
            (opt_dir / "2-name2text-0.txt").write_text("clip1.wav\tp1\t[1,1]\t你好\n", encoding="utf-8")
            merged_1a = merge_1a_outputs(opt_dir, 1)
            self.assertIn("clip1.wav", merged_1a.read_text(encoding="utf-8"))
            self.assertFalse((opt_dir / "2-name2text-0.txt").exists())

            (opt_dir / "6-name2semantic-0.tsv").write_text("clip1.wav\t12 34 56\n", encoding="utf-8")
            merged_1c = merge_1c_outputs(opt_dir, 1)
            lines = merged_1c.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(lines[0], "item_name\tsemantic_audio")
            self.assertEqual(lines[1], "clip1.wav\t12 34 56")

            (gsv / "GPT_weights_v2Pro").mkdir()
            (gsv / "SoVITS_weights_v2Pro").mkdir()
            (gsv / "GPT_weights_v2Pro" / "ams-e15.ckpt").write_text("g", encoding="utf-8")
            (gsv / "SoVITS_weights_v2Pro" / "ams_e8_s400.pth").write_text("s", encoding="utf-8")
            gpt_rel, sov_rel = find_latest_trained_weights(gsv, "ams", "v2Pro")
            self.assertEqual(gpt_rel, "GPT_weights_v2Pro/ams-e15.ckpt")
            self.assertEqual(sov_rel, "SoVITS_weights_v2Pro/ams_e8_s400.pth")

    def test_vram_guard_and_progress_parser(self):
        hw = parse_nvidia_smi_output("NVIDIA GeForce RTX 5070 Ti, 16303, 12.0")
        self.assertIsNotNone(hw)
        self.assertTrue(hw.has_gpu)
        self.assertGreater(hw.vram_gb, 15.5)

        p16 = recommend_profile(16.0, 12.0, "NVIDIA GeForce RTX 5070 Ti")
        self.assertEqual(p16.batch_size_sovits, 8)
        self.assertTrue(p16.is_half)
        self.assertFalse(p16.grad_ckpt)

        p6 = recommend_profile(6.0, 8.6, "RTX 3060 Laptop")
        self.assertEqual(p6.batch_size_sovits, 2)
        self.assertTrue(p6.grad_ckpt)

        p1660 = recommend_profile(6.0, 7.5, "NVIDIA GeForce GTX 1660 Ti")
        self.assertFalse(p1660.is_half)

        p_cpu = recommend_profile(0.0, 0.0, "CPU")
        self.assertEqual(p_cpu.tier_label, "CPU Fallback")

        self.assertAlmostEqual(parse_training_progress("Train Epoch: 4 [50%]", "train_sovits", 8), 3.5 / 8.0)
        self.assertAlmostEqual(parse_training_progress("Epoch 2: 100%|###|", "train_gpt", 15), 3.0 / 15.0)

    def test_sovits_start_and_iteration_do_not_finish_epoch(self):
        for line in ("start training from epoch 1",
                     "Saving model and optimizer state at iteration 12"):
            self.assertIsNone(parse_training_progress(line, "train_sovits", 1))
        for line, expected in (("INFO:离线验收:Train Epoch: 1 [0%]", 0.0),
                               ("INFO:离线验收:Train Epoch: 1 [50%]", 0.5),
                               ("INFO:离线验收:====> Epoch: 1", 1.0)):
            self.assertAlmostEqual(parse_training_progress(line, "train_sovits", 1), expected)

    def test_gpt_progress_uses_lightning_epoch_and_batch_percent(self):
        self.assertIsNone(parse_training_progress("Epoch 0:", "train_gpt", 1))
        for line, epochs, expected in (("Epoch 0:   0%|  |", 1, 0.0),
                                       ("Epoch 0:  25%|  |", 1, 0.25),
                                       ("Epoch 1:  50%|  |", 2, 0.75),
                                       ("Epoch 1: 100%|##|", 2, 1.0),
                                       ("GPT-e2.ckpt", 4, 0.5)):
            self.assertAlmostEqual(parse_training_progress(line, "train_gpt", epochs), expected)

    def test_chinese_exp_name_configs_are_pure_ascii(self):
        with tempfile.TemporaryDirectory() as td:
            gsv = Path(td)
            self._make_fake_gsv(gsv)
            list_p = gsv / "dataset.list"
            list_p.write_text("a.wav|spk|ZH|hello\n", encoding="utf-8")

            exp_name = "尝试2333_6d56bc"
            spec = GsvTrainingSpec(
                job_id="jobcn",
                gsv_root=gsv,
                exp_name=exp_name,
                version="v2Pro",
                inp_text_list=list_p,
                inp_wav_dir=gsv,
            )
            prepare_s2_config_and_cmd(spec)
            prepare_s1_config_and_cmd(spec)

            s2_path = gsv / "TEMP" / "studio_s2_jobcn.json"
            s1_path = gsv / "TEMP" / "studio_s1_jobcn.yaml"
            s2_raw = s2_path.read_text(encoding="utf-8")
            s1_raw = s1_path.read_text(encoding="utf-8")
            # Must be pure ASCII so -I spawned Windows workers never suffer GBK/UTF-8 mojibake
            s2_raw.encode("ascii")
            s1_raw.encode("ascii")

            for enc in ("gbk", "utf-8"):
                s2_parsed = json.loads(s2_path.read_text(encoding=enc))
                self.assertEqual(s2_parsed["name"], exp_name)
                self.assertTrue(s2_parsed["data"]["exp_dir"].endswith(exp_name))
                try:
                    import yaml  # type: ignore

                    s1_parsed = yaml.safe_load(s1_path.read_text(encoding=enc))
                except ImportError:
                    s1_parsed = json.loads(s1_path.read_text(encoding=enc))
                self.assertEqual(s1_parsed["train"]["exp_name"], exp_name)


if __name__ == "__main__":
    unittest.main()
