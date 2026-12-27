"""Regression checks for pairing, common augmentation, uncertainty and run plans."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
from PIL import Image
import torch

from config import CLASS_NAMES, KERNEL_MAP
from data import prepare_data_loaders
from data.dataloader import DeviceAreaMean, split_paths
from scripts.compare_fig5 import (
    arm_for, best_validation_epoch, canonical_splits, check_settings, expected_keys,
    holm, paired_interval, paired_test, SETTINGS, verify_checkpoint,
)
from scripts.run_fig5 import commands, main as run_experiments
from scripts.fig5_chart import gain_chart
from scripts.train import experiment_config, parse_args, set_global_seed
from scripts.verify_fig5 import check_online


class ComparisonTests(unittest.TestCase):
    def test_charts_include_negative_and_zero_differences(self):
        row = {"backbone": "resnet18", "control": "area_averaged", "gain_pp": 0.0,
               "gain_ci95_low_pp": 0.0, "gain_ci95_high_pp": 0.0}
        extra = {**row, "control": "direct_laplacian", "gain_pp": -2.5,
                 "gain_ci95_low_pp": -4.0, "gain_ci95_high_pp": 0.5}
        for lang in ("zh", "en"):
            for rows in ([row], [row, extra]):
                svg = ElementTree.fromstring(gain_chart(rows, lang))
                points = svg.findall("{http://www.w3.org/2000/svg}circle")
                self.assertEqual(len(points), len(rows))
                if len(rows) > 1:
                    self.assertLess(float(points[1].get("cx")), float(points[0].get("cx")))
                    self.assertIn("-2.50", "".join(svg.itertext()))

    def test_replay_rejects_incorrect_metadata_or_predictions(self):
        config = {**SETTINGS, "backbones": ["resnet18"], "kernels": ["laplacian"],
                  "input_type": "raw", "training_seed": 43, "data_root": "raw",
                  "split_paths": {"test": ["sample.tif"]}}
        best = {"Epoch": 3, "Val_Acc": 80.0}
        # Pass one synthetic logit vector through an identity model. No downloads or dataset.
        model = torch.nn.Identity()
        model.initial_conv = torch.nn.Conv2d(1, 1, 3, stride=3, bias=False)
        with torch.no_grad():
            model.initial_conv.weight.copy_(torch.as_tensor(KERNEL_MAP["laplacian"]))
        scores = torch.zeros(1, len(CLASS_NAMES))
        scores[0, 1] = 1
        payload = {
            "config": config, "model_state_dict": model.state_dict(), "backbone": "resnet18",
            "kernel_name": "laplacian", "class_names": list(CLASS_NAMES), "seed": config["seed"],
            "epoch": 3, "best_val_acc": 80.0,
        }
        with (TemporaryDirectory() as directory, patch("scripts.train.build_model", return_value=model),
              patch("data.prepare_data_loaders", return_value={"test": [(scores, None)]}),
              patch("data.dataloader.split_paths", return_value=config["split_paths"])):
            root = Path(directory)
            (root / "models").mkdir()
            path = root / "models/best_resnet18_laplacian.pth"
            for invalid in ({"epoch": 2}, {"class_names": list(reversed(CLASS_NAMES))},
                            {"config": {**config, "training_seed": 42}}):
                torch.save({**payload, **invalid}, path)
                with self.assertRaisesRegex(ValueError, "metadata"):
                    verify_checkpoint(root, config, best, [CLASS_NAMES[1]], "cpu")
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "predictions differ"):
                verify_checkpoint(root, config, best, [CLASS_NAMES[0]], "cpu")
            verify_checkpoint(root, config, best, [CLASS_NAMES[1]], "cpu")

    def test_validation_selects_first_max_and_stops_at_first_plateau(self):
        self.assertEqual(best_validation_epoch([20, 40, 40, 10], 20, 2), 2)
        self.assertEqual(best_validation_epoch([10, 20, 25], 3, 2), 3)
        with self.assertRaisesRegex(ValueError, "continues past"):
            best_validation_epoch([20] + [10] * 15 + [40] + [10] * 15, 150, 15)
        with self.assertRaisesRegex(ValueError, "ends before"):
            best_validation_epoch([20, 21], 20, 2)
        for invalid in ([], [np.nan], [101], [np.inf]):
            with self.assertRaisesRegex(ValueError, "Invalid"):
                best_validation_epoch(invalid, 20, 2)

    def test_wrong_readout_settings_fail_before_training(self):
        with TemporaryDirectory() as directory, patch("scripts.run_fig5.subprocess.run") as train:
            raw, processed, out = (Path(directory) / name for name in ("raw", "avg", "out"))
            raw.mkdir()
            processed.mkdir()
            (processed / "preprocessing_metadata.json").write_text(
                '{"area_average": {"stride": [1, 1]}}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "averaging"):
                run_experiments(["--raw-root", str(raw), "--processed-root", str(processed),
                                 "--runs", str(out)])
            train.assert_not_called()
            self.assertFalse(out.exists())

    def test_exact_paired_test_is_two_sided(self):
        all_right = np.ones(10, dtype=bool)
        all_wrong = ~all_right
        self.assertEqual(paired_test(all_right, all_right), (0, 0, 1.0))
        self.assertEqual(paired_test(all_right, all_wrong), (10, 0, 2 / 1024))
        self.assertEqual(paired_test(all_wrong, all_right), (0, 10, 2 / 1024))
        np.testing.assert_allclose(holm([0.1, 0.002, 0.02, 0.8]), [0.2, 0.008, 0.06, 0.8])

    def test_intervals_resample_images_not_seeds(self):
        labels = ["A", "A", "B", "B"]
        delta = [[1, 0, 1, 0]]
        first = paired_interval(delta, labels, draws=2000)
        repeated = paired_interval(delta * 3, labels, draws=2000)
        np.testing.assert_array_equal(first, repeated)
        np.testing.assert_array_equal(paired_interval([[1, 1, 0, 0]], labels, draws=50), [50, 50])
        np.testing.assert_array_equal(paired_interval([[-1, -1, 0, 0]], labels, draws=50), [-50, -50])

    def test_all_runs_and_training_seeds_are_explicit(self):
        for same_grid, count in [(False, 18), (True, 12)]:
            args = type("Args", (), {
                "runs": "out", "same_grid": same_grid, "device": "cpu",
                "raw_root": "raw", "processed_root": "average",
            })
            plan = [parse_args(cmd[3:]) for cmd in commands(args)]
            self.assertEqual(len(plan), count)
            seen = set()
            for item in plan:
                self.assertEqual(item.seed, 42)
                self.assertTrue(item.pretrained)
                self.assertEqual((item.epochs, item.patience, item.batch_size), (150, 15, 64))
                key = arm_for({"input_type": item.input_type, "kernels": item.kernels})
                seen.add((item.backbones[0], item.training_seed, key))
            self.assertEqual(seen, expected_keys(same_grid))
        self.assertEqual(parse_args(["--seed", "123"]).training_seed, 123)

    def test_sample_ids_match_across_formats_and_disjoint_splits(self):
        paths = {}
        start = 0
        for name, size in [("train", 60), ("val", 20), ("test", 20)]:
            paths[name] = [f"{label}/{i}.tif" for label in CLASS_NAMES for i in range(start, start + size)]
            start += size
        config = {"split_paths": paths, "input_type": "raw"}
        baseline = canonical_splits(config)
        config["input_type"] = "area_averaged"
        config["split_paths"] = {s: [v + "f" for v in seq] for s, seq in paths.items()}
        self.assertEqual(canonical_splits(config), baseline)
        config["split_paths"]["test"][0] = config["split_paths"]["train"][0]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            canonical_splits(config)

    def test_settings_reject_unmatched_training_or_processing(self):
        cfg = {**SETTINGS, "training_seed": 42, "input_type": "raw", "kernels": ["device"],
               "backbones": ["resnet18"], "input_preprocessing_metadata": None}
        check_settings(cfg)
        for key, value in [("pretrained", False), ("seed", 43), ("batch_size", 32)]:
            with self.assertRaisesRegex(ValueError, key):
                check_settings({**cfg, key: value})
        with TemporaryDirectory() as directory:
            args = parse_args(["--kernels", "laplacian", "--data-root", directory,
                               "--input-type", "online_average", "--num-workers", "3",
                               "--pretrained", "--epochs", "150", "--patience", "15"])
            meta = experiment_config(args, "cpu")
            check_settings(meta)
            meta["input_preprocessing_metadata"]["area_average"]["stride"] = [2, 2]
            with self.assertRaisesRegex(ValueError, "averaging"):
                check_settings(meta)


class MatchedInputTests(unittest.TestCase):
    def test_online_verification_detects_a_wrong_reading_or_label(self):
        raw = torch.rand(1, 256, 256)
        observed = DeviceAreaMean()(raw)
        self.assertLess(check_online([(raw, 1)], [(observed, 1)]), 3e-7)
        with self.assertRaisesRegex(ValueError, "class"):
            check_online([(raw, 0)], [(observed, 1)])
        observed[0, 1, 2] += 0.01
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check_online([(raw, 1)], [(observed, 1)])

    def test_pooling_drops_incomplete_edges(self):
        x = torch.arange(49, dtype=torch.float32).reshape(1, 7, 7)
        out = DeviceAreaMean()(x)
        torch.testing.assert_close(out, torch.tensor([[[8.0, 11.0], [29.0, 32.0]]]))
        with self.assertRaisesRegex(ValueError, "grayscale"):
            DeviceAreaMean()(x.expand(3, -1, -1))

    def test_raw_and_online_transforms_pair_before_pooling(self):
        with TemporaryDirectory() as folder:
            src = Path(folder)
            for label in ("a", "b"):
                (src / label).mkdir()
                for n in range(5):
                    image = np.random.default_rng(n).integers(0, 256, (28, 40, 3), dtype=np.uint8)
                    Image.fromarray(image).save(src / label / f"{n}.tif")
            options = dict(backbone_name="resnet18", data_root=src, expected_classes=("a", "b"),
                           seed=42, training_seed=44, batch_size=2, pin_memory=False)
            raw = prepare_data_loaders(**options)
            avg = prepare_data_loaders(**options, input_type="online_average")
            self.assertEqual(split_paths(raw), split_paths(avg))
            for split in ("train", "val", "test"):
                set_global_seed(44)
                x, y = next(iter(raw[split]))
                set_global_seed(44)
                z, t = next(iter(avg[split]))
                self.assertTrue(torch.equal(y, t))
                self.assertEqual(z.shape, (2, 1, 85, 85))
                ref = x[:, :, :255, :255].reshape(2, 1, 85, 3, 85, 3).mean((3, 5))
                torch.testing.assert_close(z, ref, rtol=0, atol=3e-7)
            (src / "preprocessing_metadata.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "area_averaged"):
                prepare_data_loaders(**options, input_type="online_average")
