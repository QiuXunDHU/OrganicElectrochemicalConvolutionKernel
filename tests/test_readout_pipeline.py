"""Test the input contract with small local fixtures, without network or dataset access."""

import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from data import prepare_data_loaders
from data.dataloader import DeviceAreaMean, split_paths
from scripts.prepare_conventional import main as prepare
from scripts.visualize import load_trained_model
from visusalizatio import VisualizationHelper


class ReadoutPipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.images = self.root / "Images"
        self.values = np.arange(12 * 15, dtype=np.float32).reshape(12, 15) + 0.375
        for name in ("a", "b"):
            (self.images / name).mkdir(parents=True)
            for idx in range(5):
                Image.fromarray(self.values).save(self.images / name / f"{idx}.tiff")

    def loaders(self):
        return prepare_data_loaders(
            "resnet18", data_root=self.images, expected_classes=("a", "b"),
            batch_size=2, input_type="area_averaged"
        )

    def test_windows_worker_roundtrip_and_one_scale_conversion(self):
        loaders = self.loaders()
        self.assertEqual([len(loader.dataset) for loader in loaders.values()], [6, 2, 2])
        for name in ("train", "val", "test"):
            dataset = pickle.loads(pickle.dumps(loaders[name].dataset))
            sample = dataset[0][0]
            self.assertEqual(tuple(sample.shape), (1, 12, 15))
            if name != "train":
                np.testing.assert_array_equal(sample[0].numpy(), self.values / 255)

    def test_npy_mapping_and_split_membership(self):
        raw = self.root / "original"
        dest = self.root / "readouts"
        for name in ("a", "b"):
            (raw / name).mkdir(parents=True)
            for i in range(5):
                Image.fromarray(np.arange(36, dtype=np.uint8).reshape(6, 6)).save(raw / name / f"{i}.png")
        prepare(["--input-root", str(raw), "--output-root", str(dest), "--output-format", "npy"])
        original = prepare_data_loaders("resnet18", raw, expected_classes=("a", "b"))
        args = dict(backbone_name="resnet18", data_root=dest, expected_classes=("a", "b"),
                    input_type="area_averaged")
        processed = prepare_data_loaders(**args)
        for split, paths in split_paths(original).items():
            self.assertEqual([p.replace(".png", ".npy") for p in paths], split_paths(processed)[split])
        np.testing.assert_allclose(processed["test"].dataset[0][0].numpy()[0], np.array([[7, 10], [25, 28]]) / 255)
        (dest / "a" / "1.npy").rename(dest / "a" / "renamed.npy")
        with self.assertRaisesRegex(ValueError, "manifest"):
            prepare_data_loaders(**args)

    def test_mixed_grid_and_raw_images_are_rejected(self):
        bad = self.images / "a" / "0.tiff"
        Image.new("F", (10, 10)).save(bad)
        with self.assertRaisesRegex(ValueError, "consistent spatial shape"):
            self.loaders()
        Image.new("RGB", (15, 12)).save(bad)
        with self.assertRaisesRegex(ValueError, "float32 TIFF"):
            self.loaders()
        (self.images / "preprocessing_metadata.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "area_averaged"):
            prepare_data_loaders("resnet18", self.images, expected_classes=("a", "b"))

    def test_legacy_checkpoint_cannot_claim_area_average_provenance(self):
        with patch("scripts.visualize.CustomCNN", return_value=torch.nn.Module()), \
                patch("scripts.visualize.load_model_checkpoint", return_value={"legacy_checkpoint": True}):
            with self.assertRaisesRegex(ValueError, "Legacy checkpoints"):
                load_trained_model(self.root, "resnet18", "laplacian", "cpu", "area_averaged")

    def test_online_average_visualization_requires_matching_checkpoint_metadata(self):
        payload = {
            "config": {
                "input_type": "online_average",
                "input_value_scale": 255,
                "input_preprocessing_metadata": DeviceAreaMean.metadata(),
            }
        }
        args = (self.root, "resnet18", "laplacian", "cpu")
        with patch("scripts.visualize.CustomCNN", return_value=torch.nn.Module()), \
                patch("scripts.visualize.load_model_checkpoint", return_value=payload):
            restored = load_trained_model(
                *args,
                "online_average",
                255,
                DeviceAreaMean.metadata(),
            )
            self.assertEqual(restored.split_seed, 42)
            bad = DeviceAreaMean.metadata()
            bad["area_average"]["stride"] = [2, 2]
            with self.assertRaisesRegex(ValueError, "metadata"):
                load_trained_model(*args, "online_average", 255, bad)

    def test_visualization_uses_actual_float_test_tensor(self):
        model = torch.nn.Module()
        model.initial_conv = None
        loader = self.loaders()["test"]
        viewer = VisualizationHelper(model, loader, ("a", "b"), self.root, device="cpu", max_samples=1)
        with patch.object(viewer, "_compute_gradcam", return_value=(np.zeros_like(self.values), 0)) as cam:
            viewer.visualize()
        cam.assert_called_once()
        self.assertTrue(torch.equal(cam.call_args.args[0], loader.dataset[0][0].unsqueeze(0)))
        self.assertFalse((viewer.save_dir / "processing_errors.log").exists())
        self.assertTrue((viewer.save_dir / "processing_metadata.csv").is_file())

    def test_visualization_checks_seed_scale_and_preprocessing(self):
        meta = {"area_average": {"stride": [3, 3]}}
        payload = {"seed": 7, "config": {"input_type": "area_averaged",
                   "input_value_scale": 255, "input_preprocessing_metadata": meta}}
        args = (self.root, "resnet18", "laplacian", "cpu")
        with patch("scripts.visualize.CustomCNN", return_value=torch.nn.Module()), \
                patch("scripts.visualize.load_model_checkpoint", return_value=payload):
            restored = load_trained_model(*args, "area_averaged", 255, meta)
            self.assertEqual(restored.split_seed, 7)
            with self.assertRaisesRegex(ValueError, "seed"):
                load_trained_model(*args, "area_averaged", 255, meta, expected_seed=42)
            with self.assertRaisesRegex(ValueError, "input_value_scale"):
                load_trained_model(*args, "area_averaged", 1, meta)
            with self.assertRaisesRegex(ValueError, "metadata"):
                load_trained_model(*args, "area_averaged", 255, {"area_average": {"stride": [1, 1]}})
            with self.assertRaisesRegex(ValueError, "input_type"):
                load_trained_model(*args, "raw")
