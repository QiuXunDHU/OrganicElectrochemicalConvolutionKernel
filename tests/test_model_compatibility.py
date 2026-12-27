"""Regression tests for model input adaptation and checkpoint compatibility."""

import tempfile
import unittest
from pathlib import Path

import torch

from models import CustomCNN, load_model_checkpoint


class ModelCompatibilityTests(unittest.TestCase):
    def test_densenet_boundary_after_stride_three(self):
        model = CustomCNN(
            conv_kernel=torch.ones(3, 3), backbone_name="densenet121"
        ).eval()
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError, "29x29.*28x28"):
                model(torch.zeros(1, 1, 85, 85))
            self.assertEqual(tuple(model(torch.zeros(1, 1, 87, 87)).shape), (1, 21))

    def test_archived_bias_is_frozen_and_preserved_only_when_present(self):
        model = torch.nn.Module()
        model.initial_conv = CustomCNN._build_initial_conv(
            "fixed", torch.ones(3, 3), "generic", None, None
        )
        self.assertIsNone(model.initial_conv.bias)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "legacy.pth"
            state = model.state_dict()
            state["initial_conv.bias"] = torch.tensor([-0.25])
            torch.save(state, checkpoint)
            payload = load_model_checkpoint(model, checkpoint)
            self.assertIn("initial_conv.bias", payload["adapted_legacy_keys"])
            self.assertFalse(model.initial_conv.bias.requires_grad)
            self.assertEqual(model.initial_conv(torch.ones(1, 1, 3, 3)).item(), 8.75)
            state["initial_conv.bias"] = torch.tensor([float("nan")])
            torch.save(state, checkpoint)
            with self.assertRaisesRegex(ValueError, "bias"):
                load_model_checkpoint(model, checkpoint)

    def test_dataparallel_prefix_is_removed_from_legacy_state_dict(self):
        model = CustomCNN(backbone_name="resnet18", initial_conv_mode="none")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "parallel.pth"
            torch.save(
                {f"module.{key}": value for key, value in model.state_dict().items()},
                checkpoint,
            )
            restored = CustomCNN(backbone_name="resnet18", initial_conv_mode="none")
            payload = load_model_checkpoint(restored, checkpoint)
        self.assertTrue(payload["legacy_checkpoint"])
        self.assertIn("module. prefix", payload["adapted_legacy_keys"])


if __name__ == "__main__":
    unittest.main()
