"""Regression tests for the conventional-device preprocessing contract."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.prepare_conventional import area_average, main


class AreaAverageTests(unittest.TestCase):
    def test_offset_and_overlap_are_independent_of_the_convolution_stride(self):
        values = np.arange(80, dtype=np.float32).reshape(8, 10) / 17
        observed = area_average(values, window=(3, 4), stride=(2, 3), start=(1, 2))
        reference = np.array([
            [values[y:y + 3, x:x + 4].mean() for x in (2, 5)]
            for y in (1, 3, 5)
        ])
        np.testing.assert_array_equal(observed, reference)
        self.assertEqual(area_average(values, start=(8, 0)).size, 0)

    def test_non_overlapping_complete_windows(self):
        values = np.arange(36, dtype=np.float32).reshape(6, 6)
        result = area_average(values, window=(3, 3), stride=(3, 3), edge_policy="drop")
        expected = np.asarray([[7, 10], [25, 28]], dtype=np.float32)
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result.dtype, np.float32)

    def test_partial_and_padded_edges_are_explicit(self):
        values = np.arange(16, dtype=np.float32).reshape(4, 4)
        partial = area_average(values, window=(3, 3), stride=(3, 3), edge_policy="partial")
        padded = area_average(
            values,
            window=(3, 3),
            stride=(3, 3),
            edge_policy="pad",
            pad_value=0,
        )
        np.testing.assert_allclose(partial, [[5, 7], [13, 15]])
        np.testing.assert_allclose(padded, [[5, 2.3333333], [4.3333335, 1.6666666]])

    def test_invalid_dimensions_fail_loudly(self):
        with self.assertRaises(ValueError):
            area_average(np.zeros((2, 2, 1), dtype=np.float32))
        with self.assertRaises(ValueError):
            area_average(np.zeros((4, 4), dtype=np.float32), edge_policy="unknown")


class PreprocessingCliTests(unittest.TestCase):
    def test_cli_preserves_float32_values_and_writes_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input" / "agricultural"
            destination = root / "output" / "Images"
            source.mkdir(parents=True)
            Image.fromarray(
                np.arange(36, dtype=np.uint8).reshape(6, 6), mode="L"
            ).save(source / "sample.png")

            self.assertEqual(
                main(
                    [
                        "--input-root",
                        str(root / "input"),
                        "--output-root",
                        str(destination),
                        "--window",
                        "3x3",
                        "--stride",
                        "3x3",
                        "--output-format",
                        "tiff",
                    ]
                ),
                0,
            )

            output = destination / "agricultural" / "sample.tiff"
            self.assertTrue(output.is_file())
            with Image.open(output) as image:
                self.assertEqual(image.mode, "F")
                self.assertEqual(np.asarray(image).dtype, np.float32)
                np.testing.assert_allclose(np.asarray(image), [[7, 10], [25, 28]])
            record = json.loads((destination / "manifest.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(record["input"], "agricultural/sample.png")
            self.assertEqual(record["output"], "agricultural/sample.tiff")
            meta = json.loads((destination / "preprocessing_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["processing_order"], ["grayscale", "area_average"])
            self.assertEqual(meta["area_average"]["stride"], [3, 3])
            self.assertEqual(meta["observed_range"], [7.0, 28.0])
            self.assertIn("--window 3x3", meta["command"])
            with self.assertRaises(FileExistsError):
                main(["--input-root", str(root / "input"), "--output-root", str(destination)])
            with self.assertRaisesRegex(ValueError, "non-nested"):
                main(["--input-root", str(root / "input"), "--output-root", str(source / "bad")])
            with self.assertRaisesRegex(ValueError, "already processed"):
                main(["--input-root", str(destination), "--output-root", str(root / "again")])
            self.assertFalse((root / "again").exists())

    def test_extension_collisions_do_not_write_a_partial_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "raw" / "class"
            source.mkdir(parents=True)
            for extension in ("png", "tif"):
                Image.new("L", (6, 6)).save(source / f"sample.{extension}")
            with self.assertRaisesRegex(ValueError, "same output path"):
                main(["--input-root", str(root / "raw"), "--output-root", str(root / "out")])
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
