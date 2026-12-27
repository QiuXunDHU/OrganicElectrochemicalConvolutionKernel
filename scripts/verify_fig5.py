"""Check the UC Merced README example against source images and the actual CNN test path.

This is a consistency check of the specified example, independent of any
historical Fig. 5 artefacts. No training, prediction or weight download occurs.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from config import CLASS_NAMES, DEFAULT_DATASET_ROOT, OECT_KERNEL_CSV, PROJECT_ROOT
from data import prepare_data_loaders
from scripts.train import build_model


def sample_index(loaders):
    index = {}
    for split, loader in loaders.items():
        subset = loader.dataset.subset
        source = subset.dataset
        for pos, idx in enumerate(subset.indices):
            path, label = source.samples[idx]
            key = Path(path).relative_to(source.root).as_posix()
            if key in index:
                raise ValueError(f"Duplicate sample in splits: {key}")
            index[key] = (split, CLASS_NAMES[label], pos)
    return index


def check_maps(source, readout):
    # Independent reference for this fixed example only. Accumulate in float64.
    with Image.open(source) as image:
        gray = image.convert("L").convert("F").resize((256, 256), Image.Resampling.BILINEAR)
    grid = np.asarray(gray, dtype=np.float64)[:255, :255].reshape(85, 3, 85, 3)
    reference = grid.mean(axis=(1, 3))
    with Image.open(readout) as image:
        observed = np.asarray(image)
    if observed.shape != (85, 85) or observed.dtype != np.float32:
        raise ValueError(f"Unexpected readout shape or type in {readout.name}")
    error = float(np.max(np.abs(reference - observed)))
    if not np.isfinite(error) or error > 5e-5:
        raise ValueError(f"Readout mismatch in {readout.name}: {error}")
    return error


def check_front_end(loader, position, kernel, weights, coord):
    sample, _ = loader.dataset[position]
    layer = build_model("resnet18", kernel, pretrained=False).initial_conv.eval()
    np.testing.assert_array_equal(layer.weight.detach().numpy()[0, 0], weights)
    with torch.no_grad():
        result = layer(sample.unsqueeze(0))[0, 0].numpy()
    values = sample[0].numpy().astype(np.float64)
    blocks = np.lib.stride_tricks.sliding_window_view(values, (3, 3))[::3, ::3]
    if kernel == "laplacian":
        center = blocks[:, :, 1, 1]
        reference = 8 * center - (blocks.sum(axis=(2, 3)) - center)
    else:
        reference = (blocks * weights).sum(axis=(2, 3))
    np.testing.assert_allclose(result, reference, rtol=0, atol=2e-5)
    return {
        "kernel": kernel, "weights": weights.tolist(), "input_hw": list(values.shape),
        "output_hw": list(result.shape), "output_yx": [coord, coord],
        "input_patch": blocks[coord, coord].tolist(),
        "reference": float(reference[coord, coord]), "observed": float(result[coord, coord]),
        "map_max_abs_error": float(np.max(np.abs(result - reference))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--processed-root", type=Path,
                        default=PROJECT_ROOT / "data/processed/UCMerced_conventional/Images")
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory for reports")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample", default="storagetanks/storagetanks93.tif")
    args = parser.parse_args()
    raw, processed = args.raw_root.resolve(), args.processed_root.resolve()
    if any(args.output_dir.resolve().is_relative_to(root) for root in (raw, processed)):
        parser.error("Use a report directory outside both image folders")
    if args.output_dir.exists():
        raise FileExistsError("Choose a fresh --output-dir to preserve existing results")
    meta = json.loads((processed / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    spec = meta["area_average"]
    if (spec.get("window") != [3, 3] or spec.get("stride") != [3, 3]
            or spec.get("start_yx") != [0, 0] or spec.get("edge_policy") != "drop"
            or meta.get("crop") is not None or meta.get("output_format") != "tiff"
            or meta.get("resize") != {"height": 256, "width": 256, "interpolation": "bilinear"}):
        raise ValueError("This verification script covers only the parameters in the README example")
    with (processed / "manifest.jsonl").open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    mapping = {r["input"]: r["output"] for r in records}
    raw_loaders = prepare_data_loaders("resnet18", raw, seed=args.seed)
    avg_loaders = prepare_data_loaders("resnet18", processed, seed=args.seed, input_type="area_averaged")
    originals, readouts = sample_index(raw_loaders), sample_index(avg_loaders)
    if (len(mapping) != len(records) or len(set(mapping.values())) != len(records)
            or len(records) != meta["sample_count"] or len(records) != 2100
            or set(mapping) != set(originals) or set(mapping.values()) != set(readouts)):
        raise ValueError("The manifest and both 2,100-sample datasets must match one-to-one")
    rows = []
    for path, output in sorted(mapping.items()):
        split, label, _ = originals[path]
        if (Path(path).with_suffix(".tiff").as_posix() != output
                or readouts[output][:2] != (split, label)):
            raise ValueError(f"Incorrect sample name, class or split: {path} -> {output}")
        rows.append((path, output, label, split, check_maps(raw / path, processed / output)))
    if args.sample not in originals or originals[args.sample][0] != "test":
        raise ValueError("--sample must be a test sample for this seed")
    target = mapping[args.sample]
    with Image.open(raw / args.sample) as image:
        source_hw = [image.height, image.width]
        gray = image.convert("L").convert("F").resize((256, 256), Image.Resampling.BILINEAR)
        patch = np.asarray(gray, dtype=np.float64)[30:33, 30:33]
    with Image.open(processed / target) as image:
        observed = float(np.asarray(image)[10, 10])
    with OECT_KERNEL_CSV.open(encoding="utf-8-sig", newline="") as file:
        row = next(item for item in csv.DictReader(file) if float(item["Voltage"]) == 0.05)
    device = np.array([float(row[f"P{i}"]) for i in range(1, 10)]).reshape(3, 3)
    laplacian = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
    result = {
        "scope": "UC Merced README example only", "seed": args.seed, "pairs": len(rows),
        "split_counts": {k: len(v.dataset) for k, v in raw_loaders.items()},
        "area_max_abs_error_all_images": max(row[-1] for row in rows),
        "sample": args.sample, "class": originals[args.sample][1], "split": "test",
        "source_hw": source_hw, "conventional_before_average_hw": [256, 256],
        "area_average": spec, "convolution_stride": [3, 3], "oeck_voltage_v": 0.05,
        "readout_yx": [10, 10], "gray_patch": patch.tolist(),
        "mean_reference": float(patch.mean()), "mean_observed": observed,
        "conventional": check_front_end(avg_loaders["test"], readouts[target][2], "laplacian", laplacian, 3),
        "oeck": check_front_end(raw_loaders["test"], originals[args.sample][2], "device", device, 10),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "paired_splits.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["original", "readout", "class", "split", "area_max_abs_error"])
        writer.writerows(rows)
    report = json.dumps(result, indent=2, allow_nan=False)
    (args.output_dir / "verification.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
