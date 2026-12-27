"""Check UC Merced readouts and actual CNN test inputs without training or downloads."""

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


def check_readout_settings(meta):
    """Validate the offline protocol before training and during results review."""
    if not isinstance(meta, dict):
        raise ValueError("Missing offline readout preprocessing metadata")
    spec = meta.get("area_average")
    expected = {"window": [3, 3], "stride": [3, 3], "start_yx": [0, 0], "edge_policy": "drop"}
    if not isinstance(spec, dict) or any(spec.get(k) != v for k, v in expected.items()):
        raise ValueError("Incorrect offline area averaging settings")
    if (meta.get("resize") != {"height": 256, "width": 256, "interpolation": "bilinear"}
            or meta.get("processing_order") != ["grayscale", "resize", "area_average"]
            or meta.get("crop") is not None or meta.get("augmentation") != "none"
            or meta.get("output_format") != "tiff" or meta.get("output_dtype") != "float32"
            or meta.get("sample_count") != 2100):
        raise ValueError("Incorrect offline readout preprocessing. Use the Fig. 5 preparation command.")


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
    from scripts.train import build_model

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


def check_inputs(raw, processed, seed):
    """Check identities, order and float32 values across all three splits."""
    meta = json.loads((processed / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    check_readout_settings(meta)
    with (processed / "manifest.jsonl").open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    mapping = {r["input"]: r["output"] for r in records}
    raw_loaders = prepare_data_loaders("resnet18", raw, seed=seed)
    avg_loaders = prepare_data_loaders("resnet18", processed, seed=seed, input_type="area_averaged")
    originals, readouts = sample_index(raw_loaders), sample_index(avg_loaders)
    if (len(mapping) != len(records) or len(set(mapping.values())) != len(records)
            or len(records) != meta["sample_count"] or len(records) != 2100
            or set(mapping) != set(originals) or set(mapping.values()) != set(readouts)):
        raise ValueError("The manifest and both 2,100-sample datasets must match one-to-one")
    rows = []
    for path, output in sorted(mapping.items()):
        split, label, _ = originals[path]
        if (Path(path).with_suffix(".tiff").as_posix() != output
                or readouts[output] != originals[path]):
            raise ValueError(f"Incorrect sample name, class or split: {path} -> {output}")
        rows.append((path, output, label, split, check_maps(raw / path, processed / output)))
    return raw_loaders, avg_loaders, rows, meta["area_average"]


def check_online(raw_test, online_test):
    """Compare online readings to float64 means of the actual OECK test tensors."""
    if len(raw_test) != len(online_test) or not len(raw_test):
        raise ValueError("Mismatched test datasets")
    worst = 0.0
    for i in range(len(raw_test)):
        raw, label = raw_test[i]
        observed, other_label = online_test[i]
        if (label != other_label or raw.shape != (1, 256, 256) or observed.shape != (1, 85, 85)):
            raise ValueError(f"Incorrect online class or shape at test index {i}")
        grid = raw[0, :255, :255].numpy().astype(np.float64).reshape(85, 3, 85, 3)
        error = float(np.abs(grid.mean(axis=(1, 3)) - observed[0].numpy()).max())
        if not np.isfinite(error) or error > 3e-7:
            raise ValueError(f"Online readout mismatch at test index {i}: {error}")
        worst = max(worst, error)
    return worst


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
    raw_loaders, avg_loaders, rows, spec = check_inputs(raw, processed, args.seed)
    online = prepare_data_loaders("resnet18", raw, seed=args.seed, input_type="online_average")
    originals = sample_index(raw_loaders)
    if sample_index(online) != originals:
        raise ValueError("Online sample names, classes or split order differ from the raw data")
    if args.sample not in originals or originals[args.sample][0] != "test":
        raise ValueError("--sample must be a test sample for this seed")
    pos = originals[args.sample][2]
    target = Path(args.sample).with_suffix(".tiff")
    online_error = check_online(raw_loaders["test"].dataset, online["test"].dataset)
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
        "scope": "UC Merced Fig. 5 paired protocol", "seed": args.seed, "pairs": len(rows),
        "split_counts": {k: len(v.dataset) for k, v in raw_loaders.items()},
        "area_max_abs_error_all_images": max(row[-1] for row in rows),
        "sample": args.sample, "class": originals[args.sample][1], "split": "test",
        "source_hw": source_hw, "conventional_before_average_hw": [256, 256],
        "area_average": spec, "convolution_stride": [3, 3], "oeck_voltage_v": 0.05,
        "readout_yx": [10, 10], "gray_patch": patch.tolist(),
        "mean_reference": float(patch.mean()), "mean_observed": observed,
        "online_max_abs_error_test_0_to_1": online_error,
        "conventional": check_front_end(avg_loaders["test"], pos, "laplacian", laplacian, 3),
        "online_average": check_front_end(online["test"], pos, "laplacian", laplacian, 3),
        "direct_laplacian": check_front_end(raw_loaders["test"], pos, "laplacian", laplacian, 10),
        "oeck": check_front_end(raw_loaders["test"], pos, "device", device, 10),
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
