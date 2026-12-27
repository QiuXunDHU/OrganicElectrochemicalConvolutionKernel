"""Replay archived UC Merced CNN state_dict files on their direct raw-image path."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from config import CLASS_NAMES, DEFAULT_DATASET_ROOT, KERNEL_MAP
from data import prepare_data_loaders
from data.dataloader import split_paths
from models import load_model_checkpoint
from scripts.train import build_model
from visusalizatio.visualizer import prediction_table


CNNS = ("resnet18", "mobilenet_v2", "densenet121")


def compare_counts(matrix, reference):
    """Require archived row and column labels in the original class order."""
    if tuple(reference.index) != CLASS_NAMES or tuple(reference.columns) != CLASS_NAMES:
        raise ValueError("Reference matrix does not match config.CLASS_NAMES in both axes")
    values = reference.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.floor(values)):
        raise ValueError("Expected non-negative integer counts in the reference matrix")
    delta = matrix - values.astype(np.int64)
    return {
        "identical": bool(not delta.any()),
        "max_abs_count_error": int(np.abs(delta).max()),
        "differences": [
            {"true": CLASS_NAMES[i], "predicted": CLASS_NAMES[j],
             "archived": int(values[i, j]), "replayed": int(matrix[i, j])}
            for i, j in zip(*np.nonzero(delta))
        ],
    }


def compare_metrics(labels, predictions, reference, backbone, kernel):
    """Compare all four unrounded archive metrics, even when counts are unavailable."""
    subset = reference[(reference["Backbone"] == backbone) & (reference["ConvKernel"] == kernel)]
    if len(subset) != 1:
        raise ValueError(f"Expected one archived metrics row for {backbone}/{kernel}")
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=range(len(CLASS_NAMES)), average="macro", zero_division=0
    )
    actual = {
        "Accuracy": float(accuracy_score(labels, predictions)), "Precision": float(precision),
        "Recall": float(recall), "F1": float(f1),
    }
    archived = {key: float(subset.iloc[0][key]) for key in actual}
    if not all(np.isfinite(value) and 0 <= value <= 1 for value in archived.values()):
        raise ValueError("Expected finite archived metrics in [0, 1]")
    differences = {key: actual[key] - archived[key] for key in actual}
    return {
        "archived": archived, "replayed": actual, "differences": differences,
        "agree_at_1e-12": all(abs(value) <= 1e-12 for value in differences.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-dir", type=Path, required=True, help="Archive containing models/ and data/")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory outside the archive")
    parser.add_argument("--backbones", nargs="+", choices=CNNS, default=CNNS)
    parser.add_argument("--kernels", nargs="+", choices=("device", "laplacian"), default=("device", "laplacian"))
    parser.add_argument("--seed", type=int, required=True, help="Archived sample split seed")
    parser.add_argument("--batch-size", type=int, required=True)
    args = parser.parse_args(argv)
    root, destination = args.exp_dir.resolve(), args.output_dir.resolve()
    if len(set(args.backbones)) != len(args.backbones) or len(set(args.kernels)) != len(args.kernels):
        parser.error("Choose each backbone and kernel only once")
    if destination.is_relative_to(root) or destination.is_relative_to(args.data_root.resolve()):
        parser.error("Use a separate output directory outside the archive and images")
    if destination.exists():
        raise FileExistsError(f"Preserving existing results in {destination}. Choose a new directory.")
    # All three archived CNNs used the same 288-short-side / 256-center-crop path.
    loaders = prepare_data_loaders("resnet18", args.data_root, seed=args.seed, batch_size=args.batch_size)
    paths = split_paths(loaders)["test"]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate test paths")
    destination.mkdir(parents=True, exist_ok=False)
    results_file = root / "data" / "experiment_results.csv"
    metrics = pd.read_csv(results_file) if results_file.exists() else None
    runs = []
    with torch.inference_mode():
        for name in args.backbones:
            for kernel in args.kernels:
                tag = f"{name}_{kernel}"
                checkpoint = root / "models" / f"best_{tag}.pth"
                model = build_model(name, kernel, pretrained=False)
                state = load_model_checkpoint(model, checkpoint)
                if not state.get("legacy_checkpoint"):
                    raise ValueError("This command is for archived plain state_dict files only")
                np.testing.assert_array_equal(model.initial_conv.weight[0, 0].cpu().numpy(), KERNEL_MAP[kernel])
                model.eval()
                labels, predictions = [], []
                for inputs, targets in loaders["test"]:
                    logits = model(inputs)
                    if not torch.isfinite(logits).all():
                        raise ValueError(f"Non-finite predictions for {tag}")
                    labels.extend(targets.tolist())
                    predictions.extend(logits.argmax(1).tolist())

                rows = prediction_table(paths, labels, predictions, name, kernel, "raw")
                rows.to_csv(destination / f"predictions_{tag}.csv", index=False)
                matrix = confusion_matrix(labels, predictions, labels=range(len(CLASS_NAMES)))
                filename = f"confusion_matrix_{tag}.csv"
                pd.DataFrame(matrix, index=pd.Index(CLASS_NAMES, name="Actual"),
                             columns=CLASS_NAMES).to_csv(destination / filename)
                ref = root / "data" / filename
                comparison = compare_counts(matrix, pd.read_csv(ref, index_col=0)) if ref.exists() else None
                metric_comparison = (
                    compare_metrics(labels, predictions, metrics, name, kernel) if metrics is not None else None
                )
                bias = model.initial_conv.bias
                run = {
                    "checkpoint": checkpoint.relative_to(root).as_posix(), "kernel": kernel,
                    "backbone": name, "stored_bias": None if bias is None else bias.item(),
                    "test_samples": len(paths), "correct": int(matrix.trace()),
                    "reference_comparison": comparison,
                    "metric_comparison": metric_comparison,
                }
                runs.append(run)
                print(f"{tag}: {run['correct']}/{len(paths)}. Reference comparison: {comparison}")
                if metric_comparison is not None:
                    print("Metric deltas (replay - archive):", metric_comparison["differences"])
    report = {
        "scope": "Archived raw-image replay only. No area averaging. Predictions regenerated locally.",
        "seed": args.seed, "batch_size": args.batch_size, "device": "cpu",
        "class_names": list(CLASS_NAMES), "runs": runs,
    }
    (destination / "replay.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
