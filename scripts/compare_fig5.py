"""Evaluate the complete paired UC Merced protocol from saved test predictions."""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from config import CLASS_NAMES, KERNEL_MAP
from data.dataloader import DeviceAreaMean
from scripts.fig5_chart import gain_chart
from scripts.verify_fig5 import check_readout_settings


BACKBONES = ("resnet18", "mobilenet_v2")
SAME_GRID_BACKBONES = (*BACKBONES, "densenet121")
SEEDS = (42, 43, 44)
ARMS = {
    "raw": ("device", "OECK"),
    "area_averaged": ("laplacian", "conventional"),
    "online_average": ("laplacian", "matched_conventional"),
    "direct_laplacian": ("laplacian", "direct_laplacian"),
}
SPLIT_SIZES = {"train": 1260, "val": 420, "test": 420}
SETTINGS = {
    "seed": 42, "batch_size": 64, "pretrained": True, "epochs": 150,
    "patience": 15, "num_workers": 3, "input_value_scale": 255.0,
    "class_names": list(CLASS_NAMES),
    "fixed_kernels": {name: value.tolist() for name, value in KERNEL_MAP.items()},
}


def paired_test(oeck, control):
    """Two-sided exact McNemar test on paired boolean correctness indicators."""
    wins = int(np.count_nonzero(oeck & ~control))
    losses = int(np.count_nonzero(~oeck & control))
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return wins, losses, min(1.0, 2 * tail / (2 ** n))


def holm(p_values):
    """Step-down family-wise adjustment, returned in the original row order."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(order))
    ranked = np.asarray(p_values)[order] * np.arange(len(order), 0, -1)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(ranked))
    return adjusted


def paired_interval(deltas, labels, draws=20_000, seed=20261227):
    """Stratified percentile interval in percentage points, conditional on fitted models.

    First average the paired correctness differences for each image over training
    seeds. Resample images within each true class, never treating repeated seeds
    or the two input arms as independent observations.
    """
    differences = np.asarray(deltas, dtype=float)
    labels = np.asarray(labels)
    if differences.ndim != 2 or differences.shape[1] != labels.size or not labels.size:
        raise ValueError("Expected seed-by-image paired differences and one label per image")
    per_image = differences.mean(axis=0)
    rng = np.random.default_rng(seed)
    totals = np.zeros(draws)
    for label in np.unique(labels):
        values = per_image[labels == label]
        totals += rng.choice(values, size=(draws, len(values))).sum(axis=1)
    return np.quantile(totals * (100 / len(labels)), [0.025, 0.975])


def arm_for(config):
    if config["input_type"] == "raw" and config["kernels"] == ["laplacian"]:
        return "direct_laplacian"
    return config["input_type"]


def check_settings(config):
    for key, value in SETTINGS.items():
        if config.get(key) != value:
            raise ValueError(f"Unexpected {key} in paired run")
    mode = config["input_type"]
    arm = arm_for(config)
    if mode not in ("raw", "area_averaged", "online_average") or config["kernels"] != [ARMS[arm][0]]:
        raise ValueError("Incorrect input type or kernel for the comparison")
    if len(config["backbones"]) != 1 or config["backbones"][0] not in SAME_GRID_BACKBONES:
        raise ValueError("Expected one supported CNN per paired run")
    if config["training_seed"] not in SEEDS:
        raise ValueError("Unexpected training seed")
    meta = config["input_preprocessing_metadata"]
    if mode == "raw":
        if meta is not None:
            raise ValueError("The direct kernels require raw images")
        return
    if mode == "area_averaged":
        check_readout_settings(meta)
    elif meta != DeviceAreaMean.metadata():
        raise ValueError("Incorrect online averaging settings")


def canonical_splits(config):
    """Check IDs, per-class counts, membership, order and disjointness."""
    paths = config["split_paths"]
    seen = set()
    result = {}
    for split, size in SPLIT_SIZES.items():
        samples = paths[split]
        expected_suffix = ".tiff" if config["input_type"] == "area_averaged" else ".tif"
        if any(Path(path).suffix.lower() != expected_suffix for path in samples):
            raise ValueError(f"Unexpected input file type in {split}")
        ids = [Path(path).with_suffix("").as_posix() for path in samples]
        counts = pd.Series([s.split("/")[0] for s in ids]).value_counts().to_dict()
        if len(set(ids)) != size or len(ids) != size or seen.intersection(ids):
            raise ValueError(f"Duplicate, missing or overlapping samples in {split}")
        if counts != {name: size // len(CLASS_NAMES) for name in CLASS_NAMES}:
            raise ValueError(f"Unexpected class counts in {split}")
        seen.update(ids)
        result[split] = ids
    return result


def best_validation_epoch(scores, max_epochs, patience):
    """Replay strict improvement and the first stopping decision in AdvancedTrainer."""
    values = np.asarray(scores, dtype=float)
    if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or values.min() < 0 or values.max() > 100):
        raise ValueError("Invalid validation accuracy history")
    best = 0
    for epoch, score in enumerate(values, start=1):
        if score > values[best]:
            best = epoch - 1
        if epoch == max_epochs or epoch - (best + 1) >= patience:
            if epoch != len(values):
                raise ValueError("Training history continues past the stopping epoch")
            return best + 1
    raise ValueError("Training history ends before the stopping epoch")


def verify_checkpoint(run, config, best, predictions, device):
    """Recompute each predicted class with the fitted model and its recorded data root."""
    import torch
    from data import prepare_data_loaders
    from data.dataloader import split_paths
    from models import load_model_checkpoint
    from scripts.train import build_model, resolve_device, set_global_seed

    backbone, kernel = config["backbones"][0], config["kernels"][0]
    set_global_seed(config["training_seed"])
    model = build_model(backbone, kernel, pretrained=False)
    path = run / "models" / f"best_{backbone}_{kernel}.pth"
    payload = load_model_checkpoint(model, path)
    saved = payload.get("config", {})
    if (payload.get("backbone") != backbone or payload.get("kernel_name") != kernel
            or payload.get("class_names") != list(CLASS_NAMES) or payload.get("seed") != config["seed"]
            or payload.get("epoch") != best["Epoch"]
            or not np.isclose(payload.get("best_val_acc", -1), best["Val_Acc"], rtol=0, atol=1e-10)
            or any(k not in saved or saved[k] != v for k, v in config.items())):
        raise ValueError(f"Checkpoint metadata or validation epoch mismatch in {run}")
    np.testing.assert_array_equal(model.initial_conv.weight.detach().numpy()[0, 0], KERNEL_MAP[kernel])
    del payload
    loaders = prepare_data_loaders(
        backbone, data_root=config["data_root"], seed=config["seed"], batch_size=config["batch_size"],
        input_type=config["input_type"], input_value_scale=config["input_value_scale"], num_workers=0,
    )
    if split_paths(loaders) != config["split_paths"]:
        raise ValueError(f"Checkpoint split no longer matches the input files in {run}")
    device = resolve_device(device)
    model.to(device).eval()
    actual = []
    with torch.inference_mode():
        for images, _ in loaders["test"]:
            logits = model(images.to(device))
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite predictions in {run}")
            actual.extend(CLASS_NAMES[i] for i in logits.argmax(1).tolist())
    if not np.array_equal(actual, predictions):
        raise ValueError(f"Checkpoint predictions differ from the saved classes in {run}")
    print(f"Verified {len(actual)} predictions from {run.name}", flush=True)


def load_predictions(data, config, verify_device=None):
    model = config["backbones"][0]
    mode = config["input_type"]
    kernel, group = ARMS[arm_for(config)]
    tag = f"{model}_{kernel}"
    rows = pd.read_csv(data / f"predictions_{tag}.csv")
    paths = config["split_paths"]["test"]
    if rows["sample"].tolist() != paths or rows["true_class"].tolist() != [p.split("/")[0] for p in paths]:
        raise ValueError(f"Prediction IDs or labels disagree with the test split in {data}")
    for column, value in {"model": model, "kernel": kernel, "group": group, "input_type": mode}.items():
        if not rows[column].eq(value).all():
            raise ValueError(f"Incorrect {column} in {data}")
    truth, predictions = rows["true_class"].to_numpy(), rows["predicted_class"].to_numpy()
    if not rows["predicted_class"].isin(CLASS_NAMES).all():
        raise ValueError("Unknown prediction label")
    matrix = pd.read_csv(data / f"confusion_matrix_{tag}.csv", index_col=0)
    expected = confusion_matrix(truth, predictions, labels=CLASS_NAMES)
    if (tuple(matrix.index) != CLASS_NAMES or tuple(matrix.columns) != CLASS_NAMES
            or not np.array_equal(matrix.to_numpy(), expected)):
        raise ValueError(f"Confusion matrix mismatch in {data}")
    correct = truth == predictions
    f1 = f1_score(truth, predictions, average="macro", labels=CLASS_NAMES, zero_division=0)
    metrics = pd.read_csv(data / "experiment_results.csv")
    curve = pd.read_csv(data / "training_metrics.csv")
    best_epoch = best_validation_epoch(curve["Val_Acc"], config["epochs"], config["patience"])
    best = curve.iloc[best_epoch - 1]
    if (curve["Epoch"].tolist() != list(range(1, len(curve) + 1))
            or not curve["Backbone"].eq(model).all() or not curve["Kernel"].eq(kernel).all()
            or len(metrics) != 1 or metrics.iloc[0]["Best_Epoch"] != best["Epoch"]
            or metrics.iloc[0]["Seed"] != config["seed"]
            or metrics.iloc[0]["Backbone"] != model or metrics.iloc[0]["ConvKernel"] != kernel
            or metrics.iloc[0]["Training_Seed"] != config["training_seed"]
            or not np.allclose(metrics[["Accuracy", "F1", "Best_Val_Accuracy"]].to_numpy(),
                               [correct.mean(), f1, best["Val_Acc"] / 100], atol=1e-12, rtol=0)):
        raise ValueError(f"Summary metrics or validation checkpoint mismatch in {data}")
    if verify_device is not None:
        verify_checkpoint(data.parent, config, best, predictions, verify_device)
    return correct, float(f1)


def expected_keys(supplement=False):
    if supplement:
        return {(b, seed, "direct_laplacian") for b in SAME_GRID_BACKBONES for seed in SEEDS} | {
            ("densenet121", seed, "raw") for seed in SEEDS
        }
    return {(b, seed, arm) for b in BACKBONES for seed in SEEDS
            for arm in ("raw", "area_averaged", "online_average")}


def load_runs(root, supplement=False, verify_device=None):
    runs = {}
    splits = None
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        data = directory / "data"
        config = json.loads((data / "experiment_config.json").read_text(encoding="utf-8"))
        check_settings(config)
        key = (config["backbones"][0], config["training_seed"], arm_for(config))
        if key in runs:
            raise ValueError(f"Duplicate run for {key}")
        current = canonical_splits(config)
        if splits is None:
            splits = current
        if splits != current:
            raise ValueError(f"Split membership or order mismatch in {directory.name}")
        runs[key] = load_predictions(data, config, verify_device)
    expected = expected_keys(supplement)
    if set(runs) != expected:
        raise ValueError(f"Missing {sorted(expected - set(runs))}, extra {sorted(set(runs) - expected)}")
    return runs, splits


def summarize(runs, labels, same_grid=False):
    details, summary, by_class = [], [], []
    backbone_list = SAME_GRID_BACKBONES if same_grid else BACKBONES
    controls = ("direct_laplacian",) if same_grid else ("area_averaged", "online_average")
    for backbone in backbone_list:
        for control in controls:
            paired = []
            metrics = []
            for seed in SEEDS:
                dev, f1_dev = runs[backbone, seed, "raw"]
                ref, f1_ref = runs[backbone, seed, control]
                delta = dev.astype(float) - ref.astype(float)
                paired.append(delta)
                wins, losses, p = paired_test(dev, ref)
                row = {
                    "backbone": backbone, "control": control, "training_seed": seed,
                    "oeck_correct": int(dev.sum()), "control_correct": int(ref.sum()),
                    "oeck_accuracy_pct": 100 * dev.mean(), "control_accuracy_pct": 100 * ref.mean(),
                    "gain_pp": 100 * delta.mean(), "oeck_macro_f1": f1_dev, "control_macro_f1": f1_ref,
                    "oeck_only_correct": wins, "control_only_correct": losses, "mcnemar_exact_p": p,
                }
                details.append(row)
                metrics.append(row)
            lo, hi = paired_interval(paired, labels)
            means = {k: float(np.mean([row[k] for row in metrics])) for k in (
                "oeck_accuracy_pct", "control_accuracy_pct", "gain_pp", "oeck_macro_f1", "control_macro_f1"
            )}
            summary.append({
                "backbone": backbone, "control": control, **means,
                "gain_ci95_low_pp": lo, "gain_ci95_high_pp": hi,
            })
            for name in CLASS_NAMES:
                subset = labels == name
                by_class.append({
                    "backbone": backbone, "control": control, "true_class": name,
                    "test_images": int(subset.sum()), "mean_recall_gain_pp": 100 * np.mean(np.array(paired)[:, subset]),
                })
    table = pd.DataFrame(details)
    table["holm_p"] = holm(table["mcnemar_exact_p"])
    return pd.DataFrame(summary), table, pd.DataFrame(by_class)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Directory containing the 18 run folders only")
    parser.add_argument("--same-grid-runs", type=Path, help="12 supplemental runs, using direct raw convolution")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-checkpoints", nargs="?", const="auto", metavar="DEVICE",
                        help="Recompute test predictions using saved input paths and weights (auto, cpu or cuda:N)")
    args = parser.parse_args(argv)
    dest = args.output_dir.resolve()
    roots = [root for root in (args.runs, args.same_grid_runs) if root is not None]
    if dest.exists() or any(dest.is_relative_to(root.resolve()) for root in roots):
        parser.error("Use a new directory outside the training results")
    runs, splits = load_runs(args.runs, verify_device=args.verify_checkpoints)
    labels = np.asarray([s.split("/")[0] for s in splits["test"]])
    tables = [summarize(runs, labels)]
    if args.same_grid_runs:
        extra, other_splits = load_runs(args.same_grid_runs, supplement=True, verify_device=args.verify_checkpoints)
        if other_splits != splits:
            raise ValueError("The supplemental experiment uses a different split")
        # Separate family of exploratory tests. The first two OECK runs for
        # each seed are reused rather than counted as new independent data.
        tables.append(summarize({**runs, **extra}, labels, same_grid=True))
    summary, details, per_class = (pd.concat(parts, ignore_index=True) for parts in zip(*tables))
    dest.mkdir(parents=True, exist_ok=False)
    summary.to_csv(dest / "summary.csv", index=False)
    details.to_csv(dest / "paired_tests.csv", index=False)
    per_class.to_csv(dest / "per_class.csv", index=False)
    for language in ("zh", "en"):
        chart = gain_chart(summary.to_dict("records"), language)
        (dest / f"fig5-gain-{language}.svg").write_text(chart, encoding="utf-8")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
