"""Run the complete UC Merced comparison with a fixed split and three training seeds."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from config import DEFAULT_DATASET_ROOT, PROJECT_ROOT
from data import prepare_data_loaders
from data.dataloader import split_paths
from scripts.compare_fig5 import ARMS, SETTINGS, canonical_splits, expected_keys
from scripts.verify_fig5 import check_inputs


def validate_inputs(args):
    """Fail before training if inputs cannot pass the paired analysis."""
    seed = SETTINGS["seed"]
    if args.same_grid:
        raw = prepare_data_loaders("resnet18", args.raw_root, seed=seed)
    else:
        raw, averaged, _, _ = check_inputs(args.raw_root, args.processed_root, seed)
        canonical_splits({"input_type": "area_averaged", "split_paths": split_paths(averaged)})
    canonical_splits({"input_type": "raw", "split_paths": split_paths(raw)})


def commands(args):
    for backbone, seed, arm in sorted(expected_keys(args.same_grid)):
        kernel = ARMS[arm][0]
        mode = "raw" if arm == "direct_laplacian" else arm
        dataset = args.processed_root if mode == "area_averaged" else args.raw_root
        yield [
            sys.executable, "-m", "scripts.train", "--backbones", backbone,
            "--kernels", kernel, "--input-type", mode, "--data-root", str(dataset),
            "--seed", str(SETTINGS["seed"]), "--training-seed", str(seed),
            "--pretrained", "--batch-size", str(SETTINGS["batch_size"]),
            "--epochs", str(SETTINGS["epochs"]), "--patience", str(SETTINGS["patience"]),
            "--num-workers", str(SETTINGS["num_workers"]), "--device", args.device,
            "--experiment-name", f"{backbone}_{arm}_s{seed}", "--output-root", str(args.runs),
        ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="New output directory")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:N")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--processed-root", type=Path,
                        default=PROJECT_ROOT / "data/processed/UCMerced_conventional/Images")
    parser.add_argument("--same-grid", action="store_true",
                        help="Run only the 12 supplemental direct convolutions in a separate directory")
    parser.add_argument("--dry-run", action="store_true", help="Print the exact commands without starting training")
    args = parser.parse_args(argv)
    args.runs = args.runs.expanduser().resolve()
    args.raw_root = args.raw_root.expanduser().resolve()
    args.processed_root = args.processed_root.expanduser().resolve()
    if not args.dry_run:
        if not args.raw_root.is_dir() or (args.raw_root / "preprocessing_metadata.json").exists():
            parser.error("--raw-root must be the original Images folder")
        if not args.same_grid and not (args.processed_root / "preprocessing_metadata.json").is_file():
            parser.error("Run scripts.prepare_conventional first")
        if any(args.runs.is_relative_to(p) for p in (args.raw_root, args.processed_root)):
            parser.error("Keep the experiment output outside both input trees")
        if args.runs.exists():
            parser.error("Use a new --runs directory to preserve previous results")
        print("Checking UC Merced inputs before training...", flush=True)
        validate_inputs(args)
        args.runs.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", MPLBACKEND="Agg")
    for cmd in commands(args):
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True, env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
