import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from config import (
    CLASS_NAMES,
    DEFAULT_DATASET_ROOT,
    DEVICE,
    KERNEL_MAP,
    OECT_GATE_VOLTAGE,
    OECT_RESPONSE_SOURCE,
    SUPPORTED_KERNEL_NAMES,
)
from data import SUPPORTED_INPUT_TYPES, prepare_data_loaders
from data.dataloader import DeviceAreaMean, split_paths
from models import SUPPORTED_BACKBONES, CustomCNN, load_model_checkpoint
from visusalizatio import VisualizationHelper


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate sample and Grad-CAM visualizations.")
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--backbone", choices=SUPPORTED_BACKBONES, required=True)
    parser.add_argument("--kernel", choices=SUPPORTED_KERNEL_NAMES, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--input-type",
        choices=SUPPORTED_INPUT_TYPES,
        default="raw",
        help="Input representation used to train the checkpoint.",
    )
    parser.add_argument(
        "--input-value-scale",
        type=float,
        default=255.0,
        help="Source-scale divisor for area-averaged inputs, usually 255.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, help="Defaults to the checkpoint seed, or 42 for legacy files.")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--device", default="auto")
    return parser.parse_args(argv)


def resolve_device(value):
    device = DEVICE if value == "auto" else torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device '{device}' was requested, but CUDA is unavailable")
    return torch.device(device)


def _model_arguments(kernel_name):
    if kernel_name in KERNEL_MAP:
        fixed_front_end_kind = "oect" if kernel_name == "device" else "generic"
        return KERNEL_MAP[kernel_name], "fixed", fixed_front_end_kind
    if kernel_name == "learnable":
        return None, "learnable", "generic"
    return None, "none", "generic"


def _preprocessing_signature(metadata):
    if not metadata:
        return None
    return {
        key: metadata.get(key)
        for key in (
            "script",
            "script_version",
            "output_format",
            "output_dtype",
            "processing_order",
            "value_scale",
            "augmentation",
            "resize",
            "crop",
            "area_average",
        )
    }


def load_trained_model(
    exp_dir,
    backbone,
    kernel_name,
    device,
    expected_input_type="raw",
    expected_input_value_scale=255.0,
    expected_preprocessing_metadata=None,
    expected_seed=None,
):
    kernel, mode, fixed_front_end_kind = _model_arguments(kernel_name)
    model = CustomCNN(
        conv_kernel=kernel,
        backbone_name=backbone,
        pretrained=False,
        initial_conv_mode=mode,
        fixed_front_end_kind=fixed_front_end_kind,
        oect_gate_voltage=OECT_GATE_VOLTAGE if fixed_front_end_kind == "oect" else None,
        oect_response_source=OECT_RESPONSE_SOURCE if fixed_front_end_kind == "oect" else None,
    )
    checkpoint_path = Path(exp_dir).expanduser().resolve() / "models" / f"best_{backbone}_{kernel_name}.pth"
    payload = load_model_checkpoint(model, checkpoint_path, map_location=device, strict=True)

    saved_seed = payload.get("seed")
    if saved_seed is None:
        saved_seed = payload.get("config", {}).get("seed")
    if saved_seed is not None and expected_seed is not None and saved_seed != expected_seed:
        raise ValueError(f"Checkpoint seed is {saved_seed}, but --seed is {expected_seed}")
    model.split_seed = saved_seed if saved_seed is not None else (42 if expected_seed is None else expected_seed)
    model.saved_split_paths = payload.get("config", {}).get("split_paths")
    if payload.get("class_names") and tuple(payload["class_names"]) != tuple(CLASS_NAMES):
        raise ValueError("Checkpoint class order differs from config.CLASS_NAMES")
    if expected_input_type != "raw" and kernel_name == "device":
        raise ValueError("The OECK device kernel requires raw images")
    if payload.get("legacy_checkpoint") and expected_input_type != "raw":
        raise ValueError("Legacy checkpoints lack preprocessing records and require raw images")
    if not payload.get("legacy_checkpoint"):
        saved_backbone = payload.get("backbone")
        saved_kernel = payload.get("kernel_name")
        if saved_backbone and saved_backbone != backbone:
            raise ValueError(
                f"Checkpoint backbone is '{saved_backbone}', but --backbone is '{backbone}'"
            )
        if saved_kernel and saved_kernel != kernel_name:
            raise ValueError(
                f"Checkpoint kernel is '{saved_kernel}', but --kernel is '{kernel_name}'"
            )
        saved_input_type = payload.get("config", {}).get("input_type")
        if saved_input_type and saved_input_type != expected_input_type:
            raise ValueError(
                f"Checkpoint input_type is '{saved_input_type}', but --input-type is "
                f"'{expected_input_type}'"
            )
        saved_value_scale = payload.get("config", {}).get("input_value_scale")
        if saved_value_scale is not None and float(saved_value_scale) != float(
            expected_input_value_scale
        ):
            raise ValueError(
                f"Checkpoint input_value_scale is {saved_value_scale}, but --input-value-scale "
                f"is {expected_input_value_scale}"
            )
        if expected_input_type != "raw" and not saved_input_type:
            raise ValueError(
                "The checkpoint has no input_type metadata. Refusing to visualize "
                "an area-averaged input with an unverified checkpoint."
            )
        saved_metadata = payload.get("config", {}).get("input_preprocessing_metadata")
        if expected_input_type != "raw":
            if not expected_preprocessing_metadata:
                raise ValueError("Preprocessing metadata is required for this input representation")
            if _preprocessing_signature(saved_metadata) != _preprocessing_signature(
                expected_preprocessing_metadata
            ):
                raise ValueError(
                    "The data preprocessing metadata does not match the checkpoint"
                )

    model.to(device).eval()
    return model


def main(argv=None):
    args = parse_args(argv)
    device = resolve_device(args.device)
    exp_dir = args.exp_dir.expanduser().resolve()
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory does not exist: {exp_dir}")

    print("Loading model...")
    preprocessing_metadata = None
    metadata_path = args.data_root.expanduser().resolve() / "preprocessing_metadata.json"
    if metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as metadata_file:
            preprocessing_metadata = json.load(metadata_file)
    elif args.input_type == "online_average":
        preprocessing_metadata = DeviceAreaMean.metadata()
    model = load_trained_model(
        exp_dir,
        args.backbone,
        args.kernel,
        device,
        expected_input_type=args.input_type,
        expected_input_value_scale=args.input_value_scale,
        expected_preprocessing_metadata=preprocessing_metadata,
        expected_seed=args.seed,
    )
    print("Preparing data...")
    loaders = prepare_data_loaders(
        args.backbone,
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=model.split_seed,
        expected_classes=CLASS_NAMES,
        input_type=args.input_type,
        input_value_scale=args.input_value_scale,
    )
    if model.saved_split_paths is not None and model.saved_split_paths != split_paths(loaders):
        raise ValueError("The dataset paths or split membership differ from the saved checkpoint")
    print("Generating visualizations...")
    VisualizationHelper.visualize_all_results(
        exp_dir=exp_dir,
        model=model,
        test_loader=loaders["test"],
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        device=device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
