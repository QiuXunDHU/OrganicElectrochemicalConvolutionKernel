import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "UCMerced_LandUse" / "Images"
SUPPORTED_INPUT_TYPES = ("raw", "area_averaged", "online_average")


class DeviceAreaMean:
    """Mean of complete 3x3 patches, after the same raw transforms as OECK."""

    size = 3

    @classmethod
    def metadata(cls):
        """Return an independent description for training and checkpoint validation."""
        return {
            "processing_order": ["raw_transforms", "area_average"],
            "value_scale": "float32 in [0, 1] after ToTensor and grayscale",
            "area_average": {
                "window": [cls.size, cls.size], "stride": [cls.size, cls.size],
                "start_yx": [0, 0], "edge_policy": "drop",
            },
        }

    def __call__(self, image):
        if image.ndim != 3 or image.shape[0] != 1 or min(image.shape[-2:]) < self.size:
            raise ValueError("Expected a grayscale tensor with at least one full 3x3 patch")
        return torch.nn.functional.avg_pool2d(image, kernel_size=self.size, stride=self.size, padding=0)


class ApplyTransformDataset(torch.utils.data.Dataset):
    """Apply a transform to a subset while preserving the source dataset."""

    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        image, label = self.subset[index]
        if self.transform:
            image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.subset)


def _seed_worker(worker_id):
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _generator(seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _validate_classes(actual_classes, expected_classes, dataset_root):
    if expected_classes is None:
        from config import CLASS_NAMES

        expected_classes = CLASS_NAMES
    if tuple(actual_classes) != tuple(expected_classes):
        raise ValueError(
            "Dataset classes do not match config.CLASS_NAMES. "
            f"Expected {list(expected_classes)}, found {list(actual_classes)} in {dataset_root}"
        )


def _load_raw_image(path):
    with Image.open(path) as image:
        if image.mode == "F":
            raise ValueError(f"Float readouts require --input-type area_averaged: {path}")
        return image.convert("RGB")


def _is_readout_file(path):
    return Path(path).suffix.lower() in {".tiff", ".tif", ".npy"}


def _load_image_preserving_mode(path):
    """Avoid quantizing float32 readouts through ImageFolder's RGB conversion."""
    if Path(path).suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
        if array.dtype != np.float32 or array.ndim != 2 or not array.size or not np.isfinite(array).all():
            raise ValueError(f"Expected a finite 2-D float32 NPY readout at {path}")
        return Image.fromarray(array)
    with Image.open(path) as image:
        if image.mode != "F" or image.format != "TIFF":
            raise ValueError(f"Expected a float32 TIFF readout (mode F), got {image.mode} at {path}")
        if not np.isfinite(np.asarray(image)).all():
            raise ValueError(f"Non-finite TIFF readout at {path}")
        return image.copy()


def evaluation_geometry(base_size):
    """Align raw RGB previews with the deterministic CNN/transformer evaluation crop."""
    return transforms.Compose([transforms.Resize(base_size + 32), transforms.CenterCrop(base_size)])


def split_paths(loaders):
    """Relative image paths in subset order, before any training-time shuffle."""
    result = {}
    for split, loader in loaders.items():
        subset = loader.dataset.subset
        source = subset.dataset
        result[split] = [
            Path(source.samples[i][0]).relative_to(source.root).as_posix() for i in subset.indices
        ]
    return result


def prepare_data_loaders(
    backbone_name,
    data_root=None,
    batch_size=64,
    num_workers=0,
    seed=42,
    pin_memory=None,
    expected_classes=None,
    input_type="raw",
    input_value_scale=255.0,
    training_seed=None,
):
    """Build deterministic, stratified train/validation/test data loaders.

    ``raw`` follows the historical image pipeline. ``area_averaged`` expects
    images produced by :mod:`scripts.prepare_conventional` and deliberately
    preserves their spatial grid. For a matched-input comparison only,
    ``online_average`` averages raw tensors after the common transforms.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers cannot be negative, got {num_workers}")
    if input_type not in SUPPORTED_INPUT_TYPES:
        raise ValueError(
            f"input_type must be one of {SUPPORTED_INPUT_TYPES}, got {input_type!r}"
        )
    try:
        input_value_scale = float(input_value_scale)
    except (TypeError, ValueError) as exc:
        raise ValueError("input_value_scale must be a positive finite number") from exc
    if not np.isfinite(input_value_scale) or input_value_scale <= 0:
        raise ValueError("input_value_scale must be a positive finite number")
    if input_type != "area_averaged" and input_value_scale != 255:
        raise ValueError("Raw uint8 images use a fixed scale of 255. Only readout scale is configurable.")

    dataset_root = Path(data_root or DEFAULT_DATASET_ROOT).expanduser().resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"UC Merced image directory does not exist: {dataset_root}. "
            "Pass --data-root or place the dataset in the documented default directory."
        )

    metadata_path = dataset_root / "preprocessing_metadata.json"
    if input_type != "area_averaged" and metadata_path.is_file():
        raise ValueError("Processed readouts require --input-type area_averaged. Check --data-root.")
    base_size = 224 if any(name in backbone_name.lower() for name in ("vit", "swin")) else 256
    if input_type in ("raw", "online_average"):
        full_dataset = datasets.ImageFolder(root=dataset_root, loader=_load_raw_image)
        train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(base_size, scale=(0.6, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(25),
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
                transforms.ToTensor(),
                transforms.Grayscale(num_output_channels=1),
            ]
        )
        evaluation_transform = transforms.Compose(
            [
                evaluation_geometry(base_size),
                transforms.ToTensor(),
                transforms.Grayscale(num_output_channels=1),
            ]
        )
        if input_type == "online_average":
            train_transform.transforms.append(DeviceAreaMean())
            evaluation_transform.transforms.append(DeviceAreaMean())
    else:
        # Area-averaged inputs are float32 values in the source grayscale
        # scale. ToTensor preserves float values, so scale explicitly to the
        # same 0..1 range used by the raw uint8 pipeline. No resize or crop is
        # applied because the reduced device grid is part of the experiment.
        full_dataset = datasets.ImageFolder(
            root=dataset_root, loader=_load_image_preserving_mode, is_valid_file=_is_readout_file
        )
        # Top-level torchvision transforms are pickleable by Windows workers.
        area_common = [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.0,), std=(input_value_scale,)),
        ]
        train_transform = transforms.Compose(
            area_common
            + [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(25),
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
            ]
        )
        evaluation_transform = transforms.Compose(area_common)

    _validate_classes(full_dataset.classes, expected_classes, dataset_root)

    if input_type == "area_averaged":
        if metadata_path.is_file():
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            if meta.get("sample_count") != len(full_dataset):
                raise ValueError("Readout count differs from preprocessing_metadata.json")
            manifest = dataset_root / "manifest.jsonl"
            outputs = [json.loads(line)["output"] for line in manifest.read_text(encoding="utf-8").splitlines()]
            actual = {Path(path).relative_to(dataset_root).as_posix() for path, _ in full_dataset.samples}
            if len(outputs) != len(actual) or set(outputs) != actual:
                raise ValueError("Readout files do not match manifest.jsonl")
        # The reduced grid is intentionally preserved, so a batch cannot
        # collate samples with different dimensions. Fail early with an
        # actionable message instead of surfacing a late stack error from the
        # DataLoader. The preprocessing CLI can enforce a common shape with
        # ``--resize`` before averaging.
        shapes = set()
        for path, _ in full_dataset.samples:
            with _load_image_preserving_mode(path) as image:
                shapes.add((image.height, image.width))
        if len(shapes) != 1:
            preview = sorted(shapes)[:5]
            raise ValueError(
                "area_averaged inputs must have one consistent spatial shape for "
                f"batching, found {len(shapes)} shapes including {preview}. "
                "Regenerate them with scripts/prepare_conventional.py --resize."
            )

    targets = np.asarray(full_dataset.targets)
    indices = np.arange(len(full_dataset))
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=targets,
        random_state=seed,
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.25,
        stratify=targets[train_val_idx],
        random_state=seed,
    )

    datasets_by_split = {
        "train": ApplyTransformDataset(Subset(full_dataset, train_idx), train_transform),
        "val": ApplyTransformDataset(Subset(full_dataset, val_idx), evaluation_transform),
        "test": ApplyTransformDataset(Subset(full_dataset, test_idx), evaluation_transform),
    }
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    common_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": _seed_worker,
    }
    return {
        "train": DataLoader(
            datasets_by_split["train"],
            shuffle=True,
            generator=_generator(seed if training_seed is None else training_seed),
            **common_options,
        ),
        "val": DataLoader(
            datasets_by_split["val"],
            shuffle=False,
            generator=_generator(seed + 1),
            **common_options,
        ),
        "test": DataLoader(
            datasets_by_split["test"],
            shuffle=False,
            generator=_generator(seed + 2),
            **common_options,
        ),
    }
