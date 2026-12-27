"""Generate conventional-device area-averaged UC Merced inputs.

The conventional comparison group first averages the light intensity covered by
one device and then applies the fixed Laplacian front end during training.  This
script implements only that first, offline step.  It deliberately writes to a
separate output tree and never overwrites source images.

The defaults are a documented, configurable 3x3 non-overlapping average with
remainder blocks dropped.  They are examples until the historical experiment
record is supplied.  Every invocation writes ``preprocessing_metadata.json``
and ``manifest.jsonl`` so the exact parameters and sample mapping are retained.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
SCRIPT_VERSION = "1.1"


def _parse_pair(text: str, name: str, *, allow_zero: bool = False) -> tuple[int, int]:
    pieces = text.lower().replace("x", ",").split(",")
    try:
        values = [int(piece.strip()) for piece in pieces]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be written as HEIGHTxWIDTH") from exc
    if len(values) != 2 or any(value < (0 if allow_zero else 1) for value in values):
        bound = "non-negative" if allow_zero else "positive"
        raise argparse.ArgumentTypeError(f"{name} must contain two {bound} integers")
    return values[0], values[1]


def _iter_images(input_root: Path) -> Iterable[Path]:
    for path in sorted(input_root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def _read_grayscale(path: Path) -> np.ndarray:
    """Read an image as a float32 grayscale array in the source value scale."""
    with Image.open(path) as image:
        if image.mode == "F":
            raise ValueError(f"Expected a raw UC Merced image, found a float readout at {path}")
        # PIL's conversion uses the standard luminance transform for RGB/RGBA.
        # It also handles palette and grayscale image formats consistently.
        grayscale = image.convert("L")
        array = np.asarray(grayscale, dtype=np.float32)
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"Expected a non-empty 2-D image after grayscale conversion: {path}")
    return np.ascontiguousarray(array)


def _center_crop(array: np.ndarray, size: tuple[int, int] | None) -> np.ndarray:
    if size is None:
        return array
    crop_height, crop_width = size
    height, width = array.shape
    if crop_height > height or crop_width > width:
        raise ValueError(
            f"Center crop {size} exceeds image dimensions {(height, width)}"
        )
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    return array[top : top + crop_height, left : left + crop_width]


def _resize(array: np.ndarray, size: tuple[int, int] | None) -> np.ndarray:
    if size is None:
        return array
    height, width = size
    # ``F`` preserves the float32 source values.  Resampling is intentionally
    # explicit so the operation and target size are recorded in metadata.
    image = Image.fromarray(np.asarray(array, dtype=np.float32), mode="F")
    resized = image.resize((width, height), resample=Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(resized, dtype=np.float32))


def area_average(
    array: np.ndarray,
    window: tuple[int, int] = (3, 3),
    stride: tuple[int, int] = (3, 3),
    start: tuple[int, int] = (0, 0),
    edge_policy: str = "drop",
    pad_mode: str = "constant",
    pad_value: float = 0.0,
) -> np.ndarray:
    """Average each device coverage window on a 2-D float array.

    ``drop`` retains only complete windows. ``partial`` averages the available
    pixels in an incomplete edge window. ``pad`` completes edge windows using
    ``numpy.pad`` and then averages the full window. No padding is applied before
    the first window, so ``start`` remains the explicit sampling origin.
    """
    values = np.asarray(array, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"area_average expects a 2-D array, got shape {values.shape}")
    window_height, window_width = window
    stride_height, stride_width = stride
    start_y, start_x = start
    if any(value <= 0 for value in (*window, *stride)):
        raise ValueError("window and stride values must be positive")
    if any(value < 0 for value in start):
        raise ValueError("start values must be non-negative")
    if edge_policy not in {"drop", "partial", "pad"}:
        raise ValueError("edge_policy must be one of drop, partial, or pad")
    if start_y >= values.shape[0] or start_x >= values.shape[1]:
        return np.empty((0, 0), dtype=np.float32)

    if edge_policy == "drop":
        region = values[start_y:, start_x:]
        if region.shape[0] < window_height or region.shape[1] < window_width:
            return np.empty((0, 0), dtype=np.float32)
        windows = np.lib.stride_tricks.sliding_window_view(region, window)[::stride_height, ::stride_width]
        # Flatten each device patch in row-major order, just like patch.mean().
        # Work one row at a time to bound memory for overlapping windows.
        return np.stack([
            np.ascontiguousarray(row).reshape(len(row), -1).mean(axis=1, dtype=np.float32)
            for row in windows
        ])

    rows: list[np.ndarray] = []
    y_positions = range(start_y, values.shape[0], stride_height)
    x_positions = range(start_x, values.shape[1], stride_width)
    for top in y_positions:
        row: list[float] = []
        for left in x_positions:
            bottom = min(top + window_height, values.shape[0])
            right = min(left + window_width, values.shape[1])
            actual_height = bottom - top
            actual_width = right - left
            complete = actual_height == window_height and actual_width == window_width
            patch = values[top:bottom, left:right]
            if edge_policy == "pad" and not complete:
                pad_width = (
                    (0, window_height - actual_height),
                    (0, window_width - actual_width),
                )
                if pad_mode == "constant":
                    patch = np.pad(
                        patch,
                        pad_width,
                        mode=pad_mode,
                        constant_values=pad_value,
                    )
                else:
                    patch = np.pad(patch, pad_width, mode=pad_mode)
            row.append(float(patch.mean(dtype=np.float32)))
        rows.append(np.asarray(row, dtype=np.float32))
    return np.stack(rows)


def _save_array(array: np.ndarray, path: Path, output_format: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "npy":
        np.save(path, np.asarray(array, dtype=np.float32), allow_pickle=False)
    elif output_format == "tiff":
        # TIFF mode F stores IEEE float32 values without converting to uint8.
        Image.fromarray(np.asarray(array, dtype=np.float32), mode="F").save(path, format="TIFF")
    else:  # pragma: no cover - argparse constrains this branch.
        raise ValueError(f"Unsupported output format: {output_format}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline area-average preprocessing for the conventional-device "
            "UC Merced comparison group. The Laplacian convolution remains in "
            "scripts.train and is not applied here."
        )
    )
    parser.add_argument("--input-root", type=Path, required=True, help="Raw ImageFolder root")
    parser.add_argument("--output-root", type=Path, required=True, help="Separate processed ImageFolder root")
    parser.add_argument("--window", default="3x3", help="Area-average window as HEIGHTxWIDTH")
    parser.add_argument("--stride", default="3x3", help="Area-average stride as HEIGHTxWIDTH")
    parser.add_argument("--start", default="0x0", help="Sampling origin as YxX")
    parser.add_argument(
        "--edge-policy",
        choices=("drop", "partial", "pad"),
        default="drop",
        help="How incomplete edge windows are handled",
    )
    parser.add_argument(
        "--pad-mode",
        choices=("constant", "edge", "reflect", "symmetric", "wrap"),
        default="constant",
        help="numpy.pad mode used with --edge-policy pad",
    )
    parser.add_argument("--pad-value", type=float, default=0.0, help="Constant pad value")
    parser.add_argument(
        "--resize",
        default=None,
        metavar="HEIGHTxWIDTH",
        help="Optional bilinear resize before averaging",
    )
    parser.add_argument(
        "--crop",
        default=None,
        metavar="HEIGHTxWIDTH",
        help="Optional center crop before averaging, after resize",
    )
    parser.add_argument(
        "--output-format",
        choices=("tiff", "npy"),
        default="tiff",
        help="Float32 readout format for --input-type area_averaged.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process at most this many images")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the plan without writing files")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")
    if (input_root / "preprocessing_metadata.json").is_file():
        raise ValueError("Input is already processed. Area averaging must only run once.")
    if input_root.is_relative_to(output_root) or output_root.is_relative_to(input_root):
        raise ValueError("Input and output roots must be separate, non-nested directories")
    if not args.dry_run and output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory to preserve {output_root}")
    if not np.isfinite(args.pad_value):
        raise ValueError("--pad-value must be finite")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")

    window = _parse_pair(args.window, "--window")
    stride = _parse_pair(args.stride, "--stride")
    start = _parse_pair(args.start, "--start", allow_zero=True)
    resize = _parse_pair(args.resize, "--resize") if args.resize else None
    crop = _parse_pair(args.crop, "--crop") if args.crop else None
    source_paths = list(_iter_images(input_root))
    if args.limit is not None:
        source_paths = source_paths[: args.limit]
    if not source_paths:
        raise FileNotFoundError(f"No supported images found under {input_root}")

    suffix = ".tiff" if args.output_format == "tiff" else ".npy"
    output_paths = {path.relative_to(input_root).with_suffix(suffix) for path in source_paths}
    if len(output_paths) != len(source_paths):
        raise ValueError("Multiple inputs map to the same output path after changing file extensions.")
    metadata = {
        "script": "scripts/prepare_conventional.py",
        "script_version": SCRIPT_VERSION,
        "command": subprocess.list2cmdline(
            ["python", "-m", "scripts.prepare_conventional", *(sys.argv[1:] if argv is None else argv)]
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_root": str(input_root),
        "output_root": str(output_root),
        "output_format": args.output_format,
        "output_dtype": "float32",
        "value_scale": "grayscale source scale, typically 0..255",
        "processing_order": [
            step
            for step in (
                "grayscale",
                "resize" if resize else None,
                "center_crop" if crop else None,
                "area_average",
            )
            if step is not None
        ],
        "resize": {"height": resize[0], "width": resize[1], "interpolation": "bilinear"} if resize else None,
        "crop": {"height": crop[0], "width": crop[1], "anchor": "center"} if crop else None,
        "area_average": {
            "window": list(window),
            "stride": list(stride),
            "start_yx": list(start),
            "edge_policy": args.edge_policy,
            "pad_mode": args.pad_mode if args.edge_policy == "pad" else None,
            "pad_value": args.pad_value if args.edge_policy == "pad" else None,
        },
        "augmentation": "none",
        "source_extensions": sorted(IMAGE_EXTENSIONS),
        "sample_count": len(source_paths),
    }

    if not args.dry_run:
        output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.jsonl"
    metadata_path = output_root / "preprocessing_metadata.json"

    records: list[dict] = []
    for index, source_path in enumerate(source_paths, start=1):
        relative = source_path.relative_to(input_root)
        output_relative = relative.with_suffix(suffix)
        destination = output_root / output_relative
        if destination.exists() and not args.dry_run:
            raise FileExistsError(f"Output already exists, refusing to overwrite: {destination}")
        source_array = _read_grayscale(source_path)
        transformed = _resize(source_array, resize)
        transformed = _center_crop(transformed, crop)
        averaged = area_average(
            transformed,
            window=window,
            stride=stride,
            start=start,
            edge_policy=args.edge_policy,
            pad_mode=args.pad_mode,
            pad_value=args.pad_value,
        )
        if averaged.size == 0:
            raise ValueError(
                f"No output windows for {relative} with input shape {source_array.shape}, "
                f"window={window}, stride={stride}, start={start}, edge_policy={args.edge_policy}"
            )
        record = {
            "input": relative.as_posix(),
            "output": output_relative.as_posix(),
            "input_shape": list(source_array.shape),
            "transformed_shape": list(transformed.shape),
            "output_shape": list(averaged.shape),
            "dtype": str(averaged.dtype),
            "min": float(averaged.min()),
            "max": float(averaged.max()),
        }
        records.append(record)
        if not args.dry_run:
            _save_array(averaged, destination, args.output_format)
        print(f"[{index}/{len(source_paths)}] {relative} -> {output_relative} {tuple(averaged.shape)}")

    metadata["output_shape_examples"] = records[:3]
    metadata["observed_range"] = [min(r["min"] for r in records), max(r["max"] for r in records)]
    if not args.dry_run:
        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)
        with manifest_path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} processed images to {output_root}")
        print(f"Metadata: {metadata_path}")
        print(f"Manifest: {manifest_path}")
    else:
        print("Dry run complete. No files were written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
