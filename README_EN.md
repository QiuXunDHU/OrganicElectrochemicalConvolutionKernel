<h1 align="center">PhotosistorsNetwork</h1>

<p align="center">UC Merced land-use classification with measured OECK and conventional device inputs</p>

<p align="center">
  <a href="README.md">中文</a>&emsp;
  <a href="#installation">Install</a>&emsp;
  <a href="#fig5">Fig. 5 example</a>&emsp;
  <a href="#validation">Verification</a>&emsp;
  <a href="#usage">Training</a>&emsp;
  <a href="#license">License</a>
</p>

<p align="center">
  <img src="docs/assets/fig5-inputs-en.svg" width="100%" alt="The area-averaged Laplacian example produces a 28 × 28 grid. OECK weights nine positions directly and produces an 85 × 85 grid.">
  <br>
  <sub>UC Merced evaluation example. Grid sizes reflect the example settings. Historical averaging parameters remain unverified.</sub>
</p>

<details>
<summary><strong>Supported models and full software workflow</strong></summary>

- Four front-end modes: `device`, `laplacian`, `learnable`, and `none`
- Five classification backbones: `resnet18`, `mobilenet_v2`, `densenet121`, `vit`, and `swin`
- Seeded stratified train/validation/test splitting
- Best-validation checkpoints, early stopping, and configuration records
- Classification metrics, confusion matrices, learning curves, and Grad-CAM visualization
- Compatibility with current checkpoints and legacy plain `state_dict` files

<p align="center">
  <img src="docs/assets/system-overview.svg" alt="Image-classification software workflow" width="100%">
</p>

</details>

## Installation

Python 3.10 or 3.11 is recommended. For a CPU environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install -r requirements.txt
```

For CUDA, select PyTorch 2.7.1 and torchvision 0.22.1 builds compatible with the local environment; the remaining pinned versions are listed in [`requirements.txt`](requirements.txt). `--pretrained` may download external backbone weights and is disabled by default.

## Data

Default classification-data directory:

```text
data/raw/UCMerced_LandUse/Images/
├─ <class-name>/
├─ ...
└─ <class-name>/
```

The loader checks that the class directories match the software configuration; use `--data-root` for another location. See [`data/raw/UCMerced_LandUse/readme.txt`](data/raw/UCMerced_LandUse/readme.txt) for the third-party source and usage terms.

<a name="fig5"></a>

## Fig. 5 UC Merced area-averaging example

This section covers Fig. 5D–G, the UC Merced example in S34 and S35. Fig. 5B and C use a separate Chikusei workflow.

The conventional path averages the light intensity over each device footprint before applying `laplacian` to neighboring readings. OECK uses `device` to weight the nine positions directly.

> [!IMPORTANT]
> `laplacian` selects the kernel alone. The archived CNN code uses the same raw-image loader for both groups. The original averaging script, sampling parameters, floating-point readouts and feature tensors are unavailable. The checks below validate the example calculation. The original sampling settings and classification results remain unverified for this path.

### 1. Generate conventional readouts

Run from the repository root with a new or empty output directory. The script keeps class folders and sample names. `manifest.jsonl` maps source files to readouts. `preprocessing_metadata.json` records the generation command, processing order, sampling settings, format and observed range.

```powershell
python scripts/prepare_conventional.py `
  --input-root data/raw/UCMerced_LandUse/Images `
  --output-root data/processed/UCMerced_conventional/Images `
  --window 3x3 --stride 3x3 --start 0x0 `
  --resize 256x256 --edge-policy drop --output-format tiff
```

Starting at the top left `(0,0)`, average 3×3 windows every 3 pixels in each direction. Drop incomplete windows at the bottom and right. Both front ends apply a 3×3 convolution with stride 3 and no padding on their respective input grids. The sampling stride and convolution stride are independent parameters.

| Stage | Conventional | OECK |
|---|---|---|
| Offline input | PIL 8-bit grayscale → float32 → bilinear resize to 256×256 → area average → 85×85 float TIFF | Retain raw images without area averaging |
| CNN training | Divide by 255, random horizontal and vertical flips, rotation within ±25°, brightness and contrast jitter | Random resized crop to 256×256, the same types of flips, rotation and jitter, tensor conversion and grayscale |
| CNN validation and test | Divide by 255 and preserve the grid without random augmentation | Resize the shorter RGB side to 288, center crop to 256×256, convert to tensor and grayscale |
| Front-end output | `laplacian` over each 3×3 neighborhood of readings produces 28×28 | `device` uses the [measured](data/Phototransistor.csv) P1–P9 weights at 0.05 V in row-major order and produces 85×85 |

Of 2,100 source images, 44 had dimensions other than 256×256. The example resizes before averaging to obtain a common grid for batching. Optional `--crop` would center-crop after resizing and before averaging. This example omits it. Readouts use lossless float32 TIFF or `--output-format npy`. The observed example range was 0 to 255. The `area_averaged` loader preserves this grid without repeating the average, enlarging or cropping it.

### 2. Check each group separately

**Conventional devices use the averaged readouts**

```powershell
python scripts/train.py `
  --backbones resnet18 mobilenet_v2 `
  --kernels laplacian `
  --data-root data/processed/UCMerced_conventional/Images `
  --input-type area_averaged `
  --experiment-name Fig5_conventional `
  --device cpu --seed 42 --smoke-test
```

**OECK uses raw images**

```powershell
python scripts/train.py `
  --backbones resnet18 mobilenet_v2 densenet121 `
  --kernels device `
  --data-root data/raw/UCMerced_LandUse/Images `
  --input-type raw `
  --experiment-name Fig5_OECK `
  --device cpu --seed 42 --smoke-test
```

Each command checks one forward batch per backbone and skips training and accuracy evaluation.

> [!NOTE]
> DenseNet121 requires at least **29 × 29** at the backbone input. The conventional example produces **28 × 28**, so it checks ResNet18 and MobileNetV2 only. The original DenseNet121 sampling and resizing records are missing. The network and convolution stride remain unchanged.

<a name="validation"></a>

### 3. Check sample assignments and example values

The unit tests run without a dataset download. The second command requires the full raw dataset and the TIFF outputs above. Select a new report directory. `paired_splits.csv` checks paths, classes and splits for each pair. `verification.json` records patches, weights, dimensions and outputs before any display normalization.

```powershell
python -m unittest discover -s tests -v
python -m scripts.verify_fig5 --seed 42 --output-dir experiments/Fig5_check
```

The stratified split with seed 42 contains 1,260 training, 420 validation and 420 test images. All 2,100 pairs matched. The maximum absolute readout error against independent float64 accumulation was 3.052×10⁻⁵. The table uses test image `storagetanks/storagetanks93.tif` and zero-based row, column coordinates.

| Check | Reference | Observed | Max absolute convolution error on this image |
|---|---|---|---|
| Conventional reading (10,10) | Grayscale rows and columns 30–32, sum 1655 ÷ 9 = 183.888888889 | 183.888885498 | — |
| Conventional convolution (3,3) | Eight times the center minus the eight neighbors, 0.487581521 | 0.487581402 | 5.36×10⁻⁷ |
| OECK convolution (10,10) | Dot product of nine local test-tensor values with P1–P9, 1.162396312 | 1.162396431 | 5.25×10⁻⁶ |

### 4. Replay archived CNN runs separately

These CPU replay commands require trusted local archives containing `models/best_<backbone>_<kernel>.pth`. Archived weights and results are excluded from the repository. Use new output directories.

```powershell
python -m scripts.replay_cnn `
  --exp-dir scripts/experiments/LandUse_Classification_20250512_222511 `
  --output-dir experiments/replay_20250512_222511 --seed 42 --batch-size 64

python -m scripts.replay_cnn `
  --exp-dir scripts/experiments/LandUse_Classification_20250514_151230 `
  --output-dir experiments/replay_20250514_151230 --seed 42 --batch-size 64
```

Archived code uses a 60%/20%/20% stratified split with split seed 42 and batch size 64. The 420 test paths match an archived log in order. Both CNN runs recorded 150 epochs per combination. The available training script enables pretraining for an active list of other backbones. The original CNN pretraining flag, training seed, launch command and best epoch cannot be established. The `best_` filename alone does not establish best-validation selection.

Replay preserves the frozen bias in archived `state_dict` files. Both groups use raw images. The legacy Laplacian is labeled `direct_laplacian`.

| Archive | Records available | Comparison |
|---|---|---|
| 2025-05-12 | Aggregate metrics | Four of six combinations matched on all four metrics. The ResNet18/OECK correct count differed by one. MobileNetV2/direct Laplacian differed in precision and F1. |
| 2025-05-14 | Full confusion matrices | Five of six matched exactly, including all three direct Laplacian matrices. Two ResNet18/OECK cells each differed by one count. |

`replay.json` compares archived counts, accuracy and macro metrics. The per-image predictions are regenerated. Historical predictions are missing, so the affected samples and causes cannot be established. The six-class selection rule and percentage denominators for Fig. 5E/F are unknown. The export retains all 21 classes as counts and omits inferred six-class percentages.

### 5. New training and visualization

For a new run, remove `--smoke-test` from each group command and select `--epochs`, `--patience`, `--batch-size` and whether to enable `--pretrained`. Keep both readout metadata files. `data/experiment_config.json` and checkpoints record input type and scale, preprocessing, commands, seed, split paths and checkpoint locations. `data/predictions_<backbone>_<kernel>.csv` stores `sample, true_class, predicted_class, model, group, kernel, input_type`. The same predictions generate the full confusion matrix with actual classes in rows and predicted classes in columns.

Replace the example directory below with the new experiment directory. Visualization checks input representation, processing settings and split paths against the checkpoint, uses the actual test tensor and writes to a new `visualizations/<timestamp>/` directory. Legacy plain checkpoints require raw input. For checkpoints without a split seed, supply `--seed` or use the fallback of 42.

```powershell
python -m scripts.visualize `
  --exp-dir experiments/Fig5_conventional_YYYYMMDD_HHMMSS `
  --backbone resnet18 --kernel laplacian `
  --data-root data/processed/UCMerced_conventional/Images `
  --input-type area_averaged --max-samples 100
```

## Usage

CPU smoke test for all four modes:

```powershell
python -m scripts.train `
  --backbones resnet18 `
  --kernels device laplacian learnable none `
  --batch-size 2 `
  --num-workers 0 `
  --device cpu `
  --smoke-test
```

Minimal training example:

```powershell
python -m scripts.train `
  --backbones resnet18 `
  --kernels device learnable `
  --epochs 100 `
  --patience 10 `
  --seed 42
```

Visualization after training:

```powershell
python -m scripts.visualize `
  --exp-dir experiments/LandUse_Classification_YYYYMMDD_HHMMSS `
  --backbone resnet18 `
  --kernel device `
  --max-samples 100
```

Use `python -m scripts.train --help` and `python -m scripts.visualize --help` for all options.

## Operator Interface

For a fixed 3×3 matrix \(K\) and grayscale input \(X\), the front end computes

$
Y_{b,1,u,v}=\sum_{i=0}^{2}\sum_{j=0}^{2}
K_{ij}X_{b,1,su+i,sv+j},
\qquad s=3.
$

New convolutional front ends use 1→1 channels, kernel size 3, stride 3, no padding, and no bias. `device` uses fixed measured weights. Loading an archived checkpoint preserves its existing frozen bias.

| Mode | Front end | Parameter state |
|---|---|---|
| `device` | [Measured 3×3 kernel at 0.05 V](data/Phototransistor.csv) | Frozen |
| `laplacian` | Fixed Laplacian 3×3 kernel | Frozen |
| `learnable` | Randomly initialized 3×3 convolution | Trainable |
| `none` | No front end | Not applicable |

The front end precedes the classification backbone. Its input layer is adapted separately for single-channel images.

## Outputs and Reproducibility

Results are written to `experiments/<run_name_timestamp>/`, including configuration JSON, per-epoch metrics, test metrics, confusion matrices, figures, logs, and the best model.

The default split is 60%/20%/20%. The best validation-Accuracy checkpoint is restored before testing. Retain each seed, configuration, and corresponding result when repeating runs.

## License

- Dependency versions are pinned in [`requirements.txt`](requirements.txt).
- Original project code is released under the [MIT License](LICENSE). Third-party data and external weights retain their respective source terms.
