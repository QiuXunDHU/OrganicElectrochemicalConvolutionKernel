<h1 align="center">PhotosistorsNetwork</h1>

<p align="center">UC Merced land-use classification with measured OECK and conventional device inputs</p>

<p align="center">
  <a href="README.md">中文</a>&emsp;
  <a href="#installation">Install</a>&emsp;
  <a href="#fig5">Fig. 5 inputs</a>&emsp;
  <a href="#results">Comparisons</a>&emsp;
  <a href="#validation">Verification</a>&emsp;
  <a href="#usage">Training</a>&emsp;
  <a href="#license">License</a>
</p>

<p align="center">
  <img src="docs/assets/fig5-inputs-en.svg" width="100%" alt="The area-averaged Laplacian example produces a 28 × 28 grid. OECK weights nine positions directly and produces an 85 × 85 grid.">
  <br>
  <sub>UC Merced inputs for the conventional and OECK paths. Both front ends use a 3 × 3 kernel with stride 3.</sub>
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

## Fig. 5 inputs and comparisons on UC Merced

This section covers Fig. 5D–G, the UC Merced example in S34 and S35. Fig. 5B and C use a separate Chikusei workflow.

The conventional path averages the light intensity over each device footprint before applying `laplacian` to neighboring readings. OECK uses `device` to weight the nine positions directly.

> [!IMPORTANT]
> `laplacian` selects the kernel only. The conventional controls use offline `area_averaged` readouts or `online_average`. OECK uses raw images with the measured 0.05 V weights. Train and save each group separately.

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

Of 2,100 source images, 44 had dimensions other than 256×256. The rerun resizes before averaging to obtain a common grid for batching. Optional `--crop` would center-crop after resizing and before averaging. The rerun omits it. Readouts use lossless float32 TIFF or `--output-format npy`. The observed range was 0 to 255. The `area_averaged` loader preserves this grid without repeating the average, enlarging or cropping it.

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

The primary comparison uses ResNet18 and MobileNetV2. The same-grid comparison also includes DenseNet121. All three retain their network architecture and convolution stride.

<a name="validation"></a>

### 3. Verify sample assignments and numerical results

The unit tests run without a dataset download. The second command requires the full raw dataset and the TIFF outputs above. Select a new report directory. `paired_splits.csv` checks paths, classes and splits for each pair. `verification.json` records patches, weights, dimensions and outputs before any display normalization.

```powershell
python -m unittest discover -s tests -v
python -m scripts.verify_fig5 --seed 42 --output-dir experiments/Fig5_check
```

The stratified split with seed 42 contains 1,260 training, 420 validation and 420 test images. All 2,100 pairs matched. The maximum absolute readout error against independent float64 accumulation was 3.052×10⁻⁵. The table uses test image `storagetanks/storagetanks93.tif` and zero-based row, column coordinates.

| Check | Reference | Observed | Max absolute convolution error on this image |
|---|---|---|---|
| Conventional reading (10,10) | Grayscale rows and columns 30–32, sum 1655 ÷ 9 = 183.888888889 | 183.888885498 | — |
| Offline Laplacian (3,3) | Eight times the center minus the eight neighbors, 0.487581521 | 0.487581402 | 5.36×10⁻⁷ |
| OECK convolution (10,10) | Dot product of nine local test-tensor values with P1–P9, 1.162396312 | 1.162396431 | 5.25×10⁻⁶ |

The online check independently averages 3×3 regions of the OECK evaluation tensors on the 0–1 scale. The offline check uses the 0–255 scale. Each check uses the input of its own pipeline.

### 4. Replay the archived CNN experiments

<details>
<summary>View the 2025 raw-image replay commands and discrepancies</summary>

These CPU replay commands require trusted local archives containing `models/best_<backbone>_<kernel>.pth`. Archived weights and results are excluded from the repository. Use new output directories.

```powershell
python -m scripts.replay_cnn `
  --exp-dir scripts/experiments/LandUse_Classification_20250512_222511 `
  --output-dir experiments/replay_20250512_222511 --seed 42 --batch-size 64

python -m scripts.replay_cnn `
  --exp-dir scripts/experiments/LandUse_Classification_20250514_151230 `
  --output-dir experiments/replay_20250514_151230 --seed 42 --batch-size 64
```

The archives use a 60%/20%/20% stratified split, split seed 42 and batch size 64. Both record 150 epochs per combination. The 420 test images match the logged names and order.

Replay preserves the frozen bias in archived `state_dict` files. Both groups use raw images. The legacy Laplacian is labeled `direct_laplacian`.

| Archive | Records available | Comparison |
|---|---|---|
| 2025-05-12 | Aggregate metrics | Four of six combinations matched on all four metrics. The ResNet18/OECK correct count differed by one. MobileNetV2/direct Laplacian differed in precision and F1. |
| 2025-05-14 | Full confusion matrices | Five of six matched exactly, including all three direct Laplacian matrices. Two ResNet18/OECK cells each differed by one count. |

`replay.json` compares archived counts and macro metrics. The replay generates a full 21-class count matrix from its predictions.

</details>

<a name="results"></a>

### 5. Run the paired OECK comparisons

Match test filenames and true classes within each backbone and training seed. The two experiments answer different questions.

| Comparison | Control | OECK | What the difference measures |
|---|---|---|---|
| Area averaging | Offline or online average followed by Laplacian, 28×28 output | Direct measured kernel, 85×85 output | The full classification pipeline, including sampling and spatial resolution |
| Same-grid direct convolution | Direct Laplacian on raw images, 85×85 output | Measured kernel on the same input, 85×85 output | The change in fixed kernel with the same input transforms and output size |

The offline path generates readouts before training augmentation. The online control shares the OECK raw transforms. Training crops, augments and converts to grayscale. Evaluation resizes, center crops and converts to grayscale. The control then averages 3×3 windows with stride 3. In the same-grid comparison both paths use 256×256 grayscale inputs without area averaging.

<details>
<summary>Training settings, pairing and statistical methods</summary>

- The stratified split uses seed 42 with 60 training, 20 validation and 20 test images per class. Training seeds are 42, 43 and 44. The primary analysis uses 18 runs. The supplement adds 12 and reuses the six ResNet18 and MobileNetV2 OECK models.
- The repository adapts ImageNet-initialized backbones to grayscale. Each run uses batches of 64 and three loader workers. AdamW starts at 0.0002 with weight decay 0.0001. `ReduceLROnPlateau` halves the learning rate on a validation accuracy plateau (`patience=5`). Stop at 150 epochs or after 15 epochs without improvement. Restore the first checkpoint with maximum validation accuracy before testing.
- Average the paired correctness differences over seeds for each test image. Resample images with replacement within true classes 20,000 times (seed 20261227). The lines are 95% percentile intervals conditional on the fitted models. All predictions for the same image stay together.
- Apply two-sided exact McNemar tests to paired images within each training seed. Apply Holm correction separately to the 12 primary and 9 supplemental tests.

</details>

**Rerun commands.** Complete step 1 first. These commands run sequentially on the automatically selected device. Use three fresh output directories. Append `--dry-run` to either training command to preview its plan. `--verify-checkpoints` reloads inputs from the recorded training paths and checks all 12,600 predicted labels from 30 best-validation checkpoints. Omit it to check configuration, training logs and prediction files only.

```powershell
python -m scripts.run_fig5 --runs experiments/fig5_primary --device auto
python -m scripts.run_fig5 --runs experiments/fig5_direct --same-grid --device auto
python -m scripts.compare_fig5 --runs experiments/fig5_primary `
  --same-grid-runs experiments/fig5_direct --verify-checkpoints auto `
  --output-dir experiments/fig5_comparison
```

The [analysis script](scripts/compare_fig5.py) checks splits, best validation epochs, per-image predictions, confusion matrices and metrics. Open `fig5-gain-zh.svg` or `fig5-gain-en.svg` in `experiments/fig5_comparison/`. Dots show the mean accuracy difference across three seeds (OECK minus control, in percentage points). Lines show 95% confidence intervals. Negative values favor the control.

| Output | Contents |
|---|---|
| `summary.csv` | Mean test accuracy and macro F1 for both groups, accuracy difference and confidence interval |
| `paired_tests.csv` | Correct and discordant counts per training seed, raw and adjusted p-values |
| `per_class.csv` | Test image count and mean recall difference for each of the 21 true classes |

To run only the area-averaged comparison, skip the second command and remove `--same-grid-runs experiments/fig5_direct` from the third.

### 6. New training and visualization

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

For a fixed 3×3 matrix $K$ and grayscale input $X$, the front end computes

$$
Y_{b,1,u,v}=\sum_{i=0}^{2}\sum_{j=0}^{2}
K_{ij}X_{b,1,su+i,sv+j},
\qquad s=3.
$$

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
