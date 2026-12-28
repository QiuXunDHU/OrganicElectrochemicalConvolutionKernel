# PhotosistorsNetwork

[中文](README.md) · [Experiment settings](docs/fig5.en.md) · [Verification checklist](#validation) · [MIT license](LICENSE)

This project compares conventional sensing and an organic electrochemical convolution kernel (OECK) on 21 UC Merced land-use classes. It covers Fig. 5D–G, the UC Merced example in Fig. S34 and Fig. S35. Fig. 5B and C use a separate Chikusei workflow.

![Conventional sensing averages a 256×256 image into 85×85 readings before convolution gives 28×28. OECK directly produces an 85×85 grid.](docs/assets/fig5-inputs-en.svg)

**`laplacian` selects the kernel only.** The conventional path first averages the intensity within each device footprint, then applies an eight-neighbor Laplacian to adjacent readings. OECK uses `device` to weight all nine positions directly with the [measurements at 0.05 V](data/Phototransistor.csv).

<a name="fig5"></a>

## Run the Fig. 5 experiments

Run these PowerShell commands from the repository root. Follow the [UC Merced dataset notes](data/raw/UCMerced_LandUse/readme.txt) and place 100 images per class under `data/raw/UCMerced_LandUse/Images/<class-name>/`. Use fresh directories for verification, training and analysis.

<details>
<summary>First run · Set up Python 3.10 or 3.11</summary>

These commands install the CPU build. For CUDA, replace the third line with the appropriate PyTorch 2.7.1 and torchvision 0.22.1 installation command for your system.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install -r requirements.txt
```

</details>

### 1. Generate conventional readings

Convert to grayscale, resize to 256×256 with bilinear interpolation, then average 3×3 windows from the top left with stride 3. Drop incomplete windows at the right and bottom edges. Each group then applies an unpadded 3×3 convolution on its own grid. **Convolution stride is set separately to 3.**

```powershell
python -m scripts.prepare_conventional `
  --input-root data/raw/UCMerced_LandUse/Images `
  --output-root data/processed/UCMerced_conventional/Images `
  --resize 256x256 --window 3x3 --stride 3x3 --start 0x0 `
  --edge-policy drop --output-format tiff
```

The [preprocessor](scripts/prepare_conventional.py) saves 85×85 float32 TIFFs on the 0–255 scale. `manifest.jsonl` maps each source to its output. `preprocessing_metadata.json` records the operations, settings and observed range. If matching readouts already exist, go to step 2.

### 2. Check each input path

`--smoke-test` runs one forward batch per backbone. Look for `[OK]` for each backbone. The `(2, 21)` output holds class scores for two images.

**Conventional sensing** reads the precomputed grid without averaging it again, resizing or cropping.

```powershell
python -m scripts.train --backbones resnet18 mobilenet_v2 `
  --data-root data/processed/UCMerced_conventional/Images `
  --input-type area_averaged --kernels laplacian `
  --experiment-name Fig5_conventional --device cpu --seed 42 --smoke-test
```

**OECK** reads the original images. The primary comparison uses ResNet18 and MobileNetV2. The same-grid supplement also uses DenseNet121.

```powershell
python -m scripts.train --backbones resnet18 mobilenet_v2 densenet121 `
  --data-root data/raw/UCMerced_LandUse/Images `
  --input-type raw --kernels device `
  --experiment-name Fig5_OECK --device cpu --seed 42 --smoke-test
```

<a name="sample"></a>

### 3. Check samples and convolution outputs

The [verification script](scripts/verify_fig5.py) checks each path, class and split assignment. It then recomputes the readings and convolution outputs independently.

```powershell
python -m scripts.verify_fig5 --seed 42 --output-dir experiments/Fig5_check
```

Inspect `paired_splits.csv` and `verification.json` in `experiments/Fig5_check/`. The table uses the test image `storagetanks/storagetanks93.tif`. Coordinates are zero-based (row, column). Convolution values precede display normalization.

| Check | Reference | Observed | Max. absolute error on the convolution map |
|---|---:|---:|---:|
| Conventional reading (10, 10) | 1655 ÷ 9 ≈ 183.888888889 | 183.888885498 | — |
| Conventional convolution (3, 3) | 0.487581521 | 0.487581402 | 5.36×10⁻⁷ |
| OECK convolution (10, 10) | 1.162396312 | 1.162396431 | 5.25×10⁻⁶ |

<a name="results"></a>

### 4. Train and compare paired models

The stratified split uses seed 42 with 1,260 training, 420 validation and 420 test images. Training uses seeds 42, 43 and 44, ImageNet-pretrained backbones, batches of 64 and up to 150 epochs. Training stops after 15 epochs without an improvement in validation accuracy. The first run may download pretrained weights.

The first command trains the offline, [online](docs/fig5.en.md#online) and OECK groups separately. The second adds same-grid direct convolutions. The third replays the best checkpoints and generates tables and bilingual plots. Append `--dry-run` to either training command to preview its plan.

```powershell
python -m scripts.run_fig5 --runs experiments/fig5_primary --device auto
python -m scripts.run_fig5 --runs experiments/fig5_direct --same-grid --device auto
python -m scripts.compare_fig5 --runs experiments/fig5_primary `
  --same-grid-runs experiments/fig5_direct --verify-checkpoints auto `
  --output-dir experiments/fig5_comparison
```

Each run saves its best weights to `models/best_<backbone>_<kernel>.pth`. Open `experiments/fig5_comparison/fig5-gain-en.svg` for accuracy differences and 95% confidence intervals.

[Individual training commands](docs/fig5.en.md#train) · [Visualization](docs/fig5.en.md#visualize) · [Archive replay](docs/fig5.en.md#archive)

<a name="validation"></a>

## Verification checklist for this rerun

| Verified | Evidence |
|---|---|
| ✔ Inputs | All 2,100 pairs matched. Regenerated float32 TIFFs were byte-for-byte identical. |
| ✔ Area averaging | Maximum absolute error against independent offline means across the dataset was 3.052×10⁻⁵. |
| ✔ Convolutions | Checked the eight-neighbor Laplacian and measured P1–P9 outputs point by point. |
| ✔ Consistent inputs | For five images per group, visualization matched the recorded samples, input sizes and predictions. |
| ✔ Model replay | All 12,600 predictions from 30 best checkpoints matched the saved predictions. |
| ✔ Automated tests | All [31 tests](tests) passed. Run `python -m unittest discover -s tests -v` to check locally. |
