# Fig. 5 · UC Merced experiment settings

[Run the experiments](../README_EN.md#fig5) · [中文](fig5.md) · [Training](#train) · [Visualization](#visualize) · [Archive replay](#archive)

## Inputs and sampling

Area averaging converts all intensities in one device footprint into one reading. `laplacian` applies a kernel to the grid it receives. The input type determines whether averaging takes place.

| Input type | Operations in order | Fixed kernel | Before → after convolution |
|---|---|---|---|
| `area_averaged` | Generate offline readings, then load the readout grid | `laplacian` | 85×85 → 28×28 |
| `online_average` | Transform the raw image, convert to grayscale, average | `laplacian` | 85×85 → 28×28 |
| `raw` | Transform the raw image, convert to grayscale | `device` | 256×256 → 85×85 |
| `raw` | Transform the raw image, convert to grayscale | `laplacian` | 256×256 → 85×85 |

The **area-averaged comparison** covers the complete pipeline from sampling to classification on ResNet18 and MobileNetV2. The **same-grid comparison** also includes DenseNet121. Both groups in this second comparison use the same 256×256 grayscale inputs and change only the fixed kernel. Each backbone retains its architecture. Each front end uses a 3×3 kernel, stride 3, no padding and no bias.

### Offline readings

The [preprocessor](../scripts/prepare_conventional.py) converts each image to 8-bit grayscale with PIL and then to float32. Of the 2,100 originals, 44 have dimensions other than 256×256. A bilinear resize to 256×256 before averaging ensures a common grid for batching. This run omits `--crop`. If specified, the center crop follows resizing and precedes averaging.

- Sampling starts at `(0,0)`. Both the window and sampling stride are 3×3. `drop` discards incomplete windows along the right and bottom edges.
- Offline preparation uses no augmentation. Readouts are lossless float32 TIFFs. Individual runs can use `--output-format npy` with the same float loader. The Fig. 5 verification protocol uses TIFF.
- The [loader](../data/dataloader.py) divides each reading by 255 once. Training then applies random horizontal and vertical flips, rotation (±25°), and brightness and contrast jitter (both 0.3). Validation and testing preserve the original readout grid.

<a name="online"></a>

### Raw images and online averaging

During training, randomly crop each image (area scale 0.6–1.0), resize to 256×256, apply the same types of flips, rotation and jitter, convert to a tensor and convert to grayscale. During validation and testing, resize the shorter RGB side to 288, center crop to 256×256, convert to a tensor and convert to grayscale.

The online control then averages the grayscale tensor using the window settings above. OECK uses the tensor directly. Online averaging needs only the original images. The loader rejects float readouts passed as raw images.

```powershell
python -m scripts.train --backbones resnet18 mobilenet_v2 `
  --data-root data/raw/UCMerced_LandUse/Images `
  --input-type online_average --kernels laplacian `
  --experiment-name Fig5_online --device cpu --seed 42 --smoke-test
```

### Single-image check

The [numerical table](../README_EN.md#sample) uses test image `storagetanks/storagetanks93.tif` without random augmentation. Coordinates below are zero-based (row, column).

1. In the offline grayscale image, rows 30–32 and columns 30–32 contain nine values summing to 1655. The reference reading at `(10,10)` is 1655 ÷ 9.
2. Divide offline readings by 255. The output at `(3,3)` is eight times the center reading minus the sum of its eight neighbors.
3. OECK output `(10,10)` is the dot product of the corresponding 3×3 test patch with [P1–P9 at 0.05 V](../data/Phototransistor.csv) in row-major order.

`verification.json` also records online averages and the direct Laplacian. The check uses 0–255 for offline readings and 0–1 for online readings. Independent float64 accumulation provides a pointwise reference for the float32 outputs.

<a name="train"></a>

## Training settings

The [batch runner](../scripts/run_fig5.py) launches separate jobs for each backbone, input type and training seed. The primary study trains 18 models. The same-grid supplement trains 12 more and reuses six primary OECK models. These commands preview the training jobs without writing files.

```powershell
python -m scripts.run_fig5 --runs experiments/fig5_primary --device auto --dry-run
python -m scripts.run_fig5 --runs experiments/fig5_direct --same-grid --device auto --dry-run
```

| Parameter | Rerun configuration |
|---|---|
| Split | Stratified with seed 42. Each class has 60 training, 20 validation and 20 test images. |
| Training seeds | 42, 43 and 44 control initialization, augmentation and training order. |
| Backbone | ImageNet-pretrained backbone with a single-channel input adaptation. The first run may download weights. |
| Optimization | AdamW, initial learning rate 0.0002, weight decay 0.0001, batch size 64, three loader workers |
| Schedule | `ReduceLROnPlateau` halves the learning rate on a validation accuracy plateau, `patience=5`. |
| Selection | At most 150 epochs, early stopping after 15 unimproved epochs. Test the first checkpoint with maximum validation accuracy. |

### Run one pair separately

These commands train a ResNet18 pair with training seed 42. Each writes to a separate timestamped directory under `experiments/`. Skip this pair if you already ran the [full batch](../README_EN.md#results).

```powershell
python -m scripts.train --backbones resnet18 --kernels laplacian `
  --data-root data/processed/UCMerced_conventional/Images --input-type area_averaged `
  --seed 42 --training-seed 42 --pretrained --batch-size 64 --num-workers 3 `
  --epochs 150 --patience 15 --device auto --experiment-name Fig5_conventional
```

```powershell
python -m scripts.train --backbones resnet18 --kernels device `
  --data-root data/raw/UCMerced_LandUse/Images --input-type raw `
  --seed 42 --training-seed 42 --pretrained --batch-size 64 --num-workers 3 `
  --epochs 150 --patience 15 --device auto --experiment-name Fig5_OECK
```

Each run records the input type, scale, preprocessing, command, seeds and split paths in `data/experiment_config.json` and the best checkpoint at `models/best_<backbone>_<kernel>.pth`. Keep both the readout manifest and metadata.

### Analysis and outputs

The [analysis script](../scripts/compare_fig5.py) checks sample order, best epochs, predictions and confusion matrices. `--verify-checkpoints auto` also replays each checkpoint using the input directories recorded at training time. For the primary comparison alone, skip the second training command on the main page and remove `--same-grid-runs experiments/fig5_direct` from the analysis command.

- `data/predictions_<backbone>_<kernel>.csv` records each sample path, true and predicted class, model, group, kernel and input type. The same predictions generate `data/confusion_matrix_<backbone>_<kernel>.csv`. Rows are true classes and columns are predicted classes. Cells count images.
- `summary.csv` reports mean accuracy, macro F1 and accuracy differences. `per_class.csv` reports test counts and recall differences. Each class has 20 images per seed. Average the per-seed estimates over three runs.
- Dots in `fig5-gain-zh.svg` and `fig5-gain-en.svg` show OECK minus control accuracy in percentage points. Average the paired differences over seeds per image, then resample images with replacement within each true class 20,000 times (seed 20261227). Lines are 95% percentile intervals conditional on the fitted models.
- `paired_tests.csv` records two-sided exact McNemar tests for each training seed. Apply Holm correction separately to the 12 primary and nine supplemental tests.

<a name="visualize"></a>

## Visualization

After running the individual pair above, select the latest conventional run as follows. For other runs, point `--exp-dir` to the relevant experiment directory.

```powershell
$run = Get-ChildItem -Directory experiments -Filter 'Fig5_conventional_*' |
  Sort-Object Name -Descending | Select-Object -First 1
python -m scripts.visualize --exp-dir $run.FullName `
  --backbone resnet18 --kernel laplacian --input-type area_averaged `
  --data-root data/processed/UCMerced_conventional/Images --max-samples 5
```

The [visualizer](../scripts/visualize.py) checks the input type, preprocessing and split against the checkpoint. It generates Grad-CAM from actual test tensors and writes to `visualizations/<timestamp>/` within the experiment. For the online control, use the original image folder and `--input-type online_average`. For OECK, use that folder with `--input-type raw` and `--kernel device`.

<a name="archive"></a>

## 2025 archive replay

These commands evaluate archived models trained on direct raw inputs. Both archives use a 60% / 20% / 20% stratified split, batch size 64 and 150 recorded epochs per combination. The 420 test paths match the archived order. Replay preserves the frozen bias in legacy `state_dict` files and labels direct Laplacian as `direct_laplacian`. This checks raw-input predictions against archived metrics. The independent calculations above verify the area-averaged readings.

The [replay script](../scripts/replay_cnn.py) requires trusted local archives with `models/best_<backbone>_<kernel>.pth` and `data/`. Use new output directories to preserve the original files.

```powershell
python -m scripts.replay_cnn `
  --exp-dir scripts/experiments/LandUse_Classification_20250512_222511 `
  --output-dir experiments/replay_20250512_222511 --seed 42 --batch-size 64

python -m scripts.replay_cnn `
  --exp-dir scripts/experiments/LandUse_Classification_20250514_151230 `
  --output-dir experiments/replay_20250514_151230 --seed 42 --batch-size 64
```

| Archive | Verification |
|---|---|
| 2025-05-12 | Four of six combinations matched on accuracy, precision, recall and F1. ResNet18/OECK differed by one correct prediction. MobileNetV2/direct Laplacian differed on precision and F1. |
| 2025-05-14 | Five of six confusion matrices matched cell by cell, including all three direct Laplacian matrices. Two ResNet18/OECK cells each differed by one count. |

`replay.json` records the differences. Replay regenerates per-image predictions and full 21-class count matrices from archived weights.

## Other models and interfaces

[Software pipeline](assets/system-overview.svg) · [Model implementation](../models/model.py) · [Dependency versions](../requirements.txt) · [Dataset terms](../data/raw/UCMerced_LandUse/readme.txt)

Backbone options are `resnet18`, `mobilenet_v2`, `densenet121`, `vit` and `swin`. Alongside the fixed `device` and `laplacian` kernels, `learnable` trains a 3×3 kernel and `none` skips the front end. This command checks all four modes on raw images.

```powershell
python -m scripts.train --backbones resnet18 `
  --kernels device laplacian learnable none `
  --input-type raw --batch-size 2 --num-workers 0 --device cpu --smoke-test
```

The fixed convolution uses one input and one output channel. For grayscale input $X$ and a 3×3 kernel $K$, the output is

$$
Y_{b,1,u,v}=\sum_{i=0}^{2}\sum_{j=0}^{2}K_{ij}X_{b,1,3u+i,3v+j}.
$$

Run `python -m scripts.train --help` and `python -m scripts.visualize --help` for more options. Original project code uses the [MIT license](../LICENSE). Third-party data and weights retain their respective terms.
