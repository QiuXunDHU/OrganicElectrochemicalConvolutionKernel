# 图 5 · UC Merced 实验设置

[返回运行步骤](../README.md#fig5) · [English](fig5.en.md) · [训练](#train) · [可视化](#visualize) · [存档复核](#archive)

## 输入与采样

面积平均把一个器件覆盖范围内的光强转换为一个读数。`laplacian` 只在当前网格上卷积，输入类型决定是否先取面积平均。

| 输入类型 | 处理顺序 | 固定核 | 卷积前 → 卷积后 |
|---|---|---|---|
| `area_averaged` | 先生成离线读数，再加载读数图 | `laplacian` | 85×85 → 28×28 |
| `online_average` | 原图变换、灰度化、面积平均 | `laplacian` | 85×85 → 28×28 |
| `raw` | 原图变换、灰度化 | `device` | 256×256 → 85×85 |
| `raw` | 原图变换、灰度化 | `laplacian` | 256×256 → 85×85 |

**面积平均对照**比较从采样到分类的完整流程，采用 ResNet18 和 MobileNetV2。**同尺寸对照**还包含 DenseNet121，两组均直接处理同一 256×256 灰度输入，只切换固定核。两项实验沿用各自的网络结构，卷积均为 3×3、步长 3、无补边、无偏置。

### 离线读数

[生成脚本](../scripts/prepare_conventional.py) 用 PIL 将原图转成 8 位灰度，再转为 float32。2,100 张原图中有 44 张尺寸不同于 256×256。为统一批次尺寸，先双线性缩放至 256×256，再取面积平均。本次未启用 `--crop`。如指定，中心裁剪在缩放后、平均前执行。

- 采样从 `(0,0)` 开始，窗口和面积平均步长分别为 3×3、3×3。`drop` 舍去右侧和底部不足一个窗口的区域。
- 预处理阶段不做随机增强。读数以 float32 TIFF 无损保存。单独训练时也可用 `--output-format npy` 和相同的浮点加载器，图 5 批量核验使用 TIFF。
- [加载器](../data/dataloader.py) 只将读数除以 255 一次。训练时依次随机水平翻转、垂直翻转、旋转（±25°）及扰动亮度和对比度（均为 0.3）。验证和测试保持原读数网格。

<a name="online"></a>

### 原图与在线平均

训练时随机裁剪原图（面积比例 0.6–1.0）并缩放到 256×256，执行与上文同类型的翻转、旋转、亮度及对比度扰动，再转张量并灰度化。验证和测试时将 RGB 图像短边缩放到 288，中心裁剪到 256×256，再转张量并灰度化。

在线组接着对灰度张量按上述窗口取均值，OECK 直接使用该张量。在线组无需预生成读数。加载器会拒绝将浮点读数图当作原图输入。

```powershell
python -m scripts.train --backbones resnet18 mobilenet_v2 `
  --data-root data/raw/UCMerced_LandUse/Images `
  --input-type online_average --kernels laplacian `
  --experiment-name Fig5_online --device cpu --seed 42 --smoke-test
```

### 单图核对

[首页数值表](../README.md#sample) 使用测试图 `storagetanks/storagetanks93.tif`。关闭随机增强，按从 0 开始的行列坐标核算。

1. 离线灰度图第 30–32 行、第 30–32 列的 9 个值之和为 1655。读数 `(10,10)` 的参考值为 1655 ÷ 9。
2. 将离线读数除以 255。输出 `(3,3)` 等于中心读数的 8 倍减去其八个邻居之和。
3. OECK 输出 `(10,10)` 是测试张量中对应 3×3 区域与 [0.05 V 的 P1–P9](../data/Phototransistor.csv) 按行逐项相乘之和。

`verification.json` 同时记录在线平均和原图直接卷积结果。离线读数在 0–255 尺度核算，在线读数在 0–1 尺度核算。核验采用 float64 累加，逐点与程序的 float32 输出比较。

<a name="train"></a>

## 训练设置

[批量入口](../scripts/run_fig5.py) 分别启动每个骨干、输入类型和训练种子的任务。主比较训练 18 次。同尺寸比较增加 12 次训练，复用主比较中 6 个 OECK 模型。以下命令只打印实际训练命令，不写文件。

```powershell
python -m scripts.run_fig5 --runs experiments/fig5_primary --device auto --dry-run
python -m scripts.run_fig5 --runs experiments/fig5_direct --same-grid --device auto --dry-run
```

| 参数 | 本次重跑设置 |
|---|---|
| 数据划分 | 分层划分，种子 42。每类训练 60 张、验证 20 张、测试 20 张 |
| 训练随机性 | 每次选用 42、43 或 44，同时控制初始化、增强和训练顺序 |
| 骨干 | 加载 ImageNet 预训练权重，按仓库实现适配为单通道。首次运行可能下载权重 |
| 优化 | AdamW，初始学习率 0.0002，权重衰减 0.0001，每批 64 张，3 个加载进程 |
| 学习率 | 验证准确率停滞时由 `ReduceLROnPlateau` 将学习率减半，`patience=5` |
| 模型选择 | 最多 150 轮，连续 15 轮未提高即停止。用首次达到最高验证准确率的权重测试 |

### 分别训练传统器件与 OECK

以下命令用训练种子 42 分别训练两组 ResNet18。结果存入 `experiments/` 下两个带时间戳的独立目录。已完成[批量训练](../README.md#results)的读者可跳过本节。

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

每个目录的 `data/experiment_config.json` 和最佳权重文件均记录输入类型、数值尺度、预处理、命令、种子及各划分路径。最佳权重为 `models/best_<backbone>_<kernel>.pth`。保留离线读数目录中的清单和元数据。

### 统计与输出

[分析脚本](../scripts/compare_fig5.py) 核对样本顺序、最佳轮次、逐图预测和混淆矩阵。`--verify-checkpoints auto` 另从训练时记录的输入目录回放每份权重。只做主比较时，跳过首页第二条训练命令，并从统计命令移除 `--same-grid-runs experiments/fig5_direct`。

- `data/predictions_<backbone>_<kernel>.csv` 按样本记录路径、真实和预测类别、模型、组别、卷积核及输入类型。同一份预测生成 `data/confusion_matrix_<backbone>_<kernel>.csv`。行是真实类别，列是预测类别，以张计数。
- `summary.csv` 汇总平均测试准确率、宏平均 F1 和准确率差。`per_class.csv` 给出每类测试图数与召回率差，每类分母为 20 张。先按种子计算，再取三次训练均值。
- `fig5-gain-zh.svg` 和 `fig5-gain-en.svg` 中的点为 OECK 减去对照的准确率差（百分点）。先对每张图在三个种子下的配对差取平均，再在真实类别内按图有放回抽样 20,000 次（种子 20261227）。横线是给定已训练模型的 95% 百分位置信区间。
- `paired_tests.csv` 记录每个训练种子的双侧精确 McNemar 检验。主比较 12 项与补充比较 9 项分别进行 Holm 校正。

<a name="visualize"></a>

## 可视化

执行上文的单组命令后，以下代码选取最近的传统组训练目录。若使用其他运行目录，请将 `--exp-dir` 指向对应的实验目录。

```powershell
$run = Get-ChildItem -Directory experiments -Filter 'Fig5_conventional_*' |
  Sort-Object Name -Descending | Select-Object -First 1
python -m scripts.visualize --exp-dir $run.FullName `
  --backbone resnet18 --kernel laplacian --input-type area_averaged `
  --data-root data/processed/UCMerced_conventional/Images --max-samples 5
```

[可视化脚本](../scripts/visualize.py) 按检查点核对输入、预处理和数据划分，直接使用测试张量生成 Grad-CAM。输出写入该次实验的 `visualizations/<时间戳>/`。在线组使用原图目录和 `--input-type online_average`，OECK 使用原图目录、`--input-type raw` 和 `--kernel device`。

<a name="archive"></a>

## 2025 年存档复核

以下命令用于已保存的原图直接卷积模型。两个存档均按 60% / 20% / 20% 分层划分，批量大小 64，每个组合记录 150 轮。420 张测试图的路径和顺序均与存档一致。旧 `state_dict` 保留冻结偏置，旧 Laplacian 标为 `direct_laplacian`。此处核对原图预测与存档指标，面积平均读数按上文的独立计算核验。

运行[回放脚本](../scripts/replay_cnn.py) 需在本地提供可信的 `models/best_<backbone>_<kernel>.pth` 和 `data/` 存档。使用新的输出目录，原文件保持不变。

```powershell
python -m scripts.replay_cnn `
  --exp-dir scripts/experiments/LandUse_Classification_20250512_222511 `
  --output-dir experiments/replay_20250512_222511 --seed 42 --batch-size 64

python -m scripts.replay_cnn `
  --exp-dir scripts/experiments/LandUse_Classification_20250514_151230 `
  --output-dir experiments/replay_20250514_151230 --seed 42 --batch-size 64
```

| 存档 | 核验结果 |
|---|---|
| 2025-05-12 | 6 个组合中 4 个的准确率、精确率、召回率和 F1 均一致。ResNet18／OECK 的正确数相差 1，MobileNetV2／直接 Laplacian 的精确率和 F1 有差异。 |
| 2025-05-14 | 6 份混淆矩阵中 5 份逐格一致，包含全部 3 份直接 Laplacian 矩阵。ResNet18／OECK 有两个单元格各差 1。 |

`replay.json` 记录差异。复核时从旧权重重新生成逐图预测和完整 21 类计数矩阵。

## 其他模型与接口

[软件流程图](assets/system-overview.svg) · [模型实现](../models/model.py) · [依赖版本](../requirements.txt) · [数据说明](../data/raw/UCMerced_LandUse/readme.txt)

分类骨干支持 `resnet18`、`mobilenet_v2`、`densenet121`、`vit`、`swin`。除固定的 `device`、`laplacian` 外，`learnable` 使用可训练的 3×3 核，`none` 跳过卷积前端。以下命令对原图执行四种模式的前向检查。

```powershell
python -m scripts.train --backbones resnet18 `
  --kernels device laplacian learnable none `
  --input-type raw --batch-size 2 --num-workers 0 --device cpu --smoke-test
```

固定卷积前端使用单通道输入和输出。给定灰度输入 $X$ 及 3×3 核 $K$，输出为

$$
Y_{b,1,u,v}=\sum_{i=0}^{2}\sum_{j=0}^{2}K_{ij}X_{b,1,3u+i,3v+j}.
$$

完整选项见 `python -m scripts.train --help` 和 `python -m scripts.visualize --help`。项目原创代码采用 [MIT 许可](../LICENSE)，第三方数据和权重遵循各自的来源条款。
