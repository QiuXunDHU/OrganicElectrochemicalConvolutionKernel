<h1 align="center">PhotosistorsNetwork</h1>

<p align="center">UC Merced 遥感场景分类，支持 OECK 实测卷积核与传统器件对照</p>

<p align="center">
  <a href="README_EN.md">English</a>&emsp;
  <a href="#安装">安装</a>&emsp;
  <a href="#fig5">Fig. 5 流程</a>&emsp;
  <a href="#results">配对实验</a>&emsp;
  <a href="#validation">数值核验</a>&emsp;
  <a href="#使用">训练与可视化</a>&emsp;
  <a href="#许可">许可</a>
</p>

<p align="center">
  <img src="docs/assets/fig5-inputs-zh.svg" width="100%" alt="传统组先平均再卷积，输出 28 × 28。OECK 直接对九个位置加权，输出 85 × 85。">
  <br>
  <sub>UC Merced 传统器件与 OECK 的输入路径。两组均采用 3 × 3 卷积，步长为 3。</sub>
</p>

<details>
<summary><strong>查看模型支持与完整软件流程</strong></summary>

- 四种前端模式：`device`、`laplacian`、`learnable`、`none`
- 五种分类骨干：`resnet18`、`mobilenet_v2`、`densenet121`、`vit`、`swin`
- 固定 seed 的分层训练/验证/测试划分
- 最佳验证 checkpoint、早停和配置记录
- 分类指标、混淆矩阵、训练曲线和 Grad-CAM 可视化
- 当前格式与历史 `state_dict` checkpoint 兼容

<p align="center">
  <img src="docs/assets/system-overview.svg" alt="图像分类软件流程" width="100%">
</p>

</details>

## 安装

推荐 Python 3.10 或 3.11。CPU 环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install -r requirements.txt
```

CUDA 用户应根据本机环境选择兼容的 PyTorch 2.7.1 和 torchvision 0.22.1；其余依赖版本见 [`requirements.txt`](requirements.txt)。`--pretrained` 可能下载外部骨干权重，默认关闭。

## 数据

默认分类数据目录：

```text
data/raw/UCMerced_LandUse/Images/
├─ <class-name>/
├─ ...
└─ <class-name>/
```

加载器会检查类别目录与软件配置是否一致；其他位置可通过 `--data-root` 指定。第三方数据来源与使用条款见 [`data/raw/UCMerced_LandUse/readme.txt`](data/raw/UCMerced_LandUse/readme.txt)。

<a name="fig5"></a>

## Fig. 5 的 UC Merced 输入与对照实验

本节对应 Fig. 5D–G、S34 中的 UC Merced 示例和 S35。Fig. 5B、C 使用 Chikusei 数据，另行处理。

传统器件先对每个器件覆盖区域的光强取平均，再用 `laplacian` 对相邻读数卷积。OECK 通过 `device` 直接对九个位置的光强加权。本仓库把两条路径拆成独立命令，并固定同一份样本划分。

> [!IMPORTANT]
> `laplacian` 只指定卷积核。传统器件的离线对照使用 `area_averaged` 读数图，在线对照使用 `online_average`。OECK 使用原图和 0.05 V 实测权重。各组分开训练和保存。

### 1. 生成传统组读数图

在仓库根目录执行。输出目录须为空或尚未创建。处理后的文件保留类别和样本名，`manifest.jsonl` 逐图对应原路径和输出路径。`preprocessing_metadata.json` 记录生成命令、顺序、采样参数、格式和数值范围。

```powershell
python scripts/prepare_conventional.py `
  --input-root data/raw/UCMerced_LandUse/Images `
  --output-root data/processed/UCMerced_conventional/Images `
  --window 3x3 --stride 3x3 --start 0x0 `
  --resize 256x256 --edge-policy drop --output-format tiff
```

每张图从左上角 `(0,0)` 开始，窗口为 3×3，面积平均步长为 3×3，丢弃右侧和底部不完整的窗口。两组随后各自在输入网格上做 3×3、步长 3、无补边卷积。面积平均步长和卷积步长是两个独立参数。

| 环节 | 传统器件组 | OECK 组 |
|---|---|---|
| 离线输入 | PIL 转 8 位灰度 → float32 → 双线性缩放至 256×256 → 面积平均 → 85×85 浮点 TIFF | 保留原图，不做面积平均 |
| CNN 训练 | 读数除以 255，随机水平和垂直翻转、±25° 旋转、亮度与对比度扰动 | 随机裁剪并缩放至 256×256，执行相同类型的翻转、旋转和颜色扰动，转张量后灰度化 |
| CNN 验证和测试 | 读数除以 255，保留网格，无随机增强 | RGB 短边缩放至 288，中心裁剪至 256×256，转张量后灰度化 |
| 前端输出 | `laplacian` 在相邻的 3×3 读数上计算，得到 28×28 | `device` 按行使用 [实测表](data/Phototransistor.csv) 中 0.05 V 的 P1–P9，得到 85×85 |

实测 2,100 张原图中有 44 张尺寸不同于 256×256。本次在平均前统一尺寸以便组批，未使用可选的 `--crop`。指定时，中心裁剪在缩放之后、平均之前进行。读数可保存为无损 float32 TIFF 或 `--output-format npy`，本次实测范围为 0 至 255。`area_averaged` 加载器不会重复平均、放大或裁剪读数图。

### 2. 分别检查两组前向计算

**传统器件组使用已平均的读数图**

```powershell
python scripts/train.py `
  --backbones resnet18 mobilenet_v2 `
  --kernels laplacian `
  --data-root data/processed/UCMerced_conventional/Images `
  --input-type area_averaged `
  --experiment-name Fig5_conventional `
  --device cpu --seed 42 --smoke-test
```

**OECK 组使用原始图片**

```powershell
python scripts/train.py `
  --backbones resnet18 mobilenet_v2 densenet121 `
  --kernels device `
  --data-root data/raw/UCMerced_LandUse/Images `
  --input-type raw `
  --experiment-name Fig5_OECK `
  --device cpu --seed 42 --smoke-test
```

每条命令只对每个骨干执行一个批次的前向计算，跳过训练和准确率评估。

主比较采用 ResNet18 和 MobileNetV2。同尺寸补充比较还包含 DenseNet121，三种骨干均沿用原网络结构和卷积步长。

<a name="validation"></a>

### 3. 核对样本与数值

单元测试无需下载数据。第二条命令需要完整原图和上述 TIFF 输出，报告写入新目录。`paired_splits.csv` 逐图核对路径、类别和划分，`verification.json` 记录区域、权重、尺寸以及显示归一化前的输出。

```powershell
python -m unittest discover -s tests -v
python -m scripts.verify_fig5 --seed 42 --output-dir experiments/Fig5_check
```

分层划分使用 seed 42，训练、验证、测试集分别有 1,260、420、420 张图。两组 2,100 对样本全部匹配。以 float64 独立累加，所有读数相对参考均值的最大绝对误差为 3.052×10⁻⁵。下表使用测试图 `storagetanks/storagetanks93.tif`，坐标从 0 开始，先行后列。

| 检查点 | 参考计算 | 实际值 | 该图卷积输出最大绝对误差 |
|---|---|---|---|
| 传统读数 (10,10) | 灰度图第 30–32 行、列的 9 个值之和 1655 ÷ 9 = 183.888888889 | 183.888885498 | — |
| 离线平均后卷积 (3,3) | 中心读数 × 8 减八邻域之和，得到 0.487581521 | 0.487581402 | 5.36×10⁻⁷ |
| OECK 卷积 (10,10) | 对测试张量局部 9 个值与 P1–P9 逐项相乘求和，得到 1.162396312 | 1.162396431 | 5.25×10⁻⁶ |

在线核验使用 OECK 的测试张量，按 0–1 尺度独立计算 3×3 区域均值。离线读数按 0–255 尺度核对。两条路径各自与对应的输入比较。

### 4. 复核已存档的 CNN 实验

<details>
<summary>查看 2025 年原图直接卷积的命令及复核差异</summary>

以下为本次 CPU 复核命令，需在本地提供可信存档及 `models/best_<backbone>_<kernel>.pth`。旧权重和实验记录未随仓库分发。请使用新输出目录。

```powershell
python -m scripts.replay_cnn `
  --exp-dir scripts/experiments/LandUse_Classification_20250512_222511 `
  --output-dir experiments/replay_20250512_222511 --seed 42 --batch-size 64

python -m scripts.replay_cnn `
  --exp-dir scripts/experiments/LandUse_Classification_20250514_151230 `
  --output-dir experiments/replay_20250514_151230 --seed 42 --batch-size 64
```

存档使用 60%/20%/20% 分层划分，划分种子为 42，批量大小为 64。两份记录每个组合各有 150 轮。复核时，420 张测试图的文件名和顺序与存档一致。

复核保留旧 `state_dict` 中的冻结偏置。两组均使用原图，旧 Laplacian 标为 `direct_laplacian`。

| 存档 | 可比记录 | 核对结果 |
|---|---|---|
| 2025-05-12 | 汇总指标 | 6 个组合中 4 个的四项指标均一致。ResNet18／OECK 正确数相差 1，MobileNetV2／直接 Laplacian 的精确率及 F1 有差异。 |
| 2025-05-14 | 完整混淆矩阵 | 6 份中 5 份逐格一致，包含全部 3 份直接 Laplacian 矩阵。ResNet18／OECK 有两个单元格各差 1。 |

`replay.json` 对照存档计数与宏平均指标。脚本从本次逐图预测生成完整的 21 类计数矩阵。

</details>

<a name="results"></a>

### 5. 复跑 OECK 配对实验

同一骨干、同一训练种子下，按测试图片名和真实类别配对。以下两项实验分别回答不同的问题。

| 比较 | 对照组 | OECK | 可比较的内容 |
|---|---|---|---|
| 面积平均 | 离线或在线平均后做 Laplacian，输出 28×28 | 实测核直接卷积，输出 85×85 | 包含采样和空间分辨率在内的整条分类流程 |
| 同尺寸直接卷积 | 原图直接做 Laplacian，输出 85×85 | 相同输入上用实测核，输出 85×85 | 保持输入变换和输出尺寸一致，仅更换固定核 |

离线组先生成读数图，再做训练增强。在线组与 OECK 共用原图变换，训练时裁剪、增强并灰度化，测试时缩放、中心裁剪并灰度化，然后按 3×3、步长 3 取均值。同尺寸对照省略面积平均，两组均使用 256×256 灰度输入。

<details>
<summary>训练配置、样本配对与统计方法</summary>

- 按类别分层，划分种子 42。训练、验证和测试每类分别有 60、20、20 张图。训练种子为 42、43、44。主比较安排 18 次训练，补充比较新增 12 次，其中 ResNet18 和 MobileNetV2 的 6 个 OECK 模型在两项分析中共用。
- 骨干按仓库的单通道适配方式加载 ImageNet 预训练模型。批量大小 64，3 个数据加载进程。AdamW 初始学习率 0.0002，权重衰减 0.0001。验证准确率停滞时将学习率减半（`ReduceLROnPlateau`，`patience=5`）。最多 150 轮，连续 15 轮未提高即停止。恢复首次达到最高验证准确率的权重后测试。
- 每张图先取三次训练的配对正确率差，再在各真实类别内按图有放回抽样 20,000 次（种子 20261227）。图中横线是给定已训练模型的 95% 百分位置信区间。同一图的重复预测始终一起抽取。
- 每个训练种子按同一测试图执行双侧精确 McNemar 检验。对主比较的 12 项和补充比较的 9 项分别作 Holm 校正。

</details>

**复跑命令**。先完成第 1 步。以下命令在自动选择的设备上顺序执行，三个输出目录均须为新目录。可在前两条命令后加 `--dry-run` 仅查看训练计划。`--verify-checkpoints` 会从训练时记录的目录加载输入，逐一核对 30 份最佳权重的 12,600 条预测。省略该参数时仅核对配置、训练记录和预测文件。

```powershell
python -m scripts.run_fig5 --runs experiments/fig5_primary --device auto
python -m scripts.run_fig5 --runs experiments/fig5_direct --same-grid --device auto
python -m scripts.compare_fig5 --runs experiments/fig5_primary `
  --same-grid-runs experiments/fig5_direct --verify-checkpoints auto `
  --output-dir experiments/fig5_comparison
```

[分析脚本](scripts/compare_fig5.py) 会核对数据划分、最佳验证轮次、逐图预测、混淆矩阵和指标。成功后，打开 `experiments/fig5_comparison/` 下的 `fig5-gain-zh.svg` 或 `fig5-gain-en.svg`。点表示三次训练的平均准确率差（OECK 减对照，单位为百分点），横线表示 95% 置信区间。负值表示对照准确率更高。

| 输出文件 | 内容 |
|---|---|
| `summary.csv` | 两组的平均测试准确率、宏平均 F1、准确率差和置信区间 |
| `paired_tests.csv` | 各训练种子的正确数、仅一方正确的样本数、原始和校正后的 p 值 |
| `per_class.csv` | 21 个真实类别各自的样本量与三次训练的平均召回率差 |

只做面积平均比较时，跳过第二条命令并在第三条命令中去掉 `--same-grid-runs experiments/fig5_direct`。

### 6. 新训练和可视化

新训练可移除各组命令的 `--smoke-test`，明确选择 `--epochs`、`--patience`、`--batch-size` 和是否启用 `--pretrained`。保留读数目录的两份记录。`data/experiment_config.json` 和检查点记录输入类型与尺度、预处理参数、命令、种子、各划分路径和权重位置。`data/predictions_<backbone>_<kernel>.csv` 记录 `sample, true_class, predicted_class, model, group, kernel, input_type`。同一批预测生成完整混淆矩阵，行是真实类别，列是预测类别。

将下列实验目录替换为新训练生成的目录。可视化核对检查点中的输入、预处理参数和划分，直接使用测试张量，写入新的 `visualizations/<时间戳>/`。旧裸权重只接受原图，缺少划分种子时默认 42，可用 `--seed` 指定。

```powershell
python -m scripts.visualize `
  --exp-dir experiments/Fig5_conventional_YYYYMMDD_HHMMSS `
  --backbone resnet18 --kernel laplacian `
  --data-root data/processed/UCMerced_conventional/Images `
  --input-type area_averaged --max-samples 100
```

## 使用

四模式 CPU smoke test：

```powershell
python -m scripts.train `
  --backbones resnet18 `
  --kernels device laplacian learnable none `
  --batch-size 2 `
  --num-workers 0 `
  --device cpu `
  --smoke-test
```

最小训练示例：

```powershell
python -m scripts.train `
  --backbones resnet18 `
  --kernels device learnable `
  --epochs 100 `
  --patience 10 `
  --seed 42
```

训练后可视化：

```powershell
python -m scripts.visualize `
  --exp-dir experiments/LandUse_Classification_YYYYMMDD_HHMMSS `
  --backbone resnet18 `
  --kernel device `
  --max-samples 100
```

完整参数见 `python -m scripts.train --help` 和 `python -m scripts.visualize --help`。

## 算子接口

对于固定的 3×3 矩阵 $K$ 和灰度输入 $X$，前端计算

$$
Y_{b,1,u,v}=\sum_{i=0}^{2}\sum_{j=0}^{2}
K_{ij}X_{b,1,su+i,sv+j},
\qquad s=3.
$$

新建卷积前端均为 1→1 通道、kernel size 3、stride 3、无 padding、无 bias。`device` 使用固定的实测权重。加载旧权重时保留其中已有的冻结偏置。

| 模式 | 前端 | 参数状态 |
|---|---|---|
| `device` | [0.05 V 实测 3×3 核](data/Phototransistor.csv) | 冻结 |
| `laplacian` | 固定 Laplacian 3×3 核 | 冻结 |
| `learnable` | 随机初始化 3×3 卷积 | 可训练 |
| `none` | 无前端 | 不适用 |

卷积前端位于分类骨干之前。骨干输入层单独适配为单通道输入。

## 输出与复现

运行结果写入 `experiments/<运行名称_时间戳>/`，包括配置 JSON、逐 epoch 指标、测试指标、混淆矩阵、图表、日志和最佳模型。

默认数据划分为 60%/20%/20%。测试前会恢复验证集 Accuracy 最佳的 checkpoint。重复运行时应保留 seed、配置和对应结果。

## 许可

- 依赖版本固定在 [`requirements.txt`](requirements.txt)。
- 项目原创代码采用 [MIT License](LICENSE)。第三方数据和外部权重遵循各自来源条款。
