# PhotosistorsNetwork

[English](README_EN.md) · [实验设置](docs/fig5.md) · [核验清单](#validation) · [MIT 许可](LICENSE)

本项目用 UC Merced 的 21 类遥感图像比较传统器件与有机电化学卷积核（OECK），对应论文图 5D–G、图 S34 中的 UC Merced 示例及图 S35。图 5B、C 使用 Chikusei 数据，单独处理。

![传统器件先把 256×256 灰度图平均为 85×85 读数，再卷积为 28×28。OECK 直接加权得到 85×85。](docs/assets/fig5-inputs-zh.svg)

**`laplacian` 只指定卷积核。** 传统组先对每个器件覆盖的区域取面积平均，再对相邻读数做八邻域 Laplacian 卷积。OECK 使用 `device`，保留九个位置的光强，按 [0.05 V 实测权重](data/Phototransistor.csv) 逐项加权求和。

<a name="fig5"></a>

## 运行图 5 实验

在仓库根目录用 PowerShell 执行。按[数据集说明](data/raw/UCMerced_LandUse/readme.txt)准备原图，放在 `data/raw/UCMerced_LandUse/Images/<类别名>/`，每类 100 张。核验、训练和统计分别写入新目录。

<details>
<summary>首次运行 · 安装 Python 3.10 或 3.11 环境</summary>

以下命令安装 CPU 版本。使用 CUDA 时，将第三行换成与本机兼容的 PyTorch 2.7.1 和 torchvision 0.22.1 安装命令。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install -r requirements.txt
```

</details>

### 1. 生成传统器件读数

先转灰度并双线性缩放到 256×256，再从左上角按 3×3 窗口、步长 3 取均值，舍去右侧和底部不完整的窗口。之后两组各自在输入网格上做 3×3 无补边卷积，**卷积步长独立设为 3**。

```powershell
python -m scripts.prepare_conventional `
  --input-root data/raw/UCMerced_LandUse/Images `
  --output-root data/processed/UCMerced_conventional/Images `
  --resize 256x256 --window 3x3 --stride 3x3 --start 0x0 `
  --edge-policy drop --output-format tiff
```

[预处理脚本](scripts/prepare_conventional.py) 将 85×85 读数保存为 float32 TIFF（0–255）。`manifest.jsonl` 对应原图和读数路径，`preprocessing_metadata.json` 保存处理顺序、参数及数值范围。已有同配置读数时跳到第 2 步。

### 2. 分别检查两组输入

`--smoke-test` 只检查一个批次的前向计算。每个骨干输出 `[OK]` 后再继续。日志中的 `(2, 21)` 表示两张图片的分类输出。

**传统器件组** 读取已平均的读数图，保持原网格，不再平均、缩放或裁剪。

```powershell
python -m scripts.train --backbones resnet18 mobilenet_v2 `
  --data-root data/processed/UCMerced_conventional/Images `
  --input-type area_averaged --kernels laplacian `
  --experiment-name Fig5_conventional --device cpu --seed 42 --smoke-test
```

**OECK 组** 直接读取原图。主比较使用 ResNet18 和 MobileNetV2，同尺寸补充比较还使用 DenseNet121。

```powershell
python -m scripts.train --backbones resnet18 mobilenet_v2 densenet121 `
  --data-root data/raw/UCMerced_LandUse/Images `
  --input-type raw --kernels device `
  --experiment-name Fig5_OECK --device cpu --seed 42 --smoke-test
```

<a name="sample"></a>

### 3. 核对样本与卷积

[核验脚本](scripts/verify_fig5.py) 核对每张图的路径、类别和划分，再用独立计算检查读数和卷积输出。

```powershell
python -m scripts.verify_fig5 --seed 42 --output-dir experiments/Fig5_check
```

在 `experiments/Fig5_check/` 查看 `paired_splits.csv` 和 `verification.json`。下表使用测试图 `storagetanks/storagetanks93.tif`，坐标按行、列从 0 起算。卷积值取自显示归一化之前。

| 检查点 | 参考值 | 程序输出 | 卷积图最大绝对误差 |
|---|---:|---:|---:|
| 传统读数 (10, 10) | 1655 ÷ 9 ≈ 183.888888889 | 183.888885498 | — |
| 传统卷积 (3, 3) | 0.487581521 | 0.487581402 | 5.36×10⁻⁷ |
| OECK 卷积 (10, 10) | 1.162396312 | 1.162396431 | 5.25×10⁻⁶ |

<a name="results"></a>

### 4. 训练与配对比较

按类别分层划分训练、验证和测试集（1,260 / 420 / 420 张，划分种子 42）。训练种子为 42、43、44，每批 64 张，最多 150 轮，连续 15 轮验证准确率未提高即停止。首次训练可能下载 ImageNet 预训练权重。

第一条命令分别训练离线平均、[在线平均](docs/fig5.md#online)和 OECK 三组。第二条命令补充同尺寸直接卷积对照。第三条命令回放最佳权重并生成统计表和中英文图。可在前两条命令后加 `--dry-run` 预览训练计划。

```powershell
python -m scripts.run_fig5 --runs experiments/fig5_primary --device auto
python -m scripts.run_fig5 --runs experiments/fig5_direct --same-grid --device auto
python -m scripts.compare_fig5 --runs experiments/fig5_primary `
  --same-grid-runs experiments/fig5_direct --verify-checkpoints auto `
  --output-dir experiments/fig5_comparison
```

最佳权重保存在各次训练目录下的 `models/best_<backbone>_<kernel>.pth`。打开 `experiments/fig5_comparison/fig5-gain-zh.svg` 查看准确率差和 95% 置信区间。

[单组训练命令](docs/fig5.md#train) · [可视化](docs/fig5.md#visualize) · [旧模型回放](docs/fig5.md#archive)

<a name="validation"></a>

## 本次重跑核验清单

| 已核验 | 检查结果 |
|---|---|
| ✔ 原图与读数 | 2,100 对样本逐一匹配，重新生成的浮点 TIFF 逐字节一致 |
| ✔ 面积平均 | 离线读数与独立计算的均值相比，全数据集最大绝对误差为 3.052×10⁻⁵ |
| ✔ 两组卷积 | 逐点核对八邻域 Laplacian 和实测权重 P1–P9 的计算结果 |
| ✔ 输入一致性 | 三组各抽查 5 张图，可视化的样本、输入尺寸和预测都与训练记录一致 |
| ✔ 模型回放 | 30 份最佳权重的 12,600 条预测与保存记录逐条一致 |
| ✔ 自动化测试 | [31 项测试](tests) 全部通过。用 `python -m unittest discover -s tests -v` 复查 |
