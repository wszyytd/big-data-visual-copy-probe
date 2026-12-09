# 视觉近重复检测探针

## 正式实验 近重复图像检索与索引加速

正式入口是 `run_formal.py`。复用第二轮已经下载的 HPatches 原始 ZIP、SSCD 权重和结果 ZIP。脚本核对第二轮记录的图库顺序和逐条查询来源，每张参考图增加一个逐字节复制样本。第一次在已配置的 Ubuntu 环境中运行时，新增安装 CPU 版 Faiss。

```bash
cd /mnt/fast18/sunbo/big-data-visual-copy-probe
git pull --ff-only origin main
cd probe
.venv/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements-formal.txt
.venv/bin/python -u run_formal.py \
  --hpatches-zip data/hpatches-sequences-release.zip \
  --round2-results results/round2-01.zip \
  --index-sizes 10000 50000 100000 \
  --out results/formal-01
cat results/formal-01/REPORT.md
```

默认使用已有的 `cache/sscd_disc_mixup.torchscript.pt`。如果 ZIP 或模型在其他路径，用对应参数指定，重跑使用新的 `--out`。脚本在输出的父目录临时生成评测文件，结束后清理临时文件。

1. **检测对照。** SHA-256 读取原始字节。pHash 用 DCT 的 63 个低频交流分量，做汉明距离全扫。SSCD 用归一化向量做精确余弦检索。文件哈希使用精确匹配，后两者在校准组上按第二轮相同的负例误收预算选阈值。六轮检测交替排序，每轮从实际打开同一份查询文件开始计时，图库准备单独记录。正例分原样复制、JPEG 压缩、缩放、裁剪，负例分同场景重拍和图库外图像。
2. **IVF 压测。** 共享 512 维 SSCD 查询向量。图库先放测试参考图向量和 HPatches 未用场景的真实背景向量，再加入用固定种子生成、归一化的对角高斯背景向量。默认 1 万、5 万、10 万档使用 128、256、512 个倒排桶，测试 `nprobe=4/16/32`。ANN Recall@1/5 使用同一规模、同一向量库的 FlatIP 精确近邻作真值。建库报告训练和写入时间，查询报告批量 QPS 及单查询 P50/P95。该基准使用混合图库，真实图片的副本召回率在检测实验中报告。
3. **几何复核消融。** 原样引用第二轮 A/B/C 的留出结果，并使用原来 144 个查询的分母。正式检测表使用新加原样复制样本后的查询。

结果是 `results/formal-01.zip`。其中包含 `REPORT.md`、逐样本与分场景检测表、各轮计时、索引吞吐及 Recall 曲线、真实图库成员清单，以及单列的 `round2_ablation.csv`。

## 补充实验 哈希前置与 SSCD 兜底

`run_cascade.py` 复用正式实验的留出图库、查询、阈值、线程数和批大小。脚本重新实测 SSCD、pHash → SSCD 和 SHA-256 → pHash → SSCD 三条流水线。每张查询在首个通过阈值的阶段结束，后续阶段只处理未命中的查询。

```bash
cd /mnt/fast18/sunbo/big-data-visual-copy-probe
git pull --ff-only origin main
cd probe
.venv/bin/python -u run_cascade.py \
  --hpatches-zip data/hpatches-sequences-release.zip \
  --round2-results results/round2-01.zip \
  --formal-results results/formal-01.zip \
  --out results/cascade-01
cat results/cascade-01/REPORT.md
```

默认复用 `cache/sscd_disc_mixup.torchscript.pt`。短预热后轮换流水线执行顺序，共测六轮。整批计时从读查询文件到返回判定，含哈希和按需推理，图库准备单独记录。每轮重新提取查询特征，系统文件缓存可能处于预热状态。

结果为 `results/cascade-01.zip`。`REPORT.md` 汇总召回、误收、相对本次 SSCD 的逐条预测差异、实际 SSCD 编码张数及耗时。`timings.csv` 保留各轮时间和各阶段处理量，`queries.csv` 可核对每条查询在哪个阶段退出，`summary.json` 保留分场景指标。重跑时换一个 `--out`。

## 补充实验 数字透视副本与独立重拍

`run_replay.py` 沿用第二轮的场景划分。每个参考场景取第 2 和第 6 张重拍图。用 HPatches 标注的透视变换把第 1 张原图投到重拍视角，生成数字副本。每对副本和重拍使用相同的有效重叠裁剪框、输出尺寸和 JPEG 设置。每个场景另有一张普通裁剪副本。标注的透视变换只用于制作输入，复核通过图像匹配估计变换。

```bash
cd /mnt/fast18/sunbo/big-data-visual-copy-probe
git pull --ff-only origin main
cd probe
.venv/bin/python -u run_replay.py \
  --hpatches-zip data/hpatches-sequences-release.zip \
  --round2-results results/round2-01.zip \
  --out results/replay-01
cat results/replay-01/REPORT.md
```

四条规则使用同一组 SSCD 第一名候选。SSCD 使用余弦分数，几何复核使用 SIFT＋RANSAC 内点数乘以查询图内点覆盖率，平均像素误差用整个对齐重叠区拟合亮度后计算平均绝对误差。分块方案采用 4×4 棋盘格，在一半格子估计几何和亮度，在另一半有纹理的格子核对像素，交换两次并取较差的误差。每折误差取合格格子中位绝对误差的第 75 百分位。复核缺少证据时拒绝自动判为副本。

校准组上分别选择阈值，默认以至少 95% 的正确来源召回为目标，优先减少重拍误收。达不到目标时给出该规则可达的最高召回和对应误收。留出组阈值固定。默认三轮实测，每轮重新读图和计算 SSCD 候选，之后轮换各复核方法的顺序。整批耗时由共同的读图和 SSCD 耗时加各方法的额外复核耗时组成，图库准备另计。

`results/replay-01.zip` 包含四种方法的 `REPORT.md`、`summary.json`、逐图预测和配对裁剪框 `queries.csv`，以及原始 `timings.csv`。重跑时换一个 `--out`。

## 复验 平均像素误差与 SSCD 的等召回校准

`run_pixel_confirmation.py` 在原 HPatches 校准组为两种规则分别找阈值。默认目标是 90% 副本召回，取最接近目标、且两种规则都能达到的正确匹配数。每种规则在匹配数相同时取误收最少的阈值。冻结后，两种规则在每个测试集使用同一批 SSCD 第一名候选，阈值保持固定。

```bash
cd /mnt/fast18/sunbo/big-data-visual-copy-probe
git pull --ff-only origin main
cd probe
.venv/bin/python -u run_pixel_confirmation.py \
  --hpatches-zip data/hpatches-sequences-release.zip \
  --round2-results results/round2-01.zip \
  --out results/pixel-confirm-01
cat results/pixel-confirm-01/REPORT.md
```

- **HPatches 视角测试。** 从第二轮档案排除已经做过检测的校准、测试和图库外负例场景。默认剩下 5 个视角场景，这些图以前也进入过独立的向量索引压测背景库。制作流程沿用上一轮。
- **Middlebury 外部测试。** 首次会下载约 10 MB 的 Middlebury 2006 ThirdSize 两视角 ZIP，覆盖 21 个新场景。以左视角为原图，右视角为独立拍摄负例。左图按官方视差中位数平移生成数字副本，双方取相同裁剪框并统一 JPEG 设置。真实右视角含视差，数字副本只重现整体位移。另保留每个场景的普通裁剪副本，两个测试集分别报结果。 [官方数据与引用说明](https://vision.middlebury.edu/stereo/data/scenes2006/)

若服务器访问数据站慢，可手动下载 [ALL-2views.zip](https://vision.middlebury.edu/stereo/data/scenes2006/ThirdSize/zip-2views/ALL-2views.zip) 并存为 `probe/data/middlebury-2006-2views.zip`，也可用 `--middlebury-zip` 指向其他位置。结果为 `results/pixel-confirm-01.zip`，包含冻结阈值、分场景结果、原始计时和逐图预测。重跑时换一个 `--out`。

第二轮使用真实分辨率照片，运行 `run_round2.py`。下文先给出第二轮命令，第一轮 COIL-100 的运行说明保留在后面。

## 第二轮 实拍照片的阈值校准与 CPU 批处理

已跑过第一轮的服务器可以复用 `.venv` 和 SSCD 权重。首次公开数据实验下载作者发布的 **HPatches 整图 ZIP**，约 1.28 GB。程序直接读取 ZIP 中的视角变化序列，每组用原始的 `1.ppm` 作参考，`2.ppm`、`6.ppm` 作同场景重拍负例。样本主要是具有局部平面结构的场景。 [HPatches 作者的数据说明](https://github.com/hpatches/hpatches-dataset#full-image-sequences)

```bash
cd /mnt/fast18/sunbo/big-data-visual-copy-probe
git pull --ff-only origin main
cd probe
mkdir -p data
archive=data/hpatches-sequences-release.zip
if ! .venv/bin/python -c 'import sys, zipfile; sys.exit(not zipfile.is_zipfile(sys.argv[1]))' "$archive"; then
    curl -fL --retry 3 -C - -o "$archive" \
      'https://huggingface.co/datasets/vbalnt/hpatches/resolve/594f211e80b75081ad84a396c93960c8653235f8/hpatches-sequences-release.zip?download=true'
fi
.venv/bin/python -u run_round2.py --hpatches-zip "$archive" --out results/round2-01
```

有具身、商品或其他目标场景的真实照片时，用同一套代码单独运行一份，便于验证结论是否适用于目标数据。把原照片放到 `data/round2-photos/物体编号/`，每组是同一物体或场景，第一张按文件名排序的照片作为参考，第二、第三张应为重新按快门拍出的照片。副本由程序对参考图做 JPEG 压缩、半分辨率缩放和裁剪得到。默认要 54 组。先用小批数据走通时，可以用下面的 15 组配置。

```bash
.venv/bin/python -u run_round2.py --photos data/round2-photos \
  --calibration-groups 4 --test-groups 6 --top-k 3 --out results/round2-own-01
```

### 实验口径

- **分组与分辨率。** 校准和测试按物体或拍摄序列分开。默认分别用 12 和 24 个参考组，另留 6 和 12 个组作图库外负例。原照片按 EXIF 方向解码，SIFT 默认处理原始像素，SSCD 按模型要求缩放到 320×320。RANSAC 的重投影阈值按参考图长边比例缩放，即每 1,000 像素 3 像素。需要测较低分辨率的耗时代价时，另开一次运行并设置 `--sift-max-side 1600`。
- **B 的阈值。** 在校准组遍历观测到的内点数和覆盖率组合，优先在负例误收率不超过 10% 的前提下达到至少 50% 的召回，并最大化召回。若两项目标无法同时达到，会报告未达标项，并以满足召回目标的最低误收点继续测；若召回目标本身无法达到，则测最佳可得召回点。A 是同一图库下的 SSCD 单阈值参照，按 B 的校准召回或预设召回中的较高值选择阈值。
- **C 的阈值。** 取 B 所有已接受校准候选中最低的余弦相似度作为过滤线，只跳过低分候选，留下来的仍由同一 B 规则判定。校准预测逐条核对，之后冻结阈值；测试组仍可能因过滤而漏检。
- **B/C 实测。** 两种方法共用图库特征。短预热后，默认交替执行五轮。每轮重新读图、提取查询 SSCD 特征、检索和局部复核。分别记录整批耗时、读图及副本前处理、从已解码图到判定的耗时、检索复核耗时。图库准备时间单独记录。

结果为 `results/round2-01.zip`。其中 `REPORT.md` 汇总两类负例的误收、召回、候选对和时间，`timings.csv` 保留各轮实测，`calibration_frontier.csv` 保留阈值取舍，`queries.csv`、`candidates.csv`、`gallery.csv` 可复查逐样本结果和尺寸，`comparison.png` 对照质量和时间。重跑时换一个 `--out`。

## 第一轮 COIL-100 探针

这轮实验测两个问题。第一，局部几何匹配能否减少 SSCD 把独立拍摄的照片判成副本的情况。第二，按相似度触发复核能否接近全量复核的检出效果，同时缩短批处理耗时。

## 在 Ubuntu 服务器运行

Git 同步后进入本目录。服务器的 Python 3.10 可用，代码默认用 CPU，不依赖 CUDA 或 FAISS。虚拟环境装在当前项目中，无需管理员权限。

```bash
cd probe
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_probe.py --out results/probe-01
```

首次运行会在 `cache/` 下载 COIL-100 图库约 131 MB、官方 SSCD TorchScript 权重约 99 MB。运行前确保服务器能访问 PyPI、PyTorch 下载站、Columbia 和 Meta 文件站。后续运行复用缓存，换个 `--out` 即可。

如果服务器网络限制访问 Columbia 或 Meta，可把源码之外的两个文件单独传到服务器，再指定路径。

```bash
.venv/bin/python run_probe.py \
  --coil-zip /path/to/coil-100.zip \
  --weights /path/to/sscd_disc_mixup.torchscript.pt \
  --out results/probe-01
```

下载地址支持时可以用 `curl -fL -C - -o 文件名 URL` 续传。模型路径使用官方提供的 TorchScript 权重。

- [COIL-100 官方 ZIP](https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip)
- [SSCD 官方 TorchScript 权重](https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt)

如果 `python3 -m venv` 报缺少 `ensurepip`，用服务器已有的 Conda 或 virtualenv 建一个 Python 3.10 环境，再用那个环境的解释器执行同样的 pip 和运行命令。

## 数据与实验口径

默认取互不重叠的物体组，校准集用 10 个参考物体和 5 个图库外物体，测试集用 20 个参考物体和 10 个图库外物体。测试集包含 60 个编辑副本查询、40 个同物体不同角度查询、20 个图库外物体查询。固定种子为 42。

每个参考物体的正例来自同一原图的 JPEG 重压缩、缩放和裁剪。COIL-100 的原图为 128×128 的转台照片，这组结果用于验证流程和小样本可分性。真实商品、街景或具身数据的结论应在实际场景重新测量。

有自己的照片时，使用下列目录结构。每个子文件夹只放一个场景或物体的独立拍摄照片，按文件名排序的首张作为原图，随后一至两张作为独立照片。不同子文件夹对应不同场景或物体。默认至少需要 45 组。

```text
data/photos/
  scene-001/
    01.jpg
    02.jpg
    03.jpg
  scene-002/
    01.jpg
    02.jpg
```

```bash
.venv/bin/python run_probe.py --photos data/photos --out results/probe-real
```

只有少量照片时，可加 `--calibration-groups 4 --test-groups 6 --top-k 3`，共需要 15 组。不同物体查询从未出现在当前图库的组中取图，由 SSCD 找到最相似的候选。

- **A** 用余弦相似度阈值。
- **B** 对每个 Top-K 候选做 SIFT＋RANSAC 复核。
- **C** 只对相似度落入校准区间的候选调用与 B 相同的复核。校准时允许相对 B 少检出 1 个正例，但不增加错误匹配。留出测试组用于检验这个取舍是否仍成立。

A、B 使用相同的校准负例接受率上限，默认 10%。模型最后每个查询返回一张候选或拒绝。报告分别记录错认副本来源和接收负例。批处理计时含 Top-K 检索和局部复核，图库 SIFT 和 SSCD 特征准备时间在 JSON 单列。复核次数与耗时对应本次查询组成。

## 下载结果

运行完成后下载 `results/probe-01.zip`，其中包含以下文件。

| 文件 | 内容 |
|---|---|
| `REPORT.md` | 三个方法的主要结果和批处理耗时 |
| `summary.json` | 阈值、每类错误数、候选召回上限、复核次数、各轮计时和环境版本 |
| `queries.csv` | 校准和测试查询的来源、真值和三个方法的预测 |
| `candidates.csv` | Top-K 候选、余弦相似度、几何内点、覆盖率、C 的复核状态 |
| `similarity.png`、`geometry.png` | 相似度分布和复核区间内的几何证据 |

先看 B 相对 A 是否在少误报的同时保住了副本召回，再看 C 相对 B 的质量与耗时。如果 B 对同物体重拍的误报仍然较高，报告这一限制，并用真实数据核查后再决定是否把局部复核作为主线。

数据和模型来源见 [Columbia COIL-100](https://www1.cs.columbia.edu/CAVE/software/softlib/coil-100.php) 与 [Meta SSCD](https://github.com/facebookresearch/sscd-copy-detection)。
