# 视觉近重复检测探针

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
