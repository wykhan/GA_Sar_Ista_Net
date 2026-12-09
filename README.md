# GA_Sar_Ista_Net

基于 [sar-ista-net](https://github.com/wykhan/sar-ista-net) 的二维跨观测几何探索项目，
完整继承源版本 `7a5216b` 的代码、权重、许可证及 Git 历史。
研究竖直等效相位中心阵列分别沿水平直线/圆弧运动形成的平面/柱面孔径，
首轮柱面半径0.6 m，采样200×407，目标仍为512×512二维平面。

- [实验协议、E1/E2定义与复现命令](EXPERIMENT_PROTOCOL.md)
- [科研实验报告、逐场景数据和对比图表](reports/geometry_exploration/report.md)
- [下一阶段设计：视角覆盖、有限场景物理核及最小对照](NEXT_STAGE_PROTOCOL.md)
- 新增入口：`geometry_audit.py`、`run_geometry_experiment.py`、`geometry_diagnostics.py`、
  `summarize_geometry_experiment.py`；继承的网络实现和原发布权重保持不变。
- 一键复现：`python reproduce_geometry.py --device cuda:0 --output outputs/reproduction`。

柱面采用原离散角谱模型的几何延拓及真正伴随，代表有限角度柱面片段；
没有新增实际多基地MIMO、完整人体/360°扫描或三维宽带成像。以下保留原二维项目的使用说明。

独立的二维近场雷达复数成像项目：有标签仿真训练、原始回波推理，以及
RMA / ISTA / ISTA-Net 统一评测。运行不依赖旧 SAP-ISTA-Net 或 3DRIED-Unfolding 工作区。

这里是已验证实验的二维适配，包含原训练权重；没有实现原 SAP 论文的完整合成孔径融合及多 Rx 分支。
物理模型为按距离单元的 RM 模型，并非完整宽带 FMCW 三维前向模型。

## 项目结构

```text
sar-ista-net/
├── train.py              # 有标签仿真生成、训练、验证与 checkpoint 选择
├── infer.py              # 原始 MAT / 距离聚焦回波 → 复数切片与 MIP
├── evaluate.py           # 有标签仿真、已保存图像、批量 Hammer 指标评测
├── sar_ista_net/
│   ├── model.py          # 展开网络、实虚通道与监督损失
│   ├── physics.py        # A、真正的 Aᴴ、RMA 逆核和传统 ISTA
│   ├── data.py           # 确定性复数真值、噪声和数据划分
│   ├── raw_io.py         # MATLAB v7.3 / HDF5 单 Rx 回波读取
│   ├── pipeline.py       # 预处理、尺度编码、冻结推理和结果归档
│   ├── metrics.py        # 重建误差、残差、图像熵和对比度
│   ├── runtime.py        # 配置、设备、权重和运行追溯
│   └── plotting.py       # 共用峰值标尺的 dB 显示
├── configs/              # train.yaml、capture.yaml、smoke.yaml
├── pretrained/           # 原权重和 SHA256 清单
├── tests/                # 物理/训练/指标/入口/原实现数值回归
├── reports/              # 原训练、测试、Hammer 结果和本次导出验证
├── third_party/          # 原 MIT 许可证及来源说明
├── requirements.txt     # 固定版本的直接运行依赖
└── environment.yml       # ComplexValue 环境定义
```

三个入口共用模型与物理模块，避免复制网络实现。注释说明张量形状、单位、实虚通道和归一化含义。

## 环境与安装

验证环境：Linux、Python **3.8.17**、conda **ComplexValue**、RTX 4090，PyTorch CUDA 构建 **11.8**。

| 必要第三方库 | 版本 | 用途 |
|---|---|---|
| torch | 2.0.1+cu118 | GPU、复数 FFT、卷积、自动梯度 |
| numpy | 1.23.5 | 数据生成、距离 FFT、数组归档 |
| matplotlib | 3.7.2 | 结果图 |
| h5py | 3.11.0 | MATLAB v7.3 数据 |
| PyYAML | 6.0.1 | 配置 |

不需要 scipy、torchvision 或 notebook。测试使用标准库 unittest。

```bash
git clone --branch main https://github.com/wykhan/GA_Sar_Ista_Net.git
cd GA_Sar_Ista_Net
conda activate ComplexValue
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

已有相同版本的 ComplexValue 可直接运行，无须重新安装。新建环境时，在项目根目录执行
`conda env create -f environment.yml`。所有命令采用源码目录运行方式，在项目根目录执行。
各入口支持 `--device cpu`；完整 512×512 训练建议 GPU。驱动须兼容 CUDA 11.8。

## 网络、物理与尺度

默认网络为 **9 阶段、32 特征、3×3 卷积，177,156 参数**，各阶段不共享参数。
每阶段使用数据一致性梯度、Conv/ReLU/Conv 分析、特征软阈值和独立合成变换。
没有添加 ISTA-Net+ 的输出残差连接。

```text
A(x)  = M · IFFT2(phi · FFT2(x))
Aᴴ(y) = IFFT2(conj(phi) · FFT2(M · y))
x₀    = Aᴴ(y)
rₖ    = xₖ + stepₖ · Aᴴ(y − A(xₖ))
xₖ₊₁  = synthesisₖ(soft_threshold(analysisₖ([Re(rₖ), Im(rₖ)])))
```

传播核为 exp(+j·ky·range)/ky，传播支持外置零，保留 3DRIED inclusive linspace / fftshift 约定。
固定 RMS 频谱增益 g 同时用于 A 和测量。Aᴴ 是共轭核伴随，RMA 使用不同幅度的逆核。
学习步长 `2*sigmoid(step_logit)/L`，阈值 softplus 为正；步长界不保证整个非线性网络收敛。

轴统一为 **[batch,z,x]**，内部卷积通道为 **[实部,虚部]**。
物理孔径 200×407，图像 512×512，dx=1 mm、dz=2 mm、中心频率 78.8 GHz。
x/z 平移分别为 -0.05/0.12 m，训练距离 **0.6143103952815643 m**。

```text
encoded_measurement = g * centered_pad(physical_range_echo)
scale              = max(abs(Aᴴ(encoded_measurement)))
network_input      = encoded_measurement / scale
training_label     = known_complex_truth / scale
physical_image     = network_output * scale
```

scale 是仅由输入决定的正实数，不拟合输出增益/相位。
多距离切片先恢复各自原尺度，再计算 MIP，不能对分别归一化的切片直接取最大值。

## 训练：train.py

```bash
python train.py --config configs/train.yaml --device cuda:0 --output outputs/train_run1
```

默认 train/validation/test 为 384/64/96，种子互异固定。已知复数真值包含点、线段和块状目标；
经 A 生成回波，仅物理孔径上加 15–30 dB 复高斯噪声。
**训练需要标签，标签由仿真生成，不需要真实 Hammer 反射率标签。**

损失为逐场景复数 NMSE + 0.001×按标签能量归一化的平均对称项。
对称项是不经过阈值的 `synthesis(analysis(rₖ))-rₖ`。
Adam 1e-4、batch2、最多30轮，验证集连续8轮无改善停止。
只按验证集复数 NMSE 选 checkpoint；训练不生成测试集，不读取实测数据。

输出：`best.pt`、配置/环境、源码快照与散列、数据归档、划分清单、梯度检查、history.csv 和摘要。
已有非空输出目录会报错。训练新模型不改写 `pretrained/ista_net_2d.pt`。

快速检查流程（小网格/小网络，不代表正式成像结果）：

```bash
python train.py --config configs/smoke.yaml --device cpu --output outputs/smoke_train
python evaluate.py synthetic --checkpoint outputs/smoke_train/best.pt \
  --device cpu --count 3 --output outputs/smoke_test
```

## 原始回波推理：infer.py

```bash
python infer.py --input '/data/3DRIED/Hammer/Hammer (1)/output_rawdata.mat' \
  --bins 17 --device cuda:0 --output outputs/hammer1_bin17

python infer.py --input '/data/3DRIED/Hammer/Hammer (2)/output_rawdata.mat' \
  --bins 12 13 14 15 16 17 18 19 20 21 22 23 24 --output outputs/hammer2_mip
```

默认使用发布权重，同时运行 rma / ista / ista_net；仅网络可加 `--methods ista_net`。
ISTA 默认200次、相对阈值0.01。修改基线参数时须在实验报告中说明。

MAT 适配器读取 Rx1、完整孔径、43样本运动修正、蛇形修正，沿快时间做**复数 FFT**。
Python Rx0 对应 MATLAB Rx1；输入帧数、布局和关键 RF 参数会检查。
`--bins` 是 MATLAB 一基距离单元，数组取 bin-1，距离公式仍沿用 demo：
`c/2 * (bin * fs / (slope * Nfft) - instrument_delay)`。
不要把公式中的 bin 改为 bin-1，否则无法复现当前物理配置。

自有输入也支持 `.npy` 或带 `echo` 字段的 `.npz`：

- 必须是完成距离 FFT、尚未乘 g 或归一化的复数物理回波。
- 单距离 `[200,407]`，多距离 `[Nbin,200,407]`，顺序对应 `--bins`。
- NPY/NPZ 也使用 `capture.yaml` 的距离公式；其他雷达需明确适配物理配置。
- 训练归档 `datasets/*.npz` 已编码/归一化，不能直接当作上述物理输入。

`images.npz` 保留原尺度复数图像 `[Nbin,512,512]`、物理 echo、matlab_bins、ranges_m、scales、
x_m、z_m 和 JSON 元数据。PNG 仅显示幅值 dB，各方法共用参考峰值。
训练深度对应 bin17，其他深度属于冻结权重迁移测试。

## 评测：evaluate.py

```bash
# checkpoint 默认配置的96个独立有标签仿真场景
python evaluate.py synthetic --device cuda:0 --output outputs/synthetic_test

# 评测已保存的推理结果，不改参数
python evaluate.py images --input outputs/hammer1_bin17/images.npz \
  --device cuda:0 --output outputs/hammer1_metrics

# 固定 bins12–24，批量完整采集与 MIP
python evaluate.py hammer --data-root /data/3DRIED/Hammer \
  --cases 1 2 3 4 --device cuda:0 --output outputs/hammer_stability
```

`images` 模式可增加 `--truth truth.npy`，要求原尺度、同形的真实复数反射率。
真实 Hammer 没有该真值，RMA 或照片不能作为真实复数标签。
默认 ROI x/z 均为 [-0.25,0.25] m，补充完整网格指标。
Hammer3 仅77,853帧，少于完整协议81,443帧，会记录跳过，不补零冒充完整孔径。

| 指标 | 定义 |
|---|---|
| 复数 NMSE | Σabs(x̂−x)²/Σabs(x)²，有复数真值时报告 |
| 幅值 NMSE | Σ(abs(x̂)−abs(x))²/Σabs(x)²，有真值时报告 |
| 回波相对残差 | ‖A(x̂)−y‖₂/‖y‖₂ |
| 能量图像熵 | p=abs(x̂)²/Σabs(x̂)²，H=−Σp ln p，单位 nats |
| 强度对比度 | C=sqrt(NΣp²−1)=std(abs(x̂)²)/mean(abs(x̂)²) |
| 其他 | 归一化熵、exp(H)、最高1%能量占比、对RMA的幅值余弦及能量比 |

熵/对比度参考3DRIED Eq.25/26，并明确采用单位能量解释；不声称绝对数值复现原论文表格。
使用未裁剪线性数组打分，零能量图像拒绝打分。有标签误差和回波残差使用完整复数场；
ROI 仅作用于集中度/结构代理。MIP 没有单个对应复数回波，因此不报告 MIP 回波残差。
低熵、高对比度仅说明能量集中，不能独立证明反射率更准确；RMA 结构指标明确为代理。
输出 CSV + JSON，不使用显示图片计算指标。

## 已有权重与结果

原样保留第29轮验证最优 checkpoint，没有再训练或重新选择。
`pretrained/manifest.json` 包含文件和参数散列：

```text
checkpoint SHA256:
6941458c924ca4a37d0914767e1e387f2f62d1bc5646c02726fbc873626774f2
model-state SHA256（按参数名排序的原始字节）:
1dd061770c237e6707590dd42c3d948d4514fca5313dc983e7fcc3692d42c636
```

原 checkpoint 含旧运行的历史路径元数据；新项目不使用这些路径定位输入/输出。
只使用网络/几何/仿真配置与参数。`torch.load` 只应加载可信来源的 checkpoint。

原独立96场景平均复数NMSE：RMA **0.32883**，ISTA200 **0.70427**，ISTA-Net **0.09558**。
Hammer1/2/4 固定bin17的熵/对比度均改善；固定bins12–24的MIP仅2/3改善，Hammer1 MIP变差。
详情见 [reports](reports/)，包括原训练记录、测试摘要、逐切片指标和本次导出验证记录。

## 来源和许可

保留原参考实现的 [MIT许可证](LICENSE) 和[第三方说明](third_party/NOTICE.md)。
物理/数据/指标背景：[3DRIED](https://doi.org/10.3390/rs13173366)；
网络背景：[ISTA-Net, CVPR2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhang_ISTA-Net_Interpretable_Optimization-Inspired_CVPR_2018_paper.pdf)；
拓扑参考：[pytorch-sap-ista-net](https://github.com/wykhan/pytorch-sap-ista-net)。
原始MAT、论文PDF和大型仿真训练集不随代码分发。
