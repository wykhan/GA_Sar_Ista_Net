# 二维 SAR-ISTA-Net 跨观测几何探索：实验协议

本协议说明探索性实验的操作定义，不是预注册文件。基于 `wykhan/sar-ista-net`
的 `7a5216b6b5002aae82e60e160216751513e30425`，保留原网络及发布权重。

## 几何与物理边界

- 目标为原来的二维 Cartesian x/z 复数反射率平面，图像 512×512；不建立三维体素。
- 将竖直直线阵列等效为原框架的相位中心采样，竖直 200 点、间距 2 mm。
  阵列水平平移形成平面孔径；沿圆弧运动形成柱面孔径。
- 水平方向均 407 点、相邻**路径长度** 1 mm，总路径 0.406 m。
  柱面半径 0.6 m，因此扫描角 38.7701°，是有限角度柱面片段，不是完整 360° 安检扫描。
  固定的是路径长度与采样间距；圆弧的水平投影宽度为0.3982984 m，平面为0.406 m。
- 中央距离固定为原训练值 d=0.6143103952815643 m。令 s 为居中的路径坐标，
  柱面水平位置为 R sin(s/R)，距目标平面为 d+R[cos(s/R)−1]。
  因而柱轴 y=d−R=0.0143104 m；半径不冒充中心距离。
- 保留同一离散角谱、频率 78.8 GHz、频谱 RMS 增益、传播符号、传播支持和 FFT 约定。
  在每个柱面位置独立求值相同的平面波场，并实现它的真正离散伴随。
  R→∞ 时应回到原平面算子。旧平面 RMA 不能直接用于柱面。
- **没有建立实际 Tx/Rx 多基地 MIMO、天线方向图、遮挡、多径或宽带 FMCW 柱面仿真。**
  柱面阵列在此以等效相位中心建模；本实验结论属于继承的二维 RM/角谱近似。
  原频谱 inclusive-linspace 与 DFT 栅格的约定一并保留，不声称是精确自由空间 Green 算子。

## 数据、训练和对照

- 完全复用确定性场景生成器、384/64/96 的 train/validation/test 划分、原种子及
  points/segments/shapes；逐场景散列确认跨几何真值一致、划分之间无重叠。
- 两种几何使用相同噪声随机方向和 15–30 dB SNR，幅度分别按其无噪回波能量标定。
- 归一化仍为 s=max|Aᴴy|，同一个 s 同时除测量和复数标签。只由输入决定；
  图像恢复乘回 s，不拟合真值增益或相位。
- 冻结实验使用原第 29 轮权重。CNN、阈值、学习步长参数均不改变，并核对散列。
- 柱面独立训练：同一 9 阶段/32 特征/177156 参数网络，从原训练配置的随机初始化出发；
  Adam 1e-4、batch2、最多30轮、验证集8轮无改善停止；只按64个验证场景选择权重。
  为控制变量，训练分母保持原平面训练的数值 3799.286865234375，不用测试集调参。
- 正确几何下的传统参考采用复数 L1 FISTA，带二次回溯和动量重启；12个固定验证场景
  在 λ_relative∈{1e-4,1e-3,1e-2} 中选择，验证200步、测试400步。它是有记录的
  有限预算参考，不声称全局最优成像或已经达到迭代极限。另保留原平面 RMA/ISTA200 结果。

## E1/E2 的明确区别

原网络每阶段 τ_k=2 sigmoid(a_k)/D，原 D 是谱范数上界，并不等于实际 L=||AᴴA||₂。
因此本实验分别保留实际 L、原分母 D、以及曲面算子的保守 Schur 上界，避免混为一谈。

1. **E1 直接迁移**：全部学习参数与原 D 均冻结，只更换 A/Aᴴ；初始化仍为 Aᴴy。
2. **E2 步长补偿**：D_target=D_source×L_target/L_source，等价于
   τ_target=τ_source×L_source/L_target。保留训练时 τL 的标度；初始化和样本归一化不变。
3. **E2 完整尺度对照**：α=sqrt(L_source/L_target)，同时取 A'=αA、y'=αy；
   根据同一输入规则重新计算 s'=α²s。网络输入为原 y_net/α，输出乘 α² 后返回原图像单位，
   分母保持 D_source。这与步长补偿互为替代，**不叠加**，不改变 CNN。

L 用两次独立初始化的幂迭代估计，记录 Rayleigh 商和特征向量残差；最大3000次、
残差容差2e-6。估计值不是严格上界。传统 FISTA 的回溯负责保障每次二次下降条件。

补充数值正对照：对12个验证场景人为令 A,y 同乘0.5或2，反射率不变；
检查完整归一化是否恢复原网络的物理输出。它验证尺度处理实现，**不是额外几何实验**。
另在同样12个柱面验证场景故意保留旧平面A/Aᴴ，作为物理算子更换的负对照；不并入E1主比较。

## 指标和结论边界

主指标为原尺度等价的逐场景复数 NMSE，补充幅值 NMSE、复数回波相对残差、分类型统计、
共用真值峰值标尺的 dB 图。均由线性复数数组计算；不在显示图上打分。

按场景配对，在三种目标类型内分层重采样，固定种子20261209、20000次 bootstrap，
报告均值差及均值比的95%百分位区间。不是跨训练种子的置信区间，也不是安检人体总体推断。
只训练一个柱面对照种子，不能将其差异全部归因于几何耦合。
分类型另报告单项98.33%区间（对三个类别作Bonferroni处理），防止总平均掩盖类别差异。

另记录归一化正规算子作用差异和点扩散响应。即使存在非标量差异，也不能仅据此
把重建误差归因于 CNN；匹配训练、有限角度信息量、噪声和模型近似均需保留在解释中。

## 复现

```bash
conda activate ComplexValue
python -m unittest discover -s tests -v
python evaluate.py synthetic --device cuda:0 --output outputs/inherited_synthetic_test
python geometry_audit.py --device cuda:1 --iterations 3000 --output outputs/geometry_audit_refined
python train.py --config outputs/geometry_audit_refined/cylindrical_matched.yaml \
  --device cuda:0 --output outputs/cylindrical_matched
python run_geometry_experiment.py --device cuda:1 --audit outputs/geometry_audit_refined/audit.json \
  --output outputs/classical_and_frozen
python run_geometry_experiment.py --device cuda:1 --audit outputs/geometry_audit_refined/audit.json \
  --matched outputs/cylindrical_matched/best.pt --geometries cylindrical --output outputs/matched_geometry_test
python geometry_diagnostics.py --device cuda:1
python summarize_geometry_experiment.py --classical outputs/classical_and_frozen
```

输出目录必须为空；正式结果打包在 `reports/geometry_exploration/`，大数组在本地 `outputs/`，
可以用种子和配置重建。`pretrained/ista_net_2d.pt` 始终保持原文件不变。
