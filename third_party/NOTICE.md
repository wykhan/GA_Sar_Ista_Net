# 来源与引用

二维模型的分析/阈值/合成拓扑改编自以下 MIT 许可实现：

- 仓库：https://github.com/wykhan/pytorch-sap-ista-net
- 固定版本：`d0b0ce48b2fb8309d6e2b3f9aea245dbe4b241ac`
- 原作者版权声明：Copyright (c) 2026 sheyda Asadi
- 原始完整许可证：[SAP_ISTA_NET_LICENSE](SAP_ISTA_NET_LICENSE)。

这里保留 Conv/ReLU/Conv、特征阈值、独立反变换和未阈值化的对称项，
将一维卷积迁移为二维卷积，并引入真正近场伴随、受约束步长和已记录初始化。
这是独立二维适配，未声称为原论文作者的官方实现或完整 SAP 多通道复现。

近场频谱和 MAT 读取约定来自此前已核验的本地 3DRIED-Unfolding 实验。
项目包含所需的独立 Python 适配器，运行不导入该旧项目。
物理背景、Hammer 数据与指标定义请引用：

- 3DRIED, *Remote Sensing* 2021, 13(17), 3366：
  https://doi.org/10.3390/rs13173366
- ISTA-Net, CVPR 2018：
  https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhang_ISTA-Net_Interpretable_Optimization-Inspired_CVPR_2018_paper.pdf
- SAP-ISTA-Net: Synthetic Aperture Processing Assisted ISTA Network for
  Multichannel Radar Forward-Looking Superresolution Imaging（用户提供论文）。

原始 MAT 数据和论文 PDF 不随代码分发；数据使用应遵守原数据发布条件。
