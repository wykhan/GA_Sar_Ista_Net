"""SAP ISTA-Net topology migrated to complex 2D radar images.

Derived from the MIT-licensed pytorch-sap-ista-net notebook.
License and provenance: third_party/NOTICE.md.
Each phase keeps analysis Conv/ReLU/Conv, soft threshold, synthesis
Conv/ReLU/Conv, and an unthresholded symmetry residual. There is no extra
ISTA-Net+ skip connection. See README.md for the
declared step, initialization and loss-scaling adaptations.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class FeatureTransform(nn.Module):
    """实数特征变换：Conv2d → ReLU → Conv2d，不额外加输出残差。"""

    def __init__(self, in_channels, out_channels, features=32, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, features, kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv2d(features, out_channels, kernel_size, padding=kernel_size // 2)

    def forward(self, value):
        return self.conv2(F.relu(self.conv1(value)))


class ISTAPhase2D(nn.Module):
    """一个展开阶段；各阶段独立学习卷积、步长和阈值。"""

    def __init__(
        self,
        features=32,
        kernel_size=3,
        threshold_init=0.01,
        step_fraction_init=0.5,
        initialization="identity_perturbed",
    ):
        super().__init__()
        if features < 4 or kernel_size % 2 != 1:
            raise ValueError("at least four features and an odd kernel size required")
        if not 0 < step_fraction_init < 2 or threshold_init <= 0:
            raise ValueError("positive threshold and step fraction in (0,2) required")
        self.step_logit = nn.Parameter(
            torch.tensor(math.log(step_fraction_init / (2 - step_fraction_init)))
        )
        self.log_threshold = nn.Parameter(torch.tensor(math.log(math.expm1(threshold_init))))
        self.analysis = FeatureTransform(2, features, features, kernel_size)
        self.synthesis = FeatureTransform(features, 2, features, kernel_size)
        if initialization == "identity_perturbed":
            center = kernel_size // 2
            with torch.no_grad():
                for layer in (
                    self.analysis.conv1,
                    self.analysis.conv2,
                    self.synthesis.conv1,
                    self.synthesis.conv2,
                ):
                    layer.weight.normal_(0, 0.001)
                    layer.bias.zero_()
                for channel in range(2):
                    for sign_index, sign in enumerate((1.0, -1.0)):
                        feature = 2 * channel + sign_index
                        self.analysis.conv1.weight[feature, channel, center, center] += sign
                        self.analysis.conv2.weight[feature, feature, center, center] += 1
                        self.synthesis.conv1.weight[feature, feature, center, center] += 1
                        self.synthesis.conv2.weight[channel, feature, center, center] += sign
        elif initialization != "pytorch_default":
            raise ValueError("unknown initialization")

    def forward(self, image, measurement, operator, return_symmetry=False):
        """输入/输出均为 complex [B,Z,X]；卷积内部为 real [B,2,Z,X]。"""
        # L 是 ||A||² 的上界；此步长界不等于整个非线性网络的收敛保证。
        step = 2 * torch.sigmoid(self.step_logit) / operator.lipschitz_bound
        rough = image + step * operator.adjoint(measurement - operator(image))
        # 通道 0/1 分别为实部/虚部；不能将 abs(image) 作为网络输入。
        channels = torch.stack((rough.real, rough.imag), dim=1)
        features = self.analysis(channels)
        # 阈值作用在实数特征上，softplus 确保学习阈值为正。
        shrunk = features.sign() * F.relu(features.abs() - F.softplus(self.log_threshold))
        output = self.synthesis(shrunk)
        prediction = torch.complex(output[:, 0], output[:, 1])
        symmetry = self.synthesis(features) - channels if return_symmetry else None
        return prediction, symmetry


class ISTANet2D(nn.Module):
    """默认 9 个阶段、32 特征、3×3 卷积，共 177,156 个参数。

    使用真实伴随初始化 x₀=Aᴴy。保持属性名不变以直接读取原有权重。
    """

    def __init__(
        self,
        phases=9,
        features=32,
        kernel_size=3,
        threshold_init=0.01,
        step_fraction_init=0.5,
        initialization="identity_perturbed",
    ):
        super().__init__()
        if phases < 1:
            raise ValueError("phases 必须为正")
        self.phases = nn.ModuleList(
            [
                ISTAPhase2D(
                    features,
                    kernel_size,
                    threshold_init,
                    step_fraction_init,
                    initialization,
                )
                for _ in range(phases)
            ]
        )

    def forward(self, measurement, operator, return_symmetry=False):
        if measurement.ndim != 3:
            raise ValueError("expected complex [batch,z,x] measurement")
        image = operator.adjoint(measurement)
        errors = []
        for phase in self.phases:
            image, error = phase(image, measurement, operator, return_symmetry)
            if return_symmetry:
                errors.append(error)
        return (image, errors) if return_symmetry else image

    def learned_parameters(self):
        return {
            "step_fractions": [
                float(2 * torch.sigmoid(p.step_logit).detach().cpu()) for p in self.phases
            ],
            "thresholds": [float(F.softplus(p.log_threshold).detach().cpu()) for p in self.phases],
        }


def supervised_loss(prediction, target, symmetry, symmetry_weight=0.001):
    """逐场景复数 NMSE + λ·平均对称损失；target 为已知复数标签。

    对称项是无阈值的 synthesis(analysis(rough))-rough，按标签能量归一化。
    返回总损失、重建项、对称项，三者均可微。
    """
    energy = target.abs().square().mean(dim=(-2, -1)).clamp_min(1e-12)
    reconstruction = ((prediction - target).abs().square().mean(dim=(-2, -1)) / energy).mean()
    constraint = torch.stack([e.square().mean(dim=(1, 2, 3)) for e in symmetry]).mean(dim=0)
    constraint = (constraint / energy).mean()
    return reconstruction + symmetry_weight * constraint, reconstruction, constraint
