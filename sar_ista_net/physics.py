"""Accepted 3DRIED RM slice model with a true masked Hilbert adjoint.

The inclusive spatial-frequency grid, fftshift and range sign reproduce the
local 3DRIED reference. RMS spectral scaling multiplies BOTH A and data.
The inverse/RMA kernel is kept separate from A^H.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class NearFieldOperator(nn.Module):
    """距离切片近场算子 A=M·IFFT(φ·FFT(x))，长度单位为米。

    M 为完整物理孔径的中心补零掩码；Aᴴ 使用共轭核，RMA 使用逆核。
    默认物理回波 [200,407]，图像和编码测量 [512,512]。
    """

    def __init__(
        self,
        grid_size=512,
        physical_shape=(200, 407),
        range_m=0.6143103952815643,
        frequency_hz=78.8e9,
        dx_m=0.001,
        dz_m=0.002,
        dtype=torch.complex64,
        device="cpu",
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.physical_shape = tuple(int(v) for v in physical_shape)
        self.range_m = float(range_m)
        self.dx_m, self.dz_m = float(dx_m), float(dz_m)
        if min(self.physical_shape) < 1 or max(self.physical_shape) > self.grid_size:
            raise ValueError("physical aperture must fit the reconstruction grid")
        if dtype not in (torch.complex64, torch.complex128):
            raise TypeError("complex64 or complex128 required")
        if range_m <= 0 or frequency_hz <= 0 or dx_m <= 0 or dz_m <= 0:
            raise ValueError("距离、频率和采样间隔必须为正")
        # float64 几何保留原参考的相位精度，最后才转换 complex64。
        k = 2 * math.pi * float(frequency_hz) / 299792458.0
        kx = torch.linspace(
            -math.pi / dx_m,
            math.pi / dx_m,
            self.grid_size,
            dtype=torch.float64,
            device=device,
        )
        kz = torch.linspace(
            -math.pi / dz_m,
            math.pi / dz_m,
            self.grid_size,
            dtype=torch.float64,
            device=device,
        )[:, None]
        radial = (2 * k) ** 2 - kx[None, :] ** 2 - kz**2
        ky = radial.clamp_min(0).sqrt()
        valid = (radial >= 0) & (ky > 1e-12)
        safe = torch.where(valid, ky, torch.ones_like(ky))
        phi = torch.fft.fftshift(
            torch.where(valid, torch.exp(1j * ky * self.range_m) / safe, torch.zeros_like(ky))
        ).to(dtype)
        inverse = torch.fft.fftshift(
            torch.where(valid, ky * torch.exp(-1j * ky * self.range_m), torch.zeros_like(ky))
        ).to(dtype)
        gain = phi.abs().square().mean().sqrt().reciprocal()
        mask = torch.zeros(self.grid_size, self.grid_size, dtype=torch.bool, device=device)
        zs, xs = self.support_slices()
        mask[zs, xs] = True
        self.register_buffer("mask", mask)
        self.register_buffer("gain", gain)
        self.register_buffer("phi", phi * gain)
        self.register_buffer("inverse_phi", inverse / gain)
        self.register_buffer("lipschitz_bound", self.phi.abs().square().max())

    def support_slices(self):
        nz, nx = self.physical_shape
        z, x = (self.grid_size - nz) // 2, (self.grid_size - nx) // 2
        return slice(z, z + nz), slice(x, x + nx)

    def pad(self, physical):
        if tuple(physical.shape[-2:]) != self.physical_shape:
            raise ValueError("unexpected physical-aperture shape")
        nz, nx = self.physical_shape
        z, x = (self.grid_size - nz) // 2, (self.grid_size - nx) // 2
        return F.pad(physical, (x, self.grid_size - nx - x, z, self.grid_size - nz - z))

    def crop(self, value):
        self._check(value)
        zs, xs = self.support_slices()
        return value[..., zs, xs]

    def _check(self, value):
        if not torch.is_complex(value) or tuple(value.shape[-2:]) != (
            self.grid_size,
            self.grid_size,
        ):
            raise ValueError("expected a complex [..., grid_size, grid_size] tensor")

    def _apply_spectrum(self, value, multiplier):
        self._check(value)
        return torch.fft.ifft2(torch.fft.fft2(value, norm="ortho") * multiplier, norm="ortho")

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """复数图像 → 编码测量；未观测孔径上的元素为零。"""
        return self.mask * self._apply_spectrum(image, self.phi)

    def adjoint(self, measurement: torch.Tensor) -> torch.Tensor:
        """真正的 Hilbert 伴随 Aᴴ，用于数据一致性梯度。"""
        return self._apply_spectrum(self.mask * measurement, self.phi.conj())

    def encode_raw_echo(self, physical_echo: torch.Tensor) -> torch.Tensor:
        """对距离 FFT 后的物理回波补零并乘固定 gain；不做样本归一化。"""
        return self.gain * self.pad(physical_echo)

    def rma(self, encoded_measurement: torch.Tensor) -> torch.Tensor:
        """基线 RMA；逆核与 Aᴴ 的共轭核具有不同幅度。"""
        return self._apply_spectrum(self.mask * encoded_measurement, self.inverse_phi)

    def normalization_scale(self, measurement):
        # Uses only measured input. A positive real scalar preserves phase.
        return self.adjoint(measurement).abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


def complex_soft_threshold(value, threshold):
    magnitude = value.abs()
    return (
        value
        * (magnitude - threshold).clamp_min(0)
        / magnitude.clamp_min(torch.finfo(magnitude.dtype).tiny)
    )


@torch.no_grad()
def classical_ista(measurement, operator, iterations=200, lambda_relative=0.01):
    """固定参数 ISTA 基线；200 次迭代不代表已求得最优解。

    对复数像素幅值做软阈值，保留相位；与网络共用 A/Aᴴ 和输入尺度。
    """
    image = operator.adjoint(measurement)
    lam = lambda_relative * image.abs().amax(dim=(-2, -1), keepdim=True)
    step = operator.lipschitz_bound.reciprocal()
    for _ in range(iterations):
        image = complex_soft_threshold(
            image + step * operator.adjoint(measurement - operator(image)), step * lam
        )
    return image
