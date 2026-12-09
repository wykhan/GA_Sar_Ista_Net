"""Cylindrical acquisition of the inherited discrete angular-spectrum field.

The target remains an x/z plane, not a 3-D volume. A vertical effective
phase-centre array sweeps an arc in x/y. Both geometries use the SAME legacy
dispersion, propagation sign, spectral gain and Cartesian target basis.
No planar RMA inverse is claimed for the curved acquisition.
"""

import math

import torch

from .physics import NearFieldOperator


class CylindricalOperator(NearFieldOperator):
    """Evaluate each plane wave at (R sin(theta), d+R(cos(theta)-1), z).

    theta=s/R, s being the uniformly sampled horizontal arc length. The
    central phase centre and standoff match the planar acquisition exactly.
    The cylinder axis is at y=d-R; radius and central standoff are distinct.
    A is a discrete angular-spectrum model (the inherited RM approximation),
    not a full FMCW or bistatic MIMO forward model. Arrays are [B,Z,X].
    """

    def __init__(self, *args, radius_m=0.6, **kwargs):
        super().__init__(*args, **kwargs)
        self.radius_m = float(radius_m)
        if self.radius_m <= 0 or math.isnan(self.radius_m):
            raise ValueError("radius_m must be positive (inf gives the planar limit)")
        n = self.grid_size
        nz, nx = self.physical_shape
        device, dtype = self.phi.device, self.phi.dtype
        s = (torch.arange(nx, device=device, dtype=torch.float64) - (nx - 1) / 2) * self.dx_m
        if math.isinf(self.radius_m):
            horizontal, sag = s, torch.zeros_like(s)
        else:
            if float(s.abs().max() / self.radius_m) >= math.pi / 2:
                raise ValueError("this exploration requires a front-facing partial cylinder")
            horizontal = self.radius_m * torch.sin(s / self.radius_m)
            # Stable small-curvature expression for R*(cos(theta)-1).
            sag = -2 * self.radius_m * torch.sin(s / self.radius_m / 2).square()
        if float((self.range_m + sag).min()) <= 0:
            raise ValueError("aperture must remain in front of the target plane")
        zs, xs = self.support_slices()
        centre_index = xs.start + (nx - 1) / 2
        sample_indices = centre_index + horizontal / self.dx_m
        frequency = kwargs.get("frequency_hz", args[3] if len(args) > 3 else 78.8e9)
        k = 2 * math.pi * float(frequency) / 299792458.0
        kx = torch.linspace(-math.pi / self.dx_m, math.pi / self.dx_m, n, device=device, dtype=torch.float64)
        kz = torch.linspace(-math.pi / self.dz_m, math.pi / self.dz_m, n, device=device, dtype=torch.float64)
        ky = torch.fft.fftshift(((2 * k) ** 2 - kz[:, None] ** 2 - kx[None, :] ** 2).clamp_min(0).sqrt())
        # Legacy propagation uses inclusive linspace; evaluation uses the
        # actual discrete Fourier basis. This preserves the source operator
        # EXACTLY at infinite radius, including its sampling convention.
        omega_x = 2 * math.pi * torch.fft.fftfreq(n, device=device, dtype=torch.float64)
        kernel = torch.empty(n, nx, n, device=device, dtype=dtype)
        for start in range(0, n, 16):
            stop = min(start + 16, n)
            phase = ky[start:stop, None, :] * sag[None, :, None]
            phase = phase + sample_indices[None, :, None] * omega_x[None, None, :]
            kernel[start:stop] = (torch.exp(1j * phase) * self.phi[start:stop, None, :] / math.sqrt(n)).to(dtype)
        self.register_buffer("kernel", kernel)
        self.register_buffer("arc_length_positions_m", s)
        self.register_buffer("horizontal_positions_m", horizontal)
        self.register_buffer("standoffs_m", self.range_m + sag)
        self.register_buffer("legacy_lipschitz_bound", self.lipschitz_bound.clone())
        # Schur bound on every kz block, before the contractive z crop.
        amplitude = self.phi.abs()
        bound = (nx / n * amplitude.sum(-1) * amplitude.amax(-1)).amax()
        self.register_buffer("certified_lipschitz_bound", bound)
        self.lipschitz_bound = bound.clone()

    def forward(self, image):
        self._check(image)
        spectrum = torch.fft.fft2(image, norm="ortho")
        mixed = torch.einsum("bzk,zmk->bzm", spectrum, self.kernel)
        field = torch.fft.ifft(mixed, dim=-2, norm="ortho")
        zs, _ = self.support_slices()
        return self.pad(field[..., zs, :])

    def adjoint(self, measurement):
        self._check(measurement)
        _, xs = self.support_slices()
        mixed = torch.fft.fft(measurement[..., :, xs] * self.mask[:, xs], dim=-2, norm="ortho")
        spectrum = torch.einsum("bzm,zmk->bzk", mixed, self.kernel.conj())
        return torch.fft.ifft2(spectrum, norm="ortho")

    def rma(self, encoded_measurement):
        raise NotImplementedError("planar RMA is not an inverse for cylindrical acquisition; use matched adjoint/ISTA")


@torch.no_grad()
def estimate_spectral_norm(operator, iterations=100, seed=9137, tolerance=2e-6):
    """Power iteration for lambda_max(A^H A), NOT a certified upper bound.

    A second start/convergence trace is used in the experiment. Keeping the
    estimate distinct from the legacy bound avoids changing source steps.
    """
    generator = torch.Generator(device=operator.phi.device).manual_seed(seed)
    shape = (1, operator.grid_size, operator.grid_size)
    real_dtype = operator.phi.real.dtype
    x = torch.complex(
        torch.randn(shape, generator=generator, device=operator.phi.device, dtype=real_dtype),
        torch.randn(shape, generator=generator, device=operator.phi.device, dtype=real_dtype),
    )
    x /= x.norm()
    trace = []
    for _ in range(iterations):
        normal = operator.adjoint(operator(x))
        value = float((x.conj() * normal).sum().real)
        residual = float((normal - value * x).norm() / normal.norm())
        trace.append({"rayleigh_quotient": value, "relative_eigen_residual": residual})
        x = normal / normal.norm()
        if len(trace) > 10 and residual < tolerance:
            break
    return {"lambda_max_estimate": trace[-1]["rayleigh_quotient"], "iterations": len(trace), "trace": trace}
