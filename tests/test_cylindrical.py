import math
import unittest

import torch

from sar_ista_net.cylindrical import CylindricalOperator, estimate_spectral_norm
from sar_ista_net.physics import NearFieldOperator


class CylindricalPhysicsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(38)

    def test_planar_limit_matches_original_forward_and_adjoint(self):
        flat = NearFieldOperator(16, (10, 13), dtype=torch.complex128)
        curved = CylindricalOperator(16, (10, 13), radius_m=math.inf, dtype=torch.complex128)
        x = torch.randn(2, 16, 16, dtype=torch.complex128)
        y = torch.randn_like(x)
        torch.testing.assert_close(curved(x), flat(x), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(curved.adjoint(y), flat.adjoint(y), rtol=1e-12, atol=1e-12)

    def test_dense_adjoint_gradient_and_norm(self):
        op = CylindricalOperator(8, (6, 7), radius_m=0.6, dtype=torch.complex128)
        basis = torch.eye(64, dtype=torch.complex128).reshape(64, 8, 8)
        dense = op(basis).reshape(64, 64).T
        x = torch.randn(2, 8, 8, dtype=torch.complex128, requires_grad=True)
        y = torch.randn_like(x) * op.mask
        expected = (dense.conj().T @ y.reshape(2, 64).T).T.reshape_as(y)
        torch.testing.assert_close(op.adjoint(y), expected, rtol=1e-12, atol=1e-12)
        (0.5 * (op(x) - y).abs().square().sum()).backward()
        torch.testing.assert_close(x.grad, op.adjoint(op(x.detach()) - y), rtol=1e-12, atol=1e-12)
        exact = float(torch.linalg.svdvals(dense)[0].square())
        estimate = estimate_spectral_norm(op, iterations=500, tolerance=1e-10)
        self.assertLess(abs(estimate["lambda_max_estimate"] / exact - 1), 1e-6)
        self.assertGreaterEqual(float(op.certified_lipschitz_bound), exact)

    def test_plane_wave_phase_at_physical_positions(self):
        # A single angular-spectrum plane wave must acquire the phase given
        # independently by its physical horizontal position and standoff.
        op = CylindricalOperator(32, (24, 27), radius_m=0.6, dtype=torch.complex128)
        spectrum = torch.zeros(1, 32, 32, dtype=torch.complex128)
        iz, ix = 3, 5
        spectrum[0, iz, ix] = 1
        image = torch.fft.ifft2(spectrum, norm="ortho")
        curved = op.crop(op(image))[0]
        flat = NearFieldOperator(32, (24, 27), dtype=torch.complex128)
        planar = flat.crop(flat(image))[0]
        omega = 2 * math.pi * torch.fft.fftfreq(32, dtype=torch.float64)[ix] / op.dx_m
        k = 2 * math.pi * 78.8e9 / 299792458.0
        kkx = torch.fft.fftshift(torch.linspace(-math.pi / op.dx_m, math.pi / op.dx_m, 32, dtype=torch.float64))[ix]
        kkz = torch.fft.fftshift(torch.linspace(-math.pi / op.dz_m, math.pi / op.dz_m, 32, dtype=torch.float64))[iz]
        ky = ((2 * k) ** 2 - float(kkx) ** 2 - float(kkz) ** 2) ** 0.5
        extra_phase = omega * (op.horizontal_positions_m - op.arc_length_positions_m)
        extra_phase += ky * (op.standoffs_m - op.range_m)
        torch.testing.assert_close(curved / planar, torch.exp(1j * extra_phase)[None].expand_as(curved), rtol=2e-7, atol=2e-7)


if __name__ == "__main__":
    unittest.main()
