import unittest

import torch

from sar_ista_net.geometry_experiment import fista, step_denominator, ScaledOperator, normalized_operator_prediction
from sar_ista_net.model import ISTANet2D
from sar_ista_net.physics import NearFieldOperator


class ExperimentMechanismTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(29)

    def test_step_compensation_cancels_pure_operator_gain_in_gradient(self):
        op = NearFieldOperator(16, (12, 13))
        x, y = [torch.randn(1, 16, 16, dtype=torch.complex64) for _ in range(2)]
        gain, step = 3.5, 0.03
        original = x - step * op.adjoint(op(x) - y)
        compensated = x - (step / gain**2) * gain * op.adjoint(gain * op(x) - gain * y)
        torch.testing.assert_close(compensated, original, rtol=2e-6, atol=2e-6)
        # No claim of whole-network invariance: initialization and sample
        # normalization have their own scale dependence.

    def test_fista_backtracking_and_step_context_restoration(self):
        op = NearFieldOperator(16, (12, 13))
        x = torch.zeros(1, 16, 16, dtype=torch.complex64)
        x[0, 7, 8], x[0, 10, 4] = 1 + 0.5j, 0.3 - 0.1j
        y = op(x)
        prediction, trace = fista(y, op, 1e-4, 1e-5, iterations=250)
        self.assertGreater(trace["backtracks"], 0)
        self.assertLess(float((op(prediction) - y).norm() / y.norm()), 0.01)
        self.assertLess(trace["trace"][-1]["objective_mean"], trace["trace"][0]["objective_mean"])
        previous = op.lipschitz_bound.clone()
        with self.assertRaises(RuntimeError):
            with step_denominator(op, 7):
                self.assertEqual(float(op.lipschitz_bound), 7)
                raise RuntimeError("intentional")
        torch.testing.assert_close(op.lipschitz_bound, previous)

    def test_full_normalization_preserves_whole_network_under_pure_gain(self):
        op = NearFieldOperator(16, (12, 13))
        model = ISTANet2D(phases=2, features=4).eval()
        truth = torch.randn(1, 16, 16, dtype=torch.complex64)
        raw_y = op(truth)
        scale = op.normalization_scale(raw_y)
        with torch.no_grad():
            original_physical_image = model(raw_y / scale, op) * scale
            for gain in (0.5, 2.0):
                gain_operator = ScaledOperator(op, gain, float(op.lipschitz_bound))
                changed_scale = gain**2 * scale
                changed_pair = gain * raw_y / changed_scale
                normalized = normalized_operator_prediction(
                    model, changed_pair, gain_operator, float(op.lipschitz_bound), 1 / gain**2)
                torch.testing.assert_close(normalized * changed_scale, original_physical_image, rtol=2e-6, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
