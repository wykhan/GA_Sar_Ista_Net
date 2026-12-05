import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sar_ista_net import NearFieldOperator, ISTANet2D, supervised_loss
from sar_ista_net.data import generate_scene, build_pairs


class NearFieldTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(20261205)

    def test_dense_adjoint_and_autograd_complex128(self):
        op = NearFieldOperator(8, (6, 7), dtype=torch.complex128)
        basis = torch.eye(64, dtype=torch.complex128).reshape(64, 8, 8)
        dense = op(basis).reshape(64, 64).T
        x = torch.randn(2, 8, 8, dtype=torch.complex128, requires_grad=True)
        y = torch.randn_like(x)
        expected = (dense.conj().T @ y.reshape(2, 64).T).T.reshape(2, 8, 8)
        torch.testing.assert_close(op.adjoint(y), expected, rtol=1e-12, atol=1e-12)
        (0.5 * (op(x) - y * op.mask).abs().square().sum()).backward()
        torch.testing.assert_close(
            x.grad, op.adjoint(op(x.detach()) - y * op.mask), rtol=1e-12, atol=1e-12
        )

    def test_every_phase_backprop_and_short_overfit(self):
        op = NearFieldOperator(32, (24, 28))
        target = torch.zeros(2, 32, 32, dtype=torch.complex64)
        target[:, 16, 16] = 1 + 0.5j
        target[:, 12, 19] = 0.5 - 0.2j
        measurement = op(target)
        model = ISTANet2D(phases=3, features=8)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        initial = float((model(measurement, op) - target).abs().square().sum())
        for step in range(30):
            optimizer.zero_grad()
            prediction, symmetry = model(measurement, op, True)
            loss, _, _ = supervised_loss(prediction, target, symmetry)
            loss.backward()
            for phase in model.phases:
                self.assertTrue(
                    all(
                        p.grad is not None and torch.isfinite(p.grad).all()
                        for p in phase.parameters()
                    )
                )
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in phase.parameters()), 0)
            optimizer.step()
        final = float((model(measurement, op) - target).abs().square().sum())
        self.assertLess(final, initial * 0.8)
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(
                model(measurement, op), model(measurement, op, True)[0], rtol=0, atol=0
            )

    def test_labeled_splits_and_noise_normalization(self):
        config = yaml.safe_load((ROOT / "configs/train.yaml").read_text())
        config = copy.deepcopy(config)
        config["geometry"].update(grid_size=32, physical_shape=[24, 28], x_offset_m=0, z_offset_m=0)
        config["dataset"].update(
            roi_x_m=[-0.014, 0.014],
            roi_z_m=[-0.024, 0.024],
            kinds=["points"],
            snr_db_range=[20, 20],
        )
        config["dataset"]["counts"] = {name: 3 for name in ("train", "validation", "test")}
        hashes = {}
        for split in config["dataset"]["counts"]:
            hashes[split] = {
                generate_scene(config["geometry"], config["dataset"], split, i)[1]["scene_sha256"]
                for i in range(3)
            }
        self.assertFalse(hashes["train"] & hashes["validation"])
        self.assertFalse(hashes["train"] & hashes["test"])
        a, ma = generate_scene(config["geometry"], config["dataset"], "train", 0)
        b, mb = generate_scene(config["geometry"], config["dataset"], "train", 0)
        self.assertEqual(ma, mb)
        self.assertTrue(torch.equal(a, b))
        op = NearFieldOperator(32, (24, 28))
        pairs = build_pairs(config, "train", op)
        for i, row in enumerate(pairs["manifest"]):
            measurement = op.pad(pairs["echo"][i : i + 1])
            self.assertLess(abs(float(op.normalization_scale(measurement)) - 1), 2e-5)
            self.assertLess(abs(row["achieved_snr_db"] - 20), 1e-4)
            self.assertEqual(int(torch.count_nonzero(measurement * (~op.mask))), 0)
            raw, _ = generate_scene(config["geometry"], config["dataset"], "train", i)
            torch.testing.assert_close(
                pairs["target"][i] * row["normalization_scale"], raw, rtol=2e-6, atol=2e-6
            )


if __name__ == "__main__":
    unittest.main()
