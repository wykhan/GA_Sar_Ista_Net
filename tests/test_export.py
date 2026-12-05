"""独立项目的数值兼容、原始 MAT 适配和三个入口集成验证。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sar_ista_net.physics import NearFieldOperator, classical_ista
from sar_ista_net.pipeline import IncompleteCaptureError, read_echoes
from sar_ista_net.runtime import load_model, read_config, sha256, state_sha256


class ExportTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_original_frozen_implementation_parity(self):
        """fixture 来自整理前实现；同时检查原始权重的文件/参数散列。"""
        checkpoint = ROOT / "pretrained/ista_net_2d.pt"
        manifest = json.loads((ROOT / "pretrained/manifest.json").read_text())
        self.assertEqual(sha256(checkpoint), manifest["checkpoint_sha256"])
        model, _, _ = load_model(checkpoint, "cpu")
        self.assertEqual(state_sha256(model), manifest["model_state_sha256"])
        op = NearFieldOperator(32, (24, 27))
        with np.load(ROOT / "tests/fixtures/original_outputs.npz") as oracle, torch.no_grad():
            raw = torch.from_numpy(oracle["echo"])[None]
            y = op.encode_raw_echo(raw)
            scale = op.normalization_scale(y)
            predictions = {
                "ista_net": model(y / scale, op),
                "rma": op.rma(y / scale),
                "ista": classical_ista(y / scale, op, 200, 0.01),
            }
            for method, prediction in predictions.items():
                torch.testing.assert_close(
                    (prediction * scale)[0], torch.from_numpy(oracle[method]), rtol=1e-6, atol=1e-6
                )
        self.assertEqual(state_sha256(model), manifest["model_state_sha256"])

    def test_mat_adapter_fft_motion_serpentine_and_short_capture(self):
        capture = read_config(ROOT / "configs/capture.yaml")
        capture.update(motion_error_samples=1, range_fft_size=8)
        config = {"geometry": {"physical_shape": [2, 2]}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "raw.mat"
            frames = []
            with h5py.File(path, "w") as handle:
                raw = handle.create_group("adcRawData")
                dim = raw.create_group("dim")
                for key, value in {
                    "numFrames": 5,
                    "numRxChan": 2,
                    "numSamples": 8,
                    "numChirpsPerFrame": 1,
                }.items():
                    dim.create_dataset(key, data=[[value]])
                rf = raw.create_group("rfParams")
                rf.create_dataset("sampleRate", data=[[5.0]])
                rf.create_dataset("freqSlope", data=[[70.295]])
                refs = raw.create_dataset("data", (5, 1), dtype=h5py.ref_dtype)
                for index in range(5):
                    value = np.arange(8, dtype=np.float32) + 10 * index + 1j * (index + 1)
                    frames.append(value)
                    compound = np.zeros((8, 2, 1), dtype=[("real", "<f4"), ("imag", "<f4")])
                    compound["real"][:, 0, 0] = value.real
                    compound["imag"][:, 0, 0] = value.imag
                    refs[index, 0] = handle.create_dataset("frame_%d" % index, data=compound).ref
            before = sha256(path)
            echo, _, metadata = read_echoes(path, [1, 2], config, capture)
            # row0: frames0,1；row1: frames3,4；再对 row1 做蛇形翻转。
            selected = np.array([[frames[0], frames[1]], [frames[4], frames[3]]])
            expected = np.moveaxis(np.fft.fft(selected, axis=-1)[:, :, :2], -1, 0)
            np.testing.assert_allclose(echo, expected, rtol=1e-6)
            self.assertTrue(metadata["input_unchanged"])
            self.assertEqual(sha256(path), before)
            with h5py.File(path, "a") as handle:
                handle["adcRawData/dim/numFrames"][...] = 4
            with self.assertRaises(IncompleteCaptureError):
                read_echoes(path, [1], config, capture)

    def test_three_entry_points_train_infer_evaluate(self):
        def run(*arguments):
            result = subprocess.run(
                [sys.executable, *map(str, arguments)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            run(
                "train.py",
                "--config",
                "configs/smoke.yaml",
                "--device",
                "cpu",
                "--output",
                work / "train",
            )
            checkpoint = work / "train/best.pt"
            before = sha256(checkpoint)
            run(
                "evaluate.py",
                "synthetic",
                "--checkpoint",
                checkpoint,
                "--device",
                "cpu",
                "--output",
                work / "synthetic",
                "--count",
                3,
            )
            rng = np.random.default_rng(42)
            echo = (rng.normal(size=(2, 24, 28)) + 1j * rng.normal(size=(2, 24, 28))).astype(
                np.complex64
            )
            np.save(work / "echo.npy", echo)
            run(
                "infer.py",
                "--input",
                work / "echo.npy",
                "--checkpoint",
                checkpoint,
                "--bins",
                17,
                18,
                "--device",
                "cpu",
                "--output",
                work / "inference",
            )
            run(
                "evaluate.py",
                "images",
                "--input",
                work / "inference/images.npz",
                "--device",
                "cpu",
                "--output",
                work / "metrics",
            )
            rows = json.loads((work / "metrics/metrics.json").read_text())
            self.assertEqual(len(rows), 18)  # (2 slices + 1 MIP) × 3 methods × 2 domains
            self.assertTrue(
                all(
                    row["observed_relative_residual"] is None
                    for row in rows
                    if row["view"] == "mip"
                )
            )
            self.assertEqual(sha256(checkpoint), before)


if __name__ == "__main__":
    unittest.main()
