#!/usr/bin/env python3
"""由原始回波得到二维复数图像；支持距离切片与多距离 MIP。

示例：python infer.py --input /data/output_rawdata.mat --bins 17 --output outputs/hammer1
输出 images.npz 保留复数相位、输入回波和尺度；PNG 仅供显示。
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from sar_ista_net.pipeline import METHODS, read_echoes, reconstruct_echoes, save_images
from sar_ista_net.plotting import plot_comparison
from sar_ista_net.data import scene_coordinates
from sar_ista_net.runtime import (
    DEFAULT_CHECKPOINT,
    ROOT,
    environment,
    fresh_directory,
    load_model,
    read_config,
    setup_device,
    sha256,
    write_json,
)


def infer(
    input_path,
    output,
    checkpoint,
    device,
    bins,
    capture,
    methods=METHODS,
    ista_iterations=200,
    lambda_relative=0.01,
):
    setup_device(device)
    model, config, provenance = load_model(checkpoint, device)
    out = fresh_directory(output)
    echo, ranges, input_metadata = read_echoes(input_path, bins, config, capture)
    images, scales = reconstruct_echoes(
        echo, ranges, config, model, device, methods, ista_iterations, lambda_relative
    )
    if sha256(checkpoint) != provenance["checkpoint_sha256"]:
        raise RuntimeError("推理期间 checkpoint 文件改变")
    metadata = {
        **provenance,
        **input_metadata,
        "capture_settings": capture,
        "ista_iterations": ista_iterations,
        "ista_lambda_relative": lambda_relative,
        "environment": environment(device),
        "weights_unchanged": True,
        "output_scale": "original physical units, normalization undone",
        "range_transfer_note": "bin17 为训练深度；其他深度为冻结权重迁移测试",
    }
    save_images(out / "images.npz", images, echo, bins, ranges, scales, config, metadata)
    write_json(out / "metadata.json", metadata)
    x, z = scene_coordinates(config["geometry"])
    bounds = config.get("evaluation", {}).get("roi_m", [-0.25, 0.25, -0.25, 0.25])
    for index, b in enumerate(bins):
        plot_comparison(
            out / ("bin_%02d.png" % b),
            {k: v[index] for k, v in images.items()},
            x,
            z,
            bounds,
            "MATLAB bin %d | range %.4f m" % (b, ranges[index]),
        )
    if len(bins) > 1:
        # 各距离切片已乘回自身 scale，之后才可以逐像素最大投影。
        plot_comparison(
            out / "mip.png",
            {k: np.abs(v).max(axis=0) for k, v in images.items()},
            x,
            z,
            bounds,
            "MIP | original scale | common reference peak",
        )
    print("INFERENCE_COMPLETED", str(out), flush=True)
    return out / "images.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/inference"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bins", type=int, nargs="+", default=[17], help="MATLAB 一基距离单元")
    parser.add_argument("--capture-config", type=Path, default=ROOT / "configs/capture.yaml")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--ista-iterations", type=int, default=200)
    parser.add_argument("--ista-lambda", type=float, default=0.01)
    args = parser.parse_args()
    infer(
        args.input,
        args.output,
        args.checkpoint,
        args.device,
        args.bins,
        read_config(args.capture_config),
        args.methods,
        args.ista_iterations,
        args.ista_lambda,
    )


if __name__ == "__main__":
    main()
