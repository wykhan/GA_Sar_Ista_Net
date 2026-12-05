#!/usr/bin/env python3
"""统一指标评测入口：synthetic / images / hammer 三种模式。

有标签：复数 NMSE、幅值 NMSE、回波相对残差。
无标签：能量图像熵、强度对比度、能量集中度；RMA 仅为结构参考。
所有指标使用原始线性数组，不对 dB 图片打分，不拟合复数增益。
"""

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from sar_ista_net.data import batch_from_pairs, build_pairs
from sar_ista_net.metrics import (
    image_quality,
    per_scene_metrics,
    reference_structure_metrics,
    summarize_rows,
)
from sar_ista_net.physics import classical_ista
from sar_ista_net.pipeline import (
    METHODS,
    IncompleteCaptureError,
    inspect_capture,
    load_images,
)
from sar_ista_net.runtime import (
    DEFAULT_CHECKPOINT,
    ROOT,
    fresh_directory,
    load_model,
    make_operator,
    read_config,
    setup_device,
    sha256,
    state_sha256,
    write_json,
)


def write_rows(out: Path, rows: list) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "metrics.json", rows)


def crop_roi(image, x, z, bounds):
    ix = np.flatnonzero((x >= bounds[0]) & (x <= bounds[1]))
    iz = np.flatnonzero((z >= bounds[2]) & (z <= bounds[3]))
    if not len(ix) or not len(iz):
        raise ValueError("评测 ROI 与图像网格无交集")
    return image[np.ix_(iz, ix)]


@torch.no_grad()
def score_images(archive_path, output, device, roi, truth_path=None):
    """评测 infer.py 的输出；MIP 没有对应复数回波，故不计算 MIP 残差。"""
    setup_device(device)
    out = fresh_directory(output)
    images, aux, metadata = load_images(archive_path)
    n = len(aux["ranges_m"])
    truth = None if truth_path is None else np.load(truth_path, allow_pickle=False)
    if truth is not None:
        if truth.ndim == 2:
            truth = truth[None]
        if truth.shape != next(iter(images.values())).shape or not np.iscomplexobj(truth):
            raise ValueError("truth 必须为原尺度复数反射率，与图像具有相同形状")
        if not np.isfinite(truth).all() or np.any(np.sum(np.abs(truth) ** 2, axis=(-2, -1)) == 0):
            raise ValueError("truth 各切片须有限且能量非零")
    rows = []
    for index in range(n):
        operator = make_operator({"geometry": metadata["geometry"]}, device, aux["ranges_m"][index])
        measured = operator.encode_raw_echo(torch.from_numpy(aux["echo"][index]).to(device)[None])
        for method, volume in images.items():
            prediction = torch.from_numpy(volume[index]).to(device)[None]
            residual = float((operator(prediction) - measured).norm() / measured.norm())
            supervised = {}
            if truth is not None:
                target = torch.from_numpy(truth[index]).to(device)[None]
                supervised = {
                    k: float(v[0])
                    for k, v in per_scene_metrics(prediction, target, measured, operator).items()
                }
            for domain in ("roi", "full_grid"):
                image = volume[index]
                reference = images.get("rma", volume)[index]
                if domain == "roi":
                    image = crop_roi(image, aux["x_m"], aux["z_m"], roi)
                    reference = crop_roi(reference, aux["x_m"], aux["z_m"], roi)
                proxy = reference_structure_metrics(image, reference) if "rma" in images else {}
                rows.append(
                    {
                        "view": "slice",
                        "matlab_bin": int(aux["matlab_bins"][index]),
                        "range_m": float(aux["ranges_m"][index]),
                        "domain": domain,
                        "method": method,
                        **image_quality(image),
                        **proxy,
                        "observed_relative_residual": residual,
                        **supervised,
                    }
                )
    if n > 1:
        mips = {k: np.abs(v).max(axis=0) for k, v in images.items()}
        for method, image in mips.items():
            for domain in ("roi", "full_grid"):
                selected = (
                    crop_roi(image, aux["x_m"], aux["z_m"], roi) if domain == "roi" else image
                )
                reference = mips.get("rma")
                if reference is not None and domain == "roi":
                    reference = crop_roi(reference, aux["x_m"], aux["z_m"], roi)
                rows.append(
                    {
                        "view": "mip",
                        "matlab_bin": None,
                        "range_m": None,
                        "domain": domain,
                        "method": method,
                        **image_quality(selected),
                        **(
                            reference_structure_metrics(selected, reference)
                            if reference is not None
                            else {}
                        ),
                        "observed_relative_residual": None,
                    }
                )
    write_rows(out, rows)
    write_json(
        out / "protocol.json",
        {
            "roi_m": roi,
            "entropy_log": "natural",
            "contrast": "std(|x|^2)/mean(|x|^2)",
            "clipped_before_metrics": False,
            "has_ground_truth": truth is not None,
            "supervised_metric_domain": "full complex image, no fitted gain or phase",
            "rma_is_ground_truth": False,
            "input_metadata": metadata,
        },
    )
    print("IMAGE_EVALUATION_COMPLETED", str(out), flush=True)
    return rows


@torch.no_grad()
def score_synthetic(args):
    setup_device(args.device)
    model, config, provenance = load_model(args.checkpoint, args.device)
    # 可覆盖数据分布/数量，但不能静默改变 checkpoint 的几何或网络。
    if args.config:
        requested = read_config(args.config)
        if requested["geometry"] != config["geometry"] or requested["model"] != config["model"]:
            raise ValueError("测试配置的 geometry/model 必须与 checkpoint 相同")
        config["dataset"] = requested["dataset"]
    if args.count is not None:
        config["dataset"]["counts"]["test"] = args.count
    if config["dataset"]["counts"]["test"] < 1:
        raise ValueError("测试集不能为空")
    seeds = config["dataset"]["seeds"]
    if len(set(seeds.values())) != len(seeds):
        raise ValueError("train/validation/test 必须使用不同种子")
    out = fresh_directory(args.output)
    operator = make_operator(config, args.device)
    pairs = build_pairs(config, "test", operator, out / "test_pairs.npz")
    write_json(out / "test_manifest.json", pairs["manifest"])
    rows = []
    for start in range(0, len(pairs["target"]), args.batch_size):
        indices = list(range(start, min(start + args.batch_size, len(pairs["target"]))))
        measurement, target = batch_from_pairs(pairs, indices, operator)
        estimates = {
            "rma": operator.rma(measurement),
            "ista": classical_ista(measurement, operator, args.ista_iterations, args.ista_lambda),
            "ista_net": model(measurement, operator),
        }
        for method, prediction in estimates.items():
            metrics = per_scene_metrics(prediction, target, measurement, operator)
            for local, index in enumerate(indices):
                row = {
                    "index": index,
                    "kind": pairs["manifest"][index]["kind"],
                    "method": method,
                    **{key: float(value[local]) for key, value in metrics.items()},
                    **image_quality(prediction[local].cpu().numpy()),
                }
                rows.append(row)
        print("TEST_PROGRESS", start + len(indices), flush=True)
    summary = {
        method: {
            "overall": summarize_rows([r for r in rows if r["method"] == method]),
            "by_kind": {
                kind: summarize_rows(
                    [r for r in rows if r["method"] == method and r["kind"] == kind]
                )
                for kind in sorted({r["kind"] for r in rows})
            },
        }
        for method in METHODS
    }
    if (
        state_sha256(model) != provenance["model_state_sha256"]
        or sha256(args.checkpoint) != provenance["checkpoint_sha256"]
    ):
        raise RuntimeError("评测期间权重改变")
    write_rows(out, rows)
    write_json(
        out / "summary.json",
        {
            "methods": summary,
            "provenance": provenance,
            "weights_unchanged": True,
            "ista_iterations": args.ista_iterations,
            "ista_lambda_relative": args.ista_lambda,
        },
    )
    print("SYNTHETIC_EVALUATION_COMPLETED", summary, flush=True)


def score_hammer(args):
    """批量完整采集评测，复用同一 infer.py 流程，帧不足明确跳过。"""
    from infer import infer

    setup_device(args.device)
    _, config, provenance = load_model(args.checkpoint, args.device)
    capture = read_config(args.capture_config)
    out = fresh_directory(args.output)
    audit, rows = [], []
    for number in args.cases:
        path = args.data_root / ("Hammer (%d)" % number) / "output_rawdata.mat"
        try:
            inspect_capture(path, config, capture)
        except IncompleteCaptureError as exc:
            audit.append(
                {
                    "case": number,
                    "status": "SKIPPED_INCOMPLETE_CAPTURE",
                    "reason": str(exc),
                }
            )
            print("SKIP", number, str(exc), flush=True)
            continue
        archive = infer(
            path,
            out / ("hammer_%d" % number),
            args.checkpoint,
            args.device,
            args.bins,
            capture,
            METHODS,
            args.ista_iterations,
            args.ista_lambda,
        )
        case_rows = score_images(archive, out / ("metrics_%d" % number), args.device, args.roi)
        rows.extend({"case": number, **row} for row in case_rows)
        audit.append({"case": number, "status": "COMPLETED"})
    write_json(out / "input_audit.json", audit)
    if not rows:
        raise RuntimeError("没有符合完整孔径协议的采集")
    write_rows(out, rows)
    if sha256(args.checkpoint) != provenance["checkpoint_sha256"]:
        raise RuntimeError("评测期间 checkpoint 文件改变")
    write_json(
        out / "summary.json",
        {
            "cases": audit,
            "provenance": provenance,
            "weights_unchanged": True,
            "roi_m": args.roi,
            "matlab_bins": args.bins,
            "row_count": len(rows),
            "has_reflectivity_ground_truth": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    synthetic = subparsers.add_parser("synthetic", help="生成独立有标签仿真集并比较三种算法")
    images = subparsers.add_parser("images", help="评测 infer.py 已保存的 images.npz")
    hammer = subparsers.add_parser("hammer", help="批量读取 Hammer 原始 MAT，推理并评测")
    for sub in (synthetic, images, hammer):
        sub.add_argument("--device", default="cuda:0")
        sub.add_argument("--output", type=Path, required=True)
    for sub in (synthetic, hammer):
        sub.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
        sub.add_argument("--ista-iterations", type=int, default=200)
        sub.add_argument("--ista-lambda", type=float, default=0.01)
    for sub in (images, hammer):
        sub.add_argument(
            "--roi",
            type=float,
            nargs=4,
            default=[-0.25, 0.25, -0.25, 0.25],
            metavar=("XMIN", "XMAX", "ZMIN", "ZMAX"),
        )
    synthetic.add_argument("--config", type=Path)
    synthetic.add_argument("--count", type=int)
    synthetic.add_argument("--batch-size", type=int, default=2)
    images.add_argument("--input", type=Path, required=True)
    images.add_argument("--truth", type=Path, help="可选 .npy 原尺度复数反射率真值")
    hammer.add_argument("--data-root", type=Path, required=True)
    hammer.add_argument("--cases", type=int, nargs="+", default=[1, 2, 3, 4])
    hammer.add_argument("--bins", type=int, nargs="+", default=list(range(12, 25)))
    hammer.add_argument("--capture-config", type=Path, default=ROOT / "configs/capture.yaml")
    args = parser.parse_args()
    if args.mode == "images":
        score_images(args.input, args.output, args.device, args.roi, args.truth)
    elif args.mode == "synthetic":
        if args.batch_size < 1 or args.ista_iterations < 1 or args.ista_lambda < 0:
            parser.error("batch-size/ista-iterations 必须为正，ista-lambda 必须非负")
        score_synthetic(args)
    else:
        score_hammer(args)


if __name__ == "__main__":
    main()
