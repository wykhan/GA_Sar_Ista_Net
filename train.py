#!/usr/bin/env python3
"""有标签仿真训练入口：生成复数真值/回波、训练、验证选择与保存。

示例：python train.py --device cuda:0 --output outputs/train_run1
测试集不会在训练过程中生成；真实 Hammer 不作为训练输入或标签。
"""

import argparse
import csv
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import yaml

from sar_ista_net import ISTANet2D, supervised_loss
from sar_ista_net.data import batch_from_pairs, build_pairs
from sar_ista_net.metrics import evaluate
from sar_ista_net.runtime import (
    ROOT,
    environment,
    fresh_directory,
    make_operator,
    read_config,
    setup_device,
    sha256,
    write_json,
)


def train(config: dict, device: str, output: Path) -> dict:
    """训练新模型；绝不覆盖随项目提供的 pretrained 权重。"""
    setup_device(device, config["seed"])
    settings = config["training"]
    if min(settings["epochs"], settings["batch_size"], settings["early_stop_patience"]) < 1:
        raise ValueError("epochs、batch_size、patience 必须为正")
    if any(config["dataset"]["counts"][key] < 1 for key in ("train", "validation")):
        raise ValueError("训练和验证集均须非空")
    out = fresh_directory(output)
    (out / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(out / "environment.json", environment(device))
    # 源码快照便于日后追溯；不要求旧项目存在。
    sources = [Path(__file__).resolve(), *sorted((ROOT / "sar_ista_net").glob("*.py"))]
    hashes = {}
    for source in sources:
        relative = source.relative_to(ROOT)
        target = out / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        hashes[str(relative)] = sha256(source)
    write_json(out / "source_sha256.json", hashes)

    operator = make_operator(config, device)
    model = ISTANet2D(**config["model"]).to(device)
    training = build_pairs(config, "train", operator, out / "datasets/train.npz")
    validation = build_pairs(config, "validation", operator, out / "datasets/validation.npz")
    if {r["scene_sha256"] for r in training["manifest"]} & {
        r["scene_sha256"] for r in validation["manifest"]
    }:
        raise RuntimeError("训练/验证场景重叠")
    for name, pairs in (("train", training), ("validation", validation)):
        write_json(out / (name + "_manifest.json"), pairs["manifest"])

    batch_size = settings["batch_size"]
    initial, _ = evaluate(model, validation, operator, batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    shuffle = np.random.default_rng(settings["shuffle_seed"])
    best, best_epoch, stale = float("inf"), 0, 0
    history = []
    started = time.perf_counter()
    gradient_report = None
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        permutation = shuffle.permutation(len(training["target"]))
        totals, count = np.zeros(3), 0
        for start in range(0, len(permutation), batch_size):
            indices = permutation[start : start + batch_size].tolist()
            measurement, target = batch_from_pairs(training, indices, operator)
            optimizer.zero_grad(set_to_none=True)
            prediction, symmetry = model(measurement, operator, return_symmetry=True)
            loss, reconstruction, constraint = supervised_loss(
                prediction, target, symmetry, settings["symmetry_weight"]
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("损失出现 NaN/Inf")
            loss.backward()
            # 每个参数都必须有有限梯度；首次记录各阶段的梯度范数。
            for name, parameter in model.named_parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError("参数梯度缺失或非有限：" + name)
            if gradient_report is None:
                gradient_report = {
                    name: float(p.grad.norm()) for name, p in model.named_parameters()
                }
                write_json(out / "gradient_check.json", gradient_report)
            optimizer.step()
            totals += np.array([float(loss), float(reconstruction), float(constraint)]) * len(
                indices
            )
            count += len(indices)
            if time.perf_counter() - started > settings["max_seconds"]:
                raise TimeoutError("达到配置中的训练时间上限；已有 best.pt 保留")

        metrics, _ = evaluate(model, validation, operator, batch_size)
        nmse = metrics["overall"]["complex_nmse"]
        row = {
            "epoch": epoch,
            "train_loss": totals[0] / count,
            "train_complex_nmse": totals[1] / count,
            "train_symmetry": totals[2] / count,
            "validation_complex_nmse": nmse,
            "validation_residual": metrics["overall"]["observed_relative_residual"],
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(row)
        # 只使用验证集选择模型，绝不使用测试集或 Hammer 指标选择。
        if nmse < best:
            best, best_epoch, stale = nmse, epoch, 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "validation": metrics,
                    "source_sha256": hashes,
                },
                out / "best.pt",
            )
        else:
            stale += 1
        with (out / "history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print("EPOCH", row, flush=True)
        if stale >= settings["early_stop_patience"]:
            break

    summary = {
        "status": "TRAINING_COMPLETED",
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_validation_complex_nmse": best,
        "initial_validation": initial,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds": time.perf_counter() - started,
        "checkpoint_sha256": sha256(out / "best.pt"),
        "test_data_used": False,
        "real_data_used_for_training": False,
    }
    write_json(out / "training_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("outputs/train_run1"))
    parser.add_argument("--epochs", type=int, help="覆盖配置中的最大轮数")
    args = parser.parse_args()
    config = read_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    print(train(config, args.device, args.output))


if __name__ == "__main__":
    main()
