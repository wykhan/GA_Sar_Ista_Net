"""Frozen geometry transfer and matched-geometry evaluation.

Both echoes and targets use the inherited measured-adjoint-peak scaling.
E1 freezes effective numerical steps. E2 multiplies them by L_source/L_target
using independently estimated normal-operator norms, preserving the learned
dimensionless stiffness at the training geometry. CNNs and thresholds freeze.
"""

import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from sar_ista_net.data import batch_from_pairs, build_pairs, scene_coordinates
from sar_ista_net.geometry_experiment import fista, step_denominator, normalized_operator_prediction
from sar_ista_net.metrics import per_scene_metrics, summarize_rows
from sar_ista_net.runtime import (environment, fresh_directory, load_model, make_operator,
                                 setup_device, sha256, state_sha256, write_json)


def dump_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    return {name: {"overall": summarize_rows([r for r in rows if r["method"] == name]),
                   "by_kind": {kind: summarize_rows([r for r in rows if r["method"] == name and r["kind"] == kind])
                               for kind in ("points", "segments", "shapes")}}
            for name in sorted({r["method"] for r in rows})}


@torch.no_grad()
def run(args):
    import json
    setup_device(args.device)
    out = fresh_directory(args.output)
    audit = json.loads(args.audit.read_text())
    source, config, provenance = load_model(Path("pretrained/ista_net_2d.pt"), args.device)
    source_before = state_sha256(source)
    matched = None
    if args.matched:
        matched, matched_config, matched_provenance = load_model(args.matched, args.device)
        write_json(out / "matched_provenance.json", matched_provenance)
        if matched_config["geometry"].get("aperture") != "cylindrical":
            raise ValueError("matched checkpoint must be trained on the cylinder")
    config["dataset"]["counts"]["test"] = args.count
    write_json(out / "config.json", config)
    write_json(out / "environment.json", environment(args.device))
    write_json(out / "source_provenance.json", provenance)
    write_json(out / "run_metadata.json", {
        "audit_sha256": sha256(args.audit), "audit_path": str(args.audit),
        "count": args.count, "geometries": args.geometries,
        "fista_iterations": args.fista_iterations,
        "skip_classical": args.skip_classical,
        "source_files": {str(path): sha256(path) for path in
                         [Path(__file__), *sorted(Path("sar_ista_net").glob("*.py"))]},
        "matched_checkpoint_sha256": sha256(args.matched) if args.matched else None})
    rows, all_tuning, solver_traces, normal_diagnostics = [], {}, {}, []
    examples = {}
    normal_actions = {}
    source_denom = audit["compensation"]["source_step_denominator"]
    for geometry in args.geometries:
        cfg = dict(config)
        cfg["geometry"] = dict(config["geometry"])
        if geometry == "cylindrical":
            cfg["geometry"].update(aperture="cylindrical", radius_m=0.6, step_denominator=source_denom)
        op = make_operator(cfg, args.device)
        L = audit[geometry]["lambda_max_estimate"]
        denominator = source_denom if geometry == "planar" else audit["compensation"]["compensated_step_denominator"]
        if args.matched:
            pairs = build_pairs(cfg, "test", op)
        else:
            pairs = build_pairs(cfg, "test", op, out / (geometry + "_test_pairs.npz"))
        write_json(out / (geometry + "_test_manifest.json"), pairs["manifest"])
        # Hash-disjointness checks do not require regenerating measurement arrays.
        from sar_ista_net.data import generate_scene
        split_hashes = {split: {generate_scene(cfg["geometry"], cfg["dataset"], split, i)[1]["scene_sha256"]
                                for i in range(cfg["dataset"]["counts"][split])}
                       for split in ("train", "validation", "test")}
        if any(split_hashes[a] & split_hashes[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
            raise AssertionError("data split overlap")
        selected_lambda = None
        if not args.matched and not args.skip_classical:
            tune_cfg = dict(cfg)
            tune_cfg["dataset"] = dict(cfg["dataset"])
            tune_cfg["dataset"]["counts"] = dict(cfg["dataset"]["counts"], validation=12)
            validation = build_pairs(tune_cfg, "validation", op)
            tuning = []
            for relative in (0.0001, 0.001, 0.01):
                errors = []
                for start in range(0, 12, 2):
                    y, truth = batch_from_pairs(validation, list(range(start, start + 2)), op)
                    prediction, _ = fista(y, op, L, relative, iterations=200)
                    errors.extend(per_scene_metrics(prediction, truth, y, op)["complex_nmse"].tolist())
                tuning.append({"lambda_relative": relative, "validation_complex_nmse": float(np.mean(errors))})
                print("TUNE", geometry, tuning[-1], flush=True)
            selected_lambda = min(tuning, key=lambda x: x["validation_complex_nmse"])["lambda_relative"]
            all_tuning[geometry] = {"validation_indices": list(range(12)), "iterations": 200,
                                    "candidates": tuning, "selected_lambda_relative": selected_lambda}
            write_json(out / "baseline_selection.json", all_tuning)
            del validation
        for start in range(0, args.count, 2):
            indices = list(range(start, min(start + 2, args.count)))
            y, truth = batch_from_pairs(pairs, indices, op)
            predictions = {}
            if matched is None:
                with step_denominator(op, source_denom):
                    predictions[geometry + "/frozen_direct"] = source(y, op)
                with step_denominator(op, denominator):
                    predictions[geometry + "/frozen_L_compensation"] = source(y, op)
                predictions[geometry + "/frozen_full_normalization"] = normalized_operator_prediction(
                    source, y, op, source_denom, source_denom / denominator)
                if geometry == "planar":
                    predictions[geometry + "/rma"] = op.rma(y)
                if selected_lambda is not None:
                    name = geometry + "/fista"
                    predictions[name], trace = fista(y, op, L, selected_lambda, iterations=args.fista_iterations)
                    solver_traces[geometry + "/" + str(start)] = dict(geometry=geometry, **trace)
            else:
                with step_denominator(op, matched_config["geometry"]["step_denominator"]):
                    predictions[geometry + "/matched_network"] = matched(y, op)
                with step_denominator(op, denominator):
                    predictions[geometry + "/matched_network_L_compensation"] = matched(y, op)
            for method, prediction in predictions.items():
                if not torch.isfinite(prediction).all():
                    raise FloatingPointError(method + " produced nonfinite images")
                metrics = per_scene_metrics(prediction, truth, y, op)
                for local, index in enumerate(indices):
                    row = dict(pairs["manifest"][index], method=method)
                    row.update({k: float(value[local]) for k, value in metrics.items()})
                    rows.append(row)
                    # First of each scene kind, selected BEFORE looking at images.
                    if index < 3:
                        scale = pairs["scale"][index]
                        examples[method.replace("/", "__") + "__" + str(index)] = prediction[local].cpu().numpy() * scale
                        examples["truth__" + str(index)] = truth[local].cpu().numpy() * scale
            if matched is None:
                physical_truth = truth * torch.as_tensor(pairs["scale"][indices], device=args.device, dtype=truth.real.dtype)[:, None, None]
                action = op.adjoint(op(physical_truth)) / L
                for local, index in enumerate(indices):
                    if geometry == "planar":
                        normal_actions[index] = action[local].cpu()
                    elif index in normal_actions:
                        original = normal_actions.pop(index).to(args.device)
                        changed = action[local]
                        a = float((original.conj() * changed).sum().real / original.abs().square().sum())
                        normal_diagnostics.append({"index": index, "kind": pairs["manifest"][index]["kind"],
                            "normalized_normal_action_relative_difference": float((changed - original).norm() / original.norm()),
                            "best_real_scalar": a,
                            "relative_residual_after_best_scalar": float((changed - a * original).norm() / changed.norm())})
            print("EVAL", geometry, start + len(indices), "/", args.count, flush=True)
        del pairs, op
        torch.cuda.empty_cache()
    if source_before != state_sha256(source):
        raise AssertionError("source learned parameters changed")
    if matched is not None and matched_provenance["model_state_sha256"] != state_sha256(matched):
        raise AssertionError("matched learned parameters changed")
    write_json(out / "metrics.json", rows)
    dump_csv(out / "metrics.csv", rows)
    write_json(out / "summary.json", summary(rows))
    write_json(out / "solver_traces.json", solver_traces)
    write_json(out / "normal_operator_diagnostics.json", normal_diagnostics)
    write_json(out / "freeze_check.json", {"source_state_before": source_before, "source_state_after": state_sha256(source),
                                         "learned_parameters_unchanged": True})
    x, z = scene_coordinates(config["geometry"])
    np.savez_compressed(out / "examples.npz", x_m=x, z_m=z, **examples)
    print("EXPERIMENT_COMPLETED", summary(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--audit", type=Path, default=Path("outputs/geometry_audit/audit.json"))
    parser.add_argument("--matched", type=Path)
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--geometries", nargs="+", default=["planar", "cylindrical"], choices=["planar", "cylindrical"])
    parser.add_argument("--skip-classical", action="store_true")
    parser.add_argument("--fista-iterations", type=int, default=400)
    args = parser.parse_args()
    if args.count < 3 or args.count % 3:
        parser.error("count must be a positive multiple of three")
    run(args)
