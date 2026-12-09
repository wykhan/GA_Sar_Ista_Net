"""PSFs and a pure-gain positive control, separate from the geometry test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sar_ista_net.data import batch_from_pairs, build_pairs, scene_coordinates
from sar_ista_net.geometry_experiment import ScaledOperator, normalized_operator_prediction, step_denominator
from sar_ista_net.metrics import per_scene_metrics, summarize_rows
from sar_ista_net.runtime import fresh_directory, load_model, make_operator, setup_device, state_sha256, write_json


@torch.no_grad()
def run(args):
    setup_device(args.device)
    out = fresh_directory(args.output)
    audit = json.loads(args.audit.read_text())
    model, config, _ = load_model(Path("pretrained/ista_net_2d.pt"), args.device)
    before = state_sha256(model)
    plane = make_operator(config, args.device)
    cfg = dict(config)
    cfg["geometry"] = dict(config["geometry"], aperture="cylindrical", radius_m=0.6)
    arc = make_operator(cfg, args.device)
    arrays, metrics = {}, []
    n = plane.grid_size
    for number, (iz, ix) in enumerate(((256, 256), (180, 160), (320, 390))):
        x = torch.zeros(1, n, n, device=args.device, dtype=torch.complex64)
        x[0, iz, ix] = 1
        a, b = plane.adjoint(plane(x))[0], arc.adjoint(arc(x))[0]
        arrays["planar__" + str(number)], arrays["cylindrical__" + str(number)] = a.cpu().numpy(), b.cpu().numpy()
        pa, pb = a.abs(), b.abs()
        metrics.append({"pixel_zx": [iz, ix], "planar_peak": float(pa.max()), "cylindrical_peak": float(pb.max()),
                        "planar_peak_zx": [int(v) for v in np.unravel_index(int(pa.argmax()), pa.shape)],
                        "cylindrical_peak_zx": [int(v) for v in np.unravel_index(int(pb.argmax()), pb.shape)],
                        "magnitude_cosine": float((pa * pb).sum() / pa.norm() / pb.norm())})
    x, z = scene_coordinates(config["geometry"])
    np.savez_compressed(out / "point_spread_functions.npz", x_m=x, z_m=z, **arrays)
    write_json(out / "psf_metrics.json", metrics)
    # Positive control: apply a known numerical gain to BOTH A and physical y.
    # Truth and physical imaging problem remain identical. Twelve validation
    # scenes, not the test set; no model/parameter selection occurs here.
    config["dataset"]["counts"]["validation"] = 12
    pairs = build_pairs(config, "validation", plane)
    rows = []
    denominator = audit["compensation"]["source_step_denominator"]
    for start in range(0, 12, 2):
        indices = list(range(start, start + 2))
        y, truth = batch_from_pairs(pairs, indices, plane)
        original = model(y, plane)
        for gain in (0.5, 1.0, 2.0):
            scaled = ScaledOperator(plane, gain, denominator)
            step_scaled = ScaledOperator(plane, gain, denominator * gain**2)
            predictions = {"direct": gain**2 * model(y / gain, scaled),
                           "step_only": gain**2 * model(y / gain, step_scaled),
                           "full_normalization": gain**2 * normalized_operator_prediction(
                               model, y / gain, scaled, denominator, 1 / gain**2)}
            for method, prediction in predictions.items():
                scores = per_scene_metrics(prediction, truth, y, plane)
                deviation = ((prediction - original).abs().square().sum((-2, -1)) /
                             original.abs().square().sum((-2, -1))).sqrt()
                for local, index in enumerate(indices):
                    rows.append(dict(index=index, kind=pairs["manifest"][index]["kind"], gain=gain, method=method,
                                     deviation_from_original=float(deviation[local]),
                                     **{k: float(v[local]) for k, v in scores.items()}))
    summary = {}
    for gain in (0.5, 1.0, 2.0):
        for method in ("direct", "step_only", "full_normalization"):
            selection = [r for r in rows if r["gain"] == gain and r["method"] == method]
            summary[str(gain) + "/" + method] = dict(summarize_rows(selection),
                max_relative_image_deviation=max(r["deviation_from_original"] for r in selection))
    if before != state_sha256(model):
        raise AssertionError("learned parameters changed")
    write_json(out / "gain_control_rows.json", rows)
    write_json(out / "gain_control_summary.json", summary)
    # Negative control: deliberately keep the planar physics on curved data.
    # Score both predictions against the TRUE cylindrical measurements.
    arc_pairs = build_pairs(cfg, "validation", arc)
    physics_rows = []
    for start in range(0, 12, 2):
        indices = list(range(start, start + 2))
        y, truth = batch_from_pairs(arc_pairs, indices, arc)
        with step_denominator(arc, denominator):
            correct = model(y, arc)
        wrong = model(y, plane)
        for method, prediction in (("correct_cylindrical_physics", correct), ("wrong_planar_physics", wrong)):
            scores = per_scene_metrics(prediction, truth, y, arc)
            for local, index in enumerate(indices):
                physics_rows.append(dict(index=index, method=method, **{k: float(v[local]) for k, v in scores.items()}))
    write_json(out / "physics_negative_control_rows.json", physics_rows)
    write_json(out / "physics_negative_control_summary.json", {
        method: summarize_rows([r for r in physics_rows if r["method"] == method])
        for method in ("correct_cylindrical_physics", "wrong_planar_physics")})
    if before != state_sha256(model):
        raise AssertionError("negative control changed learned parameters")
    write_json(out / "provenance.json", {"source_state_sha256": before,
        "validation_indices": list(range(12)), "gains": [0.5, 1.0, 2.0],
        "interpretation": "numerical positive control, not an additional observation geometry"})
    print("DIAGNOSTICS_COMPLETED", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--audit", type=Path, default=Path("outputs/geometry_audit_refined/audit.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/geometry_diagnostics"))
    run(parser.parse_args())
