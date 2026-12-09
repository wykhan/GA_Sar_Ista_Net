"""Reproducible physical and numerical audit before cross-geometry testing."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch

from sar_ista_net.cylindrical import CylindricalOperator, estimate_spectral_norm
from sar_ista_net.runtime import environment, fresh_directory, load_model, make_operator, setup_device, write_json


@torch.no_grad()
def audit(device, output, iterations=160):
    setup_device(device)
    out = fresh_directory(output)
    model, config, provenance = load_model(Path("pretrained/ista_net_2d.pt"), device)
    plane = make_operator(config, device)
    arguments = {k: v for k, v in config["geometry"].items() if k not in ("x_offset_m", "z_offset_m")}
    arc = CylindricalOperator(**arguments, radius_m=0.6, device=device)
    shape = (1, plane.grid_size, plane.grid_size)
    x, y = torch.randn(shape, device=device, dtype=torch.complex64), torch.randn(shape, device=device, dtype=torch.complex64)
    details = {}
    for name, op in (("planar", plane), ("cylindrical", arc)):
        left, right = (op(x).conj() * y).sum(), (x.conj() * op.adjoint(y)).sum()
        relative = float((left - right).abs() / torch.maximum(left.abs(), right.abs()))
        started = time.perf_counter()
        estimates = [estimate_spectral_norm(op, iterations=iterations, seed=seed) for seed in (9137, 1741)]
        for _ in range(5):
            op.adjoint(op(x))
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        before = time.perf_counter()
        for _ in range(20):
            op.adjoint(op(x))
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        seconds = (time.perf_counter() - before) / 20
        details[name] = {"adjoint_relative_error": relative, "power_iterations": estimates,
                         "lambda_max_estimate": max(e["lambda_max_estimate"] for e in estimates),
                         "default_step_denominator": float(op.lipschitz_bound),
                         "forward_adjoint_seconds": seconds,
                         "audit_seconds": time.perf_counter() - started}
        print(name, {k: v for k, v in details[name].items() if k != "power_iterations"}, flush=True)
    # Full-size flat limit without allocating another large operator.
    original_kernel = arc.kernel.clone()
    omega = 2 * math.pi * torch.fft.fftfreq(arc.grid_size, device=device, dtype=torch.float64)
    _, xs = arc.support_slices()
    positions = torch.arange(xs.start, xs.stop, device=device, dtype=torch.float64)
    flat = torch.exp(1j * positions[:, None] * omega[None, :]) / math.sqrt(arc.grid_size)
    arc.kernel.copy_((arc.phi[:, None, :] * flat[None]).to(arc.phi.dtype))
    details["full_size_planar_limit"] = {
        "forward_relative_error": float((arc(x) - plane(x)).norm() / plane(x).norm()),
        "adjoint_relative_error": float((arc.adjoint(y) - plane.adjoint(y)).norm() / plane.adjoint(y).norm())}
    arc.kernel.copy_(original_kernel)
    del original_kernel
    n = arc.physical_shape[1]
    details["geometry"] = {"radius_m": 0.6, "central_standoff_m": arc.range_m,
        "cylinder_axis_y_m": arc.range_m - 0.6, "arc_length_m": (n - 1) * arc.dx_m,
        "angular_span_deg": (n - 1) * arc.dx_m / 0.6 * 180 / math.pi,
        "horizontal_chord_m": float(arc.horizontal_positions_m[-1] - arc.horizontal_positions_m[0]),
        "edge_standoff_m": float(arc.standoffs_m[0]), "physical_shape": list(arc.physical_shape),
        "target_grid": [arc.grid_size] * 2,
        "frobenius_squared_both": int(np.prod(arc.physical_shape)) * float(arc.phi.abs().square().mean()),
        "certified_arc_schur_bound": float(arc.certified_lipschitz_bound)}
    ratio = details["cylindrical"]["lambda_max_estimate"] / details["planar"]["lambda_max_estimate"]
    details["compensation"] = {"L_arc_over_L_planar": ratio,
        "source_step_denominator": float(plane.lipschitz_bound),
        "compensated_step_denominator": float(plane.lipschitz_bound) * ratio,
        "step_multiplier": 1 / ratio,
        "method": "tau_arc = tau_training * L_planar_estimate / L_arc_estimate"}
    details.update(environment=environment(device), source_checkpoint=provenance)
    write_json(out / "audit.json", details)
    for name, denominator in (("cylindrical_matched", float(plane.lipschitz_bound)),):
        cfg = dict(config)
        cfg["geometry"] = dict(config["geometry"], aperture="cylindrical", radius_m=0.6, step_denominator=denominator)
        cfg["training"] = dict(config["training"], max_seconds=14400)
        import yaml
        (out / (name + ".yaml")).write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("AUDIT_SAVED", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("outputs/geometry_audit"))
    parser.add_argument("--iterations", type=int, default=160)
    args = parser.parse_args()
    audit(args.device, args.output, args.iterations)
