"""Complex metrics without fitted gain or phase alignment."""

import math

import numpy as np
import torch


def per_scene_metrics(prediction, target, measurement, operator):
    """每个场景的原始复数误差；不拟合全局相位/幅值。"""
    axes = (-2, -1)
    error = (prediction - target).abs().square().sum(dim=axes)
    energy = target.abs().square().sum(dim=axes).clamp_min(1e-20)
    amplitude = (prediction.abs() - target.abs()).square().sum(dim=axes) / energy
    measured_error = (operator(prediction) - measurement).abs().square().sum(dim=axes)
    measured_energy = measurement.abs().square().sum(dim=axes).clamp_min(1e-20)
    return {
        "complex_nmse": (error / energy).detach().cpu().numpy(),
        "amplitude_nmse": amplitude.detach().cpu().numpy(),
        "observed_relative_residual": (measured_error / measured_energy)
        .sqrt()
        .detach()
        .cpu()
        .numpy(),
    }


def summarize_rows(rows):
    keys = ("complex_nmse", "amplitude_nmse", "observed_relative_residual")
    result = {"count": len(rows)}
    for key in keys:
        values = np.array([r[key] for r in rows], dtype=np.float64)
        result[key] = float(values.mean())
        result[key + "_median"] = float(np.median(values))
    return result


@torch.no_grad()
def evaluate(model, pairs, operator, batch_size=2):
    from .data import batch_from_pairs

    model.eval()
    rows = []
    for start in range(0, len(pairs["target"]), batch_size):
        indices = list(range(start, min(start + batch_size, len(pairs["target"]))))
        measurement, target = batch_from_pairs(pairs, indices, operator)
        prediction = model(measurement, operator)
        values = per_scene_metrics(prediction, target, measurement, operator)
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("nonfinite prediction")
        for local, index in enumerate(indices):
            row = dict(pairs["manifest"][index])
            row.update({k: float(v[local]) for k, v in values.items()})
            rows.append(row)
    return {
        "overall": summarize_rows(rows),
        "by_kind": {
            kind: summarize_rows([r for r in rows if r["kind"] == kind])
            for kind in sorted({r["kind"] for r in rows})
        },
    }, rows


def image_quality(image):
    """3DRIED Eq.25/26 的明确归一化实现。

    p=|x|²/Σ|x|²；H=-Σp·ln(p)；C=sqrt(NΣp²-1)=std(I)/mean(I)。
    指标在未截断的线性图像上计算；零能量图像拒绝打分。
    图像熵/对比度仅描述集中程度，不能独立证明真实散射率准确。
    """
    value = np.asarray(image)
    if value.ndim != 2 or value.size < 2:
        raise ValueError("a 2D image with at least two pixels is required")
    if not np.isfinite(value).all():
        raise ValueError("image must be finite")
    magnitude = np.abs(value.astype(np.complex128))
    peak = float(magnitude.max())
    if peak == 0:
        raise ValueError("zero-energy image has no defined concentration metrics")
    # Peak rescaling avoids overflow and cancels from energy probabilities.
    intensity = (magnitude / peak) ** 2
    probability = intensity / intensity.sum()
    positive = probability[probability > 0]
    entropy = float(-np.sum(positive * np.log(positive)))
    n = value.size
    contrast = math.sqrt(max(float(n * np.sum(probability**2) - 1), 0.0))
    top_count = max(1, int(math.ceil(0.01 * n)))
    concentration = float(np.partition(probability.ravel(), n - top_count)[-top_count:].sum())
    return {
        "pixels": int(n),
        "entropy_nats": entropy,
        "entropy_bits": entropy / math.log(2),
        "normalized_entropy": entropy / math.log(n),
        "intensity_contrast": contrast,
        "effective_pixels": math.exp(entropy),
        "top_1pct_energy_fraction": concentration,
    }


def reference_structure_metrics(image, reference):
    """Magnitude proxies only; reference is explicitly not ground truth."""
    a = np.abs(np.asarray(image).astype(np.complex128)).ravel()
    b = np.abs(np.asarray(reference).astype(np.complex128)).ravel()
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("matching finite arrays required")
    ea, eb = float(np.dot(a, a)), float(np.dot(b, b))
    if ea <= 0 or eb <= 0:
        raise ValueError("nonzero image energies required")
    return {
        "magnitude_cosine_to_rma_proxy": float(np.dot(a, b) / math.sqrt(ea * eb)),
        "energy_ratio_to_rma": ea / eb,
    }
