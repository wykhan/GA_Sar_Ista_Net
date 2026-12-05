"""Deterministic labeled complex scenes and model-matched near-field echoes."""

import hashlib
from pathlib import Path

import numpy as np
import torch


def scene_coordinates(geometry: dict):
    """返回以米为单位的一维 x/z 坐标；网格原点含配置中的平移。"""
    n = geometry["grid_size"]
    indices = np.arange(n, dtype=np.float64) - (n - 1) / 2
    return (
        indices * geometry["dx_m"] + geometry.get("x_offset_m", 0),
        indices * geometry["dz_m"] + geometry.get("z_offset_m", 0),
    )


def generate_scene(geometry: dict, settings: dict, split: str, index: int):
    """按 split seed + index 确定性生成复数真值和场景散列。

    points/segments/shapes 轮流出现；扩展目标包含幅值纹理和相位坡度。
    此处没有读取实测回波、RMA 图像或目标照片。
    """
    seed = int(settings["seeds"][split])
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    kinds = settings["kinds"]
    kind = kinds[index % len(kinds)]
    x, z = scene_coordinates(geometry)
    xx, zz = np.meshgrid(x, z)
    xmin, xmax = settings["roi_x_m"]
    zmin, zmax = settings["roi_z_m"]
    roi = (xx >= xmin) & (xx <= xmax) & (zz >= zmin) & (zz <= zmax)
    if not roi.any():
        raise ValueError("scene ROI misses the grid")
    image = np.zeros(xx.shape, dtype=np.complex64)

    def paint(mask, coherent=True):
        mask = mask & roi
        count = int(mask.sum())
        if not count:
            return
        phase = rng.uniform(-np.pi, np.pi)
        phase = phase + rng.uniform(-50, 50) * xx[mask] + rng.uniform(-50, 50) * zz[mask]
        phase = phase + rng.normal(0, 0.12 if coherent else 0.8, count)
        amplitude = rng.uniform(0.5, 1.2) * rng.uniform(0.65, 1.0, count)
        image[mask] += (amplitude * np.exp(1j * phase)).astype(np.complex64)

    if kind == "points":
        candidates = np.flatnonzero(roi)
        chosen = rng.choice(
            candidates, min(int(rng.integers(2, 9)), len(candidates)), replace=False
        )
        amplitudes = rng.uniform(0.3, 1.2, len(chosen))
        if index % 4 == 0:
            amplitudes[-1] *= 0.2
        image.flat[chosen] = amplitudes * np.exp(1j * rng.uniform(-np.pi, np.pi, len(chosen)))
    elif kind == "segments":
        for _ in range(int(rng.integers(1, 5))):
            cx, cz = rng.uniform(xmin, xmax), rng.uniform(zmin, zmax)
            angle = rng.uniform(0, np.pi)
            length = rng.uniform(0.035, min(0.23, 0.8 * max(xmax - xmin, zmax - zmin)))
            width = rng.uniform(0.0015, 0.0055)
            along = (xx - cx) * np.cos(angle) + (zz - cz) * np.sin(angle)
            across = -(xx - cx) * np.sin(angle) + (zz - cz) * np.cos(angle)
            distance = across**2 + np.maximum(np.abs(along) - length / 2, 0) ** 2
            paint(distance <= width**2)
    elif kind == "shapes":
        for component in range(int(rng.integers(1, 5))):
            cx, cz = rng.uniform(xmin, xmax), rng.uniform(zmin, zmax)
            angle = rng.uniform(0, np.pi)
            u = (xx - cx) * np.cos(angle) + (zz - cz) * np.sin(angle)
            v = -(xx - cx) * np.sin(angle) + (zz - cz) * np.cos(angle)
            ax, az = rng.uniform(0.008, 0.045), rng.uniform(0.005, 0.03)
            mask = (
                ((u / ax) ** 2 + (v / az) ** 2 <= 1)
                if component % 2
                else ((np.abs(u) <= ax) & (np.abs(v) <= az))
            )
            paint(mask, coherent=index % 4 != 0)
    else:
        raise ValueError("unknown scene kind: " + kind)
    if not np.any(image):
        image[np.unravel_index(np.flatnonzero(roi)[len(np.flatnonzero(roi)) // 2], image.shape)] = (
            1 + 0.5j
        )
    fingerprint = hashlib.sha256(image.tobytes()).hexdigest()
    return torch.from_numpy(image), {
        "index": index,
        "split": split,
        "kind": kind,
        "seed": seed,
        "scene_sha256": fingerprint,
        "nonzero_pixels": int(np.count_nonzero(image)),
    }


@torch.no_grad()
def build_pairs(config, split, operator, archive_path=None):
    """Return normalized labels and cropped echoes; all randomness is fixed.

    The scale is max(abs(A^H y)), derived solely from the noisy input. The
    same positive scalar divides y and its label, and is saved for inversion.
    Noise exists only on the physical observation support.
    """
    settings = config["dataset"]
    if settings.get("normalization") != "measured_adjoint_peak":
        raise ValueError("仅支持训练时固定的 measured_adjoint_peak 归一化")
    seed = int(settings["seeds"][split])
    labels, echoes, scales, manifest = [], [], [], []
    device = operator.phi.device
    for index in range(int(settings["counts"][split])):
        truth, row = generate_scene(config["geometry"], settings, split, index)
        truth = truth.to(device).unsqueeze(0)
        clean = operator(truth)
        generator = torch.Generator(device=device).manual_seed(seed + 1000000 + index)
        noise = (
            torch.complex(
                torch.randn(clean.shape, generator=generator, device=device),
                torch.randn(clean.shape, generator=generator, device=device),
            )
            * operator.mask
        )
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, 100]))
        snr = float(rng.uniform(*settings["snr_db_range"]))
        noise *= clean.norm() / noise.norm().clamp_min(1e-20) * 10 ** (-snr / 20)
        observed = clean + noise
        scale = operator.normalization_scale(observed)
        label = (truth / scale)[0].cpu()
        echo = operator.crop(observed / scale)[0].cpu()
        achieved = float(20 * torch.log10(clean.norm() / noise.norm()))
        if not torch.isfinite(label).all() or not torch.isfinite(echo).all():
            raise FloatingPointError("nonfinite generated pair")
        labels.append(label)
        echoes.append(echo)
        scales.append(float(scale.item()))
        row.update(
            snr_db=snr,
            achieved_snr_db=achieved,
            normalization_scale=float(scale.item()),
            noise_seed=seed + 1000000 + index,
        )
        manifest.append(row)
    result = {
        "target": torch.stack(labels),
        "echo": torch.stack(echoes),
        "scale": np.array(scales),
        "manifest": manifest,
    }
    if archive_path is not None:
        path = Path(archive_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            target=result["target"].numpy(),
            echo=result["echo"].numpy(),
            scale=result["scale"],
            kind=np.array([m["kind"] for m in manifest]),
            scene_sha256=np.array([m["scene_sha256"] for m in manifest]),
            snr_db=np.array([m["snr_db"] for m in manifest]),
        )
    return result


def batch_from_pairs(pairs, indices, operator):
    """将 CPU 归档中的 [B,nz,nx] 回波补零到设备上的 [B,Z,X]。"""
    target = pairs["target"][indices].to(operator.phi.device)
    measured = operator.pad(pairs["echo"][indices].to(operator.phi.device))
    return measured, target
