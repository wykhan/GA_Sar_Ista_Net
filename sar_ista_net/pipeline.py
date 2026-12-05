"""回波预处理与共用推理流程，供 infer.py / evaluate.py 调用。

轴约定：物理回波 [range_bin,z,x]；图像 [range_bin,Z,X]。
MAT 中的快时间 ADC 先做距离 FFT；NPY/NPZ 输入已经完成距离 FFT。
"""

import json
from pathlib import Path

import numpy as np
import torch

from .data import scene_coordinates
from .physics import classical_ista
from .raw_io import inspect_raw_mat, load_single_rx_aperture
from .runtime import make_operator, sha256, state_sha256

METHODS = ("rma", "ista", "ista_net")


class IncompleteCaptureError(ValueError):
    """采集帧不足；不能通过补零冒充相同完整孔径。"""


def bin_range_m(matlab_bin: int, capture: dict) -> float:
    """沿用 3DRIED demo 的一基距离公式；数组访问仍使用 bin-1。"""
    return (
        299792458.0
        / 2
        * (
            matlab_bin
            * capture["sample_rate_hz"]
            / (capture["chirp_slope_hz_s"] * capture["range_fft_size"])
            - capture["instrument_delay_s"]
        )
    )


def inspect_capture(path: Path, config: dict, capture: dict) -> dict:
    metadata = inspect_raw_mat(path)
    nz, nx = config["geometry"]["physical_shape"]
    required = max(
        iz * nx + int(np.floor((iz + 1) / nz * capture["motion_error_samples"])) + nx
        for iz in range(nz)
    )
    frames = min(int(metadata["dimensions"]["numFrames"]), metadata["cell_array_stored_shape"][0])
    if frames < required:
        raise IncompleteCaptureError("帧数 %d，完整孔径需要 %d：%s" % (frames, required, path))
    rf = metadata["rf_params_file_units"]
    if not np.isclose(rf["sampleRate"] * 1e6, capture["sample_rate_hz"], rtol=1e-6):
        raise ValueError("MAT 采样率与 capture 配置不符")
    if not np.isclose(rf["freqSlope"] * 1e12, capture["chirp_slope_hz_s"], rtol=1e-6):
        raise ValueError("MAT 调频斜率与 capture 配置不符")
    if (
        int(metadata["dimensions"]["numSamples"]) != capture["range_fft_size"]
        or int(metadata["dimensions"]["numChirpsPerFrame"]) != 1
    ):
        raise ValueError("当前适配器要求每帧单 chirp，ADC 样本数等于距离 FFT 长度")
    metadata.update(required_frames=required, available_frames=frames)
    return metadata


def read_echoes(path: Path, bins: list, config: dict, capture: dict):
    """返回未经过 gain / 归一化的复数距离聚焦回波。"""
    path = Path(path)
    nfft = capture["range_fft_size"]
    if not bins or len(set(bins)) != len(bins) or any(b < 1 or b > nfft for b in bins):
        raise ValueError("--bins 必须是 1..FFT 长度内互不重复的 MATLAB 距离单元")
    before = path.stat()
    digest_before = sha256(path)
    metadata = {"input_file": path.name, "input_sha256": digest_before}
    if path.suffix.lower() == ".mat":
        metadata["capture"] = inspect_capture(path, config, capture)
        nz, nx = config["geometry"]["physical_shape"]
        adc, preprocessing = load_single_rx_aperture(
            path,
            rx_index=capture["rx_index"],
            nx=nx,
            nz=nz,
            motion_error_samples=capture["motion_error_samples"],
            serpentine_correct=capture["serpentine_correct"],
        )
        # FFT 不取 abs：保留成像所需的复数幅度与相位。
        spectrum = np.fft.fft(adc, n=nfft, axis=-1).astype(np.complex64)
        echo = np.moveaxis(spectrum[:, :, np.array(bins) - 1], -1, 0)
        metadata["preprocessing"] = preprocessing
    elif path.suffix.lower() == ".npy":
        echo = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            echo = archive["echo"]
    else:
        raise ValueError("输入支持 3DRIED .mat、距离聚焦复数 .npy 或带 echo 字段的 .npz")
    if echo.ndim == 2:
        echo = echo[None]
    expected = (len(bins), *config["geometry"]["physical_shape"])
    if echo.shape != expected or not np.iscomplexobj(echo) or not np.isfinite(echo).all():
        raise ValueError("需要有限复数距离回波，形状应为 %s，实际为 %s" % (expected, echo.shape))
    if not np.any(echo):
        raise ValueError("输入回波能量为零")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (
        after.st_size,
        after.st_mtime_ns,
    ) or digest_before != sha256(path):
        raise RuntimeError("读取期间输入文件改变")
    metadata["input_unchanged"] = True
    ranges = np.array([bin_range_m(b, capture) for b in bins], dtype=np.float64)
    return echo.astype(np.complex64), ranges, metadata


@torch.no_grad()
def reconstruct_echoes(
    echo,
    ranges,
    config,
    model,
    device,
    methods=METHODS,
    ista_iterations=200,
    lambda_relative=0.01,
):
    """归一化仅由输入确定；输出乘回 scale，支持正确的跨距离 MIP。

    不同距离重建对应不同物理算子；冻结的网络参数保持不变。
    """
    if not methods or any(name not in METHODS for name in methods):
        raise ValueError("未知成像方法")
    if ista_iterations < 1 or lambda_relative < 0:
        raise ValueError("ISTA 迭代数须为正，正则强度须非负")
    state_before = state_sha256(model)
    images = {name: [] for name in methods}
    scales = []
    for physical, distance in zip(echo, ranges):
        operator = make_operator(config, device, distance)
        encoded = operator.encode_raw_echo(torch.from_numpy(physical).to(device)[None])
        scale = operator.normalization_scale(encoded)
        measurement = encoded / scale
        for method in methods:
            if method == "ista_net":
                prediction = model(measurement, operator)
            elif method == "rma":
                prediction = operator.rma(measurement)
            else:
                prediction = classical_ista(measurement, operator, ista_iterations, lambda_relative)
            if not torch.isfinite(prediction).all():
                raise FloatingPointError("成像输出含 NaN/Inf：" + method)
            images[method].append((prediction * scale)[0].cpu().numpy())
        scales.append(float(scale))
    if state_sha256(model) != state_before:
        raise RuntimeError("推理修改了模型参数")
    return {name: np.stack(values) for name, values in images.items()}, np.array(scales)


def save_images(path, images, echo, bins, ranges, scales, config, metadata):
    x, z = scene_coordinates(config["geometry"])
    # 保存 JSON 字符串而非 Python 对象，读取时不需要 allow_pickle=True。
    np.savez_compressed(
        path,
        **images,
        echo=echo,
        matlab_bins=np.array(bins),
        ranges_m=ranges,
        scales=scales,
        x_m=x,
        z_m=z,
        metadata_json=json.dumps({**metadata, "geometry": config["geometry"]}),
    )


def load_images(path):
    with np.load(path, allow_pickle=False) as archive:
        images = {key: archive[key] for key in METHODS if key in archive}
        auxiliary = {
            key: archive[key] for key in ("echo", "matlab_bins", "ranges_m", "scales", "x_m", "z_m")
        }
        metadata = json.loads(str(archive["metadata_json"]))
    if not images:
        raise ValueError("归档中没有成像方法的输出")
    return images, auxiliary, metadata
