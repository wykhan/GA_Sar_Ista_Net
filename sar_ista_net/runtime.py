"""配置、设备、checkpoint 与可复现运行的公共工具。"""

import hashlib
import json
import os
from pathlib import Path
import platform
from typing import Optional

# 必须在首次 CUDA 运算之前设置；调用入口也会提前设置。
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import yaml

from .model import ISTANet2D
from .physics import NearFieldOperator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "pretrained/ista_net_2d.pt"


def read_config(path: Path) -> dict:
    """配置中不包含数据集或旧工作区的绝对路径。"""
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def write_json(path: Path, value: object) -> None:
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_sha256(model: torch.nn.Module) -> str:
    """按参数名排序，检测推理/评测前后权重是否改变。"""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def setup_device(device: str, seed: int = 20261205) -> torch.device:
    selected = torch.device(device)
    if selected.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用；请在可访问 GPU 的会话运行，或指定 --device cpu")
        torch.cuda.set_device(selected)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return selected


def make_operator(config: dict, device: str, range_m: Optional[float] = None) -> NearFieldOperator:
    geometry = {
        k: v for k, v in config["geometry"].items() if k not in ("x_offset_m", "z_offset_m")
    }
    if range_m is not None:
        geometry["range_m"] = float(range_m)
    aperture = geometry.pop("aperture", "planar")
    denominator = geometry.pop("step_denominator", None)
    if aperture == "cylindrical":
        from .cylindrical import CylindricalOperator
        operator = CylindricalOperator(**geometry, device=device)
    elif aperture == "planar":
        operator = NearFieldOperator(**geometry, device=device)
    else:
        raise ValueError("unknown aperture: " + aperture)
    if denominator is not None:
        if not np.isfinite(denominator) or denominator <= 0:
            raise ValueError("step_denominator must be finite and positive")
        operator.lipschitz_bound.fill_(float(denominator))
    return operator


def load_model(checkpoint: Path, device: str):
    """只加载可信 checkpoint；PyTorch 2.0 的 torch.load 使用 pickle。

    使用 checkpoint 内的网络/几何配置，防止随意更换模型形状。
    旧 checkpoint 中的 hammer/output_dir 路径从未用于新项目的 I/O。
    """
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, map_location=device)
    config = payload["config"]
    model = ISTANet2D(**config["model"]).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    return (
        model,
        config,
        {
            "checkpoint_sha256": sha256(checkpoint),
            "model_state_sha256": state_sha256(model),
            "selected_epoch": payload.get("epoch"),
        },
    )


def fresh_directory(path: Path) -> Path:
    """已有结果不会被悄悄覆盖。"""
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError("输出目录非空，请指定新目录：" + str(path))
    path.mkdir(parents=True, exist_ok=True)
    return path


def environment(device: str) -> dict:
    import h5py
    import matplotlib

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "h5py": h5py.__version__,
        "matplotlib": matplotlib.__version__,
        "PyYAML": yaml.__version__,
        "cuda_build": torch.version.cuda,
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None
        ),
        "deterministic_algorithms": True,
        "tf32": False,
    }
