"""二维近场雷达 ISTA-Net；公共接口不依赖训练脚本或旧工作区。"""

from .model import ISTANet2D, supervised_loss
from .physics import NearFieldOperator, classical_ista

__version__ = "1.0.0"
__all__ = ["ISTANet2D", "NearFieldOperator", "classical_ista", "supervised_loss"]
