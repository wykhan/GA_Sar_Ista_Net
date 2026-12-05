"""显示层只处理幅值 dB；所有评测直接使用未截断的线性复数数组。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_comparison(path, images, x, z, bounds, title, reference="rma"):
    ix = np.flatnonzero((x >= bounds[0]) & (x <= bounds[1]))
    iz = np.flatnonzero((z >= bounds[2]) & (z <= bounds[3]))
    if len(ix) == 0 or len(iz) == 0:
        raise ValueError("显示 ROI 与网格没有交集")
    selected = {k: v[np.ix_(iz, ix)] for k, v in images.items()}
    baseline = selected.get(reference, next(iter(selected.values())))
    peak = max(float(np.abs(baseline).max()), 1e-30)
    figure, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 4.6), squeeze=False)
    for axis, (name, image) in zip(axes.flat, selected.items()):
        db = np.maximum(20 * np.log10(np.maximum(np.abs(image) / peak, 1e-12)), -40)
        handle = axis.imshow(
            db,
            origin="lower",
            cmap="turbo",
            vmin=-40,
            vmax=0,
            extent=[
                x[ix[0]] * 1000,
                x[ix[-1]] * 1000,
                z[iz[0]] * 1000,
                z[iz[-1]] * 1000,
            ],
            aspect="equal",
        )
        axis.set(title=name, xlabel="x (mm)", ylabel="z (mm)")
    figure.suptitle(title, fontsize=10)
    figure.subplots_adjust(right=0.88, wspace=0.35)
    figure.colorbar(handle, cax=figure.add_axes([0.91, 0.2, 0.015, 0.6]), label="dB, common peak")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
