"""Bundle reproducible experiment evidence, figures and a short Chinese report."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sar_ista_net.metrics import summarize_rows
from sar_ista_net.runtime import sha256, write_json


LABELS = {
    "planar/frozen_direct": "Planar: trained",
    "cylindrical/frozen_direct": "Cylinder: frozen",
    "cylindrical/frozen_L_compensation": "Cylinder: step compensation",
    "cylindrical/frozen_full_normalization": "Cylinder: full normalization",
    "cylindrical/matched_network": "Cylinder: trained",
    "cylindrical/matched_network_L_compensation": "Cylinder: trained + step",
    "planar/fista": "Planar: FISTA400",
    "cylindrical/fista": "Cylinder: FISTA400",
    "planar/rma": "Planar: RMA",
}


def read(path):
    return json.loads(path.read_text())


def save(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=170, bbox_inches="tight")
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def paired(rows, first, second, bootstrap, kind=None):
    """second-first, paired by exact scene hash/index. Bootstrap is stratified."""
    a = sorted([r for r in rows if r["method"] == first and (kind is None or r["kind"] == kind)], key=lambda x: x["index"])
    b = sorted([r for r in rows if r["method"] == second and (kind is None or r["kind"] == kind)], key=lambda x: x["index"])
    if [(r["index"], r["scene_sha256"], r["noise_seed"], r["snr_db"]) for r in a] != [
        (r["index"], r["scene_sha256"], r["noise_seed"], r["snr_db"]) for r in b]:
        raise AssertionError("unpaired comparison")
    x, y = [np.array([r["complex_nmse"] for r in values]) for values in (a, b)]
    delta = y - x
    boot_a, boot_b = x[bootstrap].mean(1), y[bootstrap].mean(1)
    result = {"first": first, "second": second, "kind": kind, "mean_difference_second_minus_first": float(delta.mean()),
            "mean_difference_ci95": np.quantile(boot_b - boot_a, [.025, .975]).tolist(),
            "relative_mean_change": float(y.mean() / x.mean() - 1),
            "relative_mean_change_ci95": np.quantile(boot_b / boot_a - 1, [.025, .975]).tolist(),
            "second_better_scene_count": int(np.sum(delta < 0)),
            "second_worse_scene_count": int(np.sum(delta > 0)), "count": len(x)}
    if kind is not None:
        result["relative_mean_change_ci_bonferroni_3"] = np.quantile(
            boot_b / boot_a - 1, [.05 / 6, 1 - .05 / 6]).tolist()
    return result


def figures(rows, summaries, comparisons, args, out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    audit = read(args.audit / "audit.json")
    # Physical geometry; coordinates are relative to the aperture centre.
    s = np.linspace(-.203, .203, 407)
    xx, yy = .6 * np.sin(s / .6), audit["geometry"]["central_standoff_m"] + .6 * (np.cos(s / .6) - 1)
    fig = plt.figure(figsize=(11, 4.5))
    ax = fig.add_subplot(121, projection="3d")
    for positions, distance, color, label in ((s, np.full_like(s, audit["geometry"]["central_standoff_m"]), "C1", "Planar"),
                                               (xx, yy, "C0", "Cylindrical")):
        for height in np.linspace(-.199, .199, 5):
            ax.plot(positions, distance, np.full_like(s, height), color=color, alpha=.65)
        for j in range(0, 407, 40):
            ax.plot([positions[j]] * 2, [distance[j]] * 2, [-.199, .199], color=color, alpha=.7)
        ax.plot([], [], [], color=color, label=label)
    tx, tz = np.meshgrid([-.2555, .2555], [-.511, .511])
    ax.plot_surface(tx, np.zeros_like(tx), tz, alpha=.12, color="green")
    ax.set(xlabel="x (m)", ylabel="standoff y (m)", zlabel="z (m)", title="Vertical array + horizontal motion")
    ax.legend(loc="upper left")
    ax = fig.add_subplot(122)
    ax.plot(s, np.full_like(s, audit["geometry"]["central_standoff_m"]), "C1", label="Planar")
    ax.plot(xx, yy, "C0", label="Cylindrical, R=0.6 m")
    ax.scatter(xx[::20], yy[::20], s=9, color="C0")
    ax.set(xlabel="x relative to aperture centre (m)", ylabel="standoff y (m)",
           title="Top view of the aperture (38.77 degree arc)", ylim=(.565, .625))
    ax.legend()
    fig.tight_layout()
    save(fig, out, "geometry")

    methods = list(LABELS)
    methods = [m for m in methods if m in summaries and "matched_network_L" not in m]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    main = methods[:5]
    positions = np.arange(4)
    for number, method in enumerate(main):
        values = [summaries[method]["overall"]["complex_nmse"]] + [summaries[method]["by_kind"][k]["complex_nmse"]
                                                                  for k in ("points", "segments", "shapes")]
        axes[0].bar(positions + (number - 2) * .15, values, width=.145, label=LABELS[method])
    axes[0].set(xticks=positions, xticklabels=["All", "Points", "Segments", "Shapes"], ylabel="Mean complex NMSE",
                title="Same 96 test truths; no fitted gain or phase")
    axes[0].legend(fontsize=7)
    p = sorted([r for r in rows if r["method"] == "planar/frozen_direct"], key=lambda r: r["index"])
    c = sorted([r for r in rows if r["method"] == "cylindrical/frozen_direct"], key=lambda r: r["index"])
    for kind, color in zip(("points", "segments", "shapes"), ("C0", "C1", "C2")):
        idx = [i for i, r in enumerate(p) if r["kind"] == kind]
        axes[1].scatter([p[i]["complex_nmse"] for i in idx], [c[i]["complex_nmse"] for i in idx], s=17, color=color, label=kind)
    axes[1].plot([.0003, 1], [.0003, 1], "k--", linewidth=.8)
    axes[1].set(xscale="log", yscale="log", xlabel="Planar NMSE", ylabel="Cylinder frozen NMSE", title="Paired scenes (identity shown)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save(fig, out, "performance")

    examples = {}
    for directory in (args.frozen, args.classical, args.matched):
        with np.load(directory / "examples.npz") as arrays:
            examples.update({k: arrays[k] for k in arrays.files})
    show = [("Truth", "truth"), ("Planar trained", "planar__frozen_direct"),
            ("Cylinder frozen", "cylindrical__frozen_direct"), ("Cylinder step", "cylindrical__frozen_L_compensation"),
            ("Cylinder trained", "cylindrical__matched_network")]
    fig, axes = plt.subplots(3, len(show), figsize=(13, 8), sharex="row", sharey="row")
    extent = [examples["x_m"][0], examples["x_m"][-1], examples["z_m"][0], examples["z_m"][-1]]
    for index, kind in enumerate(("points", "segments", "shapes")):
        peak = np.abs(examples["truth__" + str(index)]).max()
        for col, (label, key) in enumerate(show):
            image = examples[(key + "__" + str(index))]
            db = 20 * np.log10(np.maximum(np.abs(image) / peak, 1e-5))
            im = axes[index, col].imshow(db, origin="lower", extent=extent, vmin=-40, vmax=0, cmap="magma", aspect="auto", interpolation="nearest")
            if index == 0:
                iz, ix = np.unravel_index(np.abs(examples["truth__0"]).argmax(), image.shape)
                cx, cz = examples["x_m"][ix], examples["z_m"][iz]
                axes[index, col].set(xlim=(cx - .012, cx + .012), ylim=(cz - .012, cz + .012))
            else:
                axes[index, col].set(xlim=(-.22, .17), ylim=(-.12, .32))
            if index == 0:
                axes[index, col].set_title(label)
            if col == 0:
                axes[index, col].set_ylabel(("points: 24 mm zoom" if index == 0 else kind) + "\nz (m)")
            if index == 2:
                axes[index, col].set_xlabel("x (m)")
    fig.subplots_adjust(right=.91, hspace=.13, wspace=.08)
    fig.colorbar(im, cax=fig.add_axes([.93, .16, .012, .66]), label="dB relative to truth peak in each row")
    save(fig, out, "reconstructions")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for geometry, color in (("planar", "C1"), ("cylindrical", "C0")):
        trace = audit[geometry]["power_iterations"][0]["trace"]
        axes[0].semilogy(np.arange(1, len(trace) + 1), [r["relative_eigen_residual"] for r in trace], color=color, label=geometry)
    axes[0].set(xlabel="Power iterations", ylabel="Relative eigenvector residual", title="Normal-operator norm audit")
    axes[0].legend()
    with np.load(args.diagnostics / "point_spread_functions.npz") as psfs:
        for number, (iz, ix) in enumerate(((256, 256), (180, 160), (320, 390))):
            for geo, style in (("planar", "-"), ("cylindrical", "--")):
                a = np.abs(psfs[geo + "__" + str(number)][iz])
                a = 20 * np.log10(np.maximum(a / a.max(), 1e-5))
                axes[1].plot(np.arange(-20, 21), a[ix - 20:ix + 21], style, color="C" + str(number),
                             label=("point %d: " % number) + geo)
    axes[1].set(xlabel="Horizontal displacement (pixels)", ylabel="Relative PSF magnitude (dB)", ylim=(-45, 1), title="Matched adjoint point responses")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, out, "operator_diagnostics")

    controls = read(args.diagnostics / "gain_control_summary.json")
    fig, ax = plt.subplots(figsize=(7, 4))
    for method, label, style in (("direct", "Frozen direct", "o-"), ("step_only", "Step only", "s--"),
                                  ("full_normalization", "Consistent full normalization", "^-")):
        ax.plot([.5, 1, 2], [controls[str(g) + "/" + method]["complex_nmse"] for g in (.5, 1.0, 2.0)], style, label=label)
    ax.set(yscale="log", xticks=[.5, 1, 2], xlabel="Known gain applied to both A and y", ylabel="Mean complex NMSE",
           title="Pure-gain positive control: 12 validation scenes")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save(fig, out, "gain_control")


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read(args.frozen / "metrics.json") if not r["method"].endswith("/fista")]
    rows += [r for r in read(args.classical / "metrics.json") if r["method"].endswith("/fista")]
    rows += read(args.matched / "metrics.json")
    for method in {r["method"] for r in rows}:
        if len([r for r in rows if r["method"] == method]) != 96:
            raise AssertionError("expected exactly 96 scenes per method")
    methods = sorted({r["method"] for r in rows})
    summaries = {m: {"overall": summarize_rows([r for r in rows if r["method"] == m]),
                     "by_kind": {k: summarize_rows([r for r in rows if r["method"] == m and r["kind"] == k])
                                 for k in ("points", "segments", "shapes")}} for m in methods}
    rng = np.random.default_rng(20261209)
    bootstrap = np.concatenate([3 * rng.integers(0, 32, (20000, 32)) + k for k in range(3)], axis=1)
    comparisons = {"E1": paired(rows, "planar/frozen_direct", "cylindrical/frozen_direct", bootstrap),
        "E2_step": paired(rows, "cylindrical/frozen_direct", "cylindrical/frozen_L_compensation", bootstrap),
        "E2_full": paired(rows, "cylindrical/frozen_direct", "cylindrical/frozen_full_normalization", bootstrap),
        "matched_training": paired(rows, "cylindrical/frozen_direct", "cylindrical/matched_network", bootstrap)}
    kind_rng = np.random.default_rng(20261209)
    comparisons["E1_by_kind"] = {kind: paired(rows, "planar/frozen_direct", "cylindrical/frozen_direct",
        kind_rng.integers(0, 32, (20000, 32)), kind) for kind in ("points", "segments", "shapes")}
    write_json(out / "metrics.json", rows)
    with (out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "summary.json", summaries)
    write_json(out / "paired_statistics.json", dict(seed=20261209, bootstrap_replicates=20000,
        stratification="32 draws within each of points/segments/shapes",
        by_kind_seed=20261209, by_kind_adjustment="also report 98.333% percentile intervals (Bonferroni for 3 kinds)", comparisons=comparisons))
    write_json(out / "run_provenance.json", {
        "source_repository": "https://github.com/wykhan/sar-ista-net",
        "source_commit": "7a5216b6b5002aae82e60e160216751513e30425",
        "frozen_run": read(args.frozen / "run_metadata.json"),
        "matched_run": read(args.matched / "run_metadata.json"),
        "source_checkpoint": read(args.frozen / "source_provenance.json"),
        "matched_checkpoint": read(args.matched / "matched_provenance.json"),
        "training_source_sha256": read(args.matched.parent / "cylindrical_matched/source_sha256.json"),
        "release_source_sha256": {str(p): sha256(p) for p in
            [*sorted(Path("sar_ista_net").glob("*.py")), *sorted(Path(".").glob("*.py"))]},
        "environment": read(args.frozen / "environment.json")})
    copies = [(args.audit / "audit.json", "operator_audit.json"),
              (args.matched.parent / "cylindrical_matched/training_summary.json", "matched_training_summary.json"),
              (args.matched.parent / "cylindrical_matched/history.csv", "matched_training_history.csv"),
              (args.matched.parent / "cylindrical_matched/config_used.yaml", "matched_training_config.yaml"),
              (args.classical / "baseline_selection.json", "baseline_selection.json"),
              (args.classical / "solver_traces.json", "solver_traces.json"),
              (args.diagnostics / "gain_control_summary.json", "gain_control_summary.json"),
              (args.diagnostics / "gain_control_rows.json", "gain_control_rows.json"),
              (args.diagnostics / "psf_metrics.json", "psf_metrics.json"),
              (args.diagnostics / "physics_negative_control_summary.json", "physics_negative_control_summary.json"),
              (args.diagnostics / "physics_negative_control_rows.json", "physics_negative_control_rows.json"),
              (args.frozen / "normal_operator_diagnostics.json", "normal_operator_diagnostics.json"),
              (args.frozen / "freeze_check.json", "freeze_check.json")]
    for source, name in copies:
        shutil.copy2(source, out / name)
        if name.endswith(".csv"):
            # Canonical LF bytes keep the published SHA256 valid after Git
            # normalizes line endings on checkout.
            (out / name).write_text((out / name).read_text(), encoding="utf-8")
    # Representative measured pairs (first of each kind), not display arrays.
    arrays = {}
    for geometry in ("planar", "cylindrical"):
        with np.load(args.frozen / (geometry + "_test_pairs.npz")) as pairs:
            arrays[geometry + "_normalized_echo"] = pairs["echo"][:3]
            arrays[geometry + "_scale"] = pairs["scale"][:3]
            if geometry == "planar":
                arrays["physical_truth"] = pairs["target"][:3] * pairs["scale"][:3, None, None]
    np.savez_compressed(out / "representative_pairs.npz", **arrays)
    figures(rows, summaries, comparisons, args, out)
    write_report(args, out, summaries, comparisons)
    files = [p for p in out.iterdir() if p.is_file() and p.name != "artifact_manifest.json"]
    write_json(out / "artifact_manifest.json", {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(files)})
    print("REPORT_SAVED", out.resolve(), flush=True)


def write_report(args, out, summaries, comparisons):
    audit = read(args.audit / "audit.json")
    training = read(args.matched.parent / "cylindrical_matched/training_summary.json")
    normal = read(args.frozen / "normal_operator_diagnostics.json")
    normres = np.mean([r["relative_residual_after_best_scalar"] for r in normal])
    psfs = read(args.diagnostics / "psf_metrics.json")
    physics = read(args.diagnostics / "physics_negative_control_summary.json")
    e1, step, full, match = [comparisons[k] for k in ("E1", "E2_step", "E2_full", "matched_training")]
    table = "\n".join("| %s | %.6f | %.6f | %.6f |" % (LABELS[m], summaries[m]["overall"]["complex_nmse"],
        summaries[m]["overall"]["amplitude_nmse"], summaries[m]["overall"]["observed_relative_residual"])
        for m in LABELS if m in summaries)
    ci = e1["relative_mean_change_ci95"]
    kind_table = "\n".join("| %s | %.6f | %.6f | %+.2f%% | [%+.2f%%, %+.2f%%] | [%+.2f%%, %+.2f%%] |" % (
        name, summaries["planar/frozen_direct"]["by_kind"][kind]["complex_nmse"],
        summaries["cylindrical/frozen_direct"]["by_kind"][kind]["complex_nmse"],
        comparisons["E1_by_kind"][kind]["relative_mean_change"] * 100,
        *[v * 100 for v in comparisons["E1_by_kind"][kind]["relative_mean_change_ci95"]],
        *[v * 100 for v in comparisons["E1_by_kind"][kind]["relative_mean_change_ci_bonferroni_3"]])
        for kind, name in (("points", "点目标"), ("segments", "线段"), ("shapes", "块状")))
    protocol_link = os.path.relpath(Path(__file__).resolve().parent / "EXPERIMENT_PROTOCOL.md", out.resolve())
    checkpoint_link = os.path.relpath(args.matched.parent / "cylindrical_matched/best.pt", out)
    released = Path(__file__).resolve().parent / "pretrained/cylindrical_matched.pt"
    if released.exists() and sha256(released) == sha256(args.matched.parent / "cylindrical_matched/best.pt"):
        checkpoint_link = os.path.relpath(released, out.resolve())
    text = f'''# SAR-ISTA-Net 跨观测几何探索实验报告

日期：2026-12-09。源版本：`7a5216b6b5002aae82e60e160216751513e30425`。

## 主要结论

**在本次 0.6 m、38.77° 有限角度柱面孔径、相同二维场景与采样条件下，总平均未发现显著退化，但分类型存在差异。**
原权重平面平均复数 NMSE 为 {summaries['planar/frozen_direct']['overall']['complex_nmse']:.6f}，
冻结迁移柱面为 {summaries['cylindrical/frozen_direct']['overall']['complex_nmse']:.6f}，相对变化
{e1['relative_mean_change']*100:+.2f}%，配对分层 bootstrap 95% 区间
[{ci[0]*100:+.2f}%，{ci[1]*100:+.2f}%]。这是当前模型和场景集合的有限证据，不能据此宣称任意观测几何均可泛化。
点目标相对误差增加约13.2%、线段约1.9%、块状略改善；不能把总平均接近解释为所有目标类型都不退化。

步长补偿相对直接迁移的 NMSE 变化为 {step['relative_mean_change']*100:+.4f}%，完整一致归一化为
{full['relative_mean_change']*100:+.4f}%。前者的作用很小，后者略变差；**没有观察到有实际意义的归一化收益**。

## 设置与可比性

保留原 512×512 复数图像、200×407 相位中心孔径、78.8 GHz、1/2 mm 水平/竖直采样、
0.6143104 m 中央距离、原 RMS 频谱增益及输入归一化。竖直直线阵列沿水平圆弧运动，
路径0.406 m、半径0.6 m、角度38.7701°；柱轴在 y=d−R=0.0143104 m。
目标仍在原 Cartesian 二维平面；不是三维体重建。圆弧边缘距平面0.5802959 m。
固定路径长度时，圆弧的水平投影为0.3982984 m、平面为0.406 m；没有声称二者的视角覆盖完全相同。

两种几何共享完全相同的真值、噪声方向及15–30 dB SNR；只改变观测位置。训练/验证/测试
384/64/96场景，点、线段、块状目标各占测试集32个。检查真值散列配对及划分无重叠。
全部为匹配离散算子的有标签仿真，未采集或评估柱面实测数据。
CNN、阈值和学习步长参数冻结，散列保持一致。柱面对照从头训练同一网络，原训练超参数、
相同种子、只按验证集选择：完成{training['completed_epochs']}轮，最优第{training['best_epoch']}轮，
耗时{training['training_seconds']:.1f}秒。没有使用测试集选择模型。

![采集几何](geometry.png)

## E1/E2 结果

| 方法 | 复数 NMSE ↓ | 幅值 NMSE ↓ | 回波相对残差 ↓ |
|---|---:|---:|---:|
{table}

所有指标直接来自线性复数数组，不拟合输出增益/相位。FISTA在12个固定验证场景中选择
正则强度，测试400步、包含回溯；不是已证明达到最优解的基准。平面RMA仅作原结果参考，
没有把平面逆核冒充柱面逆算法。

柱面匹配训练相对冻结迁移的平均 NMSE 变化为 {match['relative_mean_change']*100:+.2f}%，
配对95%区间 [{match['relative_mean_change_ci95'][0]*100:+.2f}%，{match['relative_mean_change_ci95'][1]*100:+.2f}%]。
这里仅有一个训练种子；这个区间反映测试场景变化，不覆盖训练随机性，不能把该差异全部解释为几何耦合。

| 类型 | 平面NMSE | 柱面冻结NMSE | 相对变化 | 配对95%区间 | 三类别校正区间 |
|---|---:|---:|---:|---:|---:|
{kind_table}

每类32个场景。最后一列为单项98.33%百分位区间，按三类别Bonferroni处理、近似对应家族95%覆盖。
这是探索性分组分析，没有跨训练种子的推断；应同时看绝对NMSE和相对变化。
校正后，线段的小幅退化区间仍为正；点目标区间跨零，其13.2%的点估计应作为待复核线索。

![分类型指标与配对比较](performance.png)

![每类预先固定第一个场景；点目标行放大真值最强点附近24mm窗口；所有方法共用该行真值峰值](reconstructions.png)

## 为什么归一化作用有限

原实现已经具有三层尺度机制：固定频谱RMS增益、s=max|Aᴴy|的样本尺度、以及每阶段
τ=2 sigmoid(a)/D。必须把原分母D、真实L=||AᴴA||₂和上界分开。
两种几何的L估计分别为 {audit['planar']['lambda_max_estimate']:.6f} 和
{audit['cylindrical']['lambda_max_estimate']:.6f}，比值 {audit['compensation']['L_arc_over_L_planar']:.8f}。
两次独立幂迭代均达到2e-6特征向量残差容差。原D={audit['compensation']['source_step_denominator']:.6f}；
E1固定该D；E2改为D×L_arc/L_planar={audit['compensation']['compensated_step_denominator']:.6f}，
即步长乘{audit['compensation']['step_multiplier']:.8f}。没有把上界变紧产生的变化当成几何尺度变化。
曲面算子的保守Schur上界为{audit['geometry']['certified_arc_schur_bound']:.3f}，远大于实际L估计；
不同构造方法的上界松紧不能用来衡量真实几何尺度失配。E1所用D是冻结的原训练标定，不宣称它是曲面的已证明上界。

完整尺度对照另取α=sqrt(L_planar/L_arc)，同时缩放A和物理测量y；重算s'=α²s、
网络输入y_net/α，输出乘α²返回原图像坐标。它与步长补偿分开实施。

纯增益正对照（12个验证场景）中，将A和y同时乘0.5或2：直接迁移NMSE分别约0.5931、7.8451，
仅补偿步长仍约0.5953、8.3809；完整一致归一化均恢复原0.076745，输出差异为0。
这证明完整归一化实现正确，也说明**仅改步长不能保证整个带初始化与样本尺度的网络对数值增益不变**。
该人为正对照不代表实际柱面几何存在同样大小的增益失配。

![谱范数收敛与点响应](operator_diagnostics.png)

![人为数值增益正对照](gain_control.png)

## 剩余差距能够说明什么

归一化正规算子作用在相同真值上的差异具有非标量成分：即使拟合一个实标量，平均相对残差
仍为{normres:.4f}。但三个固定点的主峰位置均正确，幅值点响应相似度为
{min(r['magnitude_cosine'] for r in psfs):.4f}–{max(r['magnitude_cosine'] for r in psfs):.4f}。
因此观测算子的确变化了，近似相似的局部成像响应可能有利于冻结先验继续使用；这只是解释线索。
总平均差异虽小，点/线目标的类别相关变化仍需复核；不能把这些变化直接归于CNN。
现有结果说明单纯尺度补偿不足以解释或消除这些变化，但不能给出尺度因素的因果贡献百分比。
非标量成像响应、有效视角覆盖和训练随机性的贡献尚未分离。

作为独立负对照，对同样12个柱面验证场景故意保留旧平面A/Aᴴ，平均复数NMSE为
{physics['wrong_planar_physics']['complex_nmse']:.6f}；正确替换柱面A/Aᴴ为
{physics['correct_cylindrical_physics']['complex_nmse']:.6f}。这说明正确更换物理算子是本实验迁移有效的必要操作，
并不是把柱面测量直接当成平面测量也能得到相同结果。该负对照不并入E1主比较。

## 限制及下一阶段

本阶段采用继承的离散RM/角谱近似，将场在真实柱面位置求值，R→∞严格回到旧算子；
小网格complex128密集伴随/自动梯度测试、全尺寸平面极限及伴随检查通过。但保留了原有
inclusive-linspace/FFT色散和有限周期网格；不是精确自由空间Green函数、宽带FMCW或实际
Tx/Rx多基地MIMO仿真。等效相位中心不包含真实MIMO基线误差、方向图、人体遮挡/多径，
38.77°片段也不代表完整360°安检。原竖直采样约定同样保留，不能把采样或离散模型限制排除在解释之外。

最值得继续研究的是**分类型差异是否稳定，以及泛化成立的边界**：先增加训练种子，并对点/线目标
按位置和SNR分层复核，再用小规模自由空间前向模型核验现有结论；随后分别改变
角度跨度、有效视角和采样密度，配套同几何训练参考，分离信息量变化与学习参数的适配需求。
当前证据不足以把“深度展开网络必然存在严重跨几何缺陷”作为论文前提；本阶段不追加三维、PnP或复杂网络。

## 复现与交付

- 完整操作定义及命令：[实验协议]({protocol_link})。
- 逐场景数据：[metrics.csv](metrics.csv)、[summary.json](summary.json)、[配对统计](paired_statistics.json)。
- [算子审计与收敛轨迹](operator_audit.json)、[训练摘要](matched_training_summary.json)、[训练历史](matched_training_history.csv)。
- [代表性输入数据](representative_pairs.npz)：各类型第一个场景的原尺度复数真值、两种几何归一化回波和恢复尺度；
  归一化回波须先按对应算子pad，不能作为infer.py的未编码物理回波输入。
- 本地`outputs/`保留96个测试场景、柱面训练/验证数据、源代码快照、完整重建示例及日志；
  大数组不提交Git，可由配置和种子生成。选中权重：[cylindrical_matched.pt]({checkpoint_link})；
  仓库发布副本位于`pretrained/cylindrical_matched.pt`。
- [文件散列清单](artifact_manifest.json)。Bootstrap为分类型配对、20000次、种子20261209；分组同时报告三类别Bonferroni区间，未进行预注册等效性检验。

物理背景参考：[3DRIED](https://doi.org/10.3390/rs13173366)；柱面MIMO成像背景参考
[Li等：Efficient Near-Field Imaging Using Cylindrical MIMO Arrays](https://arxiv.org/abs/2101.08982)。
具体数值与结论均来自本仓库实验，没有将这些文献的真实系统结果作为本实验验证。
'''
    (out / "report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=Path("outputs/classical_and_frozen"))
    parser.add_argument("--classical", type=Path, default=Path("outputs/classical_and_frozen"))
    parser.add_argument("--matched", type=Path, default=Path("outputs/matched_geometry_test"))
    parser.add_argument("--audit", type=Path, default=Path("outputs/geometry_audit_refined"))
    parser.add_argument("--diagnostics", type=Path, default=Path("outputs/geometry_diagnostics"))
    parser.add_argument("--output", type=Path, default=Path("reports/geometry_exploration"))
    run(parser.parse_args())
