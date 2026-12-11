#!/usr/bin/env python
"""Redraw the remaining manuscript figures in the reference-paper style.

Figures 7--9 are already handled separately.  This script creates paper-style
variants for Figures 3, 4, 5, 6, 10, and 11 without overwriting the originals.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image
from scipy.signal import savgol_filter


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spherical_blast_pinn.contact_air.data import load_case  # noqa: E402
from spherical_blast_pinn.contact_air.experiments import load_manifest  # noqa: E402
from make_training_loss_figure import (  # noqa: E402
    components as loss_components,
    read as read_loss_log,
    smooth_to_tolerance,
)


OUT = ROOT / "outputs/paper_figures_20261210/figures"
DATA = ROOT / "outputs/paper_figures_20261210/data"
CACHE = ROOT / "outputs/fullframes/cache/r50_full.npz"
PRED = (
    ROOT
    / "outputs/old_mode_integrated_shock_contact_smooth/"
    "selected_prediction_1024.npz"
)
FIXED_LOSS_LOG = (
    ROOT
    / "outputs/old_mode_integrated_shock_contact_smooth_fixedlog/"
    "run_6600/fixed_loss_log.jsonl"
)
MANIFEST = (
    ROOT
    / "outputs/old_mode_integrated_shock_contact_smooth/"
    "split/split_manifest_run.npz"
)

BLUE = "#2F5D9B"
RED = "#B84B45"
GREEN = "#3F866C"
ORANGE = "#C67A3C"
PURPLE = "#8666A3"
FIG04_DATA = "#000080"
FIG04_EQUATION = "#008000"
FIG04_BOUNDARY = "#FF0000"
FIG04_INITIAL = "#800080"
INK = "#202020"
GRAY = "#6F6F6F"
LIGHT_GRAY = "#D5D5D5"
GRID = "#E4E4E4"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Arial",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "font.size": 8.2,
            "axes.labelsize": 8.8,
            "axes.titlesize": 9.2,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.65,
            "axes.edgecolor": GRAY,
            "xtick.color": "#4D4D4D",
            "ytick.color": "#4D4D4D",
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _panel_label(ax, label: str, x: float = -0.11, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        fontstyle="italic",
        fontfamily="DejaVu Serif",
        color=INK,
        clip_on=False,
    )


def _grid(ax, which: str = "major") -> None:
    ax.grid(
        True,
        which=which,
        color=GRID,
        linestyle=":",
        linewidth=0.55,
        alpha=1.0,
    )
    ax.set_axisbelow(True)


def _save(fig, name: str) -> None:
    png = OUT / f"{name}.png"
    pdf = OUT / f"{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    with Image.open(png) as raster:
        raster.convert("RGB").save(
            png,
            format="PNG",
            dpi=(300, 300),
            optimize=True,
        )
    print("written", png, pdf)


def _display_smooth(values: np.ndarray, window: int = 101, poly: int = 3):
    values = np.asarray(values, dtype=float)
    width = min(int(window), values.size if values.size % 2 else values.size - 1)
    if width < 5 or width <= poly:
        return values
    return savgol_filter(values, width, poly, mode="interp")


def _figure04_loss() -> None:
    rows = [
        row
        for row in read_loss_log(FIXED_LOSS_LOG)
        if "error" not in row and int(row.get("loop", -1)) >= 0
    ]
    rows.sort(key=lambda row: int(row["loop"]))
    loop = np.asarray([int(row["loop"]) for row in rows], dtype=float)
    raw_values = {
        name: np.asarray(
            [loss_components(row)[name] for row in rows],
            dtype=float,
        )
        for name in ("数据损失", "方程残差", "边界损失", "初始损失")
    }
    values, chosen_window, _ = smooth_to_tolerance(
        raw_values,
        loop,
        threshold=0.08,
    )
    print(f"Figure 4 display smoothing window = {chosen_window} points")
    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    styles = {
        "数据损失": (FIG04_DATA, "-"),
        "方程残差": (FIG04_EQUATION, "--"),
        "边界损失": (FIG04_BOUNDARY, "-."),
        "初始损失": (FIG04_INITIAL, ":"),
    }
    for name, (color, linestyle) in styles.items():
        ax.plot(
            loop,
            np.maximum(values[name], 1.0e-12),
            color=color,
            linestyle=linestyle,
            linewidth=1.35,
            label=name,
        )
    ax.set_yscale("log")
    ax.set_xlim(float(loop.min()), float(loop.max()))
    ax.set_xlabel("迭代次数")
    ax.set_ylabel("未加权损失（对数坐标）")
    _grid(ax, "major")
    _grid(ax, "minor")
    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.96,
        edgecolor=LIGHT_GRAY,
        fancybox=False,
    )
    _panel_label(ax, "(a)", x=-0.085, y=1.01)
    _save(fig, "图4_训练损失_论文风")


def _boundary_data():
    case = load_case(CACHE, role="train")
    pred = np.load(PRED)
    times = np.asarray(pred["times"], dtype=float)
    rc = np.asarray(pred["contact_radius"], dtype=float)[:, 0]
    rs = np.asarray(pred["shock_radius"], dtype=float)

    ct = np.asarray(case.contact.times, dtype=float)
    low = np.asarray(case.contact.low, dtype=float)
    up = np.asarray(case.contact.up, dtype=float)
    cvalid = np.asarray(case.contact.valid, dtype=bool)
    cgood = cvalid & np.isfinite(low) & np.isfinite(up)
    cgood &= (ct >= times[0]) & (ct <= times[-1])
    ct, low, up = ct[cgood], low[cgood], up[cgood]
    center = 0.5 * (low + up)
    rc_at = np.interp(ct, times, rc)
    c_error = np.zeros_like(rc_at)
    below = rc_at < low
    above = rc_at > up
    c_error[below] = (rc_at - low)[below]
    c_error[above] = (rc_at - up)[above]

    st = np.asarray(case.shock.times, dtype=float)
    sr = np.asarray(case.shock.radii, dtype=float)
    svalid = np.asarray(case.shock.valid, dtype=bool)
    sgood = svalid & np.isfinite(sr)
    sgood &= (st >= times[0]) & (st <= times[-1])
    st, sr = st[sgood], sr[sgood]
    rs_at = np.interp(st, times, rs)
    s_error = (rs_at - sr) * 1000.0

    manifest = load_manifest(MANIFEST)
    test_frames = np.asarray(
        manifest.case_array("r50_full", "contact_test"), dtype=np.int64
    )
    test_times = np.asarray(case.contact.times, dtype=float)[test_frames]
    return {
        "times": times,
        "rc": rc,
        "rs": rs,
        "ct": ct,
        "low": low,
        "up": up,
        "center": center,
        "c_error_mm": c_error * 1000.0,
        "st": st,
        "sr": sr,
        "s_error_mm": s_error,
        "test_lo_us": float(np.min(test_times)) * 1e6,
        "test_hi_us": float(np.max(test_times)) * 1e6,
    }


def _figure05_06_boundaries() -> None:
    data = _boundary_data()
    metrics = json.loads(
        (DATA / "fig05_06_metrics.json").read_text(encoding="utf-8")
    )

    # Contact boundary.
    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.15),
        gridspec_kw={"width_ratios": [1.05, 1.30]},
        layout="constrained",
    )
    ct = data["ct"]
    zoom = (ct >= 900e-6) & (ct <= 1000e-6)
    ax.fill_between(
        ct[zoom] * 1e6,
        data["low"][zoom] * 1000.0,
        data["up"][zoom] * 1000.0,
        color="#D9D9D9",
        step="mid",
        linewidth=0,
        label="ALE 接触区间",
    )
    ax.plot(
        ct[zoom] * 1e6,
        data["center"][zoom] * 1000.0,
        color=INK,
        linewidth=1.05,
        label="区间中心",
    )
    pz = (data["times"] >= 900e-6) & (data["times"] <= 1000e-6)
    ax.plot(
        data["times"][pz] * 1e6,
        _display_smooth(data["rc"], 151)[pz] * 1000.0,
        color=BLUE,
        linewidth=1.35,
        label="PINN",
    )
    ax.set_xlim(900.0, 1000.0)
    ax.set_xlabel("时间 $t$ (μs)")
    ax.set_ylabel("$R_c$ (mm)")
    _grid(ax)
    ax.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.96,
        edgecolor=LIGHT_GRAY,
        fancybox=False,
    )
    _panel_label(ax, "(a)")

    ax2.axvspan(
        data["test_lo_us"],
        data["test_hi_us"],
        color=ORANGE,
        alpha=0.10,
        linewidth=0,
        label="独立测试区",
    )
    ax2.plot(
        ct * 1e6,
        _display_smooth(data["c_error_mm"], 151),
        color=BLUE,
        linewidth=1.0,
    )
    ax2.axhline(0.0, color=INK, linewidth=0.8)
    ax2.set_xlim(ct[0] * 1e6, ct[-1] * 1e6)
    ax2.set_xlabel("时间 $t$ (μs)")
    ax2.set_ylabel("接触面误差 (mm)")
    _grid(ax2)
    full_metric = metrics["contact"]["full"]
    test_metric = metrics["contact"]["test"]
    ax2.text(
        0.02,
        0.96,
        f"全段 MAE {full_metric['mae_mm']:.3f} mm   "
        f"RMSE {full_metric['rmse_mm']:.3f} mm\n"
        f"测试段 MAE {test_metric['mae_mm']:.3f} mm   "
        f"RMSE {test_metric['rmse_mm']:.3f} mm",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color="#444444",
        bbox={
            "facecolor": "white",
            "edgecolor": "#E2E2E2",
            "boxstyle": "square,pad=0.30",
            "alpha": 0.95,
        },
    )
    _panel_label(ax2, "(b)")
    _save(fig, "图5_接触面重构精度_论文风")

    # Shock boundary.
    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.15),
        gridspec_kw={"width_ratios": [1.05, 1.30]},
        layout="constrained",
    )
    st = data["st"]
    zoom = (st >= 980e-6) & (st <= 1000e-6)
    ax.plot(
        st[zoom] * 1e6,
        data["sr"][zoom] * 1000.0,
        color=INK,
        linewidth=1.25,
        label="ALE 激波面",
    )
    pz = (data["times"] >= 980e-6) & (data["times"] <= 1000e-6)
    ax.plot(
        data["times"][pz] * 1e6,
        _display_smooth(data["rs"], 151)[pz] * 1000.0,
        color=BLUE,
        linewidth=1.35,
        label="PINN",
    )
    ax.set_xlim(980.0, 1000.0)
    ax.set_xlabel("时间 $t$ (μs)")
    ax.set_ylabel("$R_s$ (mm)")
    _grid(ax)
    ax.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.96,
        edgecolor=LIGHT_GRAY,
        fancybox=False,
    )
    _panel_label(ax, "(a)")

    ax2.axvspan(
        data["test_lo_us"],
        data["test_hi_us"],
        color=ORANGE,
        alpha=0.10,
        linewidth=0,
        label="独立测试区",
    )
    ax2.plot(
        st * 1e6,
        _display_smooth(data["s_error_mm"], 151),
        color=BLUE,
        linewidth=1.0,
    )
    ax2.axhline(0.0, color=INK, linewidth=0.8)
    ax2.set_xlim(st[0] * 1e6, st[-1] * 1e6)
    ax2.set_xlabel("时间 $t$ (μs)")
    ax2.set_ylabel("激波面误差 (mm)")
    _grid(ax2)
    full_metric = metrics["shock"]["full"]
    test_metric = metrics["shock"]["test"]
    ax2.text(
        0.02,
        0.96,
        f"全段 MAE {full_metric['mae_mm']:.3f} mm   "
        f"RMSE {full_metric['rmse_mm']:.3f} mm\n"
        f"测试段 MAE {test_metric['mae_mm']:.3f} mm   "
        f"RMSE {test_metric['rmse_mm']:.3f} mm",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color="#444444",
        bbox={
            "facecolor": "white",
            "edgecolor": "#E2E2E2",
            "boxstyle": "square,pad=0.30",
            "alpha": 0.95,
        },
    )
    _panel_label(ax2, "(b)")
    _save(fig, "图6_激波面重构精度_论文风")


def _gap_figure() -> None:
    data = np.load(DATA / "flow_data.npz")
    metrics = json.loads(
        (DATA / "flow_metrics.json").read_text(encoding="utf-8")
    )
    times = np.asarray(data["times"], dtype=float) * 1e6
    radius = np.asarray(data["r_grid"], dtype=float) * 1000.0
    gap_lo, gap_hi = np.asarray(metrics["gap_time_range_s"], dtype=float) * 1e6

    printed_l2 = {
        "rho": {"full": 4.46, "no_pde": 4.73, "data_only": 5.73},
        "u": {"full": 3.63, "no_pde": 6.02, "data_only": 5.78},
        "p": {"full": 2.64, "no_pde": 3.00, "data_only": 2.38},
    }
    columns = (
        ("ref", "ALE 参考"),
        ("full", "完整 PINN"),
        ("no_pde", "无 PDE 约束模型"),
        ("data_only", "普通网络"),
    )
    fields = (
        ("rho", "(a)  密度 ρ", "ρ (kg m⁻³)"),
        ("u", "(b)  速度 u", "u (m s⁻¹)"),
        ("p", "(c)  压力 p", "p (MPa)"),
    )
    left = 0.125
    panel_width = 0.160
    gap = 0.020
    panel_height = 0.205
    row_bottoms = (0.650, 0.365, 0.080)
    cbar_x = 0.846

    # Common scales follow the existing 100/50/10/gap comparison.
    arrays = []
    for field, _, _ in fields:
        arrays.append(np.asarray(data[f"ref_{field}"], dtype=float))
        for budget in ("1.00", "0.50", "0.10"):
            for mode in ("data_only", "no_pde", "full"):
                arrays.append(
                    np.asarray(data[f"{budget}_{mode}_{field}"], dtype=float)
                )
        for mode in ("data_only", "no_pde", "full"):
            arrays.append(np.asarray(data[f"gap_{mode}_{field}"], dtype=float))
    scales = {}
    offset = 0
    for field, _, _ in fields:
        count = 1 + 9 + 3
        values = np.concatenate(
            [a[np.isfinite(a)].ravel() for a in arrays[offset : offset + count]]
        )
        if field == "p":
            values = values / 1.0e6
        scales[field] = tuple(np.percentile(values, [5.0, 95.0]))
        offset += count

    fig = plt.figure(figsize=(14.6, 8.2))
    fig.text(
        0.5,
        0.979,
        "连续空气观测缺失条件下的流场重构",
        ha="center",
        va="top",
        fontsize=12.5,
        color=INK,
    )
    fig.text(
        0.5,
        0.950,
        r"缺失区间 $\tau=0.4$--$0.6$；条件重建给定 ALE $R_s(t)$",
        ha="center",
        va="top",
        fontsize=8.8,
        color="#555555",
    )
    for col, (_, title) in enumerate(columns):
        x0 = left + col * (panel_width + gap)
        fig.text(
            x0 + panel_width / 2.0,
            0.919,
            title,
            ha="center",
            va="center",
            fontsize=9.8,
            color=INK,
        )

    ale_lo = np.asarray(data["ale_rc"])[:, None] * 1000.0
    ale_hi = np.asarray(data["ale_rs"])[:, None] * 1000.0
    inner = ale_lo + 0.03 * (ale_hi - ale_lo)
    outer = ale_hi - 0.03 * (ale_hi - ale_lo)
    edge_dx = 0.5 * (radius[1] - radius[0])
    edge_dy = 0.5 * (times[1] - times[0])

    for row, (field, row_label, unit) in enumerate(fields):
        bottom = row_bottoms[row]
        vmin, vmax = scales[field]
        fig.text(
            0.071,
            bottom + panel_height / 2.0,
            row_label,
            ha="center",
            va="center",
            fontsize=9.5,
            color=INK,
        )
        image = None
        for col, (mode, _) in enumerate(columns):
            x0 = left + col * (panel_width + gap)
            key = "ref" if mode == "ref" else f"gap_{mode}"
            values = np.asarray(data[f"{key}_{field}"], dtype=float)
            if field == "p":
                values = values / 1.0e6
            values = np.where(
                (radius[None, :] < inner) | (radius[None, :] > outer),
                np.nan,
                values,
            )

            ax = fig.add_axes([x0, bottom, panel_width, panel_height])
            image = ax.imshow(
                values,
                extent=[
                    radius[0] + edge_dx,
                    radius[-1] - edge_dx,
                    times[0] + edge_dy,
                    times[-1] - edge_dy,
                ],
                origin="lower",
                aspect="auto",
                cmap="turbo",
                vmin=vmin,
                vmax=vmax,
                interpolation="bilinear",
                rasterized=True,
            )
            image.set_zorder(1)
            image.set_clip_on(True)
            image.set_clip_path(ax.patch)
            ax.axhline(gap_lo, color="white", linestyle="--", linewidth=0.8)
            ax.axhline(gap_hi, color="white", linestyle="--", linewidth=0.8)
            ax.set_xlim(radius[0], radius[-1])
            ax.set_ylim(times[0], times[-1])
            ax.set_xticks(np.arange(200.0, 1200.1, 200.0))
            ax.set_yticks(np.arange(200.0, 800.1, 200.0))
            ax.tick_params(
                axis="both",
                which="both",
                direction="out",
                color=LIGHT_GRAY,
                width=0.55,
                length=2.5,
                pad=2.0,
                top=True,
                right=True,
                labelsize=7.2,
            )
            ax.tick_params(
                axis="both",
                which="both",
                labelcolor="#4D4D4D",
                labeltop=False,
                labelright=False,
            )
            for spine in ax.spines.values():
                spine.set_color(GRAY)
                spine.set_linewidth(0.65)
                spine.set_zorder(20)

            if col == 0:
                ax.set_ylabel("时间 $t$ (μs)", color="#333333", labelpad=3)
            else:
                ax.set_yticklabels([])
            if row == 2:
                ax.set_xlabel("位置 $r$ (mm)", color="#333333", labelpad=3)
            else:
                ax.set_xticklabels([])

            if mode != "ref":
                error = printed_l2[field][mode]
                fig.text(
                    x0 + panel_width / 2.0,
                    bottom + panel_height + 0.008,
                    f"$L_2$ = {error:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color="#555555",
                )

        cax = fig.add_axes(
            [cbar_x, bottom + 0.006, 0.009, panel_height - 0.012]
        )
        cbar = fig.colorbar(image, cax=cax, extend="both")
        cbar.set_label(unit, fontsize=8.5, color="#333333", labelpad=5)
        cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        cbar.ax.tick_params(
            labelsize=7.0,
            colors="#4D4D4D",
            width=0.55,
            length=2.5,
            pad=2.0,
        )
        cbar.outline.set_edgecolor(GRAY)
        cbar.outline.set_linewidth(0.55)

    _save(fig, "图10_连续缺测流场_论文风")


def _figure11_empirical() -> None:
    rows = list(
        csv.DictReader(
            (DATA / "fig14_peak_curves.csv").open(encoding="utf-8")
        )
    )
    z = np.asarray([float(row["Z_m_kg13"]) for row in rows], dtype=float)
    ale = np.asarray([float(row["ALE_MPa"]) for row in rows], dtype=float)
    pinn = np.asarray([float(row["PINN_MPa"]) for row in rows], dtype=float)
    henrych = np.asarray(
        [float(row["Henrych_MPa"]) for row in rows], dtype=float
    )
    kb = np.asarray(
        [float(row["KingeryBulmash_MPa"]) for row in rows], dtype=float
    )

    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(11.2, 4.25),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
        layout="constrained",
    )
    series = (
        (ale, INK, "-", "ALE 参考"),
        (pinn, BLUE, "-", "完整 PINN"),
        (henrych, GREEN, "--", "Henrych"),
        (kb, ORANGE, "-.", "Kingery-Bulmash"),
    )
    for values, color, linestyle, label in series:
        ax.loglog(
            z,
            values,
            color=color,
            linestyle=linestyle,
            linewidth=1.25,
            label=label,
        )
    ax.set_xlabel("比例距离 $Z=r/W^{1/3}$ (m kg$^{-1/3}$)")
    ax.set_ylabel("峰值入射超压 $\\Delta p$ (MPa)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    _grid(ax, "major")
    _grid(ax, "minor")
    ax.legend(
        loc="lower left",
        frameon=True,
        framealpha=0.96,
        edgecolor=LIGHT_GRAY,
        fancybox=False,
    )
    _panel_label(ax, "(a)")

    for values, color, linestyle, label in series[1:]:
        with np.errstate(divide="ignore", invalid="ignore"):
            deviation = 100.0 * (values - ale) / ale
        ax2.plot(
            z,
            deviation,
            color=color,
            linestyle=linestyle,
            linewidth=1.2,
            label=label.replace("完整 ", ""),
        )
    ax2.axhline(0.0, color=INK, linewidth=0.75)
    ax2.set_xscale("log")
    ax2.set_xlabel("比例距离 $Z=r/W^{1/3}$ (m kg$^{-1/3}$)")
    ax2.set_ylabel("相对 ALE 偏差 (%)")
    _grid(ax2, "major")
    _grid(ax2, "minor")
    ax2.legend(
        loc="upper left",
        frameon=False,
        ncol=1,
    )
    _panel_label(ax2, "(b)")
    _save(fig, "图11_峰值超压经验关系_论文风")


def main() -> int:
    _style()
    _figure04_loss()
    _figure05_06_boundaries()
    _gap_figure()
    _figure11_empirical()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
