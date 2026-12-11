#!/usr/bin/env python
"""Render the Figure 7 style sample from the frozen real-data flow archive."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "outputs/paper_figures_20261210/data"
OUT_DIR = ROOT / "outputs/paper_figures_style_samples/fig07_100pct"
SOURCE_MANIFEST = OUT_DIR / "fig07_100pct_source.json"

FIELDS = (
    ("rho", r"密度 $\rho$", r"$\rho$ (kg m$^{-3}$)"),
    ("u", r"径向速度 $u$", r"$u$ (m s$^{-1}$)"),
    ("p", r"压力 $p$", r"$p$ (MPa)"),
)
COLUMNS = (
    ("ref", "ALE 参考"),
    ("data_only", "普通网络"),
    ("no_pde", "无 PDE 约束模型"),
    ("full", "完整 PINN"),
)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": [
                "Microsoft YaHei",
                "SimHei",
                "Arial",
                "DejaVu Sans",
            ],
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Arial",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def main() -> int:
    _style()
    flow = np.load(SOURCE_DIR / "flow_data.npz")
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    times_us = np.asarray(flow["times"], dtype=float) * 1e6
    radius_mm = np.asarray(flow["r_grid"], dtype=float) * 1000.0

    fig = plt.figure(figsize=(14.0, 8.7))
    grid = fig.add_gridspec(
        3,
        5,
        left=0.062,
        right=0.952,
        bottom=0.080,
        top=0.865,
        width_ratios=(1.0, 1.0, 1.0, 1.0, 0.050),
        hspace=0.105,
        wspace=0.060,
    )
    axes = np.empty((3, 4), dtype=object)

    for row, (field, _, unit) in enumerate(FIELDS):
        scale = manifest["field_scales"][field]
        vmin, vmax = float(scale["vmin"]), float(scale["vmax"])
        norm = Normalize(vmin=vmin, vmax=vmax, clip=False)
        image = None

        for col, (key, column_title) in enumerate(COLUMNS):
            ax = fig.add_subplot(grid[row, col])
            axes[row, col] = ax
            array_key = (
                f"ref_{field}"
                if key == "ref"
                else f"1.00_{key}_{field}"
            )
            values = np.asarray(flow[array_key], dtype=float)
            if field == "p":
                values = values / 1e6

            image = ax.imshow(
                values,
                extent=[
                    float(radius_mm[0]),
                    float(radius_mm[-1]),
                    float(times_us[0]),
                    float(times_us[-1]),
                ],
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                cmap="viridis",
                norm=norm,
                rasterized=True,
            )
            ax.set_xlim(float(radius_mm[0]), float(radius_mm[-1]))
            ax.set_ylim(float(times_us[0]), float(times_us[-1]))
            ax.tick_params(direction="out", length=3, width=0.7)
            for spine in ax.spines.values():
                spine.set_linewidth(0.8)

            if row == 0:
                ax.set_title(column_title, pad=8, fontweight="bold")
            if col == 0:
                ax.set_ylabel(r"时间 $t$ ($\mu$s)")
            else:
                ax.tick_params(labelleft=False)
            if row == 2:
                ax.set_xlabel("位置 $r$ (mm)")
            else:
                ax.tick_params(labelbottom=False)

            if col == 0:
                ax.text(
                    0.025,
                    0.045,
                    FIELDS[row][1],
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=9.5,
                    fontweight="bold",
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.90,
                        "pad": 2.0,
                    },
                )
            else:
                metric = manifest["metrics"][key][field]
                label = (
                    f"相对 L2 {metric['relative_l2_pct']:.2f}%\n"
                    f"覆盖 {100 * metric['coverage_fraction']:.2f}%"
                )
                ax.text(
                    0.975,
                    0.045,
                    label,
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8.2,
                    color="#202020",
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.88,
                        "pad": 2.0,
                    },
                )

        cax = fig.add_subplot(grid[row, 4])
        colorbar = fig.colorbar(
            image,
            cax=cax,
            extend="max",
            ticks=MaxNLocator(nbins=5).tick_values(vmin, vmax),
        )
        colorbar.set_label(unit, labelpad=5)
        colorbar.ax.tick_params(labelsize=8)
        colorbar.ax.text(
            0.5,
            -0.085,
            f"最大值 {float(scale['data_max']):.3g}",
            transform=colorbar.ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.4,
            color="#555555",
        )

    fig.suptitle(
        "100% 空气观测下的流场重构（条件重建，给定 ALE $R_s$）",
        fontsize=15,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.952,
        0.035,
        "色标：ALE 与全部预算模型的联合 P1–P99；三角箭头表示超出上限",
        ha="right",
        va="bottom",
        fontsize=8.2,
        color="#555555",
    )

    outputs = {
        "png": OUT_DIR / "fig07_100pct.png",
        "pdf": OUT_DIR / "fig07_100pct.pdf",
        "svg": OUT_DIR / "fig07_100pct.svg",
    }
    fig.savefig(outputs["png"], dpi=300, bbox_inches="tight")
    fig.savefig(outputs["pdf"], bbox_inches="tight")
    fig.savefig(outputs["svg"], bbox_inches="tight")
    plt.close(fig)

    for path in outputs.values():
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
