#!/usr/bin/env python
"""Paper Figure 13: Euler-equation residuals in the similarity coordinate.

The top row follows the reference paper's Euler-residual figure: three
``(zeta, t)`` heat maps of the continuity, momentum and energy residuals,
using a linear cool-warm "error magnitude" colour scale.  The continuity panel
has its own colour bar; momentum and energy share one because their residual
magnitudes are comparable.

The bottom panel keeps the requested three-model comparison: RMS of the same
normalized residuals on one common set of physical points for the ordinary
network, the no-PDE model and the full PINN (100% air observations).

Data come from ``prepare_residual_data.py``.  The residual is evaluated in
physical coordinates with automatic differentiation; it is not the training
PDE loss.  All three models are conditional reconstructions given the ALE
``R_s(t)``; no ShockNet is involved.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs/paper_figures_20261210/data"
OUT = ROOT / "outputs/paper_figures_20261210/figures/图13_守恒残差"

MODES = ("data_only", "no_pde", "full")
COLORS = {
    "data_only": "#9E9E9E",
    "no_pde": "#56B4E9",
    "full": "#0072B2",
}
FIELDS = (
    ("mass", "质量守恒（连续方程）", 0.05),
    ("momentum", "动量守恒", 0.02),
    ("energy", "能量守恒", 0.01),
)


def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "font.sans-serif": [
            "Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"
        ],
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def main() -> int:
    _style()
    data = np.load(DATA / "residual_data.npz")
    metrics = json.loads(
        (DATA / "residual_metrics.json").read_text(encoding="utf-8")
    )
    times_us = np.asarray(data["times_s"], dtype=float) * 1e6
    zeta = np.asarray(data["zeta"], dtype=float)
    valid = np.asarray(data["full_valid"], dtype=bool)

    fig = plt.figure(figsize=(14.0, 8.8), constrained_layout=True)
    gs = fig.add_gridspec(
        2, 5,
        height_ratios=(1.0, 0.60),
        width_ratios=(1.0, 0.052, 1.0, 1.0, 0.052),
        hspace=0.10, wspace=0.10,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    cax_a = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[0, 2], sharey=ax_a)
    ax_c = fig.add_subplot(gs[0, 3], sharey=ax_a)
    cax_bc = fig.add_subplot(gs[0, 4])
    ax_bar = fig.add_subplot(gs[1, :])

    # ---- top row: (zeta, t) residual heat maps, reference-paper style ----
    axes = (ax_a, ax_b, ax_c)
    meshes = []
    for ax, (field, title, vmax), panel in zip(
        axes, FIELDS, ("(a)", "(b)", "(c)")
    ):
        values = np.asarray(data[f"full_{field}"], dtype=float)
        values = np.where(valid, np.abs(values), np.nan)
        mesh = ax.pcolormesh(
            zeta, times_us, values, shading="auto", cmap="coolwarm",
            vmin=0.0, vmax=vmax, rasterized=True,
        )
        meshes.append(mesh)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(times_us[0], times_us[-1])
        ax.set_title(f"{panel} {title}")
        ax.set_xlabel("相似坐标 $\\zeta$")
        ax.grid(True, color="white", linestyle="--", linewidth=0.45,
                alpha=0.55)
        ax.set_axisbelow(False)
        if ax is ax_a:
            ax.set_ylabel("时间 $t$ ($\\mu$s)")
        else:
            ax.tick_params(labelleft=False)

    cbar_a = fig.colorbar(meshes[0], cax=cax_a)
    cbar_a.set_label("归一化残差幅值")
    cbar_a.locator = MaxNLocator(nbins=5)
    cbar_a.update_ticks()
    cbar_bc = fig.colorbar(meshes[1], cax=cax_bc)
    cbar_bc.set_label("归一化残差幅值")
    cbar_bc.locator = MaxNLocator(nbins=5)
    cbar_bc.update_ticks()

    # ---- bottom: three-model RMS comparison -----------------------------
    x = np.arange(len(FIELDS), dtype=float)
    width = 0.24
    for index, mode in enumerate(MODES):
        values = [
            metrics["models"][mode]["rms_pct"][field]
            for field, _, _ in FIELDS
        ]
        positions = x + (index - 1) * width
        bars = ax_bar.bar(
            positions, values, width=width,
            color=COLORS[mode], edgecolor="white", linewidth=0.5,
            label=metrics["labels"][mode],
        )
        for bar, value in zip(bars, values):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.06,
                f"{value:.2f}", ha="center", va="bottom", fontsize=7.5,
                color="#222222",
            )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([title for _, title, _ in FIELDS])
    ax_bar.set_ylabel("归一化残差 RMS (%)")
    ax_bar.set_ylim(0.0, max(
        metrics["models"][mode]["rms_pct"][field]
        for mode in MODES for field, _, _ in FIELDS
    ) * 1.20)
    ax_bar.grid(axis="y", color="#E3E3E3", linewidth=0.6)
    ax_bar.set_axisbelow(True)
    ax_bar.legend(
        loc="upper right", ncol=1, frameon=True, framealpha=0.92,
        edgecolor="#DDDDDD", handlelength=1.2, fontsize=8,
    )
    ax_bar.text(
        0.005, 0.97,
        "同一批 {} 个物理点；数值越低越好".format(
            metrics["n_common_points"]
        ),
        transform=ax_bar.transAxes, ha="left", va="top", fontsize=8,
        color="#555555",
    )
    ax_bar.set_title(
        "(d) 三个模型的归一化残差 RMS（100% 空气观测，条件重建，"
        "给定 ALE $R_s$）",
        pad=8,
    )

    fig.suptitle(
        "Euler 方程守恒残差（物理坐标，非训练 PDE 损失）",
        fontsize=12.5,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(str(OUT) + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("written", OUT.with_suffix(".png"), OUT.with_suffix(".pdf"))
    print(json.dumps(metrics["models"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
