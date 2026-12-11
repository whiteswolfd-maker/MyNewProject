#!/usr/bin/env python
"""Paper Figure 3: PINN architecture and training graph.

``--paper`` draws the three-network autonomous-shock model with no ``R_0``
MLP feature:

    AirNet:     (zeta, tau(t)) -> (rho,u,p)
    ContactNet: tau(t) -> raw time coefficient -> bounded R_c geometry
    ShockNet:   tau(t) -> Mach/offset coefficients -> (R_s,D_s)

``R0`` is only used as a physical scale/lower bound outside the MLPs.  The
predicted shock geometry feeds the contact closure and moving-coordinate map.
The conditional dual-network variant is retained as
``_paper_architecture_conditional_legacy``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PAPER_STYLE = "--paper" in sys.argv
OUT = ROOT / "outputs/paper_figures_20261210/figures"
OUT = OUT / (
    "图3_网络架构_论文风" if PAPER_STYLE else "图3_网络架构"
)

C_SHOCK = "#2F5D9B" if PAPER_STYLE else "#08519C"
C_CONTACT = "#B85C3E" if PAPER_STYLE else "#D55E00"
C_AIR = "#3F7F6E" if PAPER_STYLE else "#007A5E"
C_GRAY = "#666666"
C_CHECK = "#407A5B" if PAPER_STYLE else "#2E7D32"
C_RED = "#A7443E" if PAPER_STYLE else "#C62828"
C_SHOCK_FILL = "#EDF3FB" if PAPER_STYLE else "#EAF2F8"
C_CONTACT_FILL = "#FAF0EC" if PAPER_STYLE else "#FDF0E6"
C_AIR_FILL = "#EBF4F1" if PAPER_STYLE else "#E8F5F0"
C_CHECK_FILL = "#F4F8F5" if PAPER_STYLE else "#F3FAF4"
C_CHECK_EDGE = "#CFE1D5" if PAPER_STYLE else "#C8E6C9"

# Colours sampled from the reference paper's architecture figure.
P_GREEN_FILL = "#D5E8D4"
P_GREEN_EDGE = "#82B366"
P_BLUE_FILL = "#DAE8FC"
P_BLUE_EDGE = "#6C8EBF"
P_RED_FILL = "#F8CECC"
P_RED_EDGE = "#B85450"
P_PURPLE_FILL = "#E1D5E7"
P_PURPLE_EDGE = "#9673A6"
P_GRAY_LINE = "#9E9E9E"


def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "font.sans-serif": [
            "Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"
        ],
        "axes.unicode_minus": False,
        "font.size": 8.5 if PAPER_STYLE else 9,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _box(
    ax, x, y, w, h, text, *, fc="white", ec=C_GRAY, lw=1.0,
    fontsize=9, color="#222222", rounding=0.08, zorder=3,
):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.015,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.5 * w, y + 0.5 * h, text, ha="center", va="center",
        fontsize=fontsize, color=color, zorder=zorder + 1,
        linespacing=1.25,
    )
    return patch


def _arrow(
    ax, start, end, *, color="#222222", lw=1.0, ls="-",
    style="-|>", ms=9, zorder=2,
):
    patch = FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls,
        shrinkA=0.0, shrinkB=0.0, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _polyline_arrow(ax, points, *, color="#222222", lw=1.0, ls="-", ms=9):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=2)
    _arrow(
        ax, points[-2], points[-1], color=color, lw=lw, ls=ls, ms=ms,
        zorder=2,
    )


def _cut(ax, x, y, label="截断"):
    ax.plot([x - 0.07, x + 0.07], [y - 0.07, y + 0.07],
            color=C_RED, lw=1.6, zorder=6, solid_capstyle="round")
    ax.plot([x - 0.07, x + 0.07], [y + 0.07, y - 0.07],
            color=C_RED, lw=1.6, zorder=6, solid_capstyle="round")
    ax.text(x, y - 0.13, label, ha="center", va="top", fontsize=7,
            color=C_RED, zorder=6)


def _paper_box(
    ax, x, y, w, h, text, *, kind="data", fontsize=8.0, lw=1.0,
    rounding=0.08, zorder=4, color="#111111",
):
    palette = {
        "input": (P_GREEN_FILL, P_GREEN_EDGE),
        "prediction": (P_BLUE_FILL, P_BLUE_EDGE),
        "derivative": (P_RED_FILL, P_RED_EDGE),
        "equation": (P_PURPLE_FILL, P_PURPLE_EDGE),
        "data": ("white", "#111111"),
        "loss": ("white", "#111111"),
    }
    fc, ec = palette[kind]
    dashed = kind not in {"data", "loss"}
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=(0, (4, 2)) if dashed else "-",
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.5 * w, y + 0.5 * h, text,
        ha="center", va="center", fontsize=fontsize, color=color,
        linespacing=1.22, zorder=zorder + 1,
    )
    return patch


def _paper_arrow(
    ax, start, end, *, color="#111111", lw=0.9, ls="-", ms=9,
    rad=0.0, zorder=2,
):
    patch = FancyArrowPatch(
        start, end,
        arrowstyle="-|>",
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _paper_polyline_arrow(
    ax, points, *, color="#111111", lw=0.9, ls="-", ms=9, zorder=2,
):
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=zorder)
    _paper_arrow(
        ax, points[-2], points[-1], color=color, lw=lw, ls=ls, ms=ms,
        zorder=zorder,
    )


def _paper_nodes(ax, x, ys, radius=0.145):
    for y in ys:
        ax.add_patch(
            Circle(
                (x, y), radius,
                facecolor="white", edgecolor="#111111", linewidth=0.85,
                zorder=5,
            )
        )


def _paper_fan(ax, x1, ys1, x2, ys2, *, color=P_GRAY_LINE, lw=0.55):
    for y1 in ys1:
        for y2 in ys2:
            ax.plot(
                [x1, x2], [y1, y2],
                color=color, lw=lw, alpha=0.72, zorder=1,
            )


def _paper_bracket(ax, x1, x2, y, label):
    ax.plot(
        [x1, x1, x2, x2],
        [y - 0.14, y, y, y - 0.14],
        color="#555555", lw=0.75, zorder=2,
    )
    ax.plot(
        [0.5 * (x1 + x2)] * 2,
        [y, y + 0.12],
        color="#555555", lw=0.75, zorder=2,
    )
    ax.text(
        0.5 * (x1 + x2), y + 0.20, label,
        ha="center", va="bottom", fontsize=7.7, color="#222222",
    )


def _paper_architecture_three_network_draft() -> int:
    """Earlier dense three-network draft, retained for comparison only."""
    fig, ax = plt.subplots(figsize=(16.8, 10.2))
    ax.set_xlim(0.0, 16.8)
    ax.set_ylim(0.0, 10.2)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # ------------------------------------------------------------------
    # AirNet: flow-field network
    # ------------------------------------------------------------------
    ax.text(
        0.25, 9.62, "AirNet｜三网络之一：MLP 输入只有 $(\\zeta,t)$",
        ha="left", va="center", fontsize=10.0, color="#222222",
    )

    _paper_box(
        ax, 0.85, 6.72, 1.10, 1.48,
        "$\\zeta$\n\n$t$",
        kind="input", fontsize=8.5,
    )

    top_ys = [6.55, 7.15, 7.75, 8.35]
    _paper_nodes(ax, 2.45, top_ys)
    _paper_nodes(ax, 4.30, top_ys)
    _paper_fan(ax, 1.95, [7.46], 2.305, top_ys)

    stub_targets = np.linspace(min(top_ys) - 0.08, max(top_ys) + 0.08, 5)
    _paper_fan(ax, 2.595, top_ys, 3.18, stub_targets)
    _paper_fan(ax, 4.155, top_ys, 3.55, stub_targets)
    for y in (7.20, 7.45, 7.70):
        ax.plot(
            [3.27, 3.46], [y, y],
            color="#111111", lw=1.0, linestyle="none",
            marker="o", markersize=2.2, zorder=4,
        )
    ax.text(
        3.37, 6.88, "64 neurons\nin each hidden layer",
        ha="center", va="top", fontsize=6.7, color="#333333",
    )

    _paper_fan(ax, 4.445, top_ys, 4.88, [7.46])
    _paper_box(
        ax, 4.88, 6.75, 1.02, 1.42,
        "$\\rho$\n$u$\n$p$",
        kind="prediction", fontsize=9.0,
    )
    _paper_bracket(
        ax, 2.45, 4.30, 9.02,
        "10 个全连接隐藏层 × 64，tanh",
    )

    _paper_arrow(ax, (5.90, 7.46), (6.34, 7.46), lw=1.0)
    ax.text(6.12, 7.58, "归一化", ha="center", va="bottom", fontsize=6.7)
    _paper_box(
        ax, 6.36, 6.78, 0.76, 1.36,
        "$I$\n\n$\\dfrac{\\partial}{\\partial t}$",
        kind="derivative", fontsize=8.2,
    )
    _paper_arrow(ax, (7.12, 7.46), (7.43, 7.46), lw=1.0)
    _paper_box(
        ax, 7.44, 6.94, 0.92, 1.04,
        "$\\rho_t$\n$u_t$\n$p_t$",
        kind="prediction", fontsize=8.3,
    )
    _paper_arrow(ax, (8.36, 7.46), (8.67, 7.46), lw=1.0)
    _paper_box(
        ax, 8.69, 6.78, 0.76, 1.36,
        "$I$\n\n$\\dfrac{\\partial}{\\partial \\zeta}$",
        kind="derivative", fontsize=8.2,
    )
    _paper_arrow(ax, (9.45, 7.46), (9.78, 7.46), lw=1.0)
    _paper_box(
        ax, 9.80, 6.68, 2.28, 1.56,
        "$\\mathbf{Euler}$ 方程\n"
        "质量 · 动量 · 能量\n\n"
        "界面条件 · 右边界条件",
        kind="equation", fontsize=8.1,
    )

    _paper_arrow(ax, (12.08, 7.46), (12.42, 7.46), lw=1.0)
    _paper_box(
        ax, 12.43, 6.72, 1.50, 1.48,
        "$L_{\\mathrm{air}}$\n"
        "$=\\lambda_d L_d+\\lambda_p L_{\\mathrm{PDE}}$\n"
        "$+L_{\\mathrm{interface}}+L_{\\mathrm{right}}$",
        kind="loss", fontsize=7.8, lw=1.15, rounding=0.04,
    )
    ax.text(
        12.18, 7.56, "$\\lambda_{\\mathrm{PDE}}$",
        ha="right", va="center", fontsize=7.0,
    )

    _paper_box(
        ax, 12.43, 8.56, 1.50, 0.66,
        "训练数据\nALE $\\rho,u,p$",
        kind="data", fontsize=7.5, rounding=0.08,
    )
    _paper_arrow(ax, (13.18, 8.56), (13.18, 8.20), lw=0.9)
    ax.text(
        13.25, 8.38, "$\\lambda_d$",
        ha="left", va="center", fontsize=7.0,
    )

    # Full-batch-style update path, as in the reference figure.
    _paper_polyline_arrow(
        ax,
        [(13.18, 8.20), (13.18, 9.43), (5.35, 9.43), (5.35, 8.72)],
        color="#222222", lw=0.8, zorder=2,
    )
    ax.text(
        9.10, 9.49, "反向传播 · Adam",
        ha="center", va="bottom", fontsize=7.2, color="#333333",
    )

    # ------------------------------------------------------------------
    # Geometry branch: the two actual ShockNet heads, then ContactNet
    # ------------------------------------------------------------------
    ax.text(
        0.25, 4.87, "ShockNet → ContactNet｜三网络的几何分支",
        ha="left", va="center", fontsize=10.0, color="#222222",
    )

    # Shared physical inputs of the selected networks.
    _paper_box(
        ax, 0.82, 2.24, 0.84, 1.36,
        "$t$",
        kind="input", fontsize=8.2,
    )
    ax.text(
        1.24, 3.72, "时间输入（不含 $R_0$）",
        ha="center", va="bottom", fontsize=6.4, color="#555555",
    )

    # ShockNet has two independent 7x128 MLP heads.  The offset head only
    # sees R0; the Mach head sees Chebyshev_30(t) and R0.
    offset_ys = [3.20, 3.43, 3.66]
    mach_ys = [1.92, 2.18, 2.44]
    _paper_nodes(ax, 2.25, offset_ys, radius=0.105)
    _paper_nodes(ax, 2.92, offset_ys, radius=0.105)
    _paper_nodes(ax, 2.25, mach_ys, radius=0.105)
    _paper_nodes(ax, 2.92, mach_ys, radius=0.105)
    _paper_fan(ax, 1.66, [3.43], 2.145, offset_ys)
    _paper_fan(ax, 1.66, [2.18], 2.145, mach_ys)
    offset_stubs = np.linspace(3.12, 3.74, 4)
    mach_stubs = np.linspace(1.84, 2.52, 4)
    _paper_fan(ax, 2.355, offset_ys, 2.78, offset_stubs, lw=0.45)
    _paper_fan(ax, 2.79, offset_ys, 2.66, offset_stubs, lw=0.45)
    _paper_fan(ax, 2.355, mach_ys, 2.78, mach_stubs, lw=0.45)
    _paper_fan(ax, 2.79, mach_ys, 2.66, mach_stubs, lw=0.45)
    for x, ys in ((2.58, offset_ys), (2.58, mach_ys)):
        ax.plot(
            [x - 0.05, x + 0.05], [ys[1], ys[1]],
            color="#111111", lw=0.9, linestyle="none",
            marker="o", markersize=1.8, zorder=4,
        )
    ax.text(
        2.58, 3.86, "offset_net：7×128\n常数特征；$R_0$ 只在外部缩放",
        ha="center", va="bottom", fontsize=6.1, color="#333333",
    )
    ax.text(
        2.58, 1.70, "mach_net：7×128\n输入只有 Cheb$_{30}(t)$",
        ha="center", va="top", fontsize=6.1, color="#333333",
    )

    _paper_fan(ax, 3.025, offset_ys, 3.25, [3.43])
    _paper_fan(ax, 3.025, mach_ys, 3.25, [2.18])
    _paper_box(
        ax, 3.26, 3.22, 0.58, 0.42,
        "$b$", kind="prediction", fontsize=6.8, rounding=0.04,
    )
    _paper_box(
        ax, 3.26, 1.97, 0.66, 0.42,
        "$a(t)$", kind="prediction", fontsize=6.5, rounding=0.04,
    )

    _paper_arrow(ax, (3.84, 3.43), (4.02, 3.43), lw=0.9)
    _paper_box(
        ax, 4.03, 3.13, 0.92, 0.60,
        "softplus\n$R_0\\,\\mathrm{softplus}(b)$",
        kind="derivative", fontsize=6.2, rounding=0.04,
    )
    _paper_arrow(ax, (3.92, 2.18), (4.02, 2.18), lw=0.9)
    _paper_box(
        ax, 4.03, 1.74, 1.12, 0.88,
        "$\\mathbf{Mach}$\n"
        "$M=1+\\mathrm{softplus}$\n"
        "$(a+b_0e^{-\\Delta/\\tau})$",
        kind="derivative", fontsize=5.9, rounding=0.04,
    )

    _paper_arrow(ax, (4.95, 3.43), (5.50, 3.18), lw=0.9)
    _paper_arrow(ax, (5.15, 2.18), (5.50, 2.42), lw=0.9)
    _paper_box(
        ax, 5.51, 1.78, 1.45, 1.78,
        "32 节点\nGauss–Legendre\n\n"
        "$R_s=R_0+\\mathrm{offset}$\n"
        "$+c_\\infty\\!\\int_{t_0}^{t}\\!M\\,\\mathrm{d}\\tau$\n\n"
        "$D_s=c_\\infty M$",
        kind="data", fontsize=6.2, rounding=0.05,
    )
    _paper_arrow(ax, (6.96, 2.67), (7.24, 2.67), lw=0.9)
    _paper_box(
        ax, 7.25, 2.16, 0.72, 1.02,
        "$R_s$\n\n$D_s$",
        kind="prediction", fontsize=7.8,
    )
    ax.text(
        6.23, 1.51,
        "$\\mathrm{d}R_s/\\mathrm{d}t=D_s$（结构保证）",
        ha="center", va="top", fontsize=5.9, color="#444444",
    )

    # ContactNet genuinely has only two MLP inputs.  Rs and Ds enter after the
    # MLP, in the bounded geometry closure.
    _paper_box(
        ax, 8.32, 2.30, 0.74, 0.74,
        "$t$",
        kind="input", fontsize=7.2,
    )
    ax.text(
        8.69, 3.10, "ContactNet 输入",
        ha="center", va="bottom", fontsize=6.2, color="#555555",
    )

    contact_ys = [2.42, 2.67, 2.92]
    _paper_nodes(ax, 9.38, contact_ys, radius=0.105)
    _paper_nodes(ax, 10.06, contact_ys, radius=0.105)
    _paper_fan(ax, 9.06, [2.67], 9.275, contact_ys)
    contact_stubs = np.linspace(2.36, 2.98, 4)
    _paper_fan(ax, 9.485, contact_ys, 9.94, contact_stubs, lw=0.45)
    _paper_fan(ax, 9.945, contact_ys, 9.85, contact_stubs, lw=0.45)
    for y in (2.56, 2.67, 2.78):
        ax.plot(
            [9.68, 9.76], [y, y],
            color="#111111", lw=0.8, linestyle="none",
            marker="o", markersize=1.5, zorder=4,
        )
    ax.text(
        9.72, 3.12, "6×100\n输入只有 Cheb$_{30}(t)$",
        ha="center", va="bottom", fontsize=6.1, color="#333333",
    )
    _paper_fan(ax, 10.165, contact_ys, 10.34, [2.67])
    _paper_box(
        ax, 10.35, 2.45, 0.62, 0.44,
        "$a_c$", kind="prediction", fontsize=6.8, rounding=0.04,
    )
    ax.text(
        9.78, 2.03, "$+\\mathrm{poly}(\\chi)$（线性残差支路）",
        ha="center", va="top", fontsize=5.8, color="#555555",
    )
    _paper_arrow(ax, (8.69, 2.30), (9.78, 2.12), lw=0.55,
                 color="#888888", rad=0.0)

    # Bounded geometry closure: Rs and Ds enter here, not in the MLP.
    _paper_arrow(ax, (8.00, 3.18), (11.02, 3.18), lw=0.8,
                 color=P_BLUE_EDGE, zorder=1)
    ax.text(
        9.64, 3.25, "$R_s,D_s$",
        ha="center", va="bottom", fontsize=6.2, color=P_BLUE_EDGE,
    )
    _paper_arrow(ax, (10.97, 2.67), (11.37, 2.67), lw=0.9)
    _paper_box(
        ax, 11.38, 1.90, 1.30, 1.55,
        "$\\sigma=\\mathrm{sigmoid}(a_c)$\n"
        "$R_c=R_0+(R_s-R_0)\\sigma$\n"
        "$\\dot R_c=D_s\\sigma$\n"
        "$+(R_s-R_0)\\sigma(1-\\sigma)\\dot a_c$",
        kind="derivative", fontsize=5.8, rounding=0.04,
    )
    _paper_arrow(ax, (12.68, 2.67), (12.91, 2.67), lw=0.9)
    _paper_box(
        ax, 12.92, 2.36, 0.70, 0.78,
        "$R_c$\n$\\dot R_c$",
        kind="prediction", fontsize=7.2,
    )
    _paper_arrow(ax, (12.68, 2.10), (12.91, 2.10), lw=0.9)
    _paper_box(
        ax, 12.92, 1.66, 1.02, 0.62,
        "$\\mathbf{JWL}$\n$p_c(V),\\ V\\propto R_c^3$",
        kind="equation", fontsize=5.9, rounding=0.04,
    )

    # Separate losses, because L_shock is not merely a geometry loss.
    ax.text(
        8.47, 3.98, "$L_{\\mathrm{shock}}$",
        ha="center", va="bottom", fontsize=6.4, color="#333333",
    )
    _paper_arrow(ax, (7.61, 2.16), (7.61, 1.52), lw=0.75)
    _paper_box(
        ax, 7.10, 0.66, 1.36, 0.76,
        "$L_{\\mathrm{shock}}$\n"
        "$L_{s,\\mathrm{data}}+L_{s,\\mathrm{IC}}$\n"
        "$+L_{\\mathrm{RH}}+L_{s,\\mathrm{PDE}}$",
        kind="loss", fontsize=6.1, lw=1.05, rounding=0.03,
    )
    ax.text(
        7.78, 0.52,
        "PDE/RH 项经预测几何回传到三网络",
        ha="center", va="top", fontsize=5.7, color="#444444",
    )
    _paper_arrow(ax, (13.27, 2.36), (13.27, 2.24), lw=0.85)
    _paper_box(
        ax, 13.80, 2.86, 0.94, 0.92,
        "$L_{\\mathrm{contact}}$\n"
        "$L_{c,\\mathrm{data}}$\n"
        "$+w_{\\mathrm{IC}}L_{c,\\mathrm{IC}}$\n"
        "$+w_sL_{c,\\mathrm{smooth}}$",
        kind="loss", fontsize=5.8, lw=1.05, rounding=0.03,
    )
    _paper_arrow(ax, (13.64, 3.30), (13.80, 3.30), lw=0.8)

    # Data and query geometry enter the losses / coordinate map.
    _paper_box(
        ax, 9.08, 0.78, 1.48, 0.55,
        "ALE 观测\n$R_s(t),\\ [R_c^-,R_c^+]$",
        kind="data", fontsize=6.1, rounding=0.05,
    )
    _paper_arrow(ax, (9.82, 1.33), (9.82, 1.90), lw=0.7)
    _paper_arrow(ax, (10.35, 1.05), (10.92, 0.92), lw=0.6,
                 color="#777777")
    _paper_box(
        ax, 10.93, 0.72, 1.38, 0.52,
        "$\\zeta=\\dfrac{r-R_c}{R_s-R_c}$",
        kind="data", fontsize=6.0, rounding=0.04,
    )
    _paper_arrow(ax, (12.28, 1.24), (12.70, 1.66), lw=0.65,
                 color="#777777")
    ax.text(
        12.50, 1.39, "$r$",
        ha="left", va="center", fontsize=5.9, color="#555555",
    )

    # Geometry mapping supplies zeta to AirNet.
    _paper_polyline_arrow(
        ax,
        [(11.31, 1.24), (11.31, 4.62), (1.42, 4.62), (1.42, 6.72)],
        color="#777777", lw=0.70, ls=(0, (4, 3)), zorder=1,
    )
    ax.text(
        6.20, 4.69, "$\\zeta$：几何输出驱动物流场输入",
        ha="center", va="bottom", fontsize=6.4, color="#555555",
    )

    ax.text(
        0.55, 0.35,
        "$L=L_{\\mathrm{air}}+L_{\\mathrm{contact}}+L_{\\mathrm{shock}}$"
        "，一次反向传播：$\\theta_{\\mathrm{air}}\\!\\leftarrow\\!"
        "L_{\\mathrm{air}}+L_{\\mathrm{shock}}$；"
        "$\\theta_{\\mathrm{contact}}\\!\\leftarrow\\!"
        "L_{\\mathrm{contact}}+L_{\\mathrm{shock}}$；"
        "$\\theta_{\\mathrm{shock}}\\!\\leftarrow\\!L_{\\mathrm{shock}}$",
        ha="left", va="center", fontsize=6.3, color="#333333",
    )

    # ------------------------------------------------------------------
    # Reference-style legend
    # ------------------------------------------------------------------
    lx = 15.06
    ax.text(lx + 0.55, 9.57, "图例", ha="center", va="center",
            fontsize=8.2, color="#222222")

    legend_y = [9.08, 8.43, 7.78, 7.13, 6.48, 5.83, 5.18]
    ax.add_patch(
        Circle((lx + 0.18, legend_y[0]), 0.15,
               facecolor="white", edgecolor="#111111", lw=0.85)
    )
    ax.text(lx + 0.48, legend_y[0], "神经元", va="center", fontsize=7.6)

    _paper_box(
        ax, lx + 0.02, legend_y[1] - 0.12, 0.30, 0.24,
        "", kind="data", lw=0.9, rounding=0.02,
    )
    ax.text(lx + 0.48, legend_y[1], "观测 / 数据", va="center", fontsize=7.6)

    for y, kind, label in (
        (legend_y[2], "input", "输入"),
        (legend_y[3], "prediction", "预测值"),
        (legend_y[4], "derivative", "自动微分"),
        (legend_y[5], "equation", "方程 / 边界 / 初值"),
    ):
        _paper_box(
            ax, lx + 0.02, y - 0.12, 0.30, 0.24,
            "", kind=kind, lw=0.9, rounding=0.04,
        )
        ax.text(lx + 0.48, y, label, va="center", fontsize=7.6)

    _paper_box(
        ax, lx + 0.02, legend_y[6] - 0.12, 0.30, 0.24,
        "", kind="loss", lw=0.9, rounding=0.02,
    )
    ax.text(lx + 0.48, legend_y[6], "损失函数", va="center", fontsize=7.6)

    fig.subplots_adjust(left=0.008, right=0.995, top=0.995, bottom=0.008)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in (".png", ".pdf"):
        tmp = OUT.parent / f"__tmp_fig03__{ext}"
        fig.savefig(tmp, dpi=300, bbox_inches="tight", pad_inches=0.02)
        target = OUT.with_suffix(ext)
        try:
            target.write_bytes(tmp.read_bytes())
        except PermissionError:
            if ext != ".pdf":
                raise
            target = OUT.with_name(f"{OUT.name}_无R0.pdf")
            target.write_bytes(tmp.read_bytes())
        tmp.unlink()
        written.append(target)
    plt.close(fig)
    png_target = next(path for path in written if path.suffix == ".png")
    with Image.open(png_target) as raster:
        raster.convert("RGB").save(
            png_target,
            format="PNG",
            dpi=(300, 300),
            optimize=True,
        )
    print("written", *written)
    return 0


def _paper_architecture_conditional_legacy() -> int:
    """Retained no-R0 conditional dual-network draft."""
    fig, ax = plt.subplots(figsize=(16.8, 9.8))
    ax.set_xlim(0.0, 16.8)
    ax.set_ylim(0.0, 9.8)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # ------------------------------------------------------------------
    # Upper branch: AirNet, (zeta, similarity time) -> (rho, u, p)
    # ------------------------------------------------------------------
    ax.text(
        0.25, 9.52,
        "AirNet｜流场网络：MLP 输入只有 $(\\zeta,t)$",
        ha="left", va="center", fontsize=9.8, color="#222222",
    )
    _paper_box(
        ax, 0.85, 6.78, 1.10, 1.42,
        "$\\zeta$\n\n$\\tau(t)$",
        kind="input", fontsize=8.6,
    )
    ax.text(
        1.40, 6.55, "相似时间输入",
        ha="center", va="top", fontsize=6.2, color="#555555",
    )

    top_ys = [6.60, 7.15, 7.70, 8.25]
    _paper_nodes(ax, 2.42, top_ys)
    _paper_nodes(ax, 4.18, top_ys)
    _paper_fan(ax, 1.95, [7.43], 2.275, top_ys)
    top_stubs = np.linspace(6.53, 8.32, 5)
    _paper_fan(ax, 2.565, top_ys, 3.16, top_stubs)
    _paper_fan(ax, 4.035, top_ys, 3.48, top_stubs)
    for y in (7.18, 7.43, 7.68):
        ax.plot(
            [3.23, 3.42], [y, y],
            color="#111111", lw=1.0, linestyle="none",
            marker="o", markersize=2.1, zorder=4,
        )
    ax.text(
        3.32, 6.93, "64 neurons\nin each hidden layer",
        ha="center", va="top", fontsize=6.4, color="#333333",
    )
    _paper_fan(ax, 4.325, top_ys, 4.77, [7.43])
    _paper_box(
        ax, 4.78, 6.82, 1.00, 1.38,
        "$\\rho$\n$u$\n$p$",
        kind="prediction", fontsize=8.8,
    )
    _paper_bracket(
        ax, 2.42, 4.18, 8.80,
        "10 个全连接隐藏层 × 64，tanh；三个输出头",
    )

    _paper_arrow(ax, (5.79, 7.43), (6.22, 7.43), lw=1.0)
    ax.text(5.99, 7.55, "归一化", ha="center", va="bottom", fontsize=6.5)
    _paper_box(
        ax, 6.23, 6.78, 0.76, 1.30,
        "$I$\n\n$\\dfrac{\\partial}{\\partial \\tau}$",
        kind="derivative", fontsize=7.8,
    )
    _paper_arrow(ax, (6.99, 7.43), (7.29, 7.43), lw=1.0)
    _paper_box(
        ax, 7.30, 6.92, 0.90, 1.02,
        "$\\rho_\\tau$\n$u_\\tau$\n$p_\\tau$",
        kind="prediction", fontsize=7.8,
    )
    _paper_arrow(ax, (8.21, 7.43), (8.52, 7.43), lw=1.0)
    _paper_box(
        ax, 8.53, 6.78, 0.76, 1.30,
        "$I$\n\n$\\dfrac{\\partial}{\\partial \\zeta}$",
        kind="derivative", fontsize=7.8,
    )
    _paper_arrow(ax, (9.29, 7.43), (9.62, 7.43), lw=1.0)
    _paper_box(
        ax, 9.63, 6.70, 2.30, 1.50,
        "$\\mathbf{Euler}$ 方程\n"
        "质量 · 动量 · 能量\n\n"
        "界面条件 · ALE $R_s$ 激波边界",
        kind="equation", fontsize=7.4,
    )
    _paper_arrow(ax, (11.93, 7.45), (12.27, 7.45), lw=1.0)
    _paper_box(
        ax, 12.28, 6.76, 1.55, 1.42,
        "$L_{\\mathrm{air}}$\n"
        "$=\\lambda_d L_{\\mathrm{data}}"
        "+\\lambda_p L_{\\mathrm{PDE}}$\n"
        "$+L_{\\mathrm{interface}}+L_{\\mathrm{right}}$",
        kind="loss", fontsize=7.1, lw=1.10, rounding=0.03,
    )
    _paper_box(
        ax, 12.28, 8.52, 1.55, 0.62,
        "训练数据\nALE $\\rho,u,p$",
        kind="data", fontsize=7.0, rounding=0.05,
    )
    _paper_arrow(ax, (13.05, 8.52), (13.05, 8.18), lw=0.85)
    ax.text(13.12, 8.34, "$\\lambda_d$", fontsize=6.7,
            ha="left", va="center")

    # AirNet updates from L_air only.
    _paper_polyline_arrow(
        ax,
        [(13.00, 8.18), (13.00, 9.30), (5.20, 9.30), (5.20, 8.60)],
        color="#222222", lw=0.75, zorder=1,
    )
    ax.text(
        8.95, 9.35, "反向传播 · Adam（AirNet）",
        ha="center", va="bottom", fontsize=6.8, color="#333333",
    )

    # ------------------------------------------------------------------
    # Lower branch: ContactNet, only the normalized time is an MLP input.
    # ------------------------------------------------------------------
    ax.text(
        0.25, 4.82,
        "ContactNet｜界面网络：MLP 输入只有 $\\tau(t)$",
        ha="left", va="center", fontsize=9.8, color="#222222",
    )
    _paper_box(
        ax, 0.85, 2.28, 0.98, 1.15,
        "$\\tau(t)$",
        kind="input", fontsize=8.6,
    )
    ax.text(
        1.34, 2.08, "无 $R_0$ 特征",
        ha="center", va="top", fontsize=6.2, color="#555555",
    )

    lower_ys = [2.10, 2.63, 3.16, 3.69]
    _paper_nodes(ax, 2.48, lower_ys)
    _paper_nodes(ax, 4.08, lower_ys)
    _paper_fan(ax, 1.83, [2.86], 2.335, lower_ys)
    lower_stubs = np.linspace(2.03, 3.76, 5)
    _paper_fan(ax, 2.625, lower_ys, 3.08, lower_stubs)
    _paper_fan(ax, 3.935, lower_ys, 3.48, lower_stubs)
    for y in (2.67, 2.86, 3.10):
        ax.plot(
            [3.16, 3.37], [y, y],
            color="#111111", lw=1.0, linestyle="none",
            marker="o", markersize=2.0, zorder=4,
        )
    ax.text(
        3.27, 2.40, "100 neurons",
        ha="center", va="top", fontsize=6.3, color="#333333",
    )
    _paper_fan(ax, 4.225, lower_ys, 4.61, [2.86])
    _paper_box(
        ax, 4.62, 2.52, 0.88, 0.68,
        "$a_c(\\tau)$",
        kind="prediction", fontsize=7.6,
    )
    _paper_bracket(
        ax, 2.48, 4.08, 4.10,
        "6 个隐藏层 × 100，Cheb$_{30}(\\tau)$ + 线性残差支路",
    )
    ax.text(
        3.27, 1.83,
        "$a_c=\\mathrm{MLP}(\\tau)+\\mathrm{poly}(\\tau)$",
        ha="center", va="top", fontsize=6.0, color="#444444",
    )

    # ALE/PCHIP shock geometry is external data.  It is deliberately shown
    # after the MLP, not as an input feature.
    _paper_box(
        ax, 5.72, 3.03, 1.28, 0.75,
        "外部几何数据\nALE $R_s(t)$ → PCHIP\n$D_s=\\mathrm{d}R_s/\\mathrm{d}t$",
        kind="data", fontsize=6.0, rounding=0.04,
    )
    ax.text(
        6.36, 3.88, "不是 MLP 输入",
        ha="center", va="bottom", fontsize=6.2, color="#555555",
    )
    _paper_arrow(ax, (5.00, 2.86), (7.21, 2.61), lw=0.9)
    _paper_arrow(ax, (6.36, 3.03), (7.65, 2.45), lw=0.9,
                 color=P_BLUE_EDGE)
    _paper_box(
        ax, 7.22, 1.66, 2.08, 1.98,
        "$\\sigma=\\mathrm{sigmoid}(a_c)$\n"
        "$R_c=R_0+(R_s-R_0)\\sigma$\n"
        "$\\dot R_c=D_s\\sigma$\n"
        "$+(R_s-R_0)\\sigma(1-\\sigma)\\dot a_c$",
        kind="derivative", fontsize=6.3, rounding=0.04,
    )
    ax.text(
        8.26, 1.43,
        "$R_0$ 仅作几何下界，不进入网络",
        ha="center", va="top", fontsize=6.0, color="#555555",
    )
    _paper_arrow(ax, (9.30, 2.65), (9.62, 2.65), lw=0.9)
    _paper_box(
        ax, 9.63, 2.53, 0.88, 0.72,
        "$R_c$\n$\\dot R_c$",
        kind="prediction", fontsize=7.4,
    )
    _paper_arrow(ax, (9.30, 2.15), (9.62, 2.15), lw=0.9)
    _paper_box(
        ax, 9.63, 1.72, 1.00, 0.58,
        "$\\mathbf{JWL}$\n$p_c(V)$",
        kind="equation", fontsize=6.4, rounding=0.04,
    )

    _paper_box(
        ax, 10.86, 2.65, 1.20, 1.10,
        "$L_{\\mathrm{contact}}$\n"
        "$L_{c,\\mathrm{data}}$\n"
        "$+w_{\\mathrm{IC}}L_{c,\\mathrm{IC}}$",
        kind="loss", fontsize=6.6, lw=1.10, rounding=0.03,
    )
    _paper_arrow(ax, (10.51, 2.88), (10.86, 2.88), lw=0.85)
    _paper_box(
        ax, 8.02, 0.72, 1.78, 0.52,
        "训练接触标签\n$[R_c^-(t),R_c^+(t)]$",
        kind="data", fontsize=6.2, rounding=0.04,
    )
    _paper_arrow(ax, (9.00, 1.24), (9.05, 1.66), lw=0.75)
    ax.text(
        9.10, 1.45, "$\\lambda_d$",
        ha="left", va="center", fontsize=6.1,
    )

    # Moving map, shared by both networks.
    _paper_box(
        ax, 10.05, 0.70, 1.62, 0.54,
        "$\\zeta=\\dfrac{r-R_c}{R_s-R_c}$",
        kind="data", fontsize=6.2, rounding=0.04,
    )
    _paper_arrow(ax, (9.07, 1.24), (10.05, 0.97), lw=0.65,
                 color="#777777")
    _paper_arrow(ax, (9.85, 2.15), (10.88, 1.24), lw=0.65,
                 color="#777777")
    _paper_polyline_arrow(
        ax,
        [(11.67, 1.24), (11.67, 4.51), (1.40, 4.51), (1.40, 6.78)],
        color="#777777", lw=0.70, ls=(0, (4, 3)), zorder=1,
    )
    ax.text(
        6.00, 4.57, "$\\zeta$：几何输出驱动 AirNet 输入",
        ha="center", va="bottom", fontsize=6.3, color="#555555",
    )

    # ContactNet updates from L_contact only.
    _paper_polyline_arrow(
        ax,
        [(11.46, 2.65), (12.80, 2.65), (12.80, 0.36),
         (4.08, 0.36), (4.08, 1.95)],
        color="#222222", lw=0.70, zorder=1,
    )
    ax.text(
        8.30, 0.44, "反向传播 · Adam（ContactNet）",
        ha="center", va="bottom", fontsize=6.5, color="#333333",
    )

    ax.text(
        0.55, 0.23,
        "$L=L_{\\mathrm{air}}+L_{\\mathrm{contact}}$；一次反向传播，"
        "AirNet 与 ContactNet 分别由常驻 Adam 更新",
        ha="left", va="center", fontsize=6.8, color="#333333",
    )

    # ------------------------------------------------------------------
    # Reference-style legend
    # ------------------------------------------------------------------
    lx = 15.05
    ax.text(lx + 0.55, 9.45, "图例", ha="center", va="center",
            fontsize=8.2, color="#222222")
    legend_y = [8.98, 8.33, 7.68, 7.03, 6.38, 5.73, 5.08]
    ax.add_patch(
        Circle((lx + 0.18, legend_y[0]), 0.15,
               facecolor="white", edgecolor="#111111", lw=0.85)
    )
    ax.text(lx + 0.48, legend_y[0], "神经元", va="center", fontsize=7.5)
    _paper_box(
        ax, lx + 0.02, legend_y[1] - 0.12, 0.30, 0.24,
        "", kind="data", lw=0.9, rounding=0.02,
    )
    ax.text(lx + 0.48, legend_y[1], "观测 / 外部几何", va="center",
            fontsize=7.5)
    for y, kind, label in (
        (legend_y[2], "input", "网络输入"),
        (legend_y[3], "prediction", "预测值"),
        (legend_y[4], "derivative", "自动微分 / 闭合"),
        (legend_y[5], "equation", "方程 / 边界 / JWL"),
    ):
        _paper_box(
            ax, lx + 0.02, y - 0.12, 0.30, 0.24,
            "", kind=kind, lw=0.9, rounding=0.04,
        )
        ax.text(lx + 0.48, y, label, va="center", fontsize=7.5)
    _paper_box(
        ax, lx + 0.02, legend_y[6] - 0.12, 0.30, 0.24,
        "", kind="loss", lw=0.9, rounding=0.02,
    )
    ax.text(lx + 0.48, legend_y[6], "损失函数", va="center", fontsize=7.5)

    fig.subplots_adjust(left=0.008, right=0.995, top=0.995, bottom=0.008)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in (".png", ".pdf"):
        tmp = OUT.parent / f"__tmp_fig03__{ext}"
        fig.savefig(tmp, dpi=300, bbox_inches="tight", pad_inches=0.02)
        target = OUT.with_suffix(ext)
        try:
            target.write_bytes(tmp.read_bytes())
        except PermissionError:
            if ext != ".pdf":
                raise
            target = OUT.with_name(f"{OUT.name}_无R0.pdf")
            target.write_bytes(tmp.read_bytes())
        tmp.unlink()
        written.append(target)
    plt.close(fig)
    png_target = next(path for path in written if path.suffix == ".png")
    with Image.open(png_target) as raster:
        raster.convert("RGB").save(
            png_target,
            format="PNG",
            dpi=(300, 300),
            optimize=True,
        )
    print("written", *written)
    return 0


def _paper_architecture() -> int:
    """Readable reference-style graph for the three-network model.

    Each network is shown as one independent left-to-right branch.  The graph
    separates:

    * MLP inputs from physical quantities that only enter later closures;
    * predicted quantities from automatic-differentiation operators;
    * equations/conditions from data and loss terms;
    * the three cross-branch couplings R_s/D_s -> R_c and R_c/R_s -> zeta.
    """
    fig, ax = plt.subplots(figsize=(16.8, 11.6))
    ax.set_xlim(0.0, 16.8)
    ax.set_ylim(0.0, 11.6)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # ==================================================================
    # 1. AirNet: fields
    # ==================================================================
    ax.text(0.25, 11.35, "① AirNet｜流场预测",
            ha="left", va="center", fontsize=10.2, color="#222222")
    ax.text(0.25, 11.08, "输入不包含 $R_0$",
            ha="left", va="center", fontsize=6.8, color="#555555")

    _paper_box(
        ax, 0.76, 9.72, 1.02, 1.18,
        "$\\zeta$\n$\\tau(t)$",
        kind="input", fontsize=8.4,
    )
    air_ys = [9.40, 9.90, 10.40, 10.90]
    _paper_nodes(ax, 2.30, air_ys)
    _paper_nodes(ax, 3.82, air_ys)
    _paper_fan(ax, 1.78, [10.31], 2.155, air_ys)
    stub_air = np.linspace(9.33, 10.97, 5)
    _paper_fan(ax, 2.445, air_ys, 2.98, stub_air)
    _paper_fan(ax, 3.675, air_ys, 3.32, stub_air)
    for y in (10.08, 10.32, 10.56):
        ax.plot(
            [3.05, 3.23], [y, y],
            color="#111111", lw=1.0, linestyle="none",
            marker="o", markersize=2.1, zorder=4,
        )
    ax.text(3.14, 9.25, "64 neurons / layer",
            ha="center", va="top", fontsize=6.4, color="#333333")
    _paper_fan(ax, 3.965, air_ys, 4.40, [10.30])
    _paper_box(
        ax, 4.41, 9.82, 0.96, 0.96,
        "$\\rho$\n$u$\n$p$",
        kind="prediction", fontsize=8.2,
    )
    _paper_bracket(
        ax, 2.30, 3.82, 11.02,
        "10 个隐藏层 × 64，tanh",
    )

    _paper_arrow(ax, (5.38, 10.30), (5.78, 10.30), lw=0.95)
    _paper_box(
        ax, 5.79, 9.73, 0.88, 1.14,
        "$\\dfrac{\\partial}{\\partial t}$\n"
        "$\\dfrac{\\partial}{\\partial \\zeta}$",
        kind="derivative", fontsize=7.4,
    )
    ax.text(6.23, 10.95, "自动微分",
            ha="center", va="bottom", fontsize=6.1, color="#555555")
    _paper_arrow(ax, (6.68, 10.30), (7.05, 10.30), lw=0.95)
    _paper_box(
        ax, 7.06, 9.76, 2.06, 1.08,
        "$\\mathbf{Euler}$ 方程\n"
        "质量 · 动量 · 能量\n\n"
        "界面 + 激波边界条件",
        kind="equation", fontsize=7.0,
    )
    _paper_arrow(ax, (9.13, 10.30), (9.52, 10.30), lw=0.95)
    _paper_box(
        ax, 9.53, 9.84, 1.72, 0.92,
        "$L_{\\mathrm{air}}$\n"
        "$\\lambda_d L_d+\\lambda_p L_{\\mathrm{PDE}}$\n"
        "$+L_{\\mathrm{boundary}}$",
        kind="loss", fontsize=6.6, lw=1.05, rounding=0.03,
    )
    _paper_box(
        ax, 11.56, 9.95, 1.40, 0.70,
        "ALE 数据\n$\\rho,u,p$",
        kind="data", fontsize=6.7, rounding=0.05,
    )
    _paper_arrow(ax, (11.55, 10.30), (11.25, 10.30), lw=0.8)
    ax.text(11.35, 10.42, "$\\lambda_d$",
            ha="center", va="bottom", fontsize=6.5)

    # ==================================================================
    # 2. ShockNet: two heads -> Mach -> quadrature -> Rs,Ds
    # ==================================================================
    ax.text(0.25, 8.42, "② ShockNet｜激波轨迹预测",
            ha="left", va="center", fontsize=10.2, color="#222222")
    ax.text(0.25, 8.16, "MLP 输入只有时间特征；$R_0$ 仅作物理缩放",
            ha="left", va="center", fontsize=6.8, color="#555555")

    _paper_box(
        ax, 0.76, 6.15, 0.94, 1.08,
        "$T(\\tau)$\nCheb$_{30}$",
        kind="input", fontsize=7.4,
    )
    const_x, const_y = 1.88, 7.48
    ax.add_patch(
        Circle((const_x, const_y), 0.16,
               facecolor="white", edgecolor="#111111", lw=0.8, zorder=4)
    )
    ax.text(const_x, const_y, "$1$", ha="center", va="center", fontsize=6.5)
    ax.text(1.88, 7.69, "常数输入", ha="center", va="bottom",
            fontsize=5.8, color="#555555")

    offset_ys = [7.22, 7.46, 7.70]
    mach_ys = [5.86, 6.10, 6.34]
    _paper_nodes(ax, 2.40, offset_ys, radius=0.10)
    _paper_nodes(ax, 2.92, offset_ys, radius=0.10)
    _paper_nodes(ax, 2.40, mach_ys, radius=0.10)
    _paper_nodes(ax, 2.92, mach_ys, radius=0.10)
    _paper_fan(ax, 2.04, [7.46], 2.30, offset_ys)
    _paper_fan(ax, 1.70, [6.30], 2.30, mach_ys)
    _paper_fan(ax, 2.50, offset_ys, 2.82,
               np.linspace(7.15, 7.77, 4), lw=0.43)
    _paper_fan(ax, 2.50, mach_ys, 2.82,
               np.linspace(5.79, 6.41, 4), lw=0.43)
    ax.text(2.66, 7.88, "偏移头 7×128",
            ha="center", va="bottom", fontsize=5.9, color="#333333")
    ax.text(2.66, 5.68, "Mach 头 7×128",
            ha="center", va="top", fontsize=5.9, color="#333333")

    _paper_fan(ax, 3.02, offset_ys, 3.16, [7.46])
    _paper_fan(ax, 3.02, mach_ys, 3.16, [6.10])
    _paper_box(
        ax, 3.17, 7.31, 0.62, 0.30, "$b$",
        kind="prediction", fontsize=6.5, rounding=0.03,
    )
    _paper_box(
        ax, 3.17, 5.95, 0.68, 0.30, "$a$",
        kind="prediction", fontsize=6.5, rounding=0.03,
    )
    _paper_arrow(ax, (3.80, 7.46), (4.02, 7.46), lw=0.8)
    _paper_arrow(ax, (3.86, 6.10), (4.02, 6.10), lw=0.8)
    _paper_box(
        ax, 4.03, 7.16, 1.08, 0.60,
        "$\\mathrm{offset}=$\n$R_0\\,\\mathrm{softplus}(b)$",
        kind="derivative", fontsize=5.9, rounding=0.04,
    )
    _paper_box(
        ax, 4.03, 5.68, 1.08, 0.84,
        "$M=1+\\mathrm{softplus}$\n$(a+b_0e^{-\\Delta/\\tau})$",
        kind="derivative", fontsize=5.8, rounding=0.04,
    )
    _paper_arrow(ax, (5.12, 7.46), (5.46, 7.12), lw=0.8)
    _paper_arrow(ax, (5.12, 6.10), (5.46, 6.32), lw=0.8)
    _paper_box(
        ax, 5.47, 5.57, 1.44, 1.82,
        "32 点\nGauss–Legendre\n\n"
        "$R_s=R_0+\\mathrm{offset}$\n"
        "$+c_\\infty\\!\\int M\\,\\mathrm{d}\\tau$\n\n"
        "$D_s=c_\\infty M$",
        kind="data", fontsize=5.8, rounding=0.05,
    )
    _paper_arrow(ax, (6.92, 6.48), (7.25, 6.48), lw=0.9)
    _paper_box(
        ax, 7.26, 5.84, 0.88, 1.28,
        "$R_s$\n$D_s$\n$M$",
        kind="prediction", fontsize=7.0,
    )
    _paper_arrow(ax, (8.15, 6.48), (8.55, 6.48), lw=0.9)
    _paper_box(
        ax, 8.56, 6.00, 2.10, 0.96,
        "$\\mathbf{Shock}$ 约束\n"
        "位置 / 初值 / RH / PDE",
        kind="equation", fontsize=6.8,
    )
    _paper_arrow(ax, (10.67, 6.48), (11.02, 6.48), lw=0.9)
    _paper_box(
        ax, 11.03, 5.93, 1.62, 1.10,
        "$L_{\\mathrm{shock}}$\n"
        "$L_{s,\\mathrm{data}}+L_{s,\\mathrm{IC}}$\n"
        "$+L_{\\mathrm{RH}}+L_{s,\\mathrm{PDE}}$",
        kind="loss", fontsize=5.9, lw=1.05, rounding=0.03,
    )
    _paper_box(
        ax, 12.86, 6.06, 1.12, 0.64,
        "ALE $R_s$\n仅作标签",
        kind="data", fontsize=5.9, rounding=0.04,
    )
    _paper_arrow(ax, (12.85, 6.38), (12.66, 6.38), lw=0.75)
    ax.text(3.80, 8.02, "两个独立 MLP 头",
            ha="center", va="center", fontsize=6.2, color="#333333")

    # Shock prediction is routed to ContactNet and the geometry map.
    _paper_arrow(ax, (7.70, 5.84), (7.70, 3.68), lw=0.85,
                 color=P_BLUE_EDGE, zorder=1)
    ax.text(7.78, 4.92, "$R_s,D_s$",
            ha="left", va="center", fontsize=6.0, color=P_BLUE_EDGE,
            rotation=90)

    # ==================================================================
    # 3. ContactNet: scalar time coefficient -> bounded geometry closure
    # ==================================================================
    ax.text(0.25, 4.38, "③ ContactNet｜接触面预测",
            ha="left", va="center", fontsize=10.2, color="#222222")
    ax.text(0.25, 4.13, "MLP 输入只有 Chebyshev 时间特征；$R_0,R_s,D_s$ 只在闭合中使用",
            ha="left", va="center", fontsize=6.8, color="#555555")

    _paper_box(
        ax, 0.76, 2.16, 0.94, 1.04,
        "$T(\\tau)$\nCheb$_{30}$",
        kind="input", fontsize=7.4,
    )
    contact_ys = [1.95, 2.45, 2.95, 3.45]
    _paper_nodes(ax, 2.28, contact_ys)
    _paper_nodes(ax, 3.78, contact_ys)
    _paper_fan(ax, 1.70, [2.68], 2.135, contact_ys)
    stub_contact = np.linspace(1.88, 3.52, 5)
    _paper_fan(ax, 2.425, contact_ys, 2.94, stub_contact)
    _paper_fan(ax, 3.635, contact_ys, 3.30, stub_contact)
    for y in (2.48, 2.68, 2.88):
        ax.plot(
            [3.02, 3.21], [y, y],
            color="#111111", lw=0.9, linestyle="none",
            marker="o", markersize=1.9, zorder=4,
        )
    ax.text(3.12, 1.78, "100 neurons / layer",
            ha="center", va="top", fontsize=6.2, color="#333333")
    _paper_fan(ax, 3.925, contact_ys, 4.33, [2.68])
    _paper_box(
        ax, 4.34, 2.48, 0.82, 0.40,
        "$a_c$", kind="prediction", fontsize=6.5, rounding=0.03,
    )
    _paper_bracket(
        ax, 2.28, 3.78, 3.62,
        "6 个隐藏层 × 100 + 线性残差支路",
    )

    # Physical quantities enter the closure, not the MLP.
    _paper_arrow(ax, (5.17, 2.68), (5.52, 2.68), lw=0.85)
    _paper_box(
        ax, 5.53, 1.53, 1.78, 2.14,
        "$\\sigma=\\mathrm{sigmoid}(a_c)$\n"
        "$R_c=R_0+(R_s-R_0)\\sigma$\n"
        "$\\dot R_c=D_s\\sigma+(R_s-R_0)$\n"
        "$\\times\\sigma(1-\\sigma)\\dot a_c$",
        kind="derivative", fontsize=5.8, rounding=0.04,
    )
    ax.text(6.42, 1.35,
            "MLP 到此结束；以下为物理闭合",
            ha="center", va="top", fontsize=5.9, color="#555555")
    _paper_arrow(ax, (7.32, 2.68), (7.66, 2.68), lw=0.85)
    _paper_box(
        ax, 7.67, 2.43, 0.76, 0.50,
        "$R_c$\n$\\dot R_c$",
        kind="prediction", fontsize=6.5,
    )
    _paper_arrow(ax, (7.32, 2.08), (7.66, 2.08), lw=0.85)
    _paper_box(
        ax, 7.67, 1.62, 0.94, 0.58,
        "$\\mathbf{JWL}$\n$p_c(V)$",
        kind="equation", fontsize=6.0, rounding=0.04,
    )
    _paper_arrow(ax, (8.61, 2.68), (8.96, 2.68), lw=0.85)
    _paper_arrow(ax, (8.61, 1.91), (8.96, 1.91), lw=0.85)
    _paper_box(
        ax, 8.97, 2.28, 1.78, 0.94,
        "$\\mathbf{Contact}$ 约束\n"
        "区间数据 + 初值 + 平滑",
        kind="equation", fontsize=6.6,
    )
    _paper_arrow(ax, (10.76, 2.68), (11.12, 2.68), lw=0.85)
    _paper_box(
        ax, 11.13, 2.16, 1.52, 1.04,
        "$L_{\\mathrm{contact}}$\n"
        "$L_{c,\\mathrm{data}}$\n"
        "$+w_{\\mathrm{IC}}L_{c,\\mathrm{IC}}"
        "+w_sL_{c,\\mathrm{smooth}}$",
        kind="loss", fontsize=5.8, lw=1.05, rounding=0.03,
    )
    _paper_box(
        ax, 12.92, 2.36, 1.06, 0.64,
        "ALE 区间\n仅作标签",
        kind="data", fontsize=5.8, rounding=0.04,
    )
    _paper_arrow(ax, (12.91, 2.68), (12.66, 2.68), lw=0.75)

    # ==================================================================
    # Cross-network geometry and optimizer contract
    # ==================================================================
    _paper_box(
        ax, 8.82, 0.58, 1.58, 0.52,
        "$\\zeta=\\dfrac{r-R_c}{R_s-R_c}$",
        kind="data", fontsize=6.0, rounding=0.04,
    )
    _paper_arrow(ax, (8.55, 2.43), (9.62, 1.10), lw=0.65,
                 color="#777777")
    _paper_arrow(ax, (7.70, 5.84), (9.70, 1.10), lw=0.65,
                 color="#777777", zorder=1)
    ax.text(9.20, 1.18, "$R_c,R_s,r$",
            ha="center", va="bottom", fontsize=5.8, color="#555555")
    _paper_polyline_arrow(
        ax,
        [(9.62, 0.58), (9.62, 0.30), (0.35, 0.30),
         (0.35, 10.31), (0.76, 10.31)],
        color="#777777", lw=0.65, ls=(0, (4, 3)), zorder=1,
    )
    ax.text(4.85, 0.36, "$\\zeta$ 进入 AirNet",
            ha="center", va="bottom", fontsize=5.9, color="#555555")

    ax.text(
        0.55, 0.78,
        "$L=L_{\\mathrm{air}}+L_{\\mathrm{contact}}+L_{\\mathrm{shock}}$"
        "；一次反向传播，三个常驻 Adam 分别更新",
        ha="left", va="center", fontsize=6.8, color="#333333",
    )
    ax.text(
        0.55, 0.57,
        "$\\theta_{\\mathrm{air}}\\!\\leftarrow\\!L_{\\mathrm{air}}"
        "+L_{\\mathrm{shock}}$；"
        "$\\theta_{\\mathrm{contact}}\\!\\leftarrow\\!L_{\\mathrm{contact}}"
        "+L_{\\mathrm{shock}}$；"
        "$\\theta_{\\mathrm{shock}}\\!\\leftarrow\\!L_{\\mathrm{shock}}$",
        ha="left", va="center", fontsize=6.1, color="#444444",
    )

    # ==================================================================
    # Side legend copied from the reference figure's visual language.
    # ==================================================================
    lx = 14.45
    ax.text(lx + 0.55, 10.90, "图例", ha="center", va="center",
            fontsize=8.2, color="#222222")
    legend_y = [10.45, 9.80, 9.15, 8.50, 7.85, 7.20, 6.55]
    ax.add_patch(
        Circle((lx + 0.18, legend_y[0]), 0.15,
               facecolor="white", edgecolor="#111111", lw=0.85)
    )
    ax.text(lx + 0.48, legend_y[0], "神经元", va="center", fontsize=7.4)
    _paper_box(
        ax, lx + 0.02, legend_y[1] - 0.12, 0.30, 0.24,
        "", kind="data", lw=0.9, rounding=0.02,
    )
    ax.text(lx + 0.48, legend_y[1], "观测数据 / 标签", va="center",
            fontsize=7.4)
    for y, kind, label in (
        (legend_y[2], "input", "网络输入"),
        (legend_y[3], "prediction", "网络预测"),
        (legend_y[4], "derivative", "自动微分 / 物理闭合"),
        (legend_y[5], "equation", "方程 / 边界 / 初值"),
    ):
        _paper_box(
            ax, lx + 0.02, y - 0.12, 0.30, 0.24,
            "", kind=kind, lw=0.9, rounding=0.04,
        )
        ax.text(lx + 0.48, y, label, va="center", fontsize=7.4)
    _paper_box(
        ax, lx + 0.02, legend_y[6] - 0.12, 0.30, 0.24,
        "", kind="loss", lw=0.9, rounding=0.02,
    )
    ax.text(lx + 0.48, legend_y[6], "损失函数", va="center", fontsize=7.4)

    fig.subplots_adjust(left=0.008, right=0.995, top=0.995, bottom=0.008)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in (".png", ".pdf"):
        tmp = OUT.parent / f"__tmp_fig03__{ext}"
        fig.savefig(tmp, dpi=300, bbox_inches="tight", pad_inches=0.02)
        target = OUT.with_suffix(ext)
        try:
            target.write_bytes(tmp.read_bytes())
        except PermissionError:
            if ext != ".pdf":
                raise
            target = OUT.with_name(f"{OUT.name}_三网络.pdf")
            target.write_bytes(tmp.read_bytes())
        tmp.unlink()
        written.append(target)
    plt.close(fig)
    png_target = next(path for path in written if path.suffix == ".png")
    with Image.open(png_target) as raster:
        raster.convert("RGB").save(
            png_target,
            format="PNG",
            dpi=(300, 300),
            optimize=True,
        )
    print("written", *written)
    return 0


def main() -> int:
    _style()
    if PAPER_STYLE:
        return _paper_architecture()

    fig, ax = plt.subplots(
        figsize=(12.6, 8.46) if PAPER_STYLE else (14.0, 9.4)
    )
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(0.0, 9.4)
    ax.axis("off")

    # ================= (a) forward structure ============================
    ax.text(7.0, 9.22, "(a) 前向结构：预测几何驱动流场网络",
            ha="center", va="center", fontsize=11.5)

    # Shared precursor / JWL input.
    _box(
        ax, 0.4, 8.42, 12.8, 0.50,
        "前驱解与物性参数：$p_a,\\ \\rho_a,\\ u_a,\\ c_\\infty,\\ V_{sep},\\ R_{sep}$；"
        "JWL 闭合 $p_c(V)$；网络尺度 $s_\\rho,s_u,s_p$",
        fc="#F4F4F4", ec="#BBBBBB", fontsize=8.6, color="#333333",
    )
    _arrow(ax, (3.75, 8.42), (3.75, 8.08), color="#999999", lw=0.8, ls="--")
    _arrow(ax, (6.90, 8.42), (6.90, 8.08), color="#999999", lw=0.8, ls="--")
    _arrow(ax, (12.40, 8.42), (12.40, 8.08), color="#999999", lw=0.8, ls="--")

    _box(ax, 0.4, 6.95, 1.6, 0.95,
         "时间 $t$\n炸药半径 $R_0$", fc="white", ec="#777777", fontsize=9)
    _box(
        ax, 2.6, 6.72, 2.3, 1.36,
        "ShockNet\n128×6，tanh，Chebyshev-30\n$(t,R_0)\\to(R_s,D_s)$",
        fc=C_SHOCK_FILL, ec=C_SHOCK, lw=1.0 if PAPER_STYLE else 1.3,
        fontsize=8.8,
    )
    _box(
        ax, 5.6, 6.72, 2.6, 1.36,
        "ContactNet\n100×6，tanh，Chebyshev-30\n$(t,R_0,R_s,D_s)\\to(R_c,\\dot R_c)$\n"
        "$R_c=R_0+(R_s-R_0)\\sigma(\\cdot)$",
        fc=C_CONTACT_FILL, ec=C_CONTACT, lw=1.0 if PAPER_STYLE else 1.3,
        fontsize=8.6,
    )
    _box(
        ax, 8.8, 6.80, 1.9, 1.10,
        "移动坐标映射\n$\\zeta=\\dfrac{r-R_c}{R_s-R_c}$\n$L=R_s-R_c$",
        fc="white", ec="#777777", fontsize=8.6,
    )
    _box(
        ax, 11.2, 6.72, 2.4, 1.36,
        "AirNet\n64×10，tanh\n$(\\zeta,t,R_0)\\to(\\rho,u,p)$",
        fc=C_AIR_FILL, ec=C_AIR, lw=1.0 if PAPER_STYLE else 1.3,
        fontsize=8.8,
    )

    # Forward arrows.
    _arrow(ax, (2.0, 7.40), (2.6, 7.40), lw=1.1)
    _arrow(ax, (4.9, 7.40), (5.6, 7.40), lw=1.1)
    _arrow(ax, (8.2, 7.40), (8.8, 7.40), lw=1.1)
    _arrow(ax, (10.7, 7.40), (11.2, 7.40), lw=1.1)
    ax.text(5.25, 7.53, "$R_s,\\ D_s$", ha="center", va="bottom",
            fontsize=8.2, color=C_SHOCK)
    ax.text(8.50, 7.53, "$R_c,\\ \\dot R_c$", ha="center", va="bottom",
            fontsize=8.2, color=C_CONTACT)
    ax.text(10.95, 7.53, "$\\zeta$", ha="center", va="bottom",
            fontsize=8.6, color="#333333")
    _cut(ax, 5.25, 7.22)
    _cut(ax, 8.50, 7.22)

    # Predicted Rs also feeds the geometric map.
    _polyline_arrow(
        ax, [(3.75, 6.72), (3.75, 6.28), (9.75, 6.28), (9.75, 6.80)],
        color=C_SHOCK, lw=1.0,
    )
    ax.text(6.60, 6.35, "$R_s$（预测）", ha="left", va="bottom",
            fontsize=8.2, color=C_SHOCK)
    _cut(ax, 7.30, 6.28, label="")

    # Physical query radius enters the map (PDE/data points).
    _arrow(ax, (9.05, 6.35), (9.05, 6.80), color="#777777", lw=0.9)
    ax.text(9.05, 6.31, "$r$（PDE/数据点）", ha="left", va="top",
            fontsize=7.8, color="#555555")

    # Model identity note.
    ax.text(
        7.0, 5.86,
        "训练几何使用预测 $R_s$；空气/接触损失对预测几何截断，"
        "$L_{shock}$ 不截断。$R_s\\leq R_c$ 不允许。",
        ha="center", va="center", fontsize=8.6, color="#444444",
        bbox={"facecolor": "#FAFAFA", "edgecolor": "#DDDDDD",
              "boxstyle": "round,pad=0.35", "lw": 0.6},
    )

    # ================= (b) unified loss and gradients ===================
    ax.text(7.0, 5.32, "(b) 统一损失与梯度路径：一次反向传播，三个 Adam 更新",
            ha="center", va="center", fontsize=11.5)

    # Table geometry.
    row_y = {"air": 3.84, "contact": 3.06, "shock": 2.28}
    row_h = 0.62
    col_x = {"air": 3.40, "contact": 5.80, "shock": 8.20}
    col_w = 2.20
    header_y = 4.62
    header_h = 0.46
    header_x = 0.40
    header_w = 2.80

    _box(ax, header_x, header_y, header_w, header_h, "损失项",
         fc="#EFEFEF", ec="#999999", fontsize=9.2)
    for key, name in (
        ("air", "AirNet $\\theta_{air}$"),
        ("contact", "ContactNet $\\theta_{contact}$"),
        ("shock", "ShockNet $\\theta_{shock}$"),
    ):
        _box(ax, col_x[key], header_y, col_w, header_h, name,
             fc="#EFEFEF", ec="#999999", fontsize=8.4)

    rows = {
        "air": (
            "$L_{air}=\\lambda_{data}L_{data}+\\lambda_{PDE}L_{PDE}$\n"
            "$+L_{interface}+L_{right}+L_{air\\text{-}IC}$",
            {
                "air": "✓",
                "contact": "—",
                "shock": "—",
            },
        ),
        "contact": (
            "$L_{contact}=L_{c,data}+w_{ic}L_{c,IC}$\n"
            "$+w_{smooth}L_{c,smooth}$",
            {
                "air": "—",
                "contact": "✓",
                "shock": "—",
            },
        ),
        "shock": (
            "$L_{shock}=w_{ic}L_{s,IC}+\\lambda_{data}w_d L_{s,data}$\n"
            "$+w_{RH}L_{RH}+\\lambda_{PDE}w_p L_{s,PDE}$",
            {
                "air": "✓（PDE）",
                "contact": "✓（PDE）",
                "shock": "✓",
            },
        ),
    }
    for key, (label, marks) in rows.items():
        y = row_y[key]
        _box(ax, header_x, y, header_w, row_h, label,
             fc="#F7F7F7", ec="#AAAAAA", fontsize=7.6, color="#222222")
        for col, mark in marks.items():
            is_check = mark.startswith("✓")
            _box(
                ax, col_x[col], y, col_w, row_h, mark,
                fc=C_CHECK_FILL if is_check else "#FAFAFA",
                ec=C_CHECK_EDGE if is_check else "#DDDDDD",
                fontsize=9.0 if col == "shock" else 8.4,
                color=C_CHECK if is_check else "#999999",
            )

    # Sum and one backward pass.
    _arrow(ax, (10.40, 3.15), (10.75, 3.15), color="#444444", lw=1.0)
    _box(
        ax, 10.75, 2.55, 2.95, 1.20,
        "$L=L_{air}+L_{contact}+L_{shock}$\n一次反向传播",
        fc="#E8EEF7", ec="#4A6FA5", lw=1.2, fontsize=8.8,
    )

    # Three optimizers, stacked, fed from the single backward pass.
    ax.plot([10.65, 10.65], [3.15, 0.82], color="#444444", lw=1.0,
            ls="--", zorder=2)
    for y, label in (
        (1.92, "Adam：$\\theta_{air}$（$10^{-4}$）"),
        (1.22, "Adam：$\\theta_{contact}$（$10^{-4}$）"),
        (0.52, "Adam：$\\theta_{shock}$（$10^{-3}$）"),
    ):
        _arrow(ax, (10.65, y + 0.27), (10.85, y + 0.27),
               color="#444444", lw=0.9, ls="--", ms=8)
        _box(ax, 10.85, y, 2.85, 0.54, label,
             fc="white", ec="#4A6FA5", fontsize=8.6)
    ax.text(10.48, 1.70, "梯度", ha="right", va="center", fontsize=8,
            color="#444444", rotation=90)

    # Legend and provenance notes.
    ax.text(0.40, 2.05, "✓ 该损失项产生参数梯度；— 不产生",
            ha="left", va="center", fontsize=8.0, color="#555555")
    ax.text(
        0.40, 1.55,
        "监督数据：空气/接触观测与 ALE $R_s$ 只进入损失，不进入前向几何。",
        ha="left", va="center", fontsize=8.4, color="#444444",
    )
    ax.text(
        0.40, 1.15,
        "截断位置：$L_{air}$ 的 $R_s,D_s,R_c$；$L_{contact}$ 的 $R_s,D_s$；"
        "$L_{shock}$ 使用预测值，不截断。",
        ha="left", va="center", fontsize=8.4, color="#444444",
    )
    ax.text(
        0.40, 0.75,
        "三个 Adam 优化器在一次总损失反向传播后依次 step；"
        "ShockNet 只接收 $L_{shock}$ 的梯度。",
        ha="left", va="center", fontsize=8.4, color="#444444",
    )
    ax.text(
        0.40, 0.35,
        "权重调度：$\\lambda_{data}$ 0.9→0.3，$\\lambda_{PDE}$ 0.1→0.7"
        "（前 3300 轮）；接触 IC 1.0→0.1（2000–4000 轮）。",
        ha="left", va="center", fontsize=8.4, color="#444444",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(str(OUT) + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)
    with Image.open(OUT.with_suffix(".png")) as raster:
        raster.convert("RGB").save(
            OUT.with_suffix(".png"),
            format="PNG",
            dpi=(300, 300),
            optimize=True,
        )
    print("written", OUT.with_suffix(".png"), OUT.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
