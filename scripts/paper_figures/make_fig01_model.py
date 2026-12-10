#!/usr/bin/env python
"""Paper Figure 1: spherical air-blast physical model (schematic).

(a) Axisymmetric cross-section of the spherical charge, detonation products,
    air layer and ambient air, with the contact surface Rc(t) and shock front
    Rs(t).  This is a schematic, not a measured or simulated field.
(b) One-dimensional radial model actually solved: the air layer
    Rc(t) <= r <= Rs(t), the JWL contact condition and the Rankine-Hugoniot
    shock condition.

No simulation data are read and no numbers are claimed in this figure.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/paper_figures_20261210/figures/图1_物理模型"

# Schematic radii (not to scale), shared by panels (a) and (b).
R0, RC, RS, RMAX = 0.18, 0.50, 0.86, 1.0

C_CHARGE = "#4D4D4D"
C_PRODUCT = "#E69F00"
C_AIR = "#9ECAE1"
C_AMBIENT = "#F2F2F2"
C_CONTACT = "#D55E00"
C_SHOCK = "#08519C"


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


def _half_annulus(ax, inner: float, outer: float, color: str, **kwargs) -> None:
    theta = np.linspace(0.0, np.pi, 500)
    x = np.concatenate([outer * np.cos(theta), inner * np.cos(theta)[::-1]])
    y = np.concatenate([outer * np.sin(theta), inner * np.sin(theta)[::-1]])
    ax.fill(x, y, color=color, linewidth=0.0, **kwargs)


def _arc(ax, radius: float, **kwargs) -> None:
    theta = np.linspace(0.0, np.pi, 500)
    ax.plot(radius * np.cos(theta), radius * np.sin(theta), **kwargs)


def _dimension(ax, radius: float, y: float, label: str, color: str) -> None:
    ax.annotate(
        "", xy=(radius, y), xytext=(0.0, y),
        arrowprops={"arrowstyle": "<->", "color": color, "lw": 0.9,
                    "shrinkA": 0, "shrinkB": 0},
    )
    ax.plot([radius, radius], [0.0, y], color=color, lw=0.5, ls=":")
    ax.text(radius * 0.5, y + 0.018, label, ha="center", va="bottom",
            fontsize=8.5, color=color)


def main() -> int:
    _style()
    fig = plt.figure(figsize=(11.4, 9.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=(1.22, 0.78), hspace=0.02)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---- (a) axisymmetric cross-section ---------------------------------
    _half_annulus(ax, RS, RMAX, C_AMBIENT, zorder=1)
    _half_annulus(ax, RC, RS, C_AIR, zorder=2)
    _half_annulus(ax, R0, RC, C_PRODUCT, zorder=3)
    _half_annulus(ax, 0.0, R0, C_CHARGE, zorder=4)

    _arc(ax, R0, color="#222222", lw=1.0, zorder=5)
    _arc(ax, RC, color=C_CONTACT, lw=1.7, ls="--", zorder=6)
    _arc(ax, RS, color=C_SHOCK, lw=2.3, zorder=7)
    ax.axhline(0.0, color="#555555", lw=0.9, ls="-.")

    # Region labels, placed inside the filled regions.
    ax.text(0.0, 0.075, "炸药", ha="center", va="center", fontsize=8,
            color="white", zorder=8)
    ax.text(0.0, 0.34, "爆轰产物", ha="center", va="center", fontsize=9,
            color="#5A3A00", zorder=8)
    ax.text(0.33, 0.40, "空气", ha="center", va="center", fontsize=9,
            color="#1F4E79", zorder=8)
    ax.text(0.70, 0.78, "环境空气", ha="center", va="center", fontsize=9,
            color="#444444", zorder=8)

    # Interface labels with leaders into the ambient (white/light) region.
    ax.annotate(
        "接触面 $R_c(t)$", xy=(RC * np.cos(np.deg2rad(135)),
                              RC * np.sin(np.deg2rad(135))),
        xytext=(-0.98, 0.62), ha="left", va="center", fontsize=8.5,
        color=C_CONTACT,
        arrowprops={"arrowstyle": "-", "color": C_CONTACT, "lw": 0.9,
                    "shrinkA": 2, "shrinkB": 2},
    )
    ax.annotate(
        "激波面 $R_s(t)$", xy=(RS * np.cos(np.deg2rad(48)),
                              RS * np.sin(np.deg2rad(48))),
        xytext=(0.62, 0.99), ha="left", va="center", fontsize=8.5,
        color=C_SHOCK,
        arrowprops={"arrowstyle": "-", "color": C_SHOCK, "lw": 0.9,
                    "shrinkA": 2, "shrinkB": 2},
    )

    # Interface speeds.
    ax.annotate(
        "$D_s$", xy=(RS, 0.0), xytext=(RS + 0.075, 0.08),
        fontsize=10.5, color=C_SHOCK, ha="left", va="bottom",
        arrowprops={"arrowstyle": "->", "color": C_SHOCK, "lw": 1.4},
    )
    ax.annotate(
        "$\\dot R_c$", xy=(RC, 0.0), xytext=(RC + 0.045, 0.16),
        fontsize=10.5, color=C_CONTACT, ha="left", va="bottom",
        arrowprops={"arrowstyle": "->", "color": C_CONTACT, "lw": 1.3},
    )

    # Dimension arrows below the symmetry axis.
    _dimension(ax, RC, -0.11, "$R_c(t)$", C_CONTACT)
    _dimension(ax, RS, -0.21, "$R_s(t)$", C_SHOCK)

    ax.set_xlim(-1.06 * RMAX, 1.10 * RMAX)
    ax.set_ylim(-0.25, 1.04)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) 球对称空气爆炸：轴对称截面示意（未按比例）", pad=4)

    # ---- (b) one-dimensional radial model ------------------------------
    y_bottom, y_top = 0.38, 0.64
    ax2.fill([0.0, R0, R0, 0.0], [y_bottom, y_bottom, y_top, y_top],
             color=C_CHARGE, lw=0)
    ax2.fill([R0, RC, RC, R0], [y_bottom, y_bottom, y_top, y_top],
             color=C_PRODUCT, lw=0)
    ax2.fill([RC, RS, RS, RC], [y_bottom, y_bottom, y_top, y_top],
             color=C_AIR, lw=0)
    ax2.fill([RS, 1.0, 1.0, RS], [y_bottom, y_bottom, y_top, y_top],
             color=C_AMBIENT, lw=0)
    for x, color, ls, lw in (
        (R0, "#222222", "-", 1.0),
        (RC, C_CONTACT, "--", 1.5),
        (RS, C_SHOCK, "-", 2.0),
    ):
        ax2.plot([x, x], [y_bottom - 0.03, y_top + 0.03],
                 color=color, ls=ls, lw=lw)

    # Region labels above the bar.
    ax2.text(R0 * 0.5, y_top + 0.035, "炸药", ha="center", va="bottom",
             fontsize=8, color="#333333")
    ax2.text(0.5 * (R0 + RC), y_top + 0.035, "爆轰产物", ha="center",
             va="bottom", fontsize=8.5, color="#7A4F00")
    ax2.text(0.5 * (RC + RS), y_top + 0.035, "空气层（求解区）",
             ha="center", va="bottom", fontsize=9, color="#1F4E79")
    ax2.text(0.5 * (RS + 1.0), y_top + 0.035, "环境空气", ha="center",
             va="bottom", fontsize=8, color="#444444")

    # Boundary names attached to the boundary lines.
    for x, label, color in (
        (R0, "$R_0$", "#222222"),
        (RC, "$R_c(t)$", C_CONTACT),
        (RS, "$R_s(t)$", C_SHOCK),
    ):
        ax2.text(
            x, 0.5 * (y_bottom + y_top), label, ha="center", va="center",
            fontsize=8, color=color, rotation=90,
            bbox={"facecolor": "white", "alpha": 0.9,
                  "edgecolor": "none", "pad": 0.6},
        )

    # Governing equations inside the air layer.
    ax2.text(0.5 * (RC + RS), 0.5 * (y_bottom + y_top),
             "一维球对称 Euler 方程\n$\\rho(r,t),\\ u(r,t),\\ p(r,t)$",
             ha="center", va="center", fontsize=8, color="#1F4E79")

    # Boundary-condition boxes.
    ax2.annotate(
        "接触面 $R_c(t)$\n$u=\\dot R_c$，$p=p_c(V)$（JWL）",
        xy=(RC, y_bottom - 0.02), xytext=(0.30, 0.14),
        ha="center", va="center", fontsize=8,
        color="#7A3B00",
        bbox={"facecolor": "white", "edgecolor": "#E0C9B0",
              "boxstyle": "round,pad=0.3", "lw": 0.6},
        arrowprops={"arrowstyle": "->", "color": C_CONTACT, "lw": 0.9},
    )
    ax2.annotate(
        "激波面 $R_s(t)$\nRankine–Hugoniot\n$p=p_\\infty$，$\\rho=\\rho_\\infty$",
        xy=(RS, y_bottom - 0.02), xytext=(0.86, 0.14),
        ha="center", va="center", fontsize=8,
        color="#08306B",
        bbox={"facecolor": "white", "edgecolor": "#B8C9DE",
              "boxstyle": "round,pad=0.3", "lw": 0.6},
        arrowprops={"arrowstyle": "->", "color": C_SHOCK, "lw": 0.9},
    )

    ax2.set_xlim(-0.01, 1.04)
    ax2.set_ylim(0.0, 0.84)
    ax2.set_yticks([])
    ax2.set_xticks([])
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.set_title("(b) 一维球对称模型与边界条件", pad=2)

    fig.suptitle("球对称空气爆炸物理模型", fontsize=13)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(str(OUT) + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("written", OUT.with_suffix(".png"), OUT.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
