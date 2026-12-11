"""Higher-quality residual maps: turbo colour scale, larger panels, 600 dpi.

Same data and same normalisation as the earlier versions; only presentation
changes (colour map, panel size, font sizes, resolution).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LogNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

ROOT = Path(r"F:\2-codex-coupled-handoff-pinn\pinn\outputs\paper_figures_20261210")
DATA, FIG = ROOT / "data", ROOT / "figures"

plt.rcParams.update({
    "font.family": ["Times New Roman", "Microsoft YaHei", "SimHei"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 10,
    "axes.linewidth": 0.9,
})

d = np.load(DATA / "residual_data.npz", allow_pickle=True)
zeta, t_us, common = d["zeta"], d["times_s"] * 1e6, d["common_mask"]

EQS = [("mass", "连续性方程"), ("momentum", "动量方程"), ("energy", "能量方程")]
MODELS = [("data_only", "普通网络"), ("no_pde", "无 PDE 约束"), ("full", "完整 PINN")]
VMIN = {"mass": 0.05, "momentum": 0.01, "energy": 0.003}
VMAX = {"mass": 20.0, "momentum": 7.0, "energy": 4.0}
CMAP = "turbo"


def field(model, eq):
    r = np.abs(d[f"{model}_{eq}"]) * 100.0
    ok = common & d[f"{model}_valid"] & np.isfinite(r)
    return np.where(ok & (r > 0), r, np.nan)


def panel(ax, arr, key):
    mesh = ax.pcolormesh(zeta, t_us, arr, cmap=CMAP,
                         norm=LogNorm(VMIN[key], VMAX[key], clip=True),
                         shading="nearest", rasterized=True)
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(t_us[0], t_us[-1])
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.tick_params(direction="in", length=3.5, width=0.8, labelsize=9.5)
    for s in ax.spines.values():
        s.set_linewidth(0.9)
    return mesh


# ------------------------------------------------------ nine panels, tall cells
fig = plt.figure(figsize=(11.6, 11.0))
gs = GridSpec(5, 3, figure=fig, height_ratios=[1, 1, 1, 0.13, 0.045],
              hspace=0.10, wspace=0.12, top=0.955, bottom=0.075,
              left=0.115, right=0.982)

for i, (mkey, mlabel) in enumerate(MODELS):
    for j, (ekey, elabel) in enumerate(EQS):
        ax = fig.add_subplot(gs[i, j])
        mesh = panel(ax, field(mkey, ekey), ekey)
        ax.tick_params(labelleft=(j == 0), labelbottom=(i == 2))
        if i == 2:
            ax.set_xlabel("相似坐标 ζ", fontsize=10.5, labelpad=4)
        if j == 0:
            ax.set_ylabel(f"{mlabel}\n时间 t (μs)", fontsize=10.5, labelpad=12)
        if i == 0:
            ax.set_title(elabel, fontsize=11.5, pad=8)
        if i == 2:
            cax = fig.add_subplot(gs[4, j])
            cb = plt.colorbar(mesh, cax=cax, orientation="horizontal",
                              extend="both", extendfrac=0.02)
            cb.outline.set_linewidth(0.7)
            cb.ax.tick_params(labelsize=9, direction="in", length=3, width=0.7)
            cb.set_label("残差幅值 / %（对数）", fontsize=9.5, labelpad=2)

fig.savefig(FIG / "图13e_三模型残差云图_v2.png", dpi=600, bbox_inches="tight",
            facecolor="white")
fig.savefig(FIG / "图13e_三模型残差云图_v2.pdf", bbox_inches="tight",
            facecolor="white")
plt.close(fig)

# --------------------------------------------------------- three panels, tall
fig2 = plt.figure(figsize=(8.0, 9.0))
gs2 = GridSpec(2, 2, figure=fig2, hspace=0.34, wspace=0.30,
               height_ratios=[1.0, 1.15])
panels = [(fig2.add_subplot(gs2[0, :]), "mass", "(a)"),
          (fig2.add_subplot(gs2[1, 0]), "momentum", "(b)"),
          (fig2.add_subplot(gs2[1, 1]), "energy", "(c)")]

for ax, key, tag in panels:
    mesh = panel(ax, field("full", key), key)
    ax.set_xlabel("相似坐标 ζ", fontsize=10.5, labelpad=4)
    ax.set_ylabel("时间 t (μs)", fontsize=10.5, labelpad=6)
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="4.2%", pad=0.04)
    cb = plt.colorbar(mesh, cax=cax, extend="both", extendfrac=0.05)
    cb.outline.set_linewidth(0.7)
    cb.ax.tick_params(labelsize=9, direction="in", length=3, width=0.7)
    cb.set_label("残差幅值 / %（对数）", fontsize=9.5, labelpad=2)
    ax.set_title(dict(EQS)[key], fontsize=11.5, pad=8)
    ax.text(0.0, 1.06, tag, transform=ax.transAxes, fontsize=11.5,
            ha="left", va="bottom")

panels[2][0].set_ylabel("")
panels[2][0].tick_params(labelleft=False)

fig2.savefig(FIG / "图13f_守恒残差_v2.png", dpi=600, bbox_inches="tight",
             facecolor="white")
fig2.savefig(FIG / "图13f_守恒残差_v2.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig2)
print("saved")
