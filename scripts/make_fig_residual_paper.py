"""Conservation-residual maps in the style of the reference paper's Fig.11.

Fig.11 layout: (a) continuity on top spanning both columns, (b) momentum and
(c) energy below side by side, each with its own colourbar, |residual| over
(zeta, t).  A second figure compares the three models side by side.

Values are the per-point normalised residuals already stored in
data/residual_data.npz (independent physical-coordinate check, not the
training PDE loss), expressed in percent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable

ROOT = Path(r"F:\2-codex-coupled-handoff-pinn\pinn\outputs\paper_figures_20261210")
DATA, FIG = ROOT / "data", ROOT / "figures"

plt.rcParams.update({
    "font.family": ["Times New Roman", "Microsoft YaHei", "SimHei"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9,
})

d = np.load(DATA / "residual_data.npz", allow_pickle=True)
zeta = d["zeta"]
t_us = d["times_s"] * 1e6
common = d["common_mask"]

MODELS = [("data_only", "普通网络"), ("no_pde", "无 PDE 约束"), ("full", "完整 PINN")]
EQS = [("mass", "连续性方程"), ("momentum", "动量方程"), ("energy", "能量方程")]

# Colour limits fixed a priori (about the 99th percentile of the best model) so
# the three models stay directly comparable; values above the limit are flagged
# with the colourbar arrow instead of being rescaled.
VMAX = {"mass": 5.0, "momentum": 2.0, "energy": 0.9}


def field(model: str, eq: str) -> np.ndarray:
    r = np.abs(d[f"{model}_{eq}"]) * 100.0
    ok = common & d[f"{model}_valid"] & np.isfinite(r)
    return np.where(ok, r, np.nan)


def draw(ax, arr, vmax):
    ax.set_facecolor("white")
    return ax.pcolormesh(zeta, t_us, arr, cmap="jet",
                         norm=Normalize(0.0, vmax, clip=True),
                         shading="nearest", rasterized=True)


def style(ax, xlabel=True, ylabel=True):
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(t_us[0], t_us[-1])
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    if xlabel:
        ax.set_xlabel("相似坐标 ζ")
    if ylabel:
        ax.set_ylabel("时间 t (μs)")
    ax.tick_params(direction="in", length=3, width=0.7, labelsize=8)
    for s in ax.spines.values():
        s.set_linewidth(0.8)


def add_cbar(ax, mesh):
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="4.5%", pad=0.04)
    cb = plt.colorbar(mesh, cax=cax, extend="max", extendfrac=0.06)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=7.5, direction="in", length=2.5, width=0.6)
    cb.set_label("残差幅值 / %", fontsize=7.8, labelpad=2)
    return cb


# ------------------------------------------------- 1) Fig.11 layout, full PINN
fig = plt.figure(figsize=(7.4, 7.4))
gs = GridSpec(2, 2, figure=fig, hspace=0.30, wspace=0.26,
              height_ratios=[1.0, 1.05])

panels = [(fig.add_subplot(gs[0, :]), "mass", "(a)"),
          (fig.add_subplot(gs[1, 0]), "momentum", "(b)"),
          (fig.add_subplot(gs[1, 1]), "energy", "(c)")]

for ax, key, tag in panels:
    mesh = draw(ax, field("full", key), VMAX[key])
    style(ax)
    add_cbar(ax, mesh)
    ax.set_title(dict(EQS)[key], fontsize=9.5, pad=6)
    ax.text(0.0, 1.05, tag, transform=ax.transAxes, fontsize=10,
            ha="left", va="bottom")

panels[2][0].set_ylabel("")
panels[2][0].tick_params(labelleft=False)

fig.savefig(FIG / "图13_守恒残差_论文版.png", dpi=400, bbox_inches="tight",
            facecolor="white")
fig.savefig(FIG / "图13_守恒残差_论文版.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------- 2) three models x three eqs
fig2 = plt.figure(figsize=(10.4, 8.8))
gs2 = GridSpec(4, 3, figure=fig2, height_ratios=[1, 1, 1, 0.05],
               hspace=0.12, wspace=0.10, top=0.955, bottom=0.075,
               left=0.118, right=0.985)

first_ax = {}
for i, (mkey, mlabel) in enumerate(MODELS):
    for j, (ekey, elabel) in enumerate(EQS):
        ax = fig2.add_subplot(gs2[i, j],
                              sharex=first_ax.get(j, None))
        first_ax.setdefault(j, ax)
        mesh = draw(ax, field(mkey, ekey), VMAX[ekey])
        style(ax, xlabel=(i == 2), ylabel=(j == 0))
        if i < 2:
            ax.tick_params(labelbottom=False)
        if j > 0:
            ax.tick_params(labelleft=False)
        if i == 0:
            ax.set_title(elabel, fontsize=10, pad=6)
        if j == 0:
            ax.set_ylabel(f"{mlabel}\n时间 t (μs)", fontsize=9.5, labelpad=10)
        if i == 2:
            cax = fig2.add_subplot(gs2[3, j])
            cb = plt.colorbar(mesh, cax=cax, orientation="horizontal",
                              extend="max", extendfrac=0.02)
            cb.outline.set_linewidth(0.6)
            cb.ax.tick_params(labelsize=7.5, direction="in", length=2.5, width=0.6)
            cb.set_label("残差幅值 / %", fontsize=7.8, labelpad=1)

fig2.savefig(FIG / "图13b_三模型残差云图.png", dpi=400, bbox_inches="tight",
             facecolor="white")
fig2.savefig(FIG / "图13b_三模型残差云图.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig2)

for mk, _ in MODELS:
    print(mk, {k: round(float(np.nanmax(field(mk, k))), 2) for k, _ in EQS})
print("saved")


