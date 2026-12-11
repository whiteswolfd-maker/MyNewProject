"""Log-colour variant of the residual maps (same data, same mask).

The linear version hides everything below ~1% because single frames spike to
20%.  LogNorm keeps every frame visible over three decades; no value is
altered, only the colour transfer function.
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
    "font.size": 9,
})

d = np.load(DATA / "residual_data.npz", allow_pickle=True)
zeta, t_us, common = d["zeta"], d["times_s"] * 1e6, d["common_mask"]

EQS = [("mass", "连续性方程"), ("momentum", "动量方程"), ("energy", "能量方程")]
VMIN = {"mass": 0.05, "momentum": 0.01, "energy": 0.003}
VMAX = {"mass": 20.0, "momentum": 7.0, "energy": 4.0}


def field(model, eq):
    r = np.abs(d[f"{model}_{eq}"]) * 100.0
    ok = common & d[f"{model}_valid"] & np.isfinite(r)
    return np.where(ok & (r > 0), r, np.nan)


fig = plt.figure(figsize=(7.4, 7.4))
gs = GridSpec(2, 2, figure=fig, hspace=0.30, wspace=0.30,
              height_ratios=[1.0, 1.05])
panels = [(fig.add_subplot(gs[0, :]), "mass", "(a)"),
          (fig.add_subplot(gs[1, 0]), "momentum", "(b)"),
          (fig.add_subplot(gs[1, 1]), "energy", "(c)")]

for ax, key, tag in panels:
    mesh = ax.pcolormesh(zeta, t_us, field("full", key), cmap="jet",
                         norm=LogNorm(VMIN[key], VMAX[key], clip=True),
                         shading="nearest", rasterized=True)
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(t_us[0], t_us[-1])
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("相似坐标 ζ")
    ax.set_ylabel("时间 t (μs)")
    ax.tick_params(direction="in", length=3, width=0.7, labelsize=8)
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="4.5%", pad=0.04)
    cb = plt.colorbar(mesh, cax=cax, extend="both", extendfrac=0.05)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=7.5, direction="in", length=2.5, width=0.6)
    cb.set_label("残差幅值 / %（对数）", fontsize=7.8, labelpad=2)
    ax.set_title(dict(EQS)[key], fontsize=9.5, pad=6)
    ax.text(0.0, 1.05, tag, transform=ax.transAxes, fontsize=10,
            ha="left", va="bottom")

panels[2][0].set_ylabel("")
panels[2][0].tick_params(labelleft=False)

fig.savefig(FIG / "图13c_守恒残差_对数版.png", dpi=400, bbox_inches="tight",
            facecolor="white")
fig.savefig(FIG / "图13c_守恒残差_对数版.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------- 2) nine panels, three models, log colour
MODELS = [("data_only", "普通网络"), ("no_pde", "无 PDE 约束"), ("full", "完整 PINN")]

fig2 = plt.figure(figsize=(10.4, 8.8))
gs2 = GridSpec(4, 3, figure=fig2, height_ratios=[1, 1, 1, 0.05],
               hspace=0.12, wspace=0.10, top=0.955, bottom=0.075,
               left=0.135, right=0.985)
first_ax = {}
for i, (mkey, mlabel) in enumerate(MODELS):
    for j, (ekey, elabel) in enumerate(EQS):
        ax = fig2.add_subplot(gs2[i, j])
        mesh = ax.pcolormesh(zeta, t_us, field(mkey, ekey), cmap="jet",
                             norm=LogNorm(VMIN[ekey], VMAX[ekey], clip=True),
                             shading="nearest", rasterized=True)
        ax.set_xlim(0.05, 0.95)
        ax.set_ylim(t_us[0], t_us[-1])
        ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        if i == 2:
            ax.set_xlabel("相似坐标 ζ")
        if j == 0:
            ax.set_ylabel(f"{mlabel}\n时间 t (μs)", fontsize=9.5, labelpad=14)
        ax.tick_params(direction="in", length=3, width=0.7, labelsize=8,
                       labelleft=(j == 0), labelbottom=(i == 2))
        for s in ax.spines.values():
            s.set_linewidth(0.8)
        if i == 0:
            ax.set_title(elabel, fontsize=10, pad=6)
        if i == 2:
            cax = fig2.add_subplot(gs2[3, j])
            cb = plt.colorbar(mesh, cax=cax, orientation="horizontal",
                              extend="both", extendfrac=0.02)
            cb.outline.set_linewidth(0.6)
            cb.ax.tick_params(labelsize=7.5, direction="in", length=2.5, width=0.6)
            cb.set_label("残差幅值 / %（对数）", fontsize=7.8, labelpad=1)

fig2.savefig(FIG / "图13d_三模型残差云图_对数版.png", dpi=400,
             bbox_inches="tight", facecolor="white")
fig2.savefig(FIG / "图13d_三模型残差云图_对数版.pdf",
             bbox_inches="tight", facecolor="white")
plt.close(fig2)
print("saved")

