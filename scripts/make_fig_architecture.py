"""Architecture figure, top-down pipeline (paper Fig.3/Fig.4 style).

Parameters from configs/contact_air/old_mode_integrated_shock*.yaml:
  ShockNet   MLP 128x6, Chebyshev-30 time features, 32-node Gauss-Legendre
  ContactNet MLP 100x6, Chebyshev-30, R_c = R_s*sigmoid(raw), speed by autograd
  AirNet     MLP 64x10 tanh trunk + three linear heads -> rho, u, p
Each text string is either plain Chinese/ASCII or pure mathtext; mixing them in
one string makes matplotlib parse the whole string as mathtext.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": ["Times New Roman", "Microsoft YaHei", "SimHei"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OUT = (r"F:\2-codex-coupled-handoff-pinn\pinn\outputs\paper_figures_20261210"
       r"\figures\图3_网络架构_期刊版")

INK, EDGE = "#1B2631", "#2C3E50"
C_NET, C_CON, C_OUT, C_LOSS = "#E9F1FB", "#FDF4E5", "#FFFFFF", "#EFF5EF"

fig, ax = plt.subplots(figsize=(9.2, 12.4))
ax.set_xlim(0, 100)
ax.set_ylim(0, 118)
ax.axis("off")

PX, PW = 8.0, 36.0
CX, CW = 54.0, 44.0
LS = 3.0          # line pitch in data units
PAD_T, PAD_B = 5.2, 1.8


def box(x, y, w, h, title, lines=(), fc=C_NET, tfs=10.4, lfs=8.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.35,rounding_size=0.9",
                                linewidth=1.0, edgecolor=EDGE, facecolor=fc,
                                zorder=2))
    if not lines:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=tfs, color=INK, zorder=3)
        return
    n = len(lines)
    top = y + h - 3.4
    bot = y + 1.9
    step = (top - bot) / n
    ax.text(x + w / 2, top + 0.4, title, ha="center", va="bottom",
            fontsize=tfs, color=INK, zorder=3)
    for i, s in enumerate(lines):
        ax.text(x + w / 2, top - step * (i + 0.5) + 0.3, s,
                ha="center", va="center", fontsize=lfs, color=INK, zorder=3)


def height(n):
    return 7.6 if n == 0 else PAD_T + LS * n + PAD_B


def varrow(y0, y1, text=None, tx=2.6, x=PX + PW / 2):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                                 mutation_scale=12, linewidth=1.05, color=EDGE,
                                 zorder=4, shrinkA=1, shrinkB=1))
    if text:
        ax.text(x + tx, (y0 + y1) / 2, text, ha="left", va="center",
                fontsize=8.6, color=EDGE, zorder=5)


def tocard(y0, y1):
    ax.add_patch(FancyArrowPatch((PX + PW + 0.8, y0), (CX - 0.8, y1),
                                 arrowstyle="-|>", mutation_scale=11,
                                 linewidth=0.95, color="#7F8C8D", linestyle="--",
                                 zorder=3, shrinkA=1, shrinkB=1))


stages = [
    ("输入", ["$t,\\ \\ R_0$"], C_OUT, 5.2),
    ("激波网络 ShockNet",
     ["MLP 128×6，tanh 激活", "Chebyshev-30 时间特征", "32 点 Gauss–Legendre 积分"],
     C_NET, 10.4),
    ("接触面网络 ContactNet",
     ["MLP 100×6，Chebyshev-30", "$s=\\sigma(\\mathrm{raw})$", "$R_c=R_s\\,s$",
      "速度由自动微分给出"], C_NET, 10.4),
    ("移动坐标映射",
     ["$\\zeta=(r-R_c)/(R_s-R_c)$", "$r=R_c+\\zeta\\,(R_s-R_c)$",
      "$v_g=\\dot R_c+\\zeta\\,(\\dot R_s-\\dot R_c)$"], C_CON, 10.4),
    ("流场网络 AirNet",
     ["主干 MLP 64×10，tanh", "三个线性输出头", "$\\rho,\\ u,\\ p$"], C_NET, 10.4),
    ("$\\rho(t,r),\\ \\ u(t,r),\\ \\ p(t,r)$", [], C_OUT, 10.8),
]

GAP = 4.2
y = 116.0
centers = []
for title, lines, fc, tfs in stages:
    h = height(len(lines))
    box(PX, y - h, PW, h, title, lines, fc=fc, tfs=tfs)
    centers.append(y - h / 2)
    y = y - h - GAP

# pipeline arrows with output labels
labels = [None, "$R_s(t),\\ D_s(t)$", "$R_c(t),\\ \\dot R_c(t)$", None,
          "$\\rho,\\ u,\\ p$"]
for i in range(len(stages) - 1):
    y0 = y + GAP  # not used; compute from boxes instead
for i in range(len(stages) - 1):
    bottom = None

# recompute arrow coordinates from stored geometry
geom = []
y = 116.0
for title, lines, fc, tfs in stages:
    h = height(len(lines))
    geom.append((y, y - h))
    y = y - h - GAP
for i in range(len(stages) - 1):
    varrow(geom[i][1], geom[i + 1][0], labels[i])

# ------------------------------------------------------------------ right cards
cards = [
    (centers[1], "激波监督与边界",
     ["$L_{shock}=L_{ic}+L_{data}+L_{RH}+L_{pde}$"]),
    (centers[2], "界面数据约束",
     ["区间铰链：越界才惩罚", "稠密光滑项 0.5，1024 点", "接触初始条件 1.0 → 0.1",
      "$L_{interval}+L_{smooth}+L_{c,ic}$"]),
    (centers[3], "波动边界",
     ["有限马赫 Rankine–Hugoniot", "$\\rho_{RH},\\ u_{RH},\\ p_{RH}(D_s)$"]),
    (centers[4], "方程约束",
     ["连续性 / 动量 / 能量", "$L_{pde}+L_{data}$"]),
    (centers[5], "界面条件（运动学 / 压力平衡）",
     ["$u(R_c)=\\dot R_c$", "$p(R_c)=p_{JWL}(V)$"]),
]
for cy, title, lines in cards:
    h = 5.2 + 3.9 * len(lines) + 1.6
    box(CX, cy - h / 2, CW, h, title, lines, fc=C_LOSS, tfs=10.0)
    tocard(cy, cy)

ax.plot([6.0, 94.0], [9.2, 9.2], color="#BDC3C7", lw=0.8, ls=":", zorder=1)
ax.text(50.0, 6.2,
        "$L=L_{air}+L_{contact}+L_{shock}$",
        ha="center", va="center", fontsize=10.4, color=INK)
ax.text(50.0, 3.2,
        "实测激波轨迹只作为激波损失的监督标签，前向几何一律使用网络预测值",
        ha="center", va="center", fontsize=8.4, color="#566573")

fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
fig.savefig(OUT + ".png", dpi=400, bbox_inches="tight", facecolor="white")
fig.savefig(OUT + ".pdf", bbox_inches="tight", facecolor="white")
print("saved", OUT + ".png")

