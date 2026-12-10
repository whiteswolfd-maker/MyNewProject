"""Landscape architecture figure with the training scheme.

Sources: configs/contact_air/old_mode_integrated_shock*.yaml,
contact_air/models.py, mapping.py, losses.py (schedule_weights: lambda_data
0.9->0.3, lambda_pde 0.1->0.7 over the first n_schedule = 3300 loops).
Strings are either plain Chinese/ASCII or pure mathtext, never mixed.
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
       r"\figures\图3_网络架构_横版")

INK, EDGE = "#1B2631", "#2C3E50"
C_NET, C_CON, C_OUT, C_LOSS = "#E9F1FB", "#FDF4E5", "#FFFFFF", "#EFF5EF"

fig, ax = plt.subplots(figsize=(13.4, 7.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 60)
ax.axis("off")


def panel(x, y, w, h, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.35,rounding_size=0.8",
                                linewidth=1.0, edgecolor=EDGE, facecolor=fc,
                                zorder=2))


def stack_text(x, y, w, h, title, lines, tfs=9.6, lfs=7.9):
    if not lines:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=tfs, color=INK, zorder=3)
        return
    n = len(lines)
    top = y + h - 2.6
    bot = y + 1.2
    step = (top - bot) / n
    ax.text(x + w / 2, top + 0.3, title, ha="center", va="bottom",
            fontsize=tfs, color=INK, zorder=3)
    for i, s in enumerate(lines):
        ax.text(x + w / 2, top - step * (i + 0.5) + 0.2, s, ha="center",
                va="center", fontsize=lfs, color=INK, zorder=3)


def harrow(x0, x1, y, text=None):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                 mutation_scale=11, linewidth=1.0, color=EDGE,
                                 zorder=4, shrinkA=1, shrinkB=1))
    if text:
        ax.text((x0 + x1) / 2, y + 1.5, text, ha="center", va="bottom",
                fontsize=8.0, color=EDGE, zorder=5)


BW, GAP, Y0, BH = 14.4, 1.9, 42.5, 14.0
xs = [1.5 + i * (BW + GAP) for i in range(6)]
row = [
    ("输入", ["$t,\\ \\ R_0$"], C_OUT),
    ("激波网络 ShockNet", ["MLP 128×6", "Chebyshev-30", "32 点 GL 积分"], C_NET),
    ("接触面网络 ContactNet", ["MLP 100×6", "Chebyshev-30",
                               "$R_c=R_s\\,\\sigma(\\mathrm{raw})$"], C_NET),
    ("移动坐标映射", ["$\\zeta=(r-R_c)/(R_s-R_c)$",
                      "$v_g=\\dot R_c+\\zeta\\,(\\dot R_s-\\dot R_c)$"], C_CON),
    ("流场网络 AirNet", ["主干 MLP 64×10", "三个线性输出头"], C_NET),
    ("输出", ["$\\rho,\\ u,\\ p$", "连续场，无网格"], C_OUT),
]
for (title, lines, fc), x in zip(row, xs):
    panel(x, Y0, BW, BH, fc)
    stack_text(x, Y0, BW, BH, title, lines)

labels = ["$R_s,\\ D_s$", "$R_c,\\ \\dot R_c$", None, None, None]
for i in range(5):
    harrow(xs[i] + BW, xs[i + 1], Y0 + BH / 2, labels[i])

# ---------------------------------------------------------------- constraint table
panel(1.5, 9.0, 61.0, 28.0, C_LOSS)
ax.text(32.0, 34.4, "物理约束与损失项", ha="center", va="center",
        fontsize=10.0, color=INK, zorder=3)
rows = [
    ("方程残差（连续性 / 动量 / 能量）", "$L_{pde}$"),
    ("右边界：有限马赫 Rankine–Hugoniot", "$L_{RH}$"),
    ("界面运动学相容", "$u(R_c)=\\dot R_c$"),
    ("界面压力平衡", "$p(R_c)=p_{JWL}(V)$"),
    ("接触区间：越界铰链 + 稠密光滑项", "$L_{interval}+L_{smooth}$"),
    ("观测数据与初始条件", "$L_{data},\\ \\ L_{ic}$"),
]
ytop, ystep = 30.4, 3.35
for i, (cn, mt) in enumerate(rows):
    yy = ytop - i * ystep
    ax.text(3.6, yy, cn, ha="left", va="center", fontsize=8.2, color=INK, zorder=3)
    ax.text(42.0, yy, mt, ha="left", va="center", fontsize=8.6, color=INK, zorder=3)

# ---------------------------------------------------------------- training scheme
panel(65.0, 9.0, 33.5, 28.0, C_OUT)
ax.text(81.75, 34.4, "训练方式", ha="center", va="center",
        fontsize=10.0, color=INK, zorder=3)
train_lines = [
    "一次总损失反向传播",
    "三个常驻 Adam 同步更新",
    "air 1e-4   contact 1e-4",
    "shock 3e-3",
    "$\\lambda_{data}:\\ 0.9\\rightarrow0.3$",
    "$\\lambda_{pde}:\\ 0.1\\rightarrow0.7$",
    "前 3300 轮余弦调度",
]
for i, s in enumerate(train_lines):
    ax.text(81.75, 31.0 - i * 3.25, s, ha="center", va="center",
            fontsize=8.2, color=INK, zorder=3)

# dashed links from the constraint panel to the stages it constrains
for x in (xs[1] + BW / 2, xs[2] + BW / 2, xs[3] + BW / 2, xs[4] + BW / 2):
    ax.add_patch(FancyArrowPatch((x, 37.2), (x, Y0 - 0.3), arrowstyle="-|>",
                                 mutation_scale=10, linewidth=0.9,
                                 color="#7F8C8D", linestyle="--", zorder=3,
                                 shrinkA=0, shrinkB=0))

# ---------------------------------------------------------------- footer
ax.plot([2.0, 98.0], [6.4, 6.4], color="#BDC3C7", lw=0.8, ls=":", zorder=1)
ax.text(50.0, 3.6,
        "$L=L_{air}+L_{contact}+L_{shock}$        "
        "$L_{air}=\\lambda_dL_{data}+\\lambda_{pde}L_{pde}+L_{ic}+L_{if}+L_{RH}$",
        ha="center", va="center", fontsize=9.6, color=INK)
ax.text(50.0, 1.2,
        "实测激波轨迹只作为激波损失的监督标签，前向几何一律使用网络预测值",
        ha="center", va="center", fontsize=8.2, color="#566573")

fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
fig.savefig(OUT + ".png", dpi=400, bbox_inches="tight", facecolor="white")
fig.savefig(OUT + ".pdf", bbox_inches="tight", facecolor="white")
print("saved", OUT + ".png")