"""Neuron-level architecture figure in the visual language of the reference
paper (Fig.3 / Fig.4): green input box -> neuron columns -> predicted value ->
automatic differentiation -> governing equations -> loss block carrying an
explicit loss linking node -> Adam.  Three sub-networks, one per row.

Sizes come from configs/contact_air/old_mode_integrated_shock*.yaml.
Every string is either plain Chinese/ASCII or pure mathtext, never mixed.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

plt.rcParams.update({
    "font.family": ["Times New Roman", "Microsoft YaHei", "SimHei"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OUT = (r"F:\2-codex-coupled-handoff-pinn\pinn\outputs\paper_figures_20261210"
       r"\figures\图3_网络架构_参考版")

INK, EDGE, MUTED = "#1B2631", "#2C3E50", "#7F8C8D"
C_IN, C_HID, C_OUTN = "#CDE8D2", "#D6E4F0", "#F3D9C8"
C_AD, C_EQ, C_LOSS = "#E8D5EC", "#FBE3E4", "#DCE9DC"
C_LINK = "#8E44AD"

# ---------------------------------------------------------------- column layout
X = dict(box_l=2.0, box_r=12.0, nin=16.5, h1=27.0, h2=33.5, nout=44.0,
         ob_l=47.5, ob_r=60.5, ad_l=62.5, ad_r=71.5, eq_l=74.0, eq_r=98.0,
         ls_l=100.5, ls_r=113.0, lg_l=122.0, lg_r=147.0)

fig, ax = plt.subplots(figsize=(15.2, 9.2))
ax.set_xlim(0, 152)
ax.set_ylim(0, 92)
ax.axis("off")
ax.set_aspect("equal")


def rbox(x0, y0, x1, y1, fc, ec=EDGE, lw=0.9, rs=0.8):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle=f"round,pad=0.2,rounding_size={rs}",
                                linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2))


def neuron(x, y, fc=C_HID, r=1.35):
    ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=EDGE, lw=0.7, zorder=3))


def column(x, yc, n, fc=C_HID, dy=4.6):
    ys = [yc + (i - (n - 1) / 2) * dy for i in range(n)]
    for y in ys:
        neuron(x, y, fc)
    return ys


def connect(x0, ys0, x1, ys1):
    for y0 in ys0:
        for y1 in ys1:
            ax.plot([x0 + 1.35, x1 - 1.35], [y0, y1], color="#95A5A6", lw=0.45, zorder=1)


def arrow(p0, p1, ls="-", color=EDGE, lw=0.95, rad=0.0, ms=9):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms,
                                 linewidth=lw, color=color, zorder=4, linestyle=ls,
                                 shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))


def label(x, y, s, fs=8.0, color=INK, ha="center", va="center", rot=0, weight="normal"):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, zorder=5,
            rotation=rot, fontweight=weight)


# ------------------------------------------------------------------ row builder
def row(yc, name, inputs, hid_label, n_out, out_box, ad_label,
        eq_title, eq_lines, loss_title):
    rbox(X["box_l"], yc - 7.6, X["box_r"], yc + 7.6, C_IN)
    label(7.0, yc + 5.2, "输入", fs=8.2)
    for i, s in enumerate(inputs):
        label(7.0, yc + 1.4 - i * 3.7, s, fs=8.0)
    arrow((X["box_r"] + 0.2, yc), (X["nin"] - 1.5, yc))

    ys_in = column(X["nin"], yc, len(inputs), C_IN)
    ys_h1 = column(X["h1"], yc, 4)
    ys_h2 = column(X["h2"], yc, 4)
    ys_out = column(X["nout"], yc, n_out, C_OUTN)

    connect(X["nin"], ys_in, X["h1"], ys_h1)
    connect(X["h1"], ys_h1, X["h2"], ys_h2)
    connect(X["h2"], ys_h2, X["nout"], ys_out)

    label(30.2, yc + 10.6, hid_label, fs=7.4, color=MUTED)
    label(30.2, yc - 11.8, name, fs=9.4, weight="bold")

    rbox(X["ob_l"], yc - 4.6, X["ob_r"], yc + 4.6, "white")
    label((X["ob_l"] + X["ob_r"]) / 2, yc + 1.4, out_box[0], fs=8.4)
    if len(out_box) > 1:
        label((X["ob_l"] + X["ob_r"]) / 2, yc - 1.9, out_box[1], fs=7.2, color=MUTED)
    arrow((X["nout"] + 1.5, yc), (X["ob_l"] - 0.2, yc))

    rbox(X["ad_l"], yc - 4.6, X["ad_r"], yc + 4.6, C_AD)
    label((X["ad_l"] + X["ad_r"]) / 2, yc + 1.3, "自动微分", fs=7.8)
    label((X["ad_l"] + X["ad_r"]) / 2, yc - 1.9, ad_label, fs=7.6)
    arrow((X["ob_r"] + 0.2, yc), (X["ad_l"] - 0.2, yc))

    rbox(X["eq_l"], yc - 7.4, X["eq_r"], yc + 7.4, C_EQ)
    label((X["eq_l"] + X["eq_r"]) / 2, yc + 4.9, eq_title, fs=8.2)
    for i, s in enumerate(eq_lines):
        label((X["eq_l"] + X["eq_r"]) / 2, yc + 1.2 - i * 3.2, s, fs=7.4)
    arrow((X["ad_r"] + 0.2, yc), (X["eq_l"] - 0.2, yc))

    rbox(X["ls_l"], yc - 5.8, X["ls_r"], yc + 5.8, C_LOSS)
    label((X["ls_l"] + X["ls_r"]) / 2, yc + 3.9, loss_title, fs=8.2)
    rbox(X["ls_l"] + 1.7, yc - 4.4, X["ls_r"] - 1.7, yc + 0.2, "white",
         ec=MUTED, lw=0.75, rs=0.45)
    label((X["ls_l"] + X["ls_r"]) / 2, yc - 2.1, "损失链接节点", fs=6.5)
    arrow((X["eq_r"] + 0.2, yc + 0.6), (X["ls_l"] - 0.2, yc + 0.6))
    arrow(((X["ls_l"] + X["ls_r"]) / 2, yc + 2.9),
          ((X["ls_l"] + X["ls_r"]) / 2, yc + 0.5), color=MUTED, lw=0.8)

    return ys_out


# ------------------------------------------------------------------ three rows
row(74.0, "激波网络（128×6）", ["$t$", "$R_0$"],
    "隐层 128 个神经元 × 6 层", 2, ("$R_s(t)$", "$D_s(t)$"), "$\\partial/\\partial t$",
    "激波方程与边界条件",
    ["$M=1+\\mathrm{softplus}(a)$", "32 点 Gauss–Legendre 积分",
     "$L_{ic}+L_{data}+L_{RH}+L_{pde}$"],
    "激波损失")

row(46.0, "接触面网络（100×6）", ["$t$", "$R_0$", "$R_s$"],
    "隐层 100 个神经元 × 6 层", 2, ("$R_c(t)$", "$\\dot R_c(t)$"), "$\\partial/\\partial t$",
    "界面约束条件",
    ["$R_c=R_s\\,\\sigma(\\mathrm{raw})$", "越界才惩罚（铰链）",
     "$L_{interval}+L_{smooth}+L_{ic}$"],
    "界面损失")

row(18.0, "流场网络（64×10）", ["$\\zeta$", "$t$", "$R_0$"],
    "隐层 64 个神经元 × 10 层", 3, ("$\\rho,\\ u,\\ p$", "连续场"), "$\\partial/\\partial\\zeta$",
    "守恒方程",
    ["连续性 / 动量 / 能量", "映射坐标下的球对称形式", "$L_{pde}+L_{data}$"],
    "流场损失")

# ------------------------------------------------------------------ cross-network inputs
cx = (X["ob_l"] + X["ob_r"]) / 2
arrow((cx, 69.2), (cx, 51.0), ls="--", color=C_LINK)
label(cx + 1.8, 60.1, "$R_s,\\ D_s$", fs=7.8, color=C_LINK, ha="left")
arrow((cx, 41.2), (cx, 23.2), ls="--", color=C_LINK)
label(cx + 1.8, 32.1, "$R_c,\\ \\dot R_c$", fs=7.8, color=C_LINK, ha="left")

# ------------------------------------------------------------------ loss bus
lx_c = (X["ls_l"] + X["ls_r"]) / 2
arrow((lx_c, 68.2), (lx_c, 51.8), ls="--", color=MUTED, lw=0.8)
arrow((lx_c, 40.2), (lx_c, 23.8), ls="--", color=MUTED, lw=0.8)

rbox(X["ls_l"], 1.2, X["ls_r"], 10.0, C_LOSS)
label(lx_c, 6.9, "总损失", fs=8.2)
label(lx_c, 3.6, "$L=L_{air}+L_{contact}+L_{shock}$", fs=6.6)
arrow((lx_c, 12.2), (lx_c, 10.2), color=MUTED, lw=0.8)

rbox(72.0, 1.2, 96.0, 10.0, "white")
label(84.0, 6.9, "Adam 优化器", fs=8.2)
label(84.0, 3.6, "$1\\times10^{-4}\\ /\\ 1\\times10^{-4}\\ /\\ 3\\times10^{-3}$", fs=6.8)
arrow((X["ls_l"] - 0.2, 5.6), (96.2, 5.6), color=MUTED, lw=0.9)

# ------------------------------------------------------------------ legend
label((X["lg_l"] + X["lg_r"]) / 2 - 5.0, 80.4, "图例", fs=8.8, ha="left")
items = [(C_IN, "输入值"), (C_HID, "神经元"), (C_OUTN, "预测值"),
         (C_AD, "自动微分"), (C_EQ, "方程 / 约束"), (C_LOSS, "损失块")]
for i, (fc, name) in enumerate(items):
    yy = 75.4 - i * 4.7
    if name == "神经元":
        neuron(X["lg_l"] + 1.6, yy, C_HID, r=1.4)
    else:
        rbox(X["lg_l"], yy - 1.3, X["lg_l"] + 3.2, yy + 1.3, fc)
    label(X["lg_l"] + 4.6, yy, name, fs=7.9, ha="left")
yy = 75.4 - len(items) * 4.7
rbox(X["lg_l"], yy - 1.3, X["lg_l"] + 3.2, yy + 1.3, "white", ec=MUTED, lw=0.75, rs=0.45)
label(X["lg_l"] + 4.6, yy, "损失链接节点", fs=7.9, ha="left")

fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
fig.savefig(OUT + ".png", dpi=400, bbox_inches="tight", facecolor="white")
fig.savefig(OUT + ".pdf", bbox_inches="tight", facecolor="white")
print("saved", OUT + ".png")
