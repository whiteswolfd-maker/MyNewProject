#!/usr/bin/env python
"""Paper Figure 3: autonomous-shock PINN architecture and training graph.

(a) Forward structure actually used by the selected joint model:
    (t,R0) -> ShockNet -> (Rs,Ds) -> ContactNet -> (Rc,Rc_dot)
    -> moving-coordinate map -> AirNet -> (rho,u,p).

(b) Unified loss and gradient contract.  One backward pass on
    L = L_air + L_contact + L_shock, then the three persistent Adam
    optimizers are stepped.  L_air trains AirNet only (detached geometry);
    L_contact trains ContactNet only (detached Rs,Ds); L_shock trains all
    three, with the predicted geometry left live.

The detach positions are taken from trainer.py::_joint_terms and
trainer.py::joint_step / shock_stage_terms (detach_air_contact=False).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/paper_figures_20261210/figures/图3_网络架构与训练关系"

C_SHOCK = "#08519C"
C_CONTACT = "#D55E00"
C_AIR = "#007A5E"
C_GRAY = "#666666"
C_CHECK = "#2E7D32"
C_RED = "#C62828"


def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "font.sans-serif": [
            "Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"
        ],
        "axes.unicode_minus": False,
        "font.size": 9,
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


def main() -> int:
    _style()
    fig, ax = plt.subplots(figsize=(14.0, 9.4))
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
        fc="#EAF2F8", ec=C_SHOCK, lw=1.3, fontsize=8.8,
    )
    _box(
        ax, 5.6, 6.72, 2.6, 1.36,
        "ContactNet\n100×6，tanh，Chebyshev-30\n$(t,R_0,R_s,D_s)\\to(R_c,\\dot R_c)$\n"
        "$R_c=R_0+(R_s-R_0)\\sigma(\\cdot)$",
        fc="#FDF0E6", ec=C_CONTACT, lw=1.3, fontsize=8.6,
    )
    _box(
        ax, 8.8, 6.80, 1.9, 1.10,
        "移动坐标映射\n$\\zeta=\\dfrac{r-R_c}{R_s-R_c}$\n$L=R_s-R_c$",
        fc="white", ec="#777777", fontsize=8.6,
    )
    _box(
        ax, 11.2, 6.72, 2.4, 1.36,
        "AirNet\n64×10，tanh\n$(\\zeta,t,R_0)\\to(\\rho,u,p)$",
        fc="#E8F5F0", ec=C_AIR, lw=1.3, fontsize=8.8,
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
                fc="#F3FAF4" if is_check else "#FAFAFA",
                ec="#C8E6C9" if is_check else "#DDDDDD",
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
    print("written", OUT.with_suffix(".png"), OUT.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
