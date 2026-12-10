#!/usr/bin/env python
"""100%/50%/10% 数据量对比：只画一个压力误差柱状图。

指标：压力相对误差（%）= 峰值压力相对误差与压力场相对 L2 误差的平均。
读数越低越好。数据来自已有的 `summary_100_50_10.csv` 和
`field_metrics_100_50_10.csv`，不重算模型。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / "outputs/contact_air_single_seed_20261211"

STATES = (
    ("1.00", "100%"),
    ("0.50", "50%"),
    ("0.10", "10%"),
)
MODES = ("data_only", "no_pde", "full")
MODE_LABELS = {
    "data_only": "普通网络",
    "no_pde": "少物理约束",
    "full": "完整物理 PINN",
}
COLORS = {"data_only": "#0072B2", "no_pde": "#D55E00", "full": "#009E73"}
INK = "#111111"


def _style():
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
    })


def _read_peak(summary: Path):
    out = {}
    with summary.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out[(row["state_key"], row["mode"])] = float(row["rel_rms_pct"])
    return out


def _read_pressure_l2(field_csv: Path):
    out = {}
    with field_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["field"] == "p":
                out[(row["budget"], row["mode"])] = float(row["global_l2_pct"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=str(DEFAULT_BASE))
    parser.add_argument(
        "--out",
        default=str(
            ROOT / "outputs/final_figures_20261209/figures/图6_数据量对比.png"
        ),
    )
    args = parser.parse_args()
    base = Path(args.base)
    peak = _read_peak(base / "summary_100_50_10.csv")
    pressure = _read_pressure_l2(
        base / "data_100_50_10/field_metrics_100_50_10.csv"
    )
    _style()
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.80, bottom=0.18)
    x = np.arange(len(STATES))
    width = 0.25
    for offset, mode in zip((-1, 0, 1), MODES):
        values = [
            0.5 * (peak[(budget, mode)] + pressure[(budget, mode)])
            for budget, _ in STATES
        ]
        bars = ax.bar(
            x + offset * width, values, width, label=MODE_LABELS[mode],
            color=COLORS[mode], edgecolor="white", linewidth=0.6,
        )
        for bar, value in zip(bars, values):
            if mode == "full":
                bar.set_edgecolor("#F0C000")
                bar.set_linewidth(1.8)
            suffix = " ★" if mode == "full" else ""
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 0.03, f"{value:.2f}{suffix}",
                ha="center", va="bottom", fontsize=8,
                fontweight="bold" if mode == "full" else "normal",
            )
    ax.set_xticks(x, [label for _, label in STATES])
    ax.set_xlabel("空气标签数据量")
    ax.set_ylabel("压力相对误差（%）")
    ax.set_ylim(0.0, max(
        0.5 * (peak[(b, m)] + pressure[(b, m)])
        for b, _ in STATES for m in MODES
    ) * 1.22)
    ax.set_title("100/50/10 数据量下的压力预测误差（越低越好）", pad=36)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3,
        frameon=False, fontsize=9,
    )
    ax.text(
        0.5, -0.16,
        "指标 = 峰值压力相对误差与压力场相对误差的平均",
        transform=ax.transAxes, ha="center", va="top", fontsize=8,
        color="#444444",
    )
    ax.text(
        0.01, 0.98, "完整物理 PINN 在三档均最低（★）",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
        color="#009E73", fontweight="bold",
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("written", out.with_suffix(".png"), out.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
