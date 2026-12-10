#!/usr/bin/env python
"""Paper Figures 11-12: field L2 and peak-overpressure error vs budget.

Sources (single seed 20261211, conditional reconstruction given ALE Rs):
  outputs/contact_air_single_seed_20261211/data_100_50_10/
      field_metrics_100_50_10.csv
      peak_curves_100_50_10.csv

Figure 11 uses the user-specified field relative L2
    E_q = sqrt(sum w (q_pred-q_ref)^2 / sum w q_ref^2) * 100
with uniform weights over the common 16355-point test set.
Figure 12 uses the relative L2 of the per-position peak-overpressure vector,
not the field maximum and not an average with the field error.

No smoothing, no significance marks, no "best" decoration.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/contact_air_single_seed_20261211/data_100_50_10"
OUT = ROOT / "outputs/paper_figures_20261210"

BUDGETS = (("1.00", "100%"), ("0.50", "50%"), ("0.10", "10%"))
MODES = (
    ("data_only", "普通网络", "#0072B2"),
    ("no_pde", "无 PDE 约束模型", "#D55E00"),
    ("full", "完整 PINN", "#009E73"),
)
FIELDS = (
    ("rho", "(a) 密度 $\\rho$", "$\\rho$ 相对 L2 误差 (%)"),
    ("u", "(b) 速度 $u$", "$u$ 相对 L2 误差 (%)"),
    ("p", "(c) 压力 $p$", "$p$ 相对 L2 误差 (%)"),
)


def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "font.sans-serif": [
            "Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"
        ],
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#E3E3E3",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _read_field_rows():
    rows = list(csv.DictReader(
        (SOURCE / "field_metrics_100_50_10.csv").open(encoding="utf-8")
    ))
    return {
        (row["budget"], row["mode"], row["field"]): float(row["global_l2_pct"])
        for row in rows
    }


def _read_peak_rows():
    return list(csv.DictReader(
        (SOURCE / "peak_curves_100_50_10.csv").open(encoding="utf-8")
    ))


def _peak_vector_relative_l2(rows) -> dict[tuple[str, str], float]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["budget"], row["mode"]), []).append(row)
    out = {}
    for key, values in grouped.items():
        reference = np.asarray(
            [float(row["dp_ALE_MPa"]) for row in values], dtype=float
        )
        model = np.asarray(
            [float(row["dp_model_MPa"]) for row in values], dtype=float
        )
        mask = np.isfinite(reference) & np.isfinite(model) & (reference > 0.0)
        out[key] = float(100.0 * np.sqrt(
            np.sum((model[mask] - reference[mask]) ** 2)
            / np.sum(reference[mask] ** 2)
        ))
    return out


def _save(fig, stem: str) -> None:
    fig.savefig(stem + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    plt.close(fig)


def figure11(field: dict) -> None:
    fig, axes = plt.subplots(
        1, 3, figsize=(10.6, 3.7), constrained_layout=True
    )
    x = np.arange(len(BUDGETS))
    width = 0.26
    plotted = []
    for ax, (field_name, title, ylabel) in zip(axes, FIELDS):
        for offset, (mode, label, color) in zip((-1, 0, 1), MODES):
            values = [
                field[(budget, mode, field_name)] for budget, _ in BUDGETS
            ]
            bars = ax.bar(
                x + offset * width, values, width, label=label,
                color=color, edgecolor="white", linewidth=0.6,
            )
            for index, (bar, value) in enumerate(zip(bars, values)):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0, value + 0.08,
                    f"{value:.2f}", ha="center", va="bottom", fontsize=7.2,
                )
                plotted.append({
                    "figure": "fig11", "field": field_name,
                    "budget": BUDGETS[index][0], "mode": mode,
                    "value_pct": value,
                })
        ax.set_xticks(x, [label for _, label in BUDGETS])
        ax.set_xlabel("空气观测预算")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0.0, max(
            field[(budget, mode, field_name)]
            for budget, _ in BUDGETS for mode, _, _ in MODES
        ) * 1.22)
    axes[0].legend(
        loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1,
        frameon=False, fontsize=8,
    )
    _save(fig, str(OUT / "figures/图11_数据预算_场误差"))
    with (OUT / "data/fig11_values.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(plotted[0]))
        writer.writeheader()
        writer.writerows(plotted)


def figure12(peak: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.3), constrained_layout=True)
    x = np.arange(len(BUDGETS))
    width = 0.26
    plotted = []
    for offset, (mode, label, color) in zip((-1, 0, 1), MODES):
        values = [peak[(budget, mode)] for budget, _ in BUDGETS]
        bars = ax.bar(
            x + offset * width, values, width, label=label,
            color=color, edgecolor="white", linewidth=0.6,
        )
        for index, (bar, value) in enumerate(zip(bars, values)):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, value + 0.12,
                f"{value:.2f}", ha="center", va="bottom", fontsize=8,
            )
            plotted.append({
                "figure": "fig12", "budget": BUDGETS[index][0],
                "mode": mode, "value_pct": value,
            })
    ax.set_xticks(x, [label for _, label in BUDGETS])
    ax.set_xlabel("空气观测预算")
    ax.set_ylabel("峰值入射超压相对 L2 误差 (%)")
    ax.set_title("不同观测预算下的峰值入射超压误差")
    ax.set_ylim(0.0, max(peak.values()) * 1.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95,
              edgecolor="#CCCCCC")
    _save(fig, str(OUT / "figures/图12_数据预算_峰值误差"))
    with (OUT / "data/fig12_values.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(plotted[0]))
        writer.writeheader()
        writer.writerows(plotted)


def main() -> int:
    _style()
    field = _read_field_rows()
    peak = _peak_vector_relative_l2(_read_peak_rows())
    figure11(field)
    figure12(peak)
    summary = {
        "field_l2_pct": {
            budget: {mode: {name: field[(budget, mode, name)] for name, _, _ in FIELDS}
                     for mode, _, _ in MODES}
            for budget, _ in BUDGETS
        },
        "peak_vector_l2_pct": {
            budget: {mode: peak[(budget, mode)] for mode, _, _ in MODES}
            for budget, _ in BUDGETS
        },
        "notes": {
            "source": str(SOURCE),
            "models": "conditional reconstruction given ALE Rs; not autonomous",
            "field_metric": "sqrt(sum (pred-ref)^2 / sum ref^2)*100, "
                            "uniform weights, common 16355 test points",
            "peak_metric": "relative L2 of per-position peak overpressure, "
                           "99 valid positions",
        },
    }
    (OUT / "data/fig11_12_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
