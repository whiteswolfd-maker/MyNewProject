#!/usr/bin/env python
"""Bar chart of the missing-observation (gap) reconstruction error."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODES = (("data_only", "普通网络", "#0072B2"),
         ("no_pde", "少 PDE", "#D55E00"),
         ("full", "完整物理", "#009E73"))
FIELDS = (("rho", "ρ"), ("u", "u"), ("p", "p"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    reports = {}
    for mode, _, _ in MODES:
        path = Path(args.report_dir) / f"eval_{mode}_gap.json"
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        reports[mode] = json.loads(path.read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False, "axes.grid": True,
        "grid.alpha": 0.25, "axes.axisbelow": True,
    })
    fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    x = np.arange(len(FIELDS))
    width = 0.24
    for offset, (mode, label, color) in zip((-1, 0, 1), MODES):
        values = []
        for field, _ in FIELDS:
            entry = reports[mode]["air"]["fields"][field]
            values.append(float(entry["rmse"]))
        bars = ax.bar(x + offset * width, values, width, label=label,
                      color=color, edgecolor="white", linewidth=0.6)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2.0,
                    value * 1.02, f"{value:.4f}",
                    ha="center", va="bottom", fontsize=8, rotation=90)
    ax.set_xticks(x, [label for _, label in FIELDS])
    ax.set_ylabel("归一化 RMSE（缺口区）")
    ax.set_title("连续缺测区重构误差：普通网络 / 少 PDE / 完整物理")
    ax.legend(frameon=False, ncol=3, fontsize=9)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print("written", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
