#!/usr/bin/env python
"""Plot LS-PrePost XY exports (material-average histories) without redrawing fields."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FILES = {
    "pressure": ("alematpres.xy", "材料平均压力 (Pa)"),
    "mass": ("alematmas.xy", "材料质量 (kg)"),
    "velocity": ("alematmvx.xy", "材料平均 x 方向速度 (m/s)"),
}
TITLES = {
    "pressure": "材料平均压力",
    "mass": "材料质量",
    "velocity": "材料平均 x 方向速度",
}


def read_xy(path):
    groups = []
    current = []
    with open(path, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if "#pts=" in line:
                if current:
                    groups.append(np.asarray(current, dtype=float))
                current = []
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    current.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    continue
    if current:
        groups.append(np.asarray(current, dtype=float))
    return [group for group in groups if group.size]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=r"G:/50-500/50")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False, "axes.grid": True,
        "grid.alpha": 0.25, "axes.axisbelow": True,
    })
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), constrained_layout=True)
    for ax, (key, (name, ylabel)) in zip(axes, FILES.items()):
        groups = read_xy(Path(args.source) / name)
        for index, group in enumerate(groups, start=1):
            ax.plot(group[:, 0] * 1e6, group[:, 1],
                    lw=1.2, label=f"组 {index}")
        if len(groups) > 1:
            ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel("时间 $t$ ($\\mu$s)")
        ax.set_ylabel(ylabel)
        ax.set_title(TITLES[key])
    fig.suptitle("LS-PrePost 4.7 导出：G:/50-500/50（材料平均历史）")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print("written", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
