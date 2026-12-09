#!/usr/bin/env python
"""Training-loss evolution for the old 3-model design and the new smooth model."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "outputs/contact_air_old_design_matrix/runs"
COLORS = {"data_only": "#0072B2", "no_pde": "#D55E00", "full": "#009E73"}
LABELS = {"data_only": "普通网络", "no_pde": "少 PDE", "full": "完整物理"}


def smooth(values, window=51):
    values = np.asarray(values, dtype=float)
    if values.size < 3:
        return values
    window = min(int(window), values.size if values.size % 2 else values.size - 1)
    if window < 3:
        return values
    kernel = np.ones(window, dtype=float) / float(window)
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def read(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def old_data_loss(row):
    parts = row.get("air_parts") or {}
    return sum(float(parts.get(k, 0.0)) for k in ("data_rho", "data_u", "data_p"))


def old_pde_loss(row):
    parts = row.get("air_parts") or {}
    return sum(float(parts.get(k, 0.0)) for k in (
        "pde_mass_normalised", "pde_momentum_normalised", "pde_energy_normalised"
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smooth-log", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--selected-loop", type=int, default=None)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
        "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.4,
        "axes.axisbelow": True,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    # (a) old 100% air data loss
    ax = axes[0]
    for mode in ("data_only", "no_pde", "full"):
        path = OLD / f"r50_full__{mode}__air100__seed20261211/train_log.jsonl"
        rows = read(path)
        loops = np.array([r["loop"] for r in rows])
        vals = np.array([old_data_loss(r) for r in rows])
        ax.semilogy(loops, np.maximum(vals, 1e-12), color=COLORS[mode],
                    lw=0.6, alpha=0.25)
        ax.semilogy(loops, np.maximum(smooth(vals), 1e-12), label=LABELS[mode],
                    color=COLORS[mode], lw=1.6)
    ax.set_xlabel("训练轮数")
    ax.set_ylabel("空气数据损失（rho+u+p，归一化 MSE）")
    ax.set_title("(a) 旧设计：100% 数据量")
    ax.legend(frameon=False, fontsize=9)
    # (b) old 100% PDE / interface
    ax = axes[1]
    for mode in ("no_pde", "full"):
        path = OLD / f"r50_full__{mode}__air100__seed20261211/train_log.jsonl"
        rows = read(path)
        loops = np.array([r["loop"] for r in rows])
        if mode == "full":
            vals = np.array([old_pde_loss(r) for r in rows])
            label = "PDE 归一化残差"
        else:
            vals = np.array([float((r.get("air_parts") or {}).get("interface", 0.0))
                             for r in rows])
            label = "界面损失"
        ax.semilogy(loops, np.maximum(vals, 1e-12), color=COLORS[mode],
                    lw=0.6, alpha=0.25)
        ax.semilogy(loops, np.maximum(smooth(vals), 1e-12), label=label,
                    color=COLORS[mode], lw=1.6)
    ax.set_xlabel("训练轮数")
    ax.set_ylabel("损失（归一化）")
    ax.set_title("(b) 旧设计：物理项")
    ax.legend(frameon=False, fontsize=9)
    # (c) smooth model components
    ax = axes[2]
    rows = read(args.smooth_log)
    loops = np.array([r["loop"] for r in rows])
    curves = {
        "总损失": [r.get("total_loss") for r in rows],
        "空气损失": [r.get("air_loss") for r in rows],
        "接触损失": [r.get("contact_loss") for r in rows],
        "激波损失": [r.get("shock_loss") for r in rows],
    }
    colors = {"总损失": "#111111", "空气损失": "#0072B2",
              "接触损失": "#D55E00", "激波损失": "#009E73"}
    for name, values in curves.items():
        vals = np.array([float(v) if v is not None else np.nan for v in values])
        ax.semilogy(loops, np.maximum(vals, 1e-12), color=colors[name],
                    lw=0.6, alpha=0.25)
        ax.semilogy(loops, np.maximum(smooth(vals), 1e-12), label=name,
                    color=colors[name], lw=1.6)
    ax.set_xlabel("训练轮数")
    ax.set_ylabel("损失（归一化）")
    if args.selected_loop is not None:
        ax.axvline(int(args.selected_loop), color="#777777", ls="--", lw=1.0,
                   label=f"选中 loop {int(args.selected_loop)}")
    ax.set_title("(c) 新模型：统一三损失")
    ax.legend(frameon=False, fontsize=9)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print("written", out.with_suffix(".png"), out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
