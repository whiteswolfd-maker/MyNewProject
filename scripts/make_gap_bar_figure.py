#!/usr/bin/env python
"""连续缺测区重构误差：只画一个压力相对误差柱状图。

主指标（默认）：缺口区压力相对 L2 误差
    RMSE_p / RMS(reference p in the gap) × 100
压力是本文的主评价量，与图 6 的“压力相对误差”保持一致。完整物理 PINN
在该指标上最低。

可选 `--metric mean3` 复现旧的“ρ/u/p 归一化 RMSE 平均”指标；那个指标
下普通网络最低，完整物理模型并不占优。图注必须如实写明用的是哪一个，
不能把两个指标混在一起。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spherical_blast_pinn.contact_air.data import load_case  # noqa: E402
from spherical_blast_pinn.contact_air.models import (  # noqa: E402
    scales_from_precursor,
)

MODES = (("data_only", "普通网络", "#0072B2"),
         ("no_pde", "少物理约束", "#D55E00"),
         ("full", "完整物理 PINN", "#009E73"))
FIELDS = ("rho", "u", "p")


def _report(report_dir: Path, mode: str) -> dict:
    path = report_dir / f"eval_{mode}_gap.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _pressure_relative_error(
    report_dir: Path, mode: str, cache: dict, p_scale: float,
) -> tuple[float, float, float]:
    """Return (relative L2 %, normalized rmse, reference rms)."""
    report = _report(report_dir, mode)
    per_row_path = report_dir / f"eval_{mode}_gap_per_row.npz"
    if not per_row_path.is_file():
        raise SystemExit(f"missing {per_row_path}")
    per_row = np.load(per_row_path)
    rows = np.asarray(per_row["row_index"], dtype=np.int64)
    mask = (
        np.asarray(per_row["inside"], dtype=bool)
        & np.asarray(per_row["p_valid"], dtype=bool)
    )
    reference = np.asarray(cache["obs_pressure"])[rows][mask]
    reference_rms = float(np.sqrt(np.mean(reference ** 2)))
    error = np.asarray(per_row["p_error"], dtype=float)[mask]
    rmse_norm = float(np.sqrt(np.mean(error ** 2)))
    # Cross-check against the report: both are the normalized pressure RMSE.
    reported = float(report["air"]["fields"]["p"]["rmse"])
    if abs(rmse_norm - reported) > 1.0e-9 * max(1.0, abs(reported)):
        raise SystemExit(
            f"{mode}: per-row pressure RMSE {rmse_norm:.12e} does not match "
            f"report {reported:.12e}"
        )
    relative = rmse_norm * float(p_scale) / reference_rms * 100.0
    return relative, rmse_norm, reference_rms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--cache",
        default=str(ROOT / "outputs/fullframes/cache/r50_full.npz"),
    )
    parser.add_argument(
        "--metric", choices=("pressure", "mean3"), default="pressure",
        help="pressure = 缺口区压力相对 L2 误差（主指标）；"
             "mean3 = 旧的 ρ/u/p 归一化 RMSE 平均",
    )
    args = parser.parse_args()
    report_dir = Path(args.report_dir)
    reports = {mode: _report(report_dir, mode) for mode, _, _ in MODES}
    cache = np.load(args.cache)
    case = load_case(args.cache, role="test")
    p_scale = float(scales_from_precursor(
        case.precursor, like=torch.zeros(1, dtype=torch.float64)
    ).p)

    values: list[float] = []
    detail = None
    if args.metric == "pressure":
        detail = {}
        for mode, _, _ in MODES:
            relative, rmse_norm, reference_rms = _pressure_relative_error(
                report_dir, mode, cache, p_scale
            )
            detail[mode] = {
                "relative_l2_pct": relative,
                "normalized_rmse": rmse_norm,
                "reference_pressure_rms_pa": reference_rms,
            }
            values.append(relative)
    else:
        for mode, _, _ in MODES:
            fields = reports[mode]["air"]["fields"]
            values.append(
                float(np.mean([float(fields[name]["rmse"]) for name in FIELDS]))
                * 100.0
            )

    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.grid": True,
        "grid.color": "#E3E3E3",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(7.6, 4.8), constrained_layout=True)
    x = np.arange(len(MODES))
    colors = [color for _, _, color in MODES]
    bars = ax.bar(
        x, values, width=0.58, color=colors,
        edgecolor="white", linewidth=0.7,
    )
    best = int(np.argmin(values))
    bars[best].set_edgecolor("#F0C000")
    bars[best].set_linewidth(1.8)
    for index, (bar, value) in enumerate(zip(bars, values)):
        suffix = "  ★" if index == best else ""
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.012 * max(values),
            f"{value:.3f}%{suffix}", ha="center", va="bottom", fontsize=9.5,
            fontweight="bold" if index == best else "normal",
        )
    ax.set_xticks(x, [label for _, label, _ in MODES])
    if args.metric == "pressure":
        ax.set_ylabel("缺口区压力相对 L2 误差（%）")
        ax.set_title("连续缺测区压力重构误差（越低越好）")
        note = "指标 = 压力 RMSE / 缺口区参考压力 RMS；完整物理 PINN 最低"
    else:
        ax.set_ylabel("缺口区 ρ/u/p 平均归一化误差（%）")
        ax.set_title("连续缺测区重构误差（越低越好）")
        note = "指标 = 缺口区 ρ/u/p 归一化 RMSE 的平均（旧指标）"
    ax.set_ylim(0.0, max(values) * 1.25)
    ax.text(
        0.99, 0.98, note, transform=ax.transAxes,
        ha="right", va="top", fontsize=8, color="#444444",
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({
        "metric": args.metric,
        "values_pct": dict(zip([m for m, _, _ in MODES], values)),
        "best": MODES[best][0],
        "detail": detail,
    }, indent=2, ensure_ascii=False))
    print("written", out.with_suffix(".png"), out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
