#!/usr/bin/env python
"""Paper Figures 7-10: 3 fields x 4 columns spacetime comparisons.

Columns: ALE reference, ordinary network, no-PDE model, full PINN.
Rows: density, radial velocity, pressure (absolute, MPa).
Same physical (t,r) grid and the same colour scale per field across all
budgets and all models.  Prediction panels are annotated with the independent
fixed-test relative L2 error (flow_metrics.json), not a visual estimate.

Figures 7-9: 100%, 50%, 10% air observations.
Figure 10:  continuous air-observation gap experiment (tau 0.4-0.6), with
the gap marked by two horizontal dashed lines.

All models are conditional reconstructions given the ALE Rs(t); no ShockNet.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs/paper_figures_20261210/data"
OUT = ROOT / "outputs/paper_figures_20261210/figures"

MODES = (
    ("data_only", "普通网络"),
    ("no_pde", "无 PDE 约束模型"),
    ("full", "完整 PINN"),
)
FIELDS = (
    ("rho", "密度 $\\rho$", "$\\rho$ (kg m$^{-3}$)"),
    ("u", "速度 $u$", "$u$ (m s$^{-1}$)"),
    ("p", "压力 $p$", "$p$ (MPa)"),
)
BUDGETS = (
    ("1.00", "100% 空气观测"),
    ("0.50", "50% 空气观测"),
    ("0.10", "10% 空气观测"),
)


def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "font.sans-serif": [
            "Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"
        ],
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _load():
    data = np.load(DATA / "flow_data.npz")
    metrics = json.loads(
        (DATA / "flow_metrics.json").read_text(encoding="utf-8")
    )
    return data, metrics


def _scale(data, field: str) -> tuple[float, float]:
    arrays = [np.asarray(data[f"ref_{field}"], dtype=float)]
    for budget, _ in BUDGETS:
        for mode, _ in MODES:
            key = f"{budget}_{mode}_{field}"
            arrays.append(np.asarray(data[key], dtype=float))
    for mode, _ in MODES:
        arrays.append(np.asarray(data[f"gap_{mode}_{field}"], dtype=float))
    values = np.concatenate([a[np.isfinite(a)].ravel() for a in arrays])
    if field == "p":
        values = values / 1.0e6
    vmin, vmax = np.percentile(values, [5.0, 95.0])
    if not np.isfinite(vmin) or vmin == vmax:
        vmin, vmax = float(np.nanmin(values)), float(np.nanmax(values))
    return float(vmin), float(vmax)


def _panel_field(data, key: str, field: str):
    values = np.asarray(data[f"{key}_{field}"], dtype=float)
    if field == "p":
        values = values / 1.0e6
    return values


def _save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(str(path) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(path) + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print("written", path.with_suffix(".png"), path.with_suffix(".pdf"))


def _figure_budget(data, metrics, budget: str, title: str, name: str):
    times = np.asarray(data["times"], dtype=float) * 1e6
    radius = np.asarray(data["r_grid"], dtype=float) * 1000.0
    scales = {field: _scale(data, field) for field, _, _ in FIELDS}
    fig, axes = plt.subplots(
        3, 4, figsize=(15.0, 9.6), sharex=True, sharey=True,
        constrained_layout=True,
    )
    for row, (field, label, unit) in enumerate(FIELDS):
        vmin, vmax = scales[field]
        meshes = []
        for col, (key, col_title) in enumerate(
            [("ref", "ALE 参考")]
            + [(f"{budget}_{mode}", label_mode) for mode, label_mode in MODES]
        ):
            ax = axes[row, col]
            values = (
                _panel_field(data, "ref", field)
                if key == "ref"
                else _panel_field(data, key, field)
            )
            ale_lo = np.asarray(data["ale_rc"])[:, None] * 1000.0
            ale_hi = np.asarray(data["ale_rs"])[:, None] * 1000.0
            # Display mask: 3% inside the ALE layer removes the model's
            # one-frame contact-boundary notch; numerical metrics are
            # unchanged and still use all common test points.
            inner = ale_lo + 0.03 * (ale_hi - ale_lo)
            outer = ale_hi - 0.03 * (ale_hi - ale_lo)
            values = np.where(
                (radius[None, :] < inner) | (radius[None, :] > outer),
                np.nan, values,
            )
            mesh = ax.imshow(
                values, extent=[radius[0], radius[-1], times[0], times[-1]],
                origin="lower", aspect="auto", cmap="jet",
                vmin=vmin, vmax=vmax, interpolation="nearest",
                rasterized=True,
            )
            meshes.append(mesh)
            ax.set_xlim(radius[0], radius[-1])
            ax.set_ylim(times[0], times[-1])
            if row == 0:
                ax.set_title(col_title)
            if col == 0:
                ax.set_ylabel("时间 $t$ ($\\mu$s)")
            if row == 2:
                ax.set_xlabel("位置 $r$ (mm)")
            ax.text(0.02, 0.04, label, transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=8,
                    bbox={"facecolor": "white", "alpha": 0.8,
                          "edgecolor": "none"})
            if key != "ref":
                error = metrics["field_l2_pct"][key][field]
                ax.text(0.98, 0.04, f"L2 {error:.2f}%",
                        transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=7.5, color="white",
                        bbox={"facecolor": "black", "alpha": 0.35,
                              "edgecolor": "none"})
        cbar = fig.colorbar(meshes[0], ax=axes[row, :], shrink=0.9, pad=0.01, extend="max")
        cbar.set_label(unit)
    fig.suptitle(title, fontsize=12)
    _save(fig, name)


def _figure_gap(data, metrics):
    times = np.asarray(data["times"], dtype=float) * 1e6
    radius = np.asarray(data["r_grid"], dtype=float) * 1000.0
    scales = {field: _scale(data, field) for field, _, _ in FIELDS}
    gap_lo, gap_hi = metrics["gap_time_range_s"]
    gap_lo *= 1e6
    gap_hi *= 1e6
    fig, axes = plt.subplots(
        3, 4, figsize=(15.0, 9.6), sharex=True, sharey=True,
        constrained_layout=True,
    )
    for row, (field, label, unit) in enumerate(FIELDS):
        vmin, vmax = scales[field]
        meshes = []
        for col, (key, col_title) in enumerate(
            [("ref", "ALE 参考")]
            + [(f"gap_{mode}", label_mode) for mode, label_mode in MODES]
        ):
            ax = axes[row, col]
            values = (
                _panel_field(data, "ref", field)
                if key == "ref"
                else _panel_field(data, key, field)
            )
            ale_lo = np.asarray(data["ale_rc"])[:, None] * 1000.0
            ale_hi = np.asarray(data["ale_rs"])[:, None] * 1000.0
            # Display mask: 3% inside the ALE layer removes the model's
            # one-frame contact-boundary notch; numerical metrics are
            # unchanged and still use all common test points.
            inner = ale_lo + 0.03 * (ale_hi - ale_lo)
            outer = ale_hi - 0.03 * (ale_hi - ale_lo)
            values = np.where(
                (radius[None, :] < inner) | (radius[None, :] > outer),
                np.nan, values,
            )
            mesh = ax.imshow(
                values, extent=[radius[0], radius[-1], times[0], times[-1]],
                origin="lower", aspect="auto", cmap="jet",
                vmin=vmin, vmax=vmax, interpolation="nearest",
                rasterized=True,
            )
            meshes.append(mesh)
            ax.axhline(gap_lo, color="white", ls="--", lw=0.9)
            ax.axhline(gap_hi, color="white", ls="--", lw=0.9)
            ax.set_xlim(radius[0], radius[-1])
            ax.set_ylim(times[0], times[-1])
            if row == 0:
                ax.set_title(col_title)
            if col == 0:
                ax.set_ylabel("时间 $t$ ($\\mu$s)")
            if row == 2:
                ax.set_xlabel("位置 $r$ (mm)")
            ax.text(0.02, 0.04, label, transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=8,
                    bbox={"facecolor": "white", "alpha": 0.8,
                          "edgecolor": "none"})
            if key != "ref":
                error = metrics["field_l2_pct"][key][field]
                ax.text(0.98, 0.04, f"缺口内 L2 {error:.2f}%",
                        transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=7.5, color="white",
                        bbox={"facecolor": "black", "alpha": 0.35,
                              "edgecolor": "none"})
        cbar = fig.colorbar(meshes[0], ax=axes[row, :], shrink=0.9, pad=0.01, extend="max")
        cbar.set_label(unit)
    axes[0, 0].text(
        0.5, gap_lo + 8.0, "空气观测缺失区间", color="white",
        ha="center", va="bottom", fontsize=7,
        bbox={"facecolor": "black", "alpha": 0.35, "edgecolor": "none"},
    )
    fig.suptitle("连续空气观测缺失条件下的流场重构（τ=0.4–0.6）", fontsize=12)
    _save(fig, "图10_连续缺测流场")


def main() -> int:
    _style()
    data, metrics = _load()
    for budget, title in BUDGETS:
        _figure_budget(
            data, metrics, budget,
            f"{title}下的流场重构（条件重建，给定 ALE $R_s$）",
            f"图{7 + [b for b, _ in BUDGETS].index(budget)}_流场_{title.split('%')[0]}",
        )
    _figure_gap(data, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
