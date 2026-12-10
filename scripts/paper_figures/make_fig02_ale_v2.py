#!/usr/bin/env python
"""Paper Figure 2 (v2): 1-D spherical ALE model + axisymmetric snapshots.

(a) radial model schematic.
(b)/(c) axisymmetric pressure cross-sections at two representative times,
reconstructed from the 1-D radial ALE data (not an LS-PrePost native fringe
plot and not a fake 3-D rotation).  The product region inside Rc is masked;
the air region between Rc and Rs is coloured by pressure; outside Rs is
ambient.

This is a visualization of the same d3plot radial data used by the model,
not a new simulation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from spherical_blast_pinn.contact_air.data import load_case  # noqa: E402

CACHE = ROOT / "outputs/fullframes/cache/r50_full.npz"
OUT = ROOT / "outputs/paper_figures_20261210/figures/图2_ALE计算模型与压力场"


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
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _frame_profile(case, target_t, r_grid):
    obs = case.observations
    frame_ids = np.unique(obs.frame_index)
    frame_times = {}
    frame_slices = {}
    order = np.argsort(obs.frame_index)
    sorted_frames = obs.frame_index[order]
    for frame in frame_ids:
        lo = np.searchsorted(sorted_frames, frame, side="left")
        hi = np.searchsorted(sorted_frames, frame, side="right")
        idx = order[lo:hi]
        frame_slices[int(frame)] = idx
        frame_times[int(frame)] = float(obs.time[idx][0])
    frame = min(frame_times, key=lambda f: abs(frame_times[f] - float(target_t)))
    idx = frame_slices[frame]
    radius = np.asarray(obs.radius[idx], dtype=float)
    pressure = np.asarray(obs.pressure[idx], dtype=float)
    valid = np.asarray(obs.valid_pressure[idx], dtype=bool)
    good = valid & np.isfinite(radius) & np.isfinite(pressure)
    radius = radius[good]
    pressure = pressure[good]
    sorter = np.argsort(radius)
    profile = np.interp(
        r_grid, radius[sorter], pressure[sorter],
        left=np.nan, right=np.nan,
    )
    return frame_times[frame], profile


def _interp_boundary(times, values, valid, query):
    good = valid & np.isfinite(times) & np.isfinite(values)
    return float(np.interp(query, times[good], values[good]))


def main() -> int:
    _style()
    case = load_case(CACHE, role="test")
    r_max = float(np.nanmax(np.asarray(case.observations.radius, dtype=float)))
    r_grid = np.linspace(float(case.charge_radius_m), r_max, 500)

    contact_t = np.asarray(case.contact.times, dtype=float)
    contact_low = np.asarray(case.contact.low, dtype=float)
    contact_up = np.asarray(case.contact.up, dtype=float)
    contact_valid = np.asarray(case.contact.valid, dtype=bool)
    contact_center = 0.5 * (contact_low + contact_up)
    shock_t = np.asarray(case.shock.times, dtype=float)
    shock_r = np.asarray(case.shock.radii, dtype=float)
    shock_valid = np.asarray(case.shock.valid, dtype=bool)

    targets = (300.0e-6, 700.0e-6)
    profiles = []
    for target in targets:
        frame_t, profile = _frame_profile(case, target, r_grid)
        rc = _interp_boundary(contact_t, contact_center, contact_valid, frame_t)
        rs = _interp_boundary(shock_t, shock_r, shock_valid, frame_t)
        profiles.append((frame_t, profile / 1.0e6, rc, rs))
    vmax = max(float(np.nanmax(item[1])) for item in profiles)
    vmin = 0.0

    fig = plt.figure(figsize=(11.2, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=(0.55, 1.0))
    ax0 = fig.add_subplot(gs[0, :])
    axs = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

    # (a) radial model schematic.
    r0 = float(case.charge_radius_m)
    rs_early = profiles[0][3]
    ax0.set_xlim(0.0, r_max * 1000.0)
    ax0.set_ylim(0.0, 1.0)
    ax0.axvspan(0.0, r0 * 1000.0, color="#BDBDBD")
    ax0.axvspan(r0 * 1000.0, rs_early * 1000.0, color="#CFE3F3")
    ax0.axvspan(rs_early * 1000.0, r_max * 1000.0, color="#F3F3F3")
    ax0.text(r0 * 500.0 + 60.0, 0.50, "产物区", ha="left", va="center", fontsize=8)
    ax0.text(0.5 * (r0 + rs_early) * 1000.0, 0.50, "空气区", ha="center",
             va="center", fontsize=8)
    ax0.text(0.5 * (rs_early + r_max) * 1000.0, 0.50, "环境空气",
             ha="center", va="center", fontsize=8, color="#555555")
    ax0.axvline(profiles[0][2] * 1000.0, color="#D55E00", ls="--", lw=1.1)
    ax0.axvline(rs_early * 1000.0, color="#0072B2", ls="--", lw=1.1)
    ax0.text(profiles[0][2] * 1000.0, 0.96, "$R_c$", color="#D55E00",
             ha="center", va="top", fontsize=9)
    ax0.text(rs_early * 1000.0, 0.96, "$R_s$", color="#0072B2",
             ha="center", va="top", fontsize=9)
    ax0.set_yticks([])
    ax0.set_xlabel("径向坐标 $r$ (mm)")
    ax0.set_title("(a) 一维球对称 ALE 计算模型（径向网格示意）")
    ax0.grid(False)

    # (b)/(c) axisymmetric pressure cross-sections.
    x = np.linspace(-r_max, r_max, 420)
    y = np.linspace(0.0, r_max, 230)
    xx, yy = np.meshgrid(x * 1000.0, y * 1000.0)
    rr = np.sqrt(xx ** 2 + yy ** 2) / 1000.0
    p_inf = float(case.ambient_pressure) / 1.0e6
    for ax, (frame_t, profile, rc, rs) in zip(axs, profiles):
        field = np.interp(rr, r_grid, profile, left=np.nan, right=np.nan)
        field = np.where(rr > rs, p_inf, field)
        field = np.where(rr < rc, np.nan, field)
        mesh = ax.pcolormesh(
            xx, yy, field, shading="auto", cmap="viridis",
            vmin=vmin, vmax=vmax, rasterized=True,
        )
        theta = np.linspace(0.0, np.pi, 240)
        ax.plot(rc * 1000.0 * np.cos(theta), rc * 1000.0 * np.sin(theta),
                color="#F2F2F2", lw=1.0, ls="--")
        ax.plot(rs * 1000.0 * np.cos(theta), rs * 1000.0 * np.sin(theta),
                color="#FFFFFF", lw=1.1)
        ax.set_xlim(-r_max * 1000.0, r_max * 1000.0)
        ax.set_ylim(0.0, r_max * 1000.0)
        ax.set_aspect("equal")
        ax.set_xlabel("$x$ (mm)")
        ax.set_ylabel("$y$ (mm)")
        ax.set_title(f"压力截面  $t$ = {frame_t * 1e6:.1f} $\\mu$s")
        ax.text(0.02, 0.06, "轴对称截面；由一维 ALE 径向数据重构",
                transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7, color="white",
                bbox={"facecolor": "black", "alpha": 0.35,
                      "edgecolor": "none"})
        ax.text(0.98, 0.06, "虚线 $R_c$；实线 $R_s$",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, color="white",
                bbox={"facecolor": "black", "alpha": 0.35,
                      "edgecolor": "none"})
    cbar = fig.colorbar(mesh, ax=axs, shrink=0.88, pad=0.015)
    cbar.set_label("压力 $p$ (MPa)")

    for ext in (".png", ".pdf"):
        fig.savefig(str(OUT) + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("written", OUT.with_suffix(".png"), OUT.with_suffix(".pdf"))
    print("vmax MPa", vmax, "times",
          [round(item[0] * 1e6, 1) for item in profiles])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
