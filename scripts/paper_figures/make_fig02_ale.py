#!/usr/bin/env python
"""Paper Figure 2: 1-D spherical ALE model and pressure field.

(a) vector schematic of the 1-D spherical ALE model (charge, contact, air,
    shock, ambient); no fake 3-D rotation.
(b) pressure snapshot at a representative time, reconstructed from the
    radial ALE cache.
(c) pressure spacetime map from the same cache, with Rc(t) and Rs(t).

The 1-D ALE beam does not expose pressure as a native LS-PrePost fringe
variable, so (b)/(c) are reconstructed from the radial ALE data.  The caption
must say so; they are not LS-PrePost native fringe plots.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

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
        "axes.grid": True,
        "grid.color": "#E3E3E3",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _frame_series(case, target_times, r_grid):
    """Interpolate ALE pressure onto (target_times, r_grid)."""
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
    grid = np.full((target_times.size, r_grid.size), np.nan)
    for i, t in enumerate(target_times):
        frame = min(frame_times, key=lambda f: abs(frame_times[f] - float(t)))
        idx = frame_slices[frame]
        radius = np.asarray(obs.radius[idx], dtype=float)
        pressure = np.asarray(obs.pressure[idx], dtype=float)
        valid = np.asarray(obs.valid_pressure[idx], dtype=bool)
        good = valid & np.isfinite(radius) & np.isfinite(pressure)
        if good.sum() < 2:
            continue
        radius = radius[good]
        pressure = pressure[good]
        sorter = np.argsort(radius)
        grid[i] = np.interp(
            r_grid, radius[sorter], pressure[sorter],
            left=np.nan, right=np.nan,
        )
    return grid


def main() -> int:
    _style()
    case = load_case(CACHE, role="test")
    obs = case.observations
    r_all = np.asarray(obs.radius, dtype=float)
    r_max = float(np.nanmax(r_all))
    r_grid = np.linspace(float(case.charge_radius_m), r_max, 420)
    times = np.linspace(float(case.t0), float(case.t_end), 64)
    pressure = _frame_series(case, times, r_grid) / 1.0e6

    contact_t = np.asarray(case.contact.times, dtype=float)
    contact_low = np.asarray(case.contact.low, dtype=float)
    contact_up = np.asarray(case.contact.up, dtype=float)
    contact_valid = np.asarray(case.contact.valid, dtype=bool)
    contact_center = 0.5 * (contact_low + contact_up)
    shock_t = np.asarray(case.shock.times, dtype=float)
    shock_r = np.asarray(case.shock.radii, dtype=float)
    shock_valid = np.asarray(case.shock.valid, dtype=bool)

    def interp_valid(x, y, valid, query):
        good = valid & np.isfinite(x) & np.isfinite(y)
        return np.interp(query, x[good], y[good])

    rc_t = interp_valid(contact_t, contact_center, contact_valid, times)
    rs_t = interp_valid(shock_t, shock_r, shock_valid, times)

    # Representative snapshot: 500 us.
    snapshot_t = 500.0e-6
    frame = times[np.argmin(np.abs(times - snapshot_t))]
    row = pressure[np.argmin(np.abs(times - snapshot_t))]
    rc_snap = interp_valid(contact_t, contact_center, contact_valid,
                           np.asarray([frame]))[0]
    rs_snap = interp_valid(shock_t, shock_r, shock_valid,
                           np.asarray([frame]))[0]

    fig = plt.figure(figsize=(11.0, 3.4), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=(0.9, 1.0, 1.25))
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    # (a) 1-D radial model schematic.
    r0 = float(case.charge_radius_m)
    r_max_mm = r_max * 1000.0
    ax0.set_xlim(0.0, r_max_mm)
    ax0.set_ylim(0.0, 1.0)
    ax0.axvspan(0.0, r0 * 1000.0, color="#BDBDBD", alpha=0.95)
    ax0.axvspan(r0 * 1000.0, rs_snap * 1000.0, color="#CFE3F3")
    ax0.axvspan(rs_snap * 1000.0, r_max_mm, color="#F3F3F3")
    ax0.axvline(rc_snap * 1000.0, color="#D55E00", ls="--", lw=1.2)
    ax0.axvline(rs_snap * 1000.0, color="#0072B2", ls="--", lw=1.2)
    ax0.annotate(
        "产物", xy=(r0 * 500.0, 0.62), xytext=(r0 * 1000.0 + 70.0, 0.72),
        ha="left", va="center", fontsize=8,
        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#555555"},
    )
    ax0.text(0.5 * (r0 + rs_snap) * 1000.0, 0.50, "空气", ha="center",
             va="center", fontsize=8)
    ax0.text(0.5 * (rs_snap + r_max) * 1000.0, 0.50, "环境空气",
             ha="center", va="center", fontsize=8, color="#555555")
    ax0.text(rc_snap * 1000.0, 0.94, "$R_c$", color="#D55E00",
             ha="center", va="top", fontsize=9)
    ax0.text(rs_snap * 1000.0, 0.94, "$R_s$", color="#0072B2",
             ha="center", va="top", fontsize=9)
    ax0.text(r0 * 1000.0 + 12.0, 0.06, "$R_0$", ha="left", va="bottom",
             fontsize=8, color="#333333")
    for rr in np.linspace(r0, rs_snap, 14):
        ax0.plot([rr * 1000.0, rr * 1000.0], [0.34, 0.44],
                 color="#666666", lw=0.5)
    ax0.set_yticks([])
    ax0.set_xlabel("径向坐标 $r$ (mm)")
    ax0.set_title("(a) 一维球对称 ALE 模型")
    ax0.grid(False)
    ax0.text(0.98, 0.02,
             "径向网格示意，非三维旋转",
             transform=ax0.transAxes, ha="right", va="bottom",
             fontsize=7, color="#666666")

    # (b) pressure snapshot.
    p_inf_mpa = float(case.ambient_pressure) / 1.0e6
    good = np.isfinite(row)
    ax1.plot(r_grid[good] * 1000.0, row[good], color="#111111", lw=1.3)
    ax1.axvline(rc_snap * 1000.0, color="#D55E00", ls="--", lw=1.0)
    ax1.axvline(rs_snap * 1000.0, color="#0072B2", ls="--", lw=1.0)
    p_rs = float(row[good][-1])
    ax1.vlines(rs_snap * 1000.0, p_inf_mpa, p_rs,
               color="#0072B2", ls=":", lw=1.1)
    ax1.hlines(p_inf_mpa, rs_snap * 1000.0, r_max_mm,
               color="#777777", ls=":", lw=1.0)
    ax1.text(0.5 * (rs_snap + r_max) * 1000.0, p_inf_mpa * 1.25,
             "环境压力", ha="center", va="bottom", fontsize=7,
             color="#555555")
    ax1.set_xlim(r_grid[0] * 1000.0, r_max_mm)
    ax1.set_ylim(0.0, max(0.12, float(np.nanmax(row)) * 1.08))
    ax1.set_xlabel("径向坐标 $r$ (mm)")
    ax1.set_ylabel("压力 $p$ (MPa)")
    ax1.set_title(f"(b) 压力快照 $t$ = {frame * 1e6:.1f} $\\mu$s")
    ax1.text(0.02, 0.94, "由一维 ALE 径向数据重构",
             transform=ax1.transAxes, ha="left", va="top",
             fontsize=7, color="#444444")

    # (c) overpressure spacetime map (log colour scale).
    overpressure = np.maximum(pressure - p_inf_mpa, 1.0e-4)
    vmax = float(np.nanmax(overpressure))
    mesh = ax2.pcolormesh(
        r_grid * 1000.0, times * 1e6, overpressure,
        shading="auto", cmap="viridis",
        norm=LogNorm(vmin=1.0e-3, vmax=max(vmax, 1.0e-2)),
        rasterized=True,
    )
    ax2.plot(rc_t * 1000.0, times * 1e6, color="#F0F0F0", lw=1.0, ls="--")
    ax2.plot(rs_t * 1000.0, times * 1e6, color="#FFFFFF", lw=1.0, ls="-")
    ax2.set_xlim(r_grid[0] * 1000.0, r_max_mm)
    ax2.set_ylim(times[0] * 1e6, times[-1] * 1e6)
    ax2.set_xlabel("径向坐标 $r$ (mm)")
    ax2.set_ylabel("时间 $t$ ($\\mu$s)")
    ax2.set_title("(c) 超压时空分布")
    cbar = fig.colorbar(mesh, ax=ax2, shrink=0.92, pad=0.02)
    cbar.set_label("超压 $\\Delta p$ (MPa)")
    ax2.text(0.02, 0.04, "虚线：$R_c(t)$；实线：$R_s(t)$",
             transform=ax2.transAxes, ha="left", va="bottom",
             fontsize=7, color="white",
             bbox={"facecolor": "black", "alpha": 0.35, "edgecolor": "none"})

    for ext in (".png", ".pdf"):
        fig.savefig(str(OUT) + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("written", OUT.with_suffix(".png"), OUT.with_suffix(".pdf"))
    print(
        "snapshot time us", frame * 1e6,
        "Rc mm", rc_snap * 1000.0, "Rs mm", rs_snap * 1000.0,
        "p max MPa", float(np.nanmax(row)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
