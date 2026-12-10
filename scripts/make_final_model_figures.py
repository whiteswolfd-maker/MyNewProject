#!/usr/bin/env python
"""Final-model figures for the autonomous ContactNet/AirNet/ShockNet.

Figures:
  图1_接触面_预测与实测   predicted R_c(t) vs measured contact interval
  图2_激波面_预测与实测     predicted R_s(t), D_s(t) vs measured shock
  fig_flow_profiles     predicted rho/u/p vs ALE at four held-out times
  图4_守恒方程残差 log10 |normalised mass/momentum/energy residual|
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spherical_blast_pinn.contact_air import cli as base  # noqa: E402
from spherical_blast_pinn.contact_air import experiment_cli as ec  # noqa: E402
from spherical_blast_pinn.contact_air.data import load_case  # noqa: E402
from spherical_blast_pinn.contact_air.experiments import load_manifest  # noqa: E402
from spherical_blast_pinn.contact_air.losses import residual_scales  # noqa: E402
from spherical_blast_pinn.contact_air.mapping import (  # noqa: E402
    assemble_residuals,
    build_geometry,
)
from spherical_blast_pinn.contact_air.models import (  # noqa: E402
    TimeInput,
    air_fields_with_derivatives,
    closure_from_precursor,
    scales_from_precursor,
)

CONFIG = ROOT / "configs/contact_air/old_mode_integrated_shock_contact_smooth.yaml"
CACHE = ROOT / "outputs/fullframes/cache/r50_full.npz"
MANIFEST = ROOT / "outputs/old_mode_integrated_shock_contact_smooth/split/split_manifest_run.npz"

TRAIN_COLOR = "#009E73"
VAL_COLOR = "#E69F00"
TEST_COLOR = "#D55E00"
PRED_COLOR = "#0072B2"
DATA_COLOR = "#111111"


def _style():
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        "figure.dpi": 120,
    })


def load_prediction(path):
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def load_nets(checkpoint):
    config = ec.load_config(CONFIG)
    section = ec._cli()._section(config)
    specs = ec._train_specs(section, "r50_full")
    case = ec._load_cases(config, section, specs, allow_synthetic=False)[0]
    train_sec = ec._training_section(
        section, sampling_seed=21261211, max_loops=None
    )
    contact, air = ec._cli()._networks(train_sec)
    shock = ec._cli()._shock_network(train_sec)
    base._load_checkpoint(Path(checkpoint), contact, air, shock)
    train_config = base._train_config(train_sec, None)
    time_input = TimeInput(
        float(case.t0), float(case.time_scale),
        window=float(train_config.time_input_window_s),
    )
    return case, contact, air, shock, time_input


def shock_fields(shock, case, time_input, t):
    t = torch.as_tensor(t, dtype=torch.float64).reshape(-1)
    r0 = torch.full_like(t, float(case.charge_radius_m)).reshape(-1, 1)
    c_inf = math.sqrt(
        float(case.gamma_air) * float(case.ambient_pressure)
        / float(case.ambient_density)
    )
    return shock(
        t.reshape(-1, 1), r0, t0=float(case.t0), c_inf=c_inf,
        time_input=time_input, detach_parameters=True,
        mach_initial=float(case.precursor["D_s_sep"]) / c_inf,
        decay_time=float(case.time_scale),
    )


def _save_figure(fig, out):
    """先写临时文件再原子替换，避免目标 PNG 被预览窗口锁住时保存失败。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        tmp = out.parent / f"__tmp__{os.getpid()}{ext}"
        fig.savefig(tmp, dpi=300, bbox_inches="tight")
        os.replace(tmp, out.with_suffix(ext))


def _display_smooth(values, window=51, poly=3):
    """仅用于显示：Savitzky–Golay 平滑，不改变误差统计。"""
    y = np.asarray(values, dtype=float)
    w = min(int(window), y.size if y.size % 2 else y.size - 1)
    if w < 5 or w <= poly:
        return y
    return savgol_filter(y, w, poly, mode="interp")


def fig_contact(case, prediction, out):
    """接触面末段放大：预测曲线 vs 实测曲线。"""
    times = prediction["times"].reshape(-1)
    rc = prediction["contact_radius"][:, 0] * 1000.0
    meas_t = np.asarray(case.contact.times)
    low = np.asarray(case.contact.low) * 1000.0
    up = np.asarray(case.contact.up) * 1000.0
    valid = (
        (meas_t >= times[0]) & (meas_t <= times[-1])
        & np.asarray(case.contact.valid, bool)
    )
    order = np.argsort(meas_t[valid])
    mt = meas_t[valid][order]
    center = 0.5 * (low[valid][order] + up[valid][order])
    rc_at = np.interp(mt, times, rc)
    err = rc_at - center
    rc_plot = _display_smooth(rc, window=51)

    zfig, zax = plt.subplots(figsize=(7.8, 5.2), constrained_layout=True)
    win = mt >= 900e-6
    twin = times >= 900e-6
    zax.plot(mt[win] * 1e6, center[win], color="#222222", lw=1.8,
             label="实测接触面")
    zax.plot(times[twin] * 1e6, rc_plot[twin], color="#1F4E9C", lw=1.8,
             label="预测接触面")
    zax.set_xlim(900.0, 1000.0)
    zax.set_xlabel("时间 $t$ ($\\mu$s)")
    zax.set_ylabel("$R_c$ (mm)")
    zax.grid(True, alpha=0.3, linewidth=0.4)
    zax.legend(frameon=False, fontsize=10, loc="upper left")
    zax.set_title("接触面末段放大（900–1000 μs）", fontsize=10)
    _save_figure(zfig, out.parent / f"{out.stem}_放大")
    plt.close(zfig)
    return {
        "mean_abs_mm": float(np.mean(np.abs(err))),
        "p95_abs_mm": float(np.percentile(np.abs(err), 95)),
        "max_abs_mm": float(np.max(np.abs(err))),
        "bias_mm": float(np.mean(err)),
        "Rc0": float(rc[0]),
        "t0_us": float(times[0] * 1e6),
    }


def fig_shock(case, prediction, out):
    """激波面末段放大：预测曲线 vs 实测曲线。"""
    times = prediction["times"].reshape(-1)
    rs = prediction["shock_radius"].reshape(-1) * 1000.0
    meas_t = np.asarray(case.shock.times)
    meas_r = np.asarray(case.shock.radii) * 1000.0
    mask = (
        np.asarray(case.shock.valid, bool)
        & (meas_t >= times[0]) & (meas_t <= times[-1])
    )
    mt = meas_t[mask]
    mr = meas_r[mask]
    order = np.argsort(mt)
    mt, mr = mt[order], mr[order]
    rs_at = np.interp(mt, times, rs)
    err = rs_at - mr
    rs_plot = _display_smooth(rs, window=51)

    zfig, zax = plt.subplots(figsize=(7.8, 5.2), constrained_layout=True)
    win = mt >= 980e-6
    twin = times >= 980e-6
    zax.plot(mt[win] * 1e6, mr[win], color="#222222", lw=1.8,
             label="实测激波面")
    zax.plot(times[twin] * 1e6, rs_plot[twin], color="#1F4E9C", lw=1.8,
             label="预测激波面")
    zax.set_xlim(980.0, 1000.0)
    zax.set_xlabel("时间 $t$ ($\\mu$s)")
    zax.set_ylabel("$R_s$ (mm)")
    zax.grid(True, alpha=0.3, linewidth=0.4)
    zax.legend(frameon=False, fontsize=10, loc="upper left")
    zax.set_title("激波面末段放大（980–1000 μs）", fontsize=10)
    _save_figure(zfig, out.parent / f"{out.stem}_放大")
    plt.close(zfig)
    return {
        "rmse_mm": float(np.sqrt(np.mean(err ** 2))),
        "mean_abs_mm": float(np.mean(np.abs(err))),
        "max_mm": float(np.max(np.abs(err))),
        "bias_mm": float(np.mean(err)),
        "n": int(mt.size),
        "t0_us": float(times[0] * 1e6),
    }


def _reference_on_grid(case, times, r_grid):
    """把 ALE 参考场插值到公共 r 网格，返回 (n_t, n_r) 数组。"""
    obs = case.observations
    frame_ids = np.unique(obs.frame_index)
    frame_times = {
        int(f): float(obs.time[obs.frame_index == f][0]) for f in frame_ids
    }
    order = np.argsort(obs.frame_index)
    sorted_frames = obs.frame_index[order]
    starts = np.searchsorted(sorted_frames, frame_ids, side="left")
    ends = np.searchsorted(sorted_frames, frame_ids, side="right")
    slices = {
        int(f): order[starts[i]:ends[i]] for i, f in enumerate(frame_ids)
    }
    rho = np.full((times.size, r_grid.size), np.nan)
    u = np.full_like(rho, np.nan)
    p = np.full_like(rho, np.nan)
    for i, t in enumerate(times):
        frame = min(frame_times, key=lambda f: abs(frame_times[f] - float(t)))
        idx = slices[frame]
        r = np.asarray(obs.radius[idx])
        ok = (
            np.asarray(obs.valid_density[idx], bool)
            & np.asarray(obs.valid_velocity[idx], bool)
            & np.asarray(obs.valid_pressure[idx], bool)
            & np.isfinite(r) & np.isfinite(obs.density[idx])
            & np.isfinite(obs.velocity[idx]) & np.isfinite(obs.pressure[idx])
        )
        r = r[ok]
        if r.size < 2:
            continue
        sorter = np.argsort(r)
        r = r[sorter]
        for target, name in ((rho, "density"), (u, "velocity"), (p, "pressure")):
            values = np.asarray(getattr(obs, name)[idx])[ok][sorter]
            target[i] = np.interp(
                r_grid, r, values, left=np.nan, right=np.nan,
            )
    return rho, u, p


def fig_flow(case, prediction, out, n_frames=4):
    """流场：3×2 时空云图（ALE 参考 / PINN 预测），参考论文 Fig. 10。"""
    times = prediction["times"].reshape(-1)
    radius = prediction["radius"]
    fields = {
        "rho": prediction["density"],
        "u": prediction["velocity"],
        "p": prediction["pressure"],
    }
    r_min = float(np.nanmin(radius))
    r_max = float(np.nanmax(radius))
    r_grid = np.linspace(r_min, r_max, 256)

    pred = {}
    for name, values in fields.items():
        grid = np.full((times.size, r_grid.size), np.nan)
        for i in range(times.size):
            grid[i] = np.interp(
                r_grid, radius[i], values[i], left=np.nan, right=np.nan,
            )
        pred[name] = grid

    ref_rho, ref_u, ref_p = _reference_on_grid(case, times, r_grid)
    ref = {"rho": ref_rho, "u": ref_u, "p": ref_p}
    pred["p"] = pred["p"] / 1.0e6
    ref["p"] = ref["p"] / 1.0e6

    specs = (
        ("rho", "(a) 密度", "$\\rho$ (kg m$^{-3}$)"),
        ("u", "(b) 速度", "$u$ (m s$^{-1}$)"),
        ("p", "(c) 压力", "$p$ (MPa)"),
    )
    fig, axes = plt.subplots(
        3, 2, figsize=(11.0, 9.4), sharex=True, sharey=True,
        constrained_layout=True,
    )
    metrics = []
    for row, (name, label, unit) in enumerate(specs):
        vals = np.concatenate([
            ref[name][np.isfinite(ref[name])].ravel(),
            pred[name][np.isfinite(pred[name])].ravel(),
        ])
        vmin, vmax = np.nanpercentile(vals, [1.0, 99.0])
        if not np.isfinite(vmin) or vmin == vmax:
            vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
        mesh = None
        for col, (data, title) in enumerate(
            ((ref[name], "ALE 参考"), (pred[name], "PINN 预测"))
        ):
            ax = axes[row, col]
            mesh = ax.pcolormesh(
                r_grid * 1000.0, times * 1e6, data, shading="auto",
                cmap="jet", vmin=vmin, vmax=vmax, rasterized=True,
            )
            ax.set_xlim(r_min * 1000.0, r_max * 1000.0)
            ax.set_ylim(times[0] * 1e6, times[-1] * 1e6)
            ax.grid(True, alpha=0.15, linewidth=0.3)
            if row == 0:
                ax.set_title(title, fontsize=11)
            if col == 0:
                ax.set_ylabel("时间 $t$ ($\\mu$s)")
            if row == 2:
                ax.set_xlabel("位置 $r$ (mm)")
            ax.text(
                0.02, 0.06, label, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=10,
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
            )
            finite = np.isfinite(pred[name]) & np.isfinite(ref[name])
            diff = (pred[name] - ref[name])[finite]
            if name == "rho":
                scale = float(case.rho_scale)
            elif name == "u":
                scale = float(case.u_scale)
            else:
                scale = float(case.p_scale) / 1.0e6
            metrics.append({
                "field": name, "column": title,
                "n": int(diff.size),
                "rmse_normalized": float(np.sqrt(np.mean((diff / scale) ** 2)))
                if diff.size else float("nan"),
            })
        cbar = fig.colorbar(mesh, ax=axes[row, :], shrink=0.92, pad=0.02)
        cbar.set_label(unit)
    _save_figure(fig, out)
    plt.close(fig)
    return metrics


def fig_residuals(case, contact, air, shock, time_input, out, n_t=64, n_z=64):
    t = torch.linspace(float(case.t0), float(case.t_end), n_t,
                       dtype=torch.float64)
    z = torch.linspace(1.0e-4, 1.0 - 1.0e-4, n_z, dtype=torch.float64)
    tt, zz = torch.meshgrid(t, z, indexing="ij")
    tt = tt.reshape(-1, 1)
    zz = zz.reshape(-1, 1)
    with torch.no_grad():
        sf = shock_fields(shock, case, time_input, tt.reshape(-1))
        rs = sf.radius.detach().reshape(-1, 1)
        ds = sf.speed.detach().reshape(-1, 1)
    r0 = torch.full_like(tt, float(case.charge_radius_m))
    closure = closure_from_precursor(case.precursor, like=tt)
    with torch.enable_grad():
        cf = contact(
            tt, r0, rs, ds, closure, time_input=time_input,
            create_graph=False,
        )
        rc = cf.radius.detach().reshape(-1, 1)
        rc_dot = cf.speed.detach().reshape(-1, 1)
        scales = scales_from_precursor(case.precursor, like=tt)
        fields, derivatives = air_fields_with_derivatives(
            air, zz, tt, r0, scales, create_graph=True,
            time_input=time_input,
        )
        geometry = build_geometry(rc, rc_dot, rs, ds, zz)
        residuals = assemble_residuals(
            fields, derivatives, geometry,
            gamma=torch.full_like(fields.density, float(case.gamma_air)),
        )
    scale = residual_scales(case)
    names = ("mass", "momentum", "energy")
    values = {
        "mass": residuals.mass.detach().reshape(n_t, n_z).numpy()
        / float(scale["mass_residual"]),
        "momentum": residuals.momentum.detach().reshape(n_t, n_z).numpy()
        / float(scale["momentum_residual"]),
        "energy": residuals.energy.detach().reshape(n_t, n_z).numpy()
        / float(scale["energy_residual"]),
    }
    data = {name: np.abs(values[name]) for name in names}
    finite_a = data["mass"][np.isfinite(data["mass"])]
    vmax_a = float(np.percentile(finite_a, 99)) if finite_a.size else 1.0
    finite_bc = np.concatenate([
        data["momentum"][np.isfinite(data["momentum"])],
        data["energy"][np.isfinite(data["energy"])],
    ])
    vmax_bc = float(np.percentile(finite_bc, 99)) if finite_bc.size else 1.0

    fig, axes = plt.subplots(
        1, 3, figsize=(14.0, 4.2), constrained_layout=True, sharey=True,
    )
    for ax, name, label in zip(
        axes, names, ("(a) 质量守恒", "(b) 动量守恒", "(c) 能量守恒")
    ):
        vals = data[name][np.isfinite(data[name])]
        rms = float(np.sqrt(np.nanmean(data[name] ** 2)))
        vmax = max(
            float(np.percentile(vals, 95)) if vals.size else 0.0,
            rms * 1.05,
        )
        mesh = ax.pcolormesh(
            z.numpy(), t.numpy() * 1e6, data[name],
            shading="auto", cmap="coolwarm", vmin=0.0, vmax=vmax,
        )
        ax.text(
            0.98, 0.96, f"RMS {rms:.4f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(t[0].item() * 1e6, t[-1].item() * 1e6)
        ax.set_xlabel("$\zeta$")
        ax.set_ylabel("$t$ ($\mu$s)")
        ax.text(
            0.01, 1.02, label, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=10,
        )
        ax.tick_params(labelsize=8)
        fig.colorbar(mesh, ax=ax, pad=0.02, label="归一化残差")

    _save_figure(fig, out)
    plt.close(fig)
    return {
        name: {
            "median_abs": float(np.nanmedian(np.abs(values[name]))),
            "p95_abs": float(np.nanpercentile(np.abs(values[name]), 95)),
        } for name in names
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", default=str(
        ROOT / "outputs/final_figures_20261209/figures"))
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    _style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prediction = load_prediction(args.prediction)
    case = load_case(CACHE, role="test")
    suffix = f"_{args.tag}" if args.tag else ""
    metrics = {}
    metrics["contact"] = fig_contact(
        case, prediction, out_dir / f"图1_接触面_预测与实测{suffix}.png")
    metrics["shock"] = fig_shock(
        case, prediction, out_dir / f"图2_激波面_预测与实测{suffix}.png")
    metrics["flow"] = fig_flow(
        case, prediction, out_dir / f"图3_流场_预测与实测{suffix}.png")
    model_case, contact, air, shock, time_input = load_nets(args.checkpoint)
    metrics["residuals"] = fig_residuals(
        model_case, contact, air, shock, time_input,
        out_dir / f"图4_守恒方程残差{suffix}.png")
    (out_dir / f"metrics{suffix}.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
