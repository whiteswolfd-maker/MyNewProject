#!/usr/bin/env python
"""Final-model figures for the autonomous ContactNet/AirNet/ShockNet.

Figures:
  fig_contact_vs_data   predicted R_c(t) vs measured contact interval
  fig_shock_vs_data     predicted R_s(t), D_s(t) vs measured shock
  fig_flow_profiles     predicted rho/u/p vs ALE at four held-out times
  fig_conservation_maps log10 |normalised mass/momentum/energy residual|
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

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
        "font.family": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
        "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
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


def fig_contact(case, prediction, out):
    times = prediction["times"].reshape(-1)
    rc = prediction["contact_radius"][:, 0]
    meas_t = np.asarray(case.contact.times)
    low = np.asarray(case.contact.low)
    up = np.asarray(case.contact.up)
    valid = (
        (meas_t >= times[0]) & (meas_t <= times[-1])
        & np.asarray(case.contact.valid, bool)
    )
    order = np.argsort(meas_t[valid])
    mt = meas_t[valid][order]
    ml = low[valid][order]
    mu = up[valid][order]
    rc_at = np.interp(mt, times, rc)
    dist = np.maximum(ml - rc_at, 0.0) + np.maximum(rc_at - mu, 0.0)
    fig, axes = plt.subplots(
        2, 1, figsize=(9.2, 6.4), sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0]}, constrained_layout=True,
    )
    ax = axes[0]
    ax.fill_between(mt * 1e6, ml, mu, color="#BDBDBD", alpha=0.65,
                    label="实测接触区间", linewidth=0)
    ax.plot(mt * 1e6, 0.5 * (ml + mu), color=DATA_COLOR, lw=1.2,
            label="实测接触中心")
    ax.plot(times * 1e6, rc, color=PRED_COLOR, lw=1.8, label="预测 $R_c$")
    manifest = load_manifest(MANIFEST)
    split = manifest.case_array("r50_full", "frame_split")
    frame_times = np.asarray(manifest.case_array(
        "r50_full", "frame_times_model_s"))
    for code, color, label in ((0, TRAIN_COLOR, "train"),
                               (1, VAL_COLOR, "validation"),
                               (2, TEST_COLOR, "test")):
        frames = np.flatnonzero(split == code)
        tt = frame_times[frames]
        tt = tt[(tt >= times[0]) & (tt <= times[-1])]
        step = max(1, len(tt) // 40)
        ax.scatter(tt[::step] * 1e6,
                   np.interp(tt[::step], times, rc),
                   s=9, color=color, alpha=0.7, label=label, zorder=3)
    ax.set_ylabel("$R_c$ (m)")
    ax.set_title("预测接触面与实测接触区间")
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper left")
    ax = axes[1]
    ax.plot(mt * 1e6, dist * 1000.0, color=TEST_COLOR, lw=1.2)
    ax.set_ylabel("区间外距离 (mm)")
    ax.set_xlabel("$t$ ($\\mu$s)")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return {
        "mean_mm": float(dist.mean() * 1000.0),
        "p95_mm": float(np.percentile(dist, 95) * 1000.0),
        "max_mm": float(dist.max() * 1000.0),
        "coverage": float(np.mean(dist == 0.0)),
        "Rc0": float(rc[0]),
    }


def fig_shock(case, prediction, out):
    times = prediction["times"].reshape(-1)
    rs = prediction["shock_radius"].reshape(-1)
    meas_t = np.asarray(case.shock.times)
    meas_r = np.asarray(case.shock.radii)
    mask = (
        np.asarray(case.shock.valid, bool)
        & (meas_t >= times[0]) & (meas_t <= times[-1])
    )
    mt = meas_t[mask]
    mr = meas_r[mask]
    order = np.argsort(mt)
    mt, mr = mt[order], mr[order]
    rs_at = np.interp(mt, times, rs)
    err = (rs_at - mr) * 1000.0
    fig, axes = plt.subplots(
        2, 1, figsize=(9.2, 6.2), sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0]}, constrained_layout=True,
    )
    ax = axes[0]
    ax.plot(mt * 1e6, mr * 1000.0, color=DATA_COLOR, lw=1.6,
            label="实测 $R_s$")
    ax.plot(times * 1e6, rs * 1000.0, color=PRED_COLOR, lw=1.8,
            label="预测 $R_s$")
    ax.set_ylabel("$R_s$ (mm)")
    ax.set_title("预测激波面与实测激波面")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    ax.axhline(0.0, color="#777777", lw=0.8)
    ax.plot(mt * 1e6, err, color=TEST_COLOR, lw=1.2)
    ax.set_ylabel("$R_s$ 误差 (mm)")
    ax.set_xlabel("$t$ ($\\mu$s)")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return {
        "rmse_mm": float(np.sqrt(np.mean(err ** 2))),
        "max_mm": float(np.max(np.abs(err))),
        "n": int(mt.size),
    }


def fig_flow(case, prediction, out, n_frames=4):
    times = prediction["times"].reshape(-1)
    zeta = prediction["zeta"].reshape(-1)
    fields = {
        "rho": prediction["density"],
        "u": prediction["velocity"],
        "p": prediction["pressure"],
    }
    contact = prediction["contact_radius"][:, 0]
    shock = prediction["shock_radius"].reshape(-1)
    t_end = float(case.t_end)
    targets = np.linspace(0.1, 0.9, n_frames)
    tau = (times - float(case.t0)) / max(t_end - float(case.t0), 1e-30)
    chosen = [int(np.argmin(np.abs(tau - target))) for target in targets]
    obs = case.observations
    frame_ids = np.unique(obs.frame_index)
    frame_times = {
        int(f): float(obs.time[obs.frame_index == f][0]) for f in frame_ids
    }
    fig, axes = plt.subplots(
        3, n_frames, figsize=(3.4 * n_frames, 7.2), sharex="col",
        constrained_layout=True,
    )
    rows_out = []
    for col, index in enumerate(chosen):
        t = float(times[index])
        frame = min(frame_times, key=lambda f: abs(frame_times[f] - t))
        sel = (obs.frame_index == frame)
        sel &= (np.asarray(obs.valid_density, bool)
                & np.asarray(obs.valid_velocity, bool)
                & np.asarray(obs.valid_pressure, bool)
                & np.isfinite(obs.density) & np.isfinite(obs.velocity)
                & np.isfinite(obs.pressure))
        r_obs = np.asarray(obs.radius[sel])
        order = np.argsort(r_obs)
        r_obs = r_obs[order]
        z_obs = (r_obs - contact[index]) / max(shock[index] - contact[index], 1e-30)
        inside = (z_obs >= 0.0) & (z_obs <= 1.0)
        r_obs = r_obs[inside]
        z_obs = z_obs[inside]
        for row, name in enumerate(("rho", "u", "p")):
            ax = axes[row, col]
            pred = np.interp(z_obs, zeta, fields[name][index])
            target = np.asarray(
                getattr(obs, {"rho": "density", "u": "velocity",
                              "p": "pressure"}[name])[sel]
            )[order][inside]
            if name == "p":
                pred = pred - float(case.ambient_pressure)
                target = target - float(case.ambient_pressure)
                unit = "Pa"
            else:
                unit = "kg m$^{-3}$" if name == "rho" else "m s$^{-1}$"
            ax.plot(r_obs / float(case.charge_radius_m), target,
                    color=DATA_COLOR, lw=1.3, label="ALE")
            ax.plot(r_obs / float(case.charge_radius_m), pred,
                    color=PRED_COLOR, lw=1.3, label="PINN")
            if row == 0:
                ax.set_title(f"$\\tau$={tau[index]:.2f}")
            if col == 0:
                label = {"rho": "$\\rho$", "u": "$u$", "p": "$p-p_\\infty$"}[name]
                ax.set_ylabel(f"{label} ({unit})")
            if row == 2:
                ax.set_xlabel("$r/R_0$")
            rows_out.append({
                "tau": float(tau[index]), "field": name,
                "n": int(r_obs.size),
                "rmse_normalized": float(np.sqrt(np.mean(
                    ((pred - target) / (
                        float(case.rho_scale) if name == "rho"
                        else float(case.u_scale) if name == "u"
                        else float(case.p_scale)
                    )) ** 2
                ))),
            })
    axes[0, 0].legend(frameon=False, fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return rows_out


def fig_residuals(case, contact, air, shock, time_input, out, n_t=48, n_z=48):
    t = torch.linspace(float(case.t0), float(case.t_end), n_t,
                       dtype=torch.float64)
    z = torch.linspace(0.02, 0.98, n_z, dtype=torch.float64)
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
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0),
                             constrained_layout=True)
    for ax, name in zip(axes, names):
        data = np.abs(values[name])
        finite = data[np.isfinite(data) & (data > 0.0)]
        vmin = max(float(np.percentile(finite, 1)), 1e-8) if finite.size else 1e-8
        vmax = max(float(np.percentile(finite, 99)), vmin * 10.0) \
            if finite.size else 1.0
        mesh = ax.pcolormesh(
            t.numpy() * 1e6, z.numpy(), data.T, shading="auto",
            cmap="magma", norm=LogNorm(vmin=vmin, vmax=vmax),
        )
        ax.set_title({"mass": "质量守恒", "momentum": "动量守恒",
                      "energy": "能量守恒"}[name])
        ax.set_xlabel("$t$ ($\\mu$s)")
        ax.set_ylabel("$\\zeta$")
        fig.colorbar(mesh, ax=ax, label="|归一化残差|")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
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
        case, prediction, out_dir / f"fig_contact_vs_data{suffix}.png")
    metrics["shock"] = fig_shock(
        case, prediction, out_dir / f"fig_shock_vs_data{suffix}.png")
    metrics["flow"] = fig_flow(
        case, prediction, out_dir / f"fig_flow_vs_data{suffix}.png")
    model_case, contact, air, shock, time_input = load_nets(args.checkpoint)
    metrics["residuals"] = fig_residuals(
        model_case, contact, air, shock, time_input,
        out_dir / f"fig_conservation_maps{suffix}.png")
    (out_dir / f"metrics{suffix}.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
