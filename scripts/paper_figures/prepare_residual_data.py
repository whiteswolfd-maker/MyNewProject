#!/usr/bin/env python
"""Independent conservation-residual evaluation for paper Figure 13.

This is **not** the training PDE loss.  The training loss is a weighted MSE
over random collocation points in ``(zeta, t)``.  Here each 100%-air-observation
model is evaluated on the same fixed physical ``(t, r)`` grid, using automatic
differentiation of the physical fields with respect to physical ``t`` and ``r``,
and the residual is reported as an RMS normalized by the case's characteristic
mass/momentum/energy scales.

The three models are conditional reconstructions given the ALE ``R_s(t)``:

* ``data_only``  ordinary network (fair data-weight schedule)
* ``no_pde``     no-PDE constrained model (interface/right/IC/data retained)
* ``full``       full PINN

The common grid is built from the ALE contact centre and the ALE shock radius,
so every model is queried at exactly the same physical points.  A point enters
the bar-chart statistics only when all three models are valid at it
(``0 <= zeta_model <= 1``) and it lies in the interior
``zeta_ALE in [0.05, 0.95]``.  The evaluation time window is the interior
2%-98% of the model window: the exact initial time contains the prescribed
discontinuity and the exact final time carries a PCHIP endpoint derivative
``dR_s/dt = 0``; neither is a meaningful conservation test.  The window is
stated in the figure caption and in ``residual_metrics.json``; no point is
zero-filled.

Outputs (no checkpoint or source file is modified):
    outputs/paper_figures_20261210/data/residual_data.npz
    outputs/paper_figures_20261210/data/residual_metrics.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spherical_blast_pinn.config import load_config  # noqa: E402
from spherical_blast_pinn.contact_air import cli  # noqa: E402
from spherical_blast_pinn.contact_air.data import load_case  # noqa: E402
from spherical_blast_pinn.contact_air.mapping import physical_residuals  # noqa: E402
from spherical_blast_pinn.contact_air.models import (  # noqa: E402
    closure_from_precursor,
    scales_from_precursor,
)

CACHE = ROOT / "outputs/fullframes/cache/r50_full.npz"
DATA = ROOT / "outputs/paper_figures_20261210/data"

MODEL_RUNS = {
    "data_only": ROOT
    / "outputs/contact_air_fair_data_only/runs/"
    "r50_full__data_only__air100__seed20261211",
    "no_pde": ROOT
    / "outputs/contact_air_old_design_matrix/runs/"
    "r50_full__no_pde__air100__seed20261211",
    "full": ROOT
    / "outputs/contact_air_old_design_matrix/runs/"
    "r50_full__full__air100__seed20261211",
}
MODEL_LABELS = {
    "data_only": "普通网络",
    "no_pde": "无 PDE 约束模型",
    "full": "完整 PINN",
}
N_TIMES = 220
N_ZETA = 161
TIME_KEEP = (0.02, 0.98)
ZETA_HEAT = (0.005, 0.995)
ZETA_BAR = (0.05, 0.95)


def _load_model(run: Path):
    config = load_config(run / "expanded_config.yaml")
    section = cli._section(config)
    specs = cli._case_specs(section)
    spec = next(item for item in specs if item.get("case_id") == "r50_full")
    case = cli._make_prediction_case(
        section, spec, config, allow_synthetic=True
    )
    contact, air = cli._networks(section)
    payload = cli._load_checkpoint(run / "last.pt", contact, air)
    return case, contact, air, payload.get("loop")


def _ale_contact_center(times: np.ndarray) -> np.ndarray:
    case = load_case(CACHE, role="test")
    contact = case.contact
    ct = np.asarray(contact.times, dtype=float)
    low = np.asarray(contact.low, dtype=float)
    up = np.asarray(contact.up, dtype=float)
    valid = np.asarray(contact.valid, dtype=bool)
    good = valid & np.isfinite(low) & np.isfinite(up)
    centre = 0.5 * (low + up)
    return np.interp(times, ct[good], centre[good])


def _residual_terms(
    case,
    contact,
    air,
    times: torch.Tensor,
    zeta_ale: torch.Tensor,
    r_common: torch.Tensor,
    rs: torch.Tensor,
    ds: torch.Tensor,
):
    """Return normalized residuals and validity on one physical grid.

    ``times``, ``zeta_ale`` and ``r_common`` are 1-D tensors; the returned
    arrays are ``(n_times, n_zeta)``.  The residual itself is the physical
    Euler residual (``mapping.physical_residuals``); the normalization uses
    the case characteristic scales, identical for all three models.
    """
    n_t, n_z = times.numel(), zeta_ale.numel()
    tt = times.reshape(-1, 1).expand(n_t, n_z).reshape(-1, 1)
    zz_ale = zeta_ale.reshape(1, -1).expand(n_t, n_z).reshape(-1, 1)
    rr = r_common.reshape(-1, 1)
    rs_flat = rs.reshape(-1, 1).expand(n_t, n_z).reshape(-1, 1)
    ds_flat = ds.reshape(-1, 1).expand(n_t, n_z).reshape(-1, 1)
    r0 = torch.full_like(tt, float(case.charge_radius_m))
    closure = closure_from_precursor(case.precursor, like=tt)

    with torch.enable_grad():
        c_fields = contact(
            tt, r0, rs_flat, ds_flat, closure, time_input=case.time_input
        )
    rc = c_fields.radius.detach()
    rc_dot = c_fields.speed.detach()
    length = rs_flat - rc
    zeta_model = (rr - rc) / length

    # Do not evaluate the network outside its own moving domain.  Values just
    # outside are not clipped: they are flagged invalid and excluded.
    valid = (
        torch.isfinite(zeta_model)
        & (zeta_model >= 0.0)
        & (zeta_model <= 1.0)
        & (length > 0.0)
    )
    zeta_eval = torch.where(valid, zeta_model, torch.zeros_like(zeta_model))

    t_leaf = tt.detach().clone().requires_grad_(True)
    z_leaf = zeta_eval.detach().clone().requires_grad_(True)
    scales = scales_from_precursor(case.precursor, like=tt)
    fields = air(z_leaf, t_leaf, r0, scales, time_input=case.time_input)

    grads: dict[str, torch.Tensor] = {}
    for name, output in (
        ("rho", fields.density),
        ("u", fields.velocity),
        ("p", fields.pressure),
    ):
        grads[f"{name}_t"] = torch.autograd.grad(
            output.sum(), t_leaf, retain_graph=True
        )[0].detach()
        grads[f"{name}_z"] = torch.autograd.grad(
            output.sum(), z_leaf, retain_graph=True
        )[0].detach()

    # Physical derivatives at fixed r: q_t = Q_t + Q_zeta * zeta_t,
    # q_r = Q_zeta / L.  This is the standard moving-coordinate chain rule;
    # it uses the model's own R_c and dR_c/dt and the supplied R_s, dR_s/dt.
    zeta_t = (
        -rc_dot * length - (rr - rc) * (ds_flat - rc_dot)
    ) / length ** 2
    rho = fields.density.detach()
    u = fields.velocity.detach()
    p = fields.pressure.detach()
    rho_t = grads["rho_t"] + grads["rho_z"] * zeta_t
    rho_r = grads["rho_z"] / length
    u_t = grads["u_t"] + grads["u_z"] * zeta_t
    u_r = grads["u_z"] / length
    p_t = grads["p_t"] + grads["p_z"] * zeta_t
    p_r = grads["p_z"] / length

    gamma = torch.full_like(rho, float(case.gamma_air))
    residual = physical_residuals(
        rho, u, p, rho_t, rho_r, u_t, u_r, p_t, p_r, rr, gamma=gamma
    )

    # Independent term-by-term check against the shared physical residual.
    inv_r = 1.0 / rr
    rho_u = rho * u
    mass_check = rho_t + (rho_r * u + rho * u_r) + 2.0 * rho_u * inv_r
    mom_check = (
        rho_t * u + rho * u_t
        + (rho_r * u * u + 2.0 * rho * u * u_r + p_r)
        + 2.0 * rho * u * u * inv_r
    )
    g1 = float(case.gamma_air) - 1.0
    energy = p / g1 + 0.5 * rho * u * u
    energy_t = p_t / g1 + 0.5 * (
        rho_t * u * u + 2.0 * rho * u * u_t
    )
    flux = u * (
        float(case.gamma_air) * p / g1 + 0.5 * rho * u * u
    )
    flux_r = u_r * (
        float(case.gamma_air) * p / g1 + 0.5 * rho * u * u
    ) + u * (
        float(case.gamma_air) * p_r / g1
        + 0.5 * (rho_r * u * u + 2.0 * rho * u * u_r)
    )
    energy_check = energy_t + flux_r + 2.0 * u * (energy + p) * inv_r
    for name, check, shared in (
        ("mass", mass_check, residual.mass),
        ("momentum", mom_check, residual.momentum),
        ("energy", energy_check, residual.energy),
    ):
        scale = float(shared.abs().max()) + 1.0
        difference = float((check - shared).abs().max())
        if difference / scale > 1.0e-10:
            raise RuntimeError(
                f"residual self-check failed for {name}: {difference / scale:.3e}"
            )

    s_rho = float(case.rho_scale)
    s_u = float(case.u_scale)
    s_p = float(case.p_scale)
    s_R = float(case.length_scale)
    gamma_air = float(case.gamma_air)
    t_star = s_R / s_u
    s_E = s_p / max(gamma_air - 1.0, 1.0e-12) + 0.5 * s_rho * s_u ** 2
    reference = {
        "mass": s_rho / t_star,
        "momentum": s_rho * s_u / t_star,
        "energy": s_E / t_star,
    }

    arrays = {}
    for name in ("mass", "momentum", "energy"):
        values = getattr(residual, name) / reference[name]
        arrays[name] = values.reshape(n_t, n_z).numpy()
    valid_np = valid.reshape(n_t, n_z).numpy()
    zeta_model_np = zeta_model.reshape(n_t, n_z).numpy()
    rc_np = rc.reshape(n_t, n_z).numpy()
    rc_dot_np = rc_dot.reshape(n_t, n_z).numpy()
    return arrays, valid_np, zeta_model_np, rc_np, rc_dot_np, reference


def main() -> int:
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    case0, _, _, _ = _load_model(next(iter(MODEL_RUNS.values())))
    t0, t_end = float(case0.t0), float(case0.t_end)
    span = t_end - t0
    times_np = np.linspace(
        t0 + TIME_KEEP[0] * span, t0 + TIME_KEEP[1] * span, N_TIMES
    )
    zeta_np = np.linspace(ZETA_HEAT[0], ZETA_HEAT[1], N_ZETA)
    rc_ale = _ale_contact_center(times_np)
    case_ale = load_case(CACHE, role="test")
    rs_np, ds_np = case_ale.shock.position_and_derivative(times_np)
    rs_np = np.asarray(rs_np, dtype=float)
    ds_np = np.asarray(ds_np, dtype=float)
    r_np = rc_ale[:, None] + zeta_np[None, :] * (
        rs_np[:, None] - rc_ale[:, None]
    )
    if not np.all(np.isfinite(r_np)) or not np.all(
        rs_np[:, None] > rc_ale[:, None]
    ):
        raise RuntimeError("the ALE common grid is not finite or has R_s <= R_c")

    times = torch.as_tensor(times_np, dtype=torch.float64)
    zeta_ale = torch.as_tensor(zeta_np, dtype=torch.float64)
    r_common = torch.as_tensor(r_np, dtype=torch.float64)
    rs_t = torch.as_tensor(rs_np, dtype=torch.float64).reshape(-1, 1)
    ds_t = torch.as_tensor(ds_np, dtype=torch.float64).reshape(-1, 1)

    payload = {
        "times_s": times_np,
        "zeta": zeta_np,
        "r_m": r_np,
        "ale_rc_m": rc_ale,
        "ale_rs_m": rs_np,
    }
    metrics = {
        "note": (
            "independent physical-coordinate conservation residual; not the "
            "training PDE loss. Conditional reconstructions given ALE Rs."
        ),
        "time_window_s": [float(times_np[0]), float(times_np[-1])],
        "time_window_fraction_of_model": list(TIME_KEEP),
        "time_window_full_s": [t0, t_end],
        "zeta_heatmap_range": list(ZETA_HEAT),
        "zeta_bar_range": list(ZETA_BAR),
        "n_times": N_TIMES,
        "n_zeta": N_ZETA,
        "models": {},
        "labels": MODEL_LABELS,
        "residual_definition": {
            "mass": "rho_t + (rho u)_r + 2 rho u / r",
            "momentum": "(rho u)_t + (rho u^2 + p)_r + 2 rho u^2 / r",
            "energy": "E_t + [u(E+p)]_r + 2 u(E+p)/r, "
                      "E = p/(gamma-1) + rho u^2/2",
        },
        "normalization": (
            "RMS residual divided by the case characteristic residual scale "
            "(rho_scale/T*, rho_scale*u_scale/T*, E_scale/T*); same scale for "
            "all three models."
        ),
        "common_mask": (
            "zeta_ALE in [0.05,0.95] and 0 <= zeta_model <= 1 for every model"
        ),
        "excluded": (
            "the first and last 2% of the model time window are excluded: t0 "
            "contains the prescribed initial discontinuity, and the PCHIP "
            "shock segment has dR_s/dt=0 at its final knot."
        ),
    }

    valid_all = np.ones((N_TIMES, N_ZETA), dtype=bool)
    zeta_model_all = {}
    for key, run in MODEL_RUNS.items():
        case, contact, air, loop = _load_model(run)
        arrays, valid, zeta_model, rc, rc_dot, reference = _residual_terms(
            case, contact, air, times, zeta_ale, r_common, rs_t, ds_t
        )
        if not np.allclose(
            [case.t0, case.t_end], [t0, t_end], rtol=0.0, atol=1.0e-15
        ):
            raise RuntimeError(f"{key}: model time window changed")
        for name in ("mass", "momentum", "energy"):
            payload[f"{key}_{name}"] = arrays[name]
        payload[f"{key}_valid"] = valid
        payload[f"{key}_zeta_model"] = zeta_model
        payload[f"{key}_rc_m"] = rc[:, 0]
        payload[f"{key}_rc_dot_m_s"] = rc_dot[:, 0]
        valid_all &= valid
        zeta_model_all[key] = zeta_model
        metrics["models"][key] = {
            "label": MODEL_LABELS[key],
            "run": str(run.relative_to(ROOT)).replace("\\", "/"),
            "checkpoint_loop": loop,
            "residual_scale": reference,
            "valid_fraction": float(valid.mean()),
        }

    zeta_bar = (
        (zeta_np >= ZETA_BAR[0]) & (zeta_np <= ZETA_BAR[1])
    )[None, :]
    mask = valid_all & zeta_bar
    metrics["n_common_points"] = int(mask.sum())
    metrics["common_mask_fraction"] = float(mask.mean())
    for key in MODEL_RUNS:
        metrics["models"][key]["rms_pct"] = {}
        for name in ("mass", "momentum", "energy"):
            values = payload[f"{key}_{name}"][mask]
            metrics["models"][key]["rms_pct"][name] = float(
                100.0 * np.sqrt(np.mean(values ** 2))
            )
            metrics["models"][key][f"max_abs_pct_{name}"] = float(
                100.0 * np.max(np.abs(values))
            )

    payload["common_mask"] = mask
    np.savez_compressed(DATA / "residual_data.npz", **payload)
    (DATA / "residual_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("written", DATA / "residual_data.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
