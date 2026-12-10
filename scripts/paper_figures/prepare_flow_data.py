#!/usr/bin/env python
"""Predict the 9 budget models and 3 gap models, build common flow grids.

No training.  Existing checkpoints are used as-is.  Predictions are
conditional: the ALE measured Rs(t) is an input (no ShockNet in these runs).
The output ``flow_data.npz`` is the single source for Figures 7-10:
same time grid, same physical r grid, ALE reference, and every model field
interpolated to that grid (NaN outside the model domain).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from spherical_blast_pinn.contact_air.data import load_case  # noqa: E402
from spherical_blast_pinn.contact_air.models import (  # noqa: E402
    scales_from_precursor,
)
import torch  # noqa: E402

CACHE = ROOT / "outputs/fullframes/cache/r50_full.npz"
DATA = ROOT / "outputs/paper_figures_20261210/data"
PREDS = DATA / "preds"
N_TIMES = 256
N_ZETA = 128
N_R = 256

BUDGET_RUNS = {
    ("1.00", "data_only"): "outputs/contact_air_fair_data_only/runs/r50_full__data_only__air100__seed20261211",
    ("0.50", "data_only"): "outputs/contact_air_fair_data_only_50/runs/r50_full__data_only__air050__seed20261211",
    ("0.10", "data_only"): "outputs/contact_air_fair_data_only/runs/r50_full__data_only__air010__seed20261211",
    ("1.00", "no_pde"): "outputs/contact_air_old_design_matrix/runs/r50_full__no_pde__air100__seed20261211",
    ("0.50", "no_pde"): "outputs/contact_air_states_100_50_10/runs/r50_full__no_pde__air050__seed20261211",
    ("0.10", "no_pde"): "outputs/contact_air_old_design_matrix/runs/r50_full__no_pde__air010__seed20261211",
    ("1.00", "full"): "outputs/contact_air_old_design_matrix/runs/r50_full__full__air100__seed20261211",
    ("0.50", "full"): "outputs/contact_air_states_100_50_10/runs/r50_full__full__air050__seed20261211",
    ("0.10", "full"): "outputs/contact_air_old_design_matrix/runs/r50_full__full__air010__seed20261211",
}
GAP_RUNS = {
    "data_only": "outputs/contact_air_old_design_gap/runs/r50_full__data_only__air100__seed20261211",
    "no_pde": "outputs/contact_air_old_design_gap/runs/r50_full__no_pde__air100__seed20261211",
    "full": "outputs/contact_air_old_design_gap/runs/r50_full__full__air100__seed20261211",
}


def _predict(run_dir: Path, key: str) -> Path:
    PREDS.mkdir(parents=True, exist_ok=True)
    out = PREDS / f"pred_{key}.npz"
    if out.is_file():
        return out
    command = [
        sys.executable, "-m", "spherical_blast_pinn.cli.contact_air",
        "predict",
        "--config", str(run_dir / "expanded_config.yaml"),
        "--checkpoint", str(run_dir / "last.pt"),
        "--case", "r50_full",
        "--n-times", str(N_TIMES),
        "--n-zeta", str(N_ZETA),
        "--output", str(out),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run(command, cwd=ROOT, env=env, check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return out


def _reference_on_grid(case, times, r_grid):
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
    out = {
        name: np.full((times.size, r_grid.size), np.nan)
        for name in ("rho", "u", "p")
    }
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
        for name, attr in (("rho", "density"), ("u", "velocity"), ("p", "pressure")):
            values = np.asarray(getattr(obs, attr)[idx])[ok][sorter]
            out[name][i] = np.interp(
                r_grid, r, values, left=np.nan, right=np.nan,
            )
    return out


def _interp_prediction(prediction, times, r_grid):
    ptimes = np.asarray(prediction["times"], dtype=float)
    radius = np.asarray(prediction["radius"], dtype=float)
    fields = {
        "rho": np.asarray(prediction["density"], dtype=float),
        "u": np.asarray(prediction["velocity"], dtype=float),
        "p": np.asarray(prediction["pressure"], dtype=float),
    }
    out = {name: np.full((times.size, r_grid.size), np.nan) for name in fields}
    for i, t in enumerate(times):
        j = int(np.argmin(np.abs(ptimes - t)))
        r = radius[j]
        for name, values in fields.items():
            # radius is monotone Rc -> Rs; interpolate only inside the model.
            out[name][i] = np.interp(
                r_grid, r, values[j], left=np.nan, right=np.nan,
            )
    return out


def _field_l2(per_row_path: Path, cache, targets, scales):
    payload = np.load(per_row_path)
    rows = payload["row_index"]
    out = {}
    for name in ("rho", "u", "p"):
        mask = (
            payload["inside"] & payload[f"{name}_valid"]
            & np.isfinite(payload[f"{name}_error"])
            & (np.abs(targets[name][rows]) > 0.0)
        )
        error = payload[f"{name}_error"][mask] * scales[name]
        truth = targets[name][rows][mask]
        out[name] = float(100.0 * np.sqrt(
            np.sum(error ** 2) / np.sum(truth ** 2)
        ))
    return out


def main() -> int:
    case = load_case(CACHE, role="test")
    times = np.linspace(float(case.t0), float(case.t_end), N_TIMES)
    pred_paths = {}
    for key, path in BUDGET_RUNS.items():
        pred_paths[key] = _predict(ROOT / path, f"{key[0]}_{key[1]}")
    for mode, path in GAP_RUNS.items():
        pred_paths[("gap", mode)] = _predict(
            ROOT / path, f"gap_{mode}"
        )
    predictions = {}
    for key, path in pred_paths.items():
        with np.load(path) as handle:
            predictions[key] = {name: handle[name] for name in handle.files}

    r_max = max(
        float(np.nanmax(np.asarray(pred["radius"], dtype=float)))
        for pred in predictions.values()
    )
    r_grid = np.linspace(float(case.charge_radius_m), r_max, N_R)
    reference = _reference_on_grid(case, times, r_grid)

    contact_t = np.asarray(case.contact.times, dtype=float)
    contact_low = np.asarray(case.contact.low, dtype=float)
    contact_up = np.asarray(case.contact.up, dtype=float)
    contact_valid = np.asarray(case.contact.valid, dtype=bool)
    contact_center = 0.5 * (contact_low + contact_up)
    shock_t = np.asarray(case.shock.times, dtype=float)
    shock_r = np.asarray(case.shock.radii, dtype=float)
    shock_valid = np.asarray(case.shock.valid, dtype=bool)

    def _interp(x, y, valid, query):
        good = valid & np.isfinite(x) & np.isfinite(y)
        return np.interp(query, x[good], y[good])

    arrays = {
        "times": times,
        "r_grid": r_grid,
        "ale_rc": _interp(contact_t, contact_center, contact_valid, times),
        "ale_rs": _interp(shock_t, shock_r, shock_valid, times),
        "ref_rho": reference["rho"],
        "ref_u": reference["u"],
        "ref_p": reference["p"],
    }
    for key, prediction in predictions.items():
        label = f"{key[0]}_{key[1]}" if key[0] != "gap" else f"gap_{key[1]}"
        grid = _interp_prediction(prediction, times, r_grid)
        for name in ("rho", "u", "p"):
            arrays[f"{label}_{name}"] = grid[name]
    np.savez_compressed(DATA / "flow_data.npz", **arrays)

    cache = np.load(CACHE, allow_pickle=False)
    targets = {
        "rho": cache["obs_density"],
        "u": cache["obs_velocity"],
        "p": cache["obs_pressure"],
    }
    scales = {
        "rho": 7.35,
        "u": 6960.793518310745,
        "p": 71225390.21469861,
    }
    metrics = {}
    for key, path in BUDGET_RUNS.items():
        metrics[f"{key[0]}_{key[1]}"] = _field_l2(
            Path(ROOT / path) / "test_fixed_budget_per_row.npz",
            cache, targets, scales,
        )
    gap_report = ROOT / "outputs/contact_air_old_design_gap"
    for mode in GAP_RUNS:
        metrics[f"gap_{mode}"] = _field_l2(
            gap_report / f"eval_{mode}_gap_per_row.npz",
            cache, targets, scales,
        )
    gap_meta = json.loads(
        (gap_report / "eval_full_gap.json").read_text(encoding="utf-8")
    )["gap"]
    (DATA / "flow_metrics.json").write_text(json.dumps({
        "field_l2_pct": metrics,
        "gap_tau_range": gap_meta["tau_range"],
        "gap_time_range_s": gap_meta["model_time_range_s"],
        "note": "conditional reconstruction given ALE Rs; data_only uses the fair data-weight schedule",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", DATA / "flow_data.npz", DATA / "flow_metrics.json")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
