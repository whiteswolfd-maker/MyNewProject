from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spherical_blast_pinn.config import load_config
from spherical_blast_pinn.contact_air import experiment_cli as ec
from spherical_blast_pinn.contact_air.experiments import load_manifest


ROOT = Path(__file__).resolve().parents[1]
run = ROOT / "outputs/r50_direct_boundary_detached/final_paper_6600"
eval_path = (
    ROOT
    / "outputs/r50_direct_boundary_detached/evaluations/fixed_budget"
    / "final_paper_6600/test_autonomous_per_row.npz"
)
config_path = (
    ROOT / "configs/contact_air/r50_direct_boundary_paper_final.yaml"
)
manifest_path = (
    ROOT
    / "outputs/r50_direct_boundary_detached/split_final_paper"
    / "split_manifest.npz"
)

config = load_config(config_path)
section = ec._cli()._section(config)
manifest = load_manifest(manifest_path)
specs = ec._train_specs(section, "r50_full")
case = ec._load_cases(
    config, section, specs, allow_synthetic=False
)[0]
payload = np.load(eval_path)

rows = payload["row_index"]
t = np.asarray(case.observations.time[rows], dtype=np.float64)
quantiles = np.quantile(t, [1 / 3, 2 / 3])
groups = {
    "early": t <= quantiles[0],
    "middle": (t > quantiles[0]) & (t <= quantiles[1]),
    "late": t > quantiles[1],
}
scales = {
    "rho": float(case.rho_scale),
    "u": float(case.u_scale),
    "p": float(case.p_scale),
}
references = {
    "rho": np.asarray(case.observations.density[rows], dtype=float),
    "u": np.asarray(case.observations.velocity[rows], dtype=float),
    "p": np.asarray(case.observations.pressure[rows], dtype=float),
}


def stats(error: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    values = np.abs(error[valid])
    return {
        "rmse": float(np.sqrt(np.mean(values * values))),
        "mae": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


result: dict[str, object] = {
    "time_strata_s": {
        "early": [float(t.min()), float(quantiles[0])],
        "middle": [float(quantiles[0]), float(quantiles[1])],
        "late": [float(quantiles[1]), float(t.max())],
    },
    "overall": {},
    "by_time": {},
}
for field in ("rho", "u", "p"):
    error = payload[f"{field}_error"]
    valid = payload[f"{field}_valid"] & payload["inside"]
    overall = stats(error, valid)
    result["overall"][field] = {
        **overall,
        "rmse_physical": overall["rmse"] * scales[field],
        "mae_physical": overall["mae"] * scales[field],
        "p95_physical": overall["p95"] * scales[field],
        "max_physical": overall["max"] * scales[field],
    }
    result["by_time"][field] = {}
    for name, mask in groups.items():
        sample = valid & mask
        local = stats(error, sample)
        ref = references[field][sample]
        result["by_time"][field][name] = {
            **local,
            "n": int(sample.sum()),
            "rmse_physical": local["rmse"] * scales[field],
            "reference_rms": float(
                np.sqrt(np.mean(np.asarray(ref, dtype=float) ** 2))
            ),
        }

print(json.dumps(result, indent=2))
