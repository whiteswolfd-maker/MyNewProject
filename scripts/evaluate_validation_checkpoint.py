#!/usr/bin/env python
"""Evaluate a version-6 checkpoint on the fixed validation batch (predicted R_s)."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import torch

from spherical_blast_pinn.contact_air import cli as base
from spherical_blast_pinn.contact_air import experiment_cli as ec
from spherical_blast_pinn.contact_air.experiment_eval import (
    EvaluationSettings, evaluate_batch,
)
from spherical_blast_pinn.contact_air.experiments import (
    load_manifest, make_fixed_batch,
)
from spherical_blast_pinn.contact_air.models import TimeInput

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/contact_air/old_mode_integrated_shock_contact_smooth.yaml"
MANIFEST = ROOT / "outputs/old_mode_integrated_shock_contact_smooth/split/split_manifest_run.npz"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    config = ec.load_config(CONFIG)
    section = ec._cli()._section(config)
    specs = ec._train_specs(section, "r50_full")
    case = ec._load_cases(config, section, specs, allow_synthetic=False)[0]
    manifest = load_manifest(MANIFEST)
    training_section = ec._training_section(
        section, sampling_seed=21261211, max_loops=None)
    contact, air = ec._cli()._networks(training_section)
    shock = ec._cli()._shock_network(training_section)
    base._load_checkpoint(Path(args.checkpoint), contact, air, shock)
    tc = base._train_config(training_section, None)
    ti = TimeInput(float(case.t0), float(case.time_scale),
                   window=float(tc.time_input_window_s))
    c_inf = math.sqrt(float(case.gamma_air) * float(case.ambient_pressure)
                      / float(case.ambient_density))
    def shock_fn(t):
        tf = t.reshape(-1)
        r0 = torch.full_like(tf, float(case.charge_radius_m)).reshape(-1, 1)
        return shock(
            tf.reshape(-1, 1), r0, t0=float(case.t0), c_inf=c_inf,
            time_input=ti, detach_parameters=True,
            mach_initial=float(case.precursor["D_s_sep"]) / c_inf,
            decay_time=float(case.time_scale),
        )
    batch = make_fixed_batch(
        case,
        manifest.case_array("r50_full", "air_validation_eval_rows"),
        manifest.case_array("r50_full", "contact_validation"),
    )
    report = evaluate_batch(
        case, batch, contact, air,
        settings=EvaluationSettings(min_air_field_coverage=0.0,
                                    min_contact_evaluable_coverage=0.0),
        include_pde=False, shock_fn=shock_fn, time_input=ti,
    )
    report.pop("_per_row", None)
    fields = report["air"]["fields"]
    air_mean = float(np.mean([fields[name]["rmse"] for name in ("rho", "u", "p")]))
    contact_rmse = report["contact"]["violation_rmse"]
    shock_rmse = report["shock"]["shock_rmse_Rsep"]
    raw = air_mean + float(contact_rmse or 0.0) + float(shock_rmse or 0.0)
    out = {
        "checkpoint": str(args.checkpoint),
        "air_mean": air_mean,
        "contact_rmse": contact_rmse,
        "shock_rmse": shock_rmse,
        "raw_score": raw,
        "air": fields,
        "contact": report["contact"],
        "shock": report["shock"],
    }
    print(json.dumps(out, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
