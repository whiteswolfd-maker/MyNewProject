#!/usr/bin/env python
"""Evaluate the autonomous three-network checkpoint on a fixed split.

The historical ``evaluate-split`` command intentionally keeps its original
measured-shock contract.  This read-only companion evaluates AirNet and
ContactNet on the PREDICTED ``Rs``/``Ds`` from ShockNet, while reading the
measured shock trajectory only as the held-out shock score.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from spherical_blast_pinn.config import load_config
from spherical_blast_pinn.contact_air import experiment_cli
from spherical_blast_pinn.contact_air.experiment_eval import (
    aggregate_reports,
    evaluate_batch,
    per_row_payload,
)
from spherical_blast_pinn.contact_air.experiments import (
    file_sha256,
    fixed_batch_for_split,
    load_manifest,
)
from spherical_blast_pinn.contact_air.models import TimeInput


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if hasattr(value, "detach"):
        return float(value.detach())
    return str(value)


def evaluate(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    config = load_config(args.config)
    section = experiment_cli._cli()._section(config)
    manifest = load_manifest(args.manifest)
    run_dir = Path(args.experiment_dir)
    identity = json.loads(
        (run_dir / "experiment_identity.json").read_text(encoding="utf-8")
    )
    core = identity.get("core", {})
    case_id = str(core["case_id"])
    specs = experiment_cli._train_specs(section, case_id)
    cases = experiment_cli._load_cases(
        config, section, specs, allow_synthetic=False
    )
    if len(cases) != 1:
        raise RuntimeError(f"expected one case, got {len(cases)}")
    case = cases[0]
    batch = fixed_batch_for_split(case, manifest, args.split)

    contact_net, air_net = experiment_cli._cli()._networks(section)
    shock_net = experiment_cli._cli()._shock_network(section)
    if shock_net is None:
        raise RuntimeError("autonomous evaluation requires a configured ShockNet")
    checkpoint = (
        Path(args.checkpoint)
        if args.checkpoint
        else run_dir / "last.pt"
    )
    payload = experiment_cli._cli()._load_checkpoint(
        checkpoint, contact_net, air_net, shock_net
    )

    window = section.get("networks", {}).get("time_input_window_s")
    time_input = (
        TimeInput(
            float(case.t0),
            float(case.time_scale),
            window=float(window),
        )
        if window is not None
        else case.time_input
    )
    c_inf = math.sqrt(
        float(case.gamma_air)
        * float(case.ambient_pressure)
        / float(case.ambient_density)
    )

    def shock_fn(t: torch.Tensor):
        t = torch.as_tensor(t, dtype=torch.float64).reshape(-1)
        r0 = torch.full_like(t, float(case.charge_radius_m))
        with torch.enable_grad():
            return shock_net(
                t,
                r0,
                t0=float(case.t0),
                c_inf=c_inf,
                time_input=time_input,
            )

    settings = experiment_cli._evaluation_settings(section)
    case_report = evaluate_batch(
        case,
        batch,
        contact_net,
        air_net,
        settings=settings,
        include_pde=False,
        shock_fn=shock_fn,
        time_input=time_input,
    )
    row_payload = per_row_payload(case_report)
    case_report.pop("_per_row", None)
    aggregate = aggregate_reports([case_report], settings)

    result = {
        **aggregate,
        "schema_version": 1,
        "evaluation_protocol": "autonomous_fixed_budget",
        "case_id": case_id,
        "experiment_id": identity.get("experiment_id"),
        "experiment_identity_core_sha256": identity.get("core_sha256"),
        "manifest_digest": manifest.metadata.get("manifest_digest"),
        "split": str(args.split),
        "checkpoint": str(checkpoint),
        "checkpoint_role": "last" if checkpoint.name == "last.pt" else "custom",
        "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_loop": int(payload.get("loop", -1)),
        "target_loops": int((payload.get("config") or {}).get("loops", -1)),
        "selected_by_validation": False,
        "task_statement": (
            "autonomous evaluation: AirNet and ContactNet use the PREDICTED "
            "Rs(t), Ds(t) from ShockNet; the measured shock trajectory is read "
            "only as the held-out shock-position score."
        ),
    }
    return result, row_payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report, row_payload = evaluate(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    sidecar = output.with_name(output.stem + "_per_row.npz")
    if row_payload:
        np.savez_compressed(sidecar, **row_payload)
    print(json.dumps(report, indent=2, default=_json_default))
    print(f"written: {output}")
    if row_payload:
        print(f"written: {sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
