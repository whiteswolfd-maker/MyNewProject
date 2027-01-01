#!/usr/bin/env python3
"""Inspect AirNet's two-input contract without training or reading any labels."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from spherical_blast_pinn.contact_air import cli  # noqa: E402
from spherical_blast_pinn.contact_air.models import TimeInput  # noqa: E402
from spherical_blast_pinn.contact_air.trainer import describe_matches  # noqa: E402


def _checkpoint_fields(path, checks):
    if not isinstance(checks, dict):
        raise TypeError("checkpoint_checks must be a dict")
    return {"checkpoint_path": str(path), "checkpoint_checks": checks}


def inspect_inputs(config_path, checkpoint=None):
    section = cli._section(cli.load_config(config_path))
    contact, air = cli._networks(section)
    report = {}
    if checkpoint is not None:
        payload = cli._load_checkpoint(Path(checkpoint), contact, air)
        report.update(_checkpoint_fields(checkpoint, {
            "loop": payload["loop"], "compatible": True,
        }))
    description = air.describe()
    checks = {
        "uses_two_inputs": air.trunk[0].in_features == 2,
        "input_names": description["inputs"] == ["zeta", "t_s"],
        "rejects_radius_gate_metadata": not describe_matches(
            dict(description, r0_input_gate="similarity_time"), description
        ),
    }
    # Use dimensionless probes only. An untrained Z-score model has no fitted
    # moments, so do not invent any training statistics for a config-only audit.
    if air.time_input_mode != "zscore" or checkpoint is not None:
        zeta = torch.tensor([[0.25], [0.75]], dtype=air.dtype)
        t = torch.tensor([[0.0], [1.0]], dtype=air.dtype)
        ti = TimeInput(0.0, 1.0, window=1.0)
        expected = torch.cat([zeta, air.scaled_time(t, ti)], dim=-1)
        checks["feature_order"] = torch.equal(air._network_inputs(zeta, t, ti), expected)
    return {**report, "checks": checks, "ok": all(checks.values()),
            "air": description, "contact": contact.describe()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/contact_air/radial_air_r50.yaml"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", default="outputs/fullframes/time_input_experiment/factor_checks/r0_gate_design.json")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.resolve() in {Path(p).resolve() for p in (args.config, args.checkpoint) if p}:
        parser.error("output must differ from the configuration and checkpoint")
    report = inspect_inputs(args.config, args.checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(output), "ok": report["ok"]}))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
