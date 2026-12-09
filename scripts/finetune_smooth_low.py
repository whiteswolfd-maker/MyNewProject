#!/usr/bin/env python
"""Short continuation of the unified joint loss with a lower contact-smooth weight.

This is a tuning utility, not a new training mode: it loads a completed
version-6 checkpoint, keeps the same training case/split, and runs
``joint_step`` for a fixed number of steps.  It is used only if the dense
contact term leaves the shock/air terms above the acceptance range.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import replace
from pathlib import Path

import torch

from spherical_blast_pinn.contact_air import cli as base
from spherical_blast_pinn.contact_air import experiment_cli as ec
from spherical_blast_pinn.contact_air.experiments import (
    load_manifest,
    training_case,
)
from spherical_blast_pinn.contact_air.sampling import SamplingStreams
from spherical_blast_pinn.contact_air.trainer import (
    AlternatingTrainer,
    TermPlan,
    TrainConfig,
    seed_everything,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/contact_air/old_mode_integrated_shock_contact_smooth.yaml"
MANIFEST = ROOT / "outputs/old_mode_integrated_shock_contact_smooth/split/split_manifest_run.npz"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--smooth-weight", type=float, default=0.1)
    parser.add_argument("--shock-data-weight", type=float, default=1.0)
    parser.add_argument("--shock-rh-weight", type=float, default=1.0)
    parser.add_argument("--shock-pde-weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=5.0e-5)
    parser.add_argument("--shock-lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()

    config = ec.load_config(CONFIG)
    section = ec._cli()._section(config)
    specs = ec._train_specs(section, "r50_full")
    case = ec._load_cases(config, section, specs, allow_synthetic=False)[0]
    manifest = load_manifest(MANIFEST)
    train_case = training_case(
        case, manifest, budget=1.0, gap=False,
    )
    training_section = ec._training_section(
        section, sampling_seed=args.seed + 100000, max_loops=None,
    )
    seed_everything(args.seed)
    contact, air = ec._cli()._networks(training_section)
    shock = ec._cli()._shock_network(training_section)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if int(payload.get("version", 0)) != 6:
        raise SystemExit("this utility needs a version-6 checkpoint")
    contact.load_state_dict(payload["contact_net"])
    air.load_state_dict(payload["air_net"])
    shock.load_state_dict(payload["shock_net"])

    cfg = base._train_config(training_section, None)
    cfg = replace(
        cfg,
        loops=int(args.steps),
        learning_rate=float(args.lr),
        shock_learning_rate=float(args.shock_lr),
        contact_smooth_weight=float(args.smooth_weight),
        shock_data_weight=float(args.shock_data_weight),
        shock_rh_weight=float(args.shock_rh_weight),
        shock_pde_weight=float(args.shock_pde_weight),
        validation_holdout_fraction=0.0,
        validation_data_points=0,
        validation_contact_points=0,
        log_every=0,
        checkpoint_every=0,
        validate_every=0,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer = AlternatingTrainer(
        cases=[train_case],
        contact_net=contact,
        air_net=air,
        shock_net=shock,
        config=cfg,
        output_dir=out_dir,
        term_plan=TermPlan.for_mode("full"),
        sampling_streams=SamplingStreams.from_seed(args.seed + 100000),
    )
    trainer.opt_contact.load_state_dict(payload["opt_contact"])
    trainer.opt_air.load_state_dict(payload["opt_air"])
    trainer.opt_shock.load_state_dict(payload["opt_shock"])
    for optimizer, lr in (
        (trainer.opt_contact, args.lr),
        (trainer.opt_air, args.lr),
        (trainer.opt_shock, args.shock_lr),
    ):
        for group in optimizer.param_groups:
            group["lr"] = float(lr)
    trainer.loop = int(payload.get("loop", 0))
    start_loop = int(trainer.loop)
    print(
        f"fine-tune from loop {start_loop}: smooth={args.smooth_weight} "
        f"shock_data={args.shock_data_weight} shock_rh={args.shock_rh_weight} "
        f"shock_pde={args.shock_pde_weight} "
        f"lr={args.lr} shock_lr={args.shock_lr}",
        flush=True,
    )
    records = []
    for step in range(1, int(args.steps) + 1):
        record = trainer.joint_step()
        records.append(record)
        trainer.loop += 1
        if step % 50 == 0:
            print(
                f"{step:5d} total={record.get('total_loss'):.6f} "
                f"air={record.get('air_loss'):.6f} "
                f"contact={record.get('contact_loss'):.6f} "
                f"shock={record.get('shock_loss'):.6f}",
                flush=True,
            )
        if step % 100 == 0:
            trainer.save(out_dir / f"step_{start_loop + step}.pt")
    trainer.save(out_dir / "last.pt")
    with (out_dir / "finetune_log.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, default=str) + "\n")
    print("saved", out_dir / "last.pt", flush=True)


if __name__ == "__main__":
    main()
