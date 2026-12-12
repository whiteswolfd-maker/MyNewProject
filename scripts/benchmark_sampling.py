#!/usr/bin/env python3
"""Measure the indexed sampler and, optionally, a real training loop.

This is an engineering benchmark, not a convergence result.  It compares the
indexed sampler with its own scan fallback (the pre-index code path) on the
same observations and random seeds.  The fallback is used only for timing.

    PYTHONPATH=src python scripts/benchmark_sampling.py \
        --config configs/contact_air/split_train_r50_500_fullframes.yaml \
        --case r50_full --calls 30 \
        --output outputs/fullframes/sampling_benchmark.json

Add ``--full-step`` to build the configured 10/10 split and time one complete
alternating step (fast vs scan), the contact-stage forward/backward on one
case, and validation scoring.  The trainer selects CPU explicitly; CUDA
synchronisation is therefore a no-op, but the helper still synchronises when a
CUDA device is actually used.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from spherical_blast_pinn.config import load_config  # noqa: E402
from spherical_blast_pinn.contact_air.cli import (  # noqa: E402
    _case_specs,
    _make_case,
    _networks,
    _section,
    _train_config,
)
from spherical_blast_pinn.contact_air.data import AirObservationStore  # noqa: E402
from spherical_blast_pinn.contact_air.losses import schedule_weights  # noqa: E402
from spherical_blast_pinn.contact_air.sampling import (  # noqa: E402
    sample_case_batch,
)
from spherical_blast_pinn.contact_air.trainer import (  # noqa: E402
    AlternatingTrainer,
    seed_everything,
)


def _sync() -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass


def _timed(function, repeats: int) -> dict:
    _sync()
    started = time.perf_counter()
    for _ in range(int(repeats)):
        function()
    _sync()
    elapsed = time.perf_counter() - started
    return {
        "repeats": int(repeats),
        "total_s": elapsed,
        "mean_s": elapsed / float(repeats),
    }


def _contact_stage_forward(trainer, case, batch):
    """Benchmark the exact loss used by the trainer for this case."""
    pde, data = schedule_weights(trainer.loop, trainer.config.n_schedule)
    if trainer.config.training_mode == "joint":
        _, contact = trainer._joint_terms(case, batch, lambda_pde=pde, lambda_data=data)
        return contact.total
    terms = trainer.contact_stage_terms(case, batch)
    return trainer._combine_contact_plan(
        terms=terms, lambda_pde=pde, lambda_data=data,
    ).total


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--case", default="r50_full")
    parser.add_argument("--calls", type=int, default=30)
    parser.add_argument("--scan-calls", type=int, default=5)
    parser.add_argument("--full-step", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    section = _section(config)
    specs = {str(spec["case_id"]): spec for spec in _case_specs(section)}
    case = _make_case(section, specs[args.case], config, allow_synthetic=False)

    def draw():
        sample_case_batch(
            case, n_pde=205, n_ic=51, n_right=51, n_data=51, n_contact=51,
            generator=torch.Generator().manual_seed(7),
        )

    # Warm the page cache and torch kernels.
    draw()
    fast_sample = _timed(draw, args.calls)

    original_sample = AirObservationStore.sample
    AirObservationStore.sample = AirObservationStore._sample_scan
    try:
        draw()
        scan_sample = _timed(draw, args.scan_calls)
    finally:
        AirObservationStore.sample = original_sample

    payload = {
        "config": args.config,
        "case": args.case,
        "observations": case.observations.size,
        "frames": int(case.observations._frame_ids.size),
        "sampling": {
            "fast": fast_sample,
            "scan": scan_sample,
            "speedup": (
                scan_sample["mean_s"] / fast_sample["mean_s"]
                if fast_sample["mean_s"] > 0.0 else None
            ),
        },
        "environment": {
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "note": "the trainer constructs networks on CPU; GPU is not used",
        },
    }

    if args.full_step:
        train_specs = [
            spec for spec in _case_specs(section)
            if str(spec.get("role", "train")) == "train"
        ]
        validation_specs = [
            spec for spec in _case_specs(section)
            if str(spec.get("role", "train")) == "validation"
        ]
        train_cases = [
            _make_case(section, spec, config, allow_synthetic=False)
            for spec in train_specs
        ]
        validation_cases = [
            _make_case(section, spec, config, allow_synthetic=False)
            for spec in validation_specs
        ]
        seed_everything(int(section.get("training", {}).get("seed", 0)))
        contact, air = _networks(section)
        trainer = AlternatingTrainer(
            cases=train_cases, contact_net=contact, air_net=air,
            config=_train_config(section, None),
            output_dir=Path(args.output).parent / "_benchmark_trainer_run",
            external_validation_cases=validation_cases,
        )
        def step():
            trainer.step()
        step()
        fast_step = _timed(step, 2)
        AirObservationStore.sample = AirObservationStore._sample_scan
        try:
            step()
            scan_step = _timed(step, 1)
        finally:
            AirObservationStore.sample = original_sample
        trainer.evaluate()
        evaluate = _timed(trainer.evaluate, 1)

        # Contact-stage forward and backward on one case, same batch.
        def contact_batch():
            return sample_case_batch(
                case, n_pde=205, n_ic=51, n_right=0, n_data=0, n_contact=51,
                generator=torch.Generator().manual_seed(31),
            )

        # Warm up graph construction and the backward kernels.
        trainer.opt_contact.zero_grad(set_to_none=True)
        with torch.enable_grad():
            warm = _contact_stage_forward(trainer, case, contact_batch())
        warm.backward()
        batch = contact_batch()
        trainer.opt_contact.zero_grad(set_to_none=True)
        _sync()
        started = time.perf_counter()
        with torch.enable_grad():
            total = _contact_stage_forward(trainer, case, batch)
        _sync()
        forward_s = time.perf_counter() - started
        started = time.perf_counter()
        total.backward()
        _sync()
        backward_s = time.perf_counter() - started
        payload["step"] = {
            "fast": fast_step,
            "scan": scan_step,
            "speedup": (
                scan_step["mean_s"] / fast_step["mean_s"]
                if fast_step["mean_s"] > 0.0 else None
            ),
            "contact_stage_forward_s": forward_s,
            "contact_stage_backward_s": backward_s,
            "validation_evaluate_s": evaluate["mean_s"],
            "note": "contact-stage timings are one case on the configured CPU device",
        }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
