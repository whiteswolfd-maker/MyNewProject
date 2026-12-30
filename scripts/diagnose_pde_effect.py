#!/usr/bin/env python3
"""Read-only gradient decomposition for the final Full-PINN checkpoints.

The experiment matrix already records total loss values.  This diagnostic
answers a narrower question: on one fixed sampled batch at the final
checkpoint, how large is the PDE-only gradient compared with the gradient of
all non-PDE terms?  It does not train, select a checkpoint, or modify results.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from spherical_blast_pinn.config import load_config  # noqa: E402
from spherical_blast_pinn.contact_air import cli, experiment_protocol  # noqa: E402
from spherical_blast_pinn.contact_air.trainer import (  # noqa: E402
    AlternatingTrainer,
    TermPlan,
)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _gradient_norm(loss: torch.Tensor, module: torch.nn.Module) -> float:
    grads = torch.autograd.grad(
        loss,
        tuple(module.parameters()),
        allow_unused=True,
        retain_graph=True,
    )
    squares = [grad.detach().square().sum() for grad in grads if grad is not None]
    if not squares:
        return 0.0
    return float(torch.sqrt(torch.stack(squares).sum()))


def _cosine_from_norms(
    combined: float, base: float, component: float,
) -> float | None:
    """Return cos(base gradient, component gradient) from three norms."""
    if base <= 0.0 or component <= 0.0:
        return None
    dot = 0.5 * (combined * combined - base * base - component * component)
    return dot / (base * component)


def _diagnose_spec(
    *,
    plan: dict[str, Any],
    spec: dict[str, Any],
    config: Any,
    gap: bool,
) -> dict[str, Any]:
    section = cli._section(config)
    manifest = experiment_protocol.load_manifest(_resolve(plan["manifest_path"]))
    case_spec = next(
        value for value in cli._case_specs(section)
        if str(value["case_id"]) == str(spec["case_id"])
    )
    case = cli._make_case(
        section, case_spec, config, allow_synthetic=False,
    )
    train_case = experiment_protocol.training_case(
        case, manifest,
        budget=float(spec["budget_fraction"]),
        gap=gap,
    )
    contact, air = cli._networks(section)
    checkpoint = torch.load(
        _resolve(spec["output_dir"]) / "last.pt",
        map_location="cpu",
        weights_only=False,
    )
    contact.load_state_dict(checkpoint["contact_net"])
    air.load_state_dict(checkpoint["air_net"])
    train_config = replace(
        cli._train_config(section, None),
        validation_holdout_fraction=0.0,
        validation_data_points=0,
        validation_contact_points=0,
    )
    trainer = AlternatingTrainer(
        cases=[train_case],
        contact_net=contact,
        air_net=air,
        config=train_config,
        output_dir=_resolve(
            "outputs/pde_gradient_diagnostics/"
            + str(spec["experiment_id"])
        ),
        term_plan=TermPlan.for_mode("full"),
    )
    _, batch = trainer._batches()[0]
    trainer.term_plan = TermPlan.for_mode("full")
    full_air, full_contact = trainer._joint_terms(
        train_case, batch, lambda_pde=0.7, lambda_data=0.3,
    )
    trainer.term_plan = TermPlan.for_mode("no_pde")
    base_air, base_contact = trainer._joint_terms(
        train_case, batch, lambda_pde=0.0, lambda_data=0.3,
    )
    pde_air = full_air.total - base_air.total
    pde_contact = full_contact.total - base_contact.total
    full_air_grad = _gradient_norm(full_air.total, air)
    base_air_grad = _gradient_norm(base_air.total, air)
    pde_air_grad = _gradient_norm(pde_air, air)
    full_contact_grad = _gradient_norm(full_contact.total, contact)
    base_contact_grad = _gradient_norm(base_contact.total, contact)
    pde_contact_grad = _gradient_norm(pde_contact, contact)
    return {
        "experiment_id": spec["experiment_id"],
        "condition": (
            "D" if gap else {
                "0.10": "C", "0.50": "B", "1.00": "A",
            }[str(spec["budget_key"])]
        ),
        "mode": spec["mode"],
        "loss": {
            "air_full": float(full_air.total.detach()),
            "air_no_pde": float(base_air.total.detach()),
            "air_pde_only": float(pde_air.detach()),
            "contact_full": float(full_contact.total.detach()),
            "contact_no_pde": float(base_contact.total.detach()),
            "contact_pde_only": float(pde_contact.detach()),
        },
        "gradient_norm": {
            "air_full": full_air_grad,
            "air_no_pde": base_air_grad,
            "air_pde_only": pde_air_grad,
            "contact_full": full_contact_grad,
            "contact_no_pde": base_contact_grad,
            "contact_pde_only": pde_contact_grad,
        },
        "pde_gradient_share": {
            "air": (
                pde_air_grad / full_air_grad if full_air_grad else None
            ),
            "contact": (
                pde_contact_grad / full_contact_grad
                if full_contact_grad else None
            ),
        },
        "pde_vs_non_pde_cosine": {
            "air": _cosine_from_norms(
                full_air_grad, base_air_grad, pde_air_grad
            ),
            "contact": _cosine_from_norms(
                full_contact_grad, base_contact_grad, pde_contact_grad
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--main-plan", required=True)
    parser.add_argument("--gap-plan", required=True)
    parser.add_argument(
        "--output",
        default="outputs/pde_gradient_diagnostics.json",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    main_plan = _read(_resolve(args.main_plan))
    gap_plan = _read(_resolve(args.gap_plan))
    records = []
    for plan, gap in ((main_plan, False), (gap_plan, True)):
        for spec in plan["official"]:
            if str(spec["mode"]) != "full":
                continue
            records.append(_diagnose_spec(
                plan=plan, spec=spec, config=config, gap=gap,
            ))
    output = _resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"records": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "records": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
