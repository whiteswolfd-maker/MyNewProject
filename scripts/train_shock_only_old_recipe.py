#!/usr/bin/env python3
"""Train ShockNet alone on the old R50 split; leave old contact/air untouched.

This is the decoupled "old mode + shock branch" experiment:

* the old joint contact/air checkpoint is loaded read-only and is never updated;
* ShockNet is fitted on the same old training frames, fixed time window and
  measured R_s labels;
* the optional ``--combined-out`` bundle copies the old contact/air weights and
  adds the fitted ShockNet for inference with ``predict-autonomous``.

The default architecture/optimizer are the selected search result
(Cheb-30, 128x6, lr 3e-3).  This script does not train air/contact.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from spherical_blast_pinn.config import load_config
from spherical_blast_pinn.contact_air import cli
from spherical_blast_pinn.contact_air.data import CaseData, load_case
from spherical_blast_pinn.contact_air.models import ShockNet, TimeInput


def _in_range(case: CaseData, indices: np.ndarray) -> np.ndarray:
    return np.asarray([
        int(index) for index in indices
        if case.t0 <= float(case.contact.times[index]) <= case.t_end
        and bool(case.contact.valid[index])
        and case.shock.has_slope(float(case.contact.times[index]))
    ], dtype=np.int64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="old-mode experiment config")
    parser.add_argument("--manifest", required=True, help="old split_manifest.npz")
    parser.add_argument("--case", default="r50_full")
    parser.add_argument("--out", required=True, help="ShockNet .pt output")
    parser.add_argument("--old-checkpoint", default=None)
    parser.add_argument("--combined-out", default=None)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--degree", type=int, default=30)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    config = load_config(args.config)
    section = cli._section(config)
    spec = next(
        (item for item in cli._case_specs(section)
         if str(item.get("case_id")) == args.case),
        None,
    )
    if spec is None:
        raise SystemExit(f"case {args.case!r} is not in {args.config}")
    case = cli._make_case(section, spec, config, allow_synthetic=False)
    window = float(case.t_end - case.t0)
    time_input = TimeInput(case.t0, case.time_scale, window=window)
    c_inf = math.sqrt(
        float(case.gamma_air) * float(case.ambient_pressure)
        / float(case.ambient_density)
    )

    manifest = np.load(args.manifest, allow_pickle=False)
    train_idx = _in_range(case, np.asarray(manifest[f"{args.case}::contact_train"]))
    val_idx = _in_range(case, np.asarray(manifest[f"{args.case}::contact_validation"]))
    test_idx = _in_range(case, np.asarray(manifest[f"{args.case}::contact_test"]))
    train_view = case.subset_frames(train_idx, role="train")
    if train_view.shock_supervision is None:
        raise SystemExit("training subset has no shock supervision trajectory")
    t_train = torch.as_tensor(train_view.contact.times)
    ref_train = torch.as_tensor(
        train_view.shock_supervision.position(train_view.contact.times)
    )
    t_val = torch.as_tensor(case.contact.times[val_idx])
    ref_val = torch.as_tensor(case.shock.position(case.contact.times[val_idx]))
    t_test = torch.as_tensor(case.contact.times[test_idx])
    ref_test = torch.as_tensor(case.shock.position(case.contact.times[test_idx]))
    all_idx = np.flatnonzero(
        (np.asarray(case.contact.times) >= case.t0)
        & (np.asarray(case.contact.times) <= case.t_end)
        & np.asarray(case.contact.valid, bool)
        & np.asarray([
            case.shock.has_slope(float(t)) for t in case.contact.times
        ])
    )
    t_all = torch.as_tensor(case.contact.times[all_idx])
    ref_all = torch.as_tensor(case.shock.position(case.contact.times[all_idx]))

    torch.manual_seed(int(args.seed))
    net = ShockNet(
        width=int(args.width), depth=int(args.depth),
        time_input_mode="similarity", time_features="chebyshev",
        chebyshev_degree=int(args.degree),
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=float(args.lr))

    def predict(t: torch.Tensor):
        r0 = torch.full_like(t.reshape(-1, 1), float(case.charge_radius_m))
        return net(
            t.reshape(-1, 1), r0, t0=float(case.t0), c_inf=c_inf,
            time_input=time_input,
            mach_initial=float(case.precursor["D_s_sep"]) / c_inf,
            decay_time=float(case.time_scale),
        )

    def rmse_mm(t: torch.Tensor, ref: torch.Tensor) -> float:
        with torch.no_grad():
            predicted = predict(t).radius.reshape(-1).numpy()
        return float(
            np.sqrt(np.mean(((predicted - ref.numpy()) / case.length_scale) ** 2))
            * case.length_scale * 1000.0
        )

    t0 = torch.tensor([case.t0])
    best = (float("inf"), None)
    for step in range(int(args.steps) + 1):
        fields = predict(t_train)
        loss = torch.mean(
            ((fields.radius.reshape(-1) - ref_train) / case.length_scale) ** 2
        )
        initial = predict(t0)
        loss = loss + torch.mean(
            ((initial.radius.reshape(-1) - case.initial.Rs0) / case.length_scale) ** 2
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 500 == 0 or step == int(args.steps):
            val = rmse_mm(t_val, ref_val)
            if val < best[0]:
                best = (val, {
                    key: value.detach().clone()
                    for key, value in net.state_dict().items()
                })
            print(
                f"step {step:5d} loss {loss.item():.3e} "
                f"val {val:.3f} mm test {rmse_mm(t_test, ref_test):.3f} mm "
                f"all {rmse_mm(t_all, ref_all):.3f} mm",
                flush=True,
            )
    net.load_state_dict(best[1])
    metrics = {
        "train_rmse_mm": rmse_mm(t_train, ref_train),
        "val_rmse_mm": rmse_mm(t_val, ref_val),
        "test_rmse_mm": rmse_mm(t_test, ref_test),
        "all_rmse_mm": rmse_mm(t_all, ref_all),
    }
    print("selected", metrics)
    shock_payload = {
        "state_dict": net.state_dict(),
        "describe": net.describe(),
        "case": case.case_id,
        "window": window,
        "config": {
            "width": int(args.width), "depth": int(args.depth),
            "time_features": "chebyshev",
            "chebyshev_degree": int(args.degree),
            "lr": float(args.lr), "steps": int(args.steps),
        },
        "metrics": metrics,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(shock_payload, out)

    if args.combined_out:
        if not args.old_checkpoint:
            raise SystemExit("--combined-out requires --old-checkpoint")
        old = torch.load(args.old_checkpoint, map_location="cpu", weights_only=False)
        payload = dict(old)
        payload["version"] = 6
        payload["autonomous_shock"] = True
        payload["shock_net"] = shock_payload["state_dict"]
        payload["shock_net_describe"] = shock_payload["describe"]
        payload["opt_shock"] = None
        config_values = dict(old.get("config", {}))
        config_values.update({
            "autonomous_shock": True,
            "time_input_window_s": window,
            "shock_initial_decay_factor": 1.0,
            "shock_ic_weight": 1.0,
            "shock_data_weight": 1.0,
            "shock_rh_weight": 1.0,
            "shock_pde_weight": 1.0,
            "n_shock_data": int(len(train_idx)),
        })
        payload["config"] = config_values
        payload["shock_task"] = {
            "mode": "old_mode_plus_shock_v1",
            "predicted_fields": ["R_s", "D_s"],
            "reference_used_as": "training label and diagnostic only",
            "parameterization": shock_payload["describe"]["parameterization"],
            "air_contact_training": (
                "old joint recipe with measured shock; frozen for shock-only fit"
            ),
        }
        payload["bundle"] = {
            "kind": "old_contact_air_plus_shock",
            "old_checkpoint": str(args.old_checkpoint),
            "shock_checkpoint": str(out),
            "time_input_window_s": window,
            "note": (
                "Inference bundle: old contact/air weights + separately trained "
                "ShockNet. The contact/air training was not changed."
            ),
        }
        payload["effective_learning_rates"] = {
            "contact": 1.0e-4, "air": 1.0e-4, "shock": float(args.lr),
        }
        combined = Path(args.combined_out)
        combined.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, combined)
        print(f"combined: {combined}")
    print(f"shock: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
