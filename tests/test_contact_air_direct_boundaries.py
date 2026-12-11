"""Direct boundary networks with no bounded contact output."""
from __future__ import annotations

import math

import pytest
import torch

from spherical_blast_pinn.contact_air.models import (
    AirNet,
    ContactNet,
    ShockNet,
    TimeInput,
    closure_from_precursor,
)
from spherical_blast_pinn.contact_air.testing import synthetic_case_for
from spherical_blast_pinn.contact_air.trainer import (
    AlternatingTrainer,
    TrainConfig,
    seed_everything,
)


def _case():
    return synthetic_case_for(
        0.05, case_id="r050", n_frames=13, n_radial=800
    )


def _contact(width=8, depth=2):
    return ContactNet(
        width=width,
        depth=depth,
        time_reference_s=0.01,
        time_input_mode="similarity",
        contact_output="direct_radius",
        time_features="chebyshev",
        chebyshev_degree=8,
        include_r0_feature=False,
    )


def _shock(width=8, depth=2):
    return ShockNet(
        width=width,
        depth=depth,
        time_reference_s=0.01,
        time_input_mode="similarity",
        architecture="direct_mlp",
        time_features="chebyshev",
        chebyshev_degree=8,
        include_r0=False,
    )


def test_direct_contact_radius_has_autograd_speed_and_no_rs_dependency():
    case = _case()
    net = _contact()
    t = torch.linspace(
        case.t0, case.t_end, 9, dtype=torch.float64
    ).reshape(-1, 1).requires_grad_(True)
    r0 = torch.full_like(t, float(case.charge_radius_m))
    rs = torch.linspace(0.13, 0.3, 9, dtype=torch.float64).reshape(-1, 1)
    rs.requires_grad_(True)
    ds = torch.full_like(rs, 900.0)
    closure = closure_from_precursor(case.precursor, like=t)
    time_input = TimeInput(
        case.t0, case.time_scale, window=case.t_end - case.t0
    )

    fields = net(
        t, r0, rs, ds, closure,
        time_input=time_input, create_graph=True,
    )
    assert torch.isfinite(fields.radius).all()
    assert torch.isfinite(fields.speed).all()
    derivative = torch.autograd.grad(
        fields.radius.sum(), t, retain_graph=True
    )[0]
    assert torch.allclose(
        derivative, fields.speed, rtol=1.0e-9, atol=1.0e-7
    )
    grad_rs = torch.autograd.grad(
        fields.radius.sum(), rs, allow_unused=True,
    )[0]
    assert grad_rs is None


def test_direct_shock_and_contact_use_the_same_mlp_shapes():
    contact = _contact()
    shock = _shock()
    assert shock.describe()["architecture"] == "direct_mlp"
    assert (
        tuple(contact.net[0].weight.shape)
        == tuple(shock.direct_net[0].weight.shape)
    )
    assert contact.describe()["width"] == shock.describe()["width"] == 8
    assert contact.describe()["depth"] == shock.describe()["depth"] == 2

    case = _case()
    t = torch.linspace(
        case.t0, case.t_end, 7, dtype=torch.float64
    ).reshape(-1, 1).requires_grad_(True)
    r0 = torch.full_like(t, float(case.charge_radius_m))
    c_inf = math.sqrt(
        case.gamma_air * case.ambient_pressure / case.ambient_density
    )
    time_input = TimeInput(
        case.t0, case.time_scale, window=case.t_end - case.t0
    )
    fields = shock(
        t, r0, t0=float(case.t0), c_inf=c_inf,
        time_input=time_input,
    )
    derivative = torch.autograd.grad(fields.radius.sum(), t)[0]
    assert torch.allclose(
        derivative, fields.speed, rtol=1.0e-8, atol=1.0e-6
    )


def test_joint_detached_parameters_are_isolated(tmp_path):
    case = _case()
    seed_everything(17)
    contact = _contact()
    air = AirNet(
        width=8, depth=1, time_reference_s=0.01,
        include_r0=False,
    )
    shock = _shock()
    config = TrainConfig(
        n_pde=6,
        n_ic=2,
        n_right=2,
        n_data=4,
        n_contact=4,
        n_shock_data=4,
        loops=1,
        learning_rate=1.0e-3,
        shock_learning_rate=1.0e-3,
        autonomous_shock=True,
        training_mode="joint_detached",
        log_every=0,
        validate_every=0,
        checkpoint_every=0,
        validation_holdout_fraction=0.0,
        validation_data_points=0,
        validation_contact_points=0,
        time_input_window_s=case.t_end - case.t0,
        contact_smooth_weight=0.0,
        contact_ic_weight=1.0,
        air_ic_weight=0.0,
    )
    trainer = AlternatingTrainer(
        cases=[case],
        contact_net=contact,
        air_net=air,
        shock_net=shock,
        config=config,
        output_dir=tmp_path,
    )
    batch = trainer._batches()[0][1]
    lambda_pde, lambda_data = 0.2, 0.8
    flow, contact_loss, shock_loss, _ = trainer.joint_detached_terms(
        case,
        batch,
        lambda_pde=lambda_pde,
        lambda_data=lambda_data,
    )

    def used_grad(loss, params):
        grads = torch.autograd.grad(
            loss, params, retain_graph=True, allow_unused=True,
        )
        return [grad for grad in grads if grad is not None]

    air_params = list(air.parameters())
    contact_params = list(contact.parameters())
    shock_params = list(shock.parameters())

    assert used_grad(flow.total, air_params)
    assert not used_grad(flow.total, contact_params)
    assert not used_grad(flow.total, shock_params)

    assert used_grad(contact_loss.total, contact_params)
    assert not used_grad(contact_loss.total, air_params)
    assert not used_grad(contact_loss.total, shock_params)

    assert used_grad(shock_loss.total, shock_params)
    assert not used_grad(shock_loss.total, air_params)
    assert not used_grad(shock_loss.total, contact_params)


def test_joint_terms_skip_a_subcritical_rh_batch(tmp_path, monkeypatch):
    case = _case()
    seed_everything(19)
    trainer = AlternatingTrainer(
        cases=[case],
        contact_net=_contact(),
        air_net=AirNet(
            width=8,
            depth=1,
            time_reference_s=0.01,
            include_r0=False,
        ),
        shock_net=_shock(),
        config=TrainConfig(
            n_pde=6,
            n_ic=2,
            n_right=2,
            n_data=4,
            n_contact=4,
            n_shock_data=4,
            loops=1,
            autonomous_shock=True,
            training_mode="joint_detached",
            log_every=0,
            validate_every=0,
            checkpoint_every=0,
            validation_holdout_fraction=0.0,
            validation_data_points=0,
            validation_contact_points=0,
            time_input_window_s=case.t_end - case.t0,
            contact_smooth_weight=0.0,
            air_ic_weight=0.0,
        ),
        output_dir=tmp_path,
    )
    batch = trainer._batches()[0][1]
    original = trainer._joint_boundary_inputs
    c_inf = math.sqrt(
        case.gamma_air * case.ambient_pressure / case.ambient_density
    )

    def low_mach_boundary(case_in, t):
        r0, rs, ds = original(case_in, t)
        if t is batch.t_right:
            ds = torch.full_like(ds, 0.5 * c_inf)
        return r0, rs, ds

    monkeypatch.setattr(
        trainer, "_joint_boundary_inputs", low_mach_boundary
    )
    flow, _unused_contact = trainer._joint_terms(
        case,
        batch,
        lambda_pde=0.2,
        lambda_data=0.8,
        allow_subcritical_rh=True,
    )
    assert flow.parts["right"] == 0.0
    assert flow.parts["right_skipped_subcritical"] == 1.0
