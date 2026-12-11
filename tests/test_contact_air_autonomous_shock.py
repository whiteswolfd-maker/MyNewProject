"""Autonomous ShockNet: constraints, isolation, checkpoints and prediction.

These tests use the analytic synthetic fixture only; they are engineering
checks, not TNT validation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spherical_blast_pinn.contact_air.cli import main as cli_main
from spherical_blast_pinn.contact_air.experiment_eval import (
    EvaluationSettings,
    evaluate_batch,
)
from spherical_blast_pinn.contact_air.losses import (
    combine_shock,
    data_coordinates,
    domain_partition_counts,
    right_loss,
    shock_data_loss,
    shock_ic_loss,
)
from spherical_blast_pinn.contact_air.models import (
    AirNet,
    ContactNet,
    ShockFields,
    ShockNet,
    TimeInput,
    closure_from_precursor,
    scales_from_precursor,
)
from spherical_blast_pinn.contact_air.sampling import (
    SamplingStreams,
    sample_case_batch,
)
from spherical_blast_pinn.contact_air.testing import synthetic_case_for
from spherical_blast_pinn.contact_air.trainer import (
    AlternatingTrainer,
    TrainConfig,
    TrainingError,
    seed_everything,
)


def _shock(width=8, depth=1, *, time_features="linear"):
    return ShockNet(
        width=width, depth=depth, time_reference_s=0.01,
        time_features=time_features,
    )


def _config(**overrides):
    values = dict(
        n_pde=8, n_ic=4, n_right=4, n_data=8, n_contact=6, n_shock_data=4,
        loops=2, learning_rate=1.0e-3, shock_learning_rate=2.0e-3,
        log_every=0, checkpoint_every=0, validate_every=0, seed=11,
        validation_holdout_fraction=0.3, validation_data_points=8,
        validation_contact_points=6, autonomous_shock=True,
    )
    values.update(overrides)
    return TrainConfig(**values)


def _trainer(tmp_path, case, *, config=None, seed=11):
    seed_everything(seed)
    return AlternatingTrainer(
        cases=[case],
        contact_net=ContactNet(
            width=8, depth=1, time_reference_s=0.01,
            contact_output="bounded_rs",
        ),
        air_net=AirNet(width=8, depth=1, time_reference_s=0.01),
        shock_net=_shock(),
        config=config or _config(),
        output_dir=tmp_path,
    )


def _c_inf(case):
    return math.sqrt(
        case.gamma_air * case.ambient_pressure / case.ambient_density
    )


def _shock_decay(case):
    c_inf = _c_inf(case)
    return (
        float(case.precursor["D_s_sep"]) / c_inf,
        float(case.time_scale),
    )


def test_both_boundaries_use_the_same_epsilon_and_theory_targets():
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    precursor = case.precursor
    epsilon = float(case.epsilon)
    assert epsilon > 0.0
    assert case.t0 == pytest.approx(
        float(precursor["t_sep"]) + epsilon, rel=0.0, abs=1.0e-18
    )
    assert case.initial.Rc0 == pytest.approx(
        float(precursor["R_sep"]) + float(precursor["u_c_sep"]) * epsilon,
        rel=0.0, abs=1.0e-15,
    )
    assert case.initial.Rs0 == pytest.approx(
        float(precursor["R_sep"]) + float(precursor["D_s_sep"]) * epsilon,
        rel=0.0, abs=1.0e-15,
    )
    assert case.initial.Rc0 < case.initial.Rs0
    # The two IC losses are separate terms with the theoretical targets.
    assert case.initial.Rs0 != case.initial.Rc0
    assert float(precursor["D_s_sep"]) > float(precursor["u_c_sep"])


@pytest.mark.parametrize("features", ["linear", "log1p", "sqrt"])
def test_shock_physics_constraints_and_derivative_consistency(features):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    net = _shock(time_features=features)
    times = torch.linspace(case.t0, case.t_end, 19)
    t = times.reshape(-1, 1).requires_grad_(True)
    r0 = torch.full_like(t, float(case.charge_radius_m))
    mach_initial, decay_time = _shock_decay(case)
    fields = net(
        t, r0, t0=float(case.t0), c_inf=_c_inf(case),
        mach_initial=mach_initial, decay_time=decay_time,
    )
    assert torch.isfinite(fields.radius).all()
    assert torch.isfinite(fields.speed).all()
    assert bool((fields.radius > r0).all())
    assert bool((fields.speed > _c_inf(case)).all())
    # The reported D_s is exactly the autograd derivative of the reported R_s.
    derivative = torch.autograd.grad(
        fields.radius.sum(), t, create_graph=False
    )[0]
    assert torch.allclose(
        derivative, fields.speed, rtol=1.0e-9, atol=1.0e-6
    )
    # The initial position is a learned soft offset, not a hard-coded theory
    # value: changing only the offset head changes R_s(t0).
    t0 = torch.full((1, 1), float(case.t0))
    before = net(
        t0, torch.full_like(t0, float(case.charge_radius_m)),
        t0=float(case.t0), c_inf=_c_inf(case),
        mach_initial=mach_initial, decay_time=decay_time,
    ).radius.item()
    with torch.no_grad():
        net.offset_net[-1].bias.add_(0.2)
    after = net(
        t0, torch.full_like(t0, float(case.charge_radius_m)),
        t0=float(case.t0), c_inf=_c_inf(case),
        mach_initial=mach_initial, decay_time=decay_time,
    ).radius.item()
    assert after > before


def test_shock_chebyshev_features_keep_derivative_consistency():
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    net = ShockNet(
        width=16, depth=2, time_reference_s=0.01,
        time_input_mode="similarity", time_features="chebyshev",
        chebyshev_degree=8,
    )
    times = torch.linspace(case.t0, case.t_end, 17)
    t = times.reshape(-1, 1).requires_grad_(True)
    r0 = torch.full_like(t, float(case.charge_radius_m))
    ti = TimeInput(case.t0, case.time_scale, window=case.t_end - case.t0)
    mach_initial, decay_time = _shock_decay(case)
    fields = net(
        t, r0, t0=float(case.t0), c_inf=_c_inf(case), time_input=ti,
        mach_initial=mach_initial, decay_time=decay_time,
    )
    derivative = torch.autograd.grad(fields.radius.sum(), t)[0]
    assert torch.allclose(derivative, fields.speed, rtol=1.0e-6, atol=1.0e-4)
    assert bool((fields.radius > r0).all())
    assert bool((fields.speed > _c_inf(case)).all())
    assert net.describe()["chebyshev_degree"] == 8


def test_shock_rejects_times_before_case_origin():
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    net = _shock()
    with pytest.raises(Exception, match="t >="):
        net(
            torch.tensor([[case.t0 * 0.5]]),
            torch.tensor([[float(case.charge_radius_m)]]),
            t0=float(case.t0), c_inf=_c_inf(case),
        )


def test_bounded_contact_keeps_rs_to_rc_dependency_and_full_product_rule():
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    contact = ContactNet(
        width=8, depth=2, time_reference_s=0.01,
        contact_output="bounded_rs",
    )
    t = torch.linspace(case.t0, case.t_end, 7).reshape(-1, 1)
    r0 = torch.full_like(t, float(case.charge_radius_m))
    shock_radius = torch.linspace(0.13, 0.3, 7).reshape(-1, 1)
    shock_radius.requires_grad_(True)
    shock_speed = torch.full_like(shock_radius, 900.0)
    shock_speed.requires_grad_(True)
    closure = closure_from_precursor(
        case.precursor, like=t
    )
    fields = contact(
        t, r0, shock_radius, shock_speed, closure, create_graph=True
    )
    assert bool((fields.radius > r0).all())
    assert bool((fields.radius < shock_radius).all())
    assert torch.isfinite(fields.speed).all()
    grad_rs = torch.autograd.grad(
        fields.radius.sum(), shock_radius, retain_graph=True
    )[0]
    grad_ds = torch.autograd.grad(
        fields.radius.sum(), shock_speed, retain_graph=True,
        allow_unused=True,
    )[0]
    # R_c = R0 + (R_s-R0) s: dR_c/dR_s = s > 0 and dR_c/dD_s = 0.
    assert bool((grad_rs > 0.0).all())
    assert grad_ds is None
    # The speed carries the dR_s/dt term through s as well.
    grad_speed = torch.autograd.grad(
        fields.speed.sum(), shock_speed, retain_graph=True
    )[0]
    assert bool((grad_speed > 0.0).all())


def test_shock_ic_and_data_losses_reach_the_shock_parameters():
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    net = _shock()
    batch = sample_case_batch(
        case, n_pde=0, n_ic=4, n_right=0, n_data=0, n_contact=0,
        n_shock_data=5, generator=torch.Generator().manual_seed(3),
    )
    mach_initial, decay_time = _shock_decay(case)
    t_ic = batch.t_ic.reshape(-1, 1)
    fields_ic = net(
        t_ic, torch.full_like(t_ic, float(case.charge_radius_m)),
        t0=float(case.t0), c_inf=_c_inf(case),
        mach_initial=mach_initial, decay_time=decay_time,
    )
    t_data = batch.t_shock_data.reshape(-1, 1)
    fields_data = net(
        t_data, torch.full_like(t_data, float(case.charge_radius_m)),
        t0=float(case.t0), c_inf=_c_inf(case),
        mach_initial=mach_initial, decay_time=decay_time,
    )
    loss = shock_ic_loss(fields_ic, case).total + shock_data_loss(
        fields_data, batch, case
    ).total
    loss.backward()
    offset_grad = net.offset_net[-1].bias.grad
    mach_grad = net.mach_net[-1].bias.grad
    assert offset_grad is not None and bool(torch.isfinite(offset_grad))
    assert mach_grad is not None and bool(torch.isfinite(mach_grad))
    assert float(offset_grad.abs()) > 0.0
    assert float(mach_grad.abs()) > 0.0


def test_rh_targets_depend_on_the_predicted_speed():
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    net = _shock()
    batch = sample_case_batch(
        case, n_pde=0, n_ic=0, n_right=4, n_data=0, n_contact=0,
        generator=torch.Generator().manual_seed(5),
    )
    air = AirNet(width=8, depth=1, time_reference_s=0.01)
    scales = scales_from_precursor(case.precursor, like=torch.zeros(1, 1))
    mach_initial, decay_time = _shock_decay(case)
    t = batch.t_right.reshape(-1, 1)
    shock = net(
        t, torch.full_like(t, float(case.charge_radius_m)),
        t0=float(case.t0), c_inf=_c_inf(case),
        mach_initial=mach_initial, decay_time=decay_time,
    )
    term = right_loss(
        net=air, batch=batch, case=case, scales=scales,
        functional=True, shock_speed=shock.speed,
    )
    term.total.backward()
    gradients = [
        p.grad for p in net.parameters() if p.grad is not None
    ]
    assert gradients
    assert any(float(g.abs().sum()) > 0.0 for g in gradients)


def test_three_stage_isolation_freezes_and_updates_the_right_branch(tmp_path):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    trainer = _trainer(tmp_path, case)
    batches = trainer._batches()

    def snapshot(net):
        return [p.detach().clone() for p in net.parameters()]

    def unchanged(net, before):
        return all(
            torch.equal(p, q)
            for p, q in zip(before, net.parameters())
        )

    contact_before = snapshot(trainer.contact_net)
    air_before = snapshot(trainer.air_net)
    shock_before = snapshot(trainer.shock_net)
    trainer._air_update(batches)
    assert unchanged(trainer.contact_net, contact_before)
    assert unchanged(trainer.shock_net, shock_before)
    assert any(p.grad is not None for p in trainer.air_net.parameters())

    contact_before = snapshot(trainer.contact_net)
    air_before = snapshot(trainer.air_net)
    shock_before = snapshot(trainer.shock_net)
    trainer.contact_update(batches, lambda_pde=0.5, lambda_data=0.5)
    assert unchanged(trainer.air_net, air_before)
    assert unchanged(trainer.shock_net, shock_before)
    assert any(p.grad is not None for p in trainer.contact_net.parameters())

    contact_before = snapshot(trainer.contact_net)
    air_before = snapshot(trainer.air_net)
    shock_before = snapshot(trainer.shock_net)
    trainer.shock_update(batches)
    assert unchanged(trainer.contact_net, contact_before)
    assert unchanged(trainer.air_net, air_before)
    assert any(
        not torch.equal(p, q)
        for p, q in zip(shock_before, trainer.shock_net.parameters())
    )
    assert all(
        p.grad is None for p in trainer.contact_net.parameters()
    )
    assert all(p.grad is None for p in trainer.air_net.parameters())


def test_shock_labels_are_restricted_to_training_frames(tmp_path):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=21, n_radial=800)
    trainer = _trainer(tmp_path, case)
    training_case = trainer.cases[0]
    validation_case = trainer.validation_cases[0]
    train_frames = set(np.asarray(training_case.contact.times).tolist())
    validation_frames = set(np.asarray(validation_case.contact.times).tolist())
    assert train_frames
    assert validation_frames
    assert train_frames.isdisjoint(validation_frames)
    batch = sample_case_batch(
        training_case, n_pde=0, n_ic=0, n_right=0, n_data=0, n_contact=0,
        n_shock_data=6, generator=torch.Generator().manual_seed(7),
    )
    sampled = set(np.asarray(batch.t_shock_data).tolist())
    assert sampled
    assert sampled <= train_frames
    assert sampled.isdisjoint(validation_frames)
    # The PCHIP training target is built from training frames only, so it
    # cannot borrow a held-out neighbouring point through its stencil.
    supervision = training_case.shock_supervision
    assert supervision is not None
    supervision_times = set(np.asarray(supervision.times).tolist())
    assert supervision_times <= train_frames
    assert supervision_times.isdisjoint(validation_frames)


def test_checkpoint_v6_saves_three_optimizers_and_resumes(tmp_path):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    trainer = _trainer(tmp_path / "a", case)
    trainer.step()
    path = trainer.save(tmp_path / "a" / "last.pt")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["version"] == 6
    assert payload["autonomous_shock"] is True
    assert "shock_net" in payload and "opt_shock" in payload
    assert set(payload["effective_learning_rates"]) == {
        "contact", "air", "shock"
    }

    resumed = _trainer(tmp_path / "b", case)
    info = resumed.load(path)
    assert info["loop"] == 1
    continuous_step = trainer.step()
    resumed_step = resumed.step()
    assert continuous_step["shock_loss"] == pytest.approx(
        resumed_step["shock_loss"], rel=1.0e-10, abs=1.0e-14
    )
    for left, right in (
        (trainer.contact_net, resumed.contact_net),
        (trainer.air_net, resumed.air_net),
        (trainer.shock_net, resumed.shock_net),
    ):
        for p, q in zip(left.parameters(), right.parameters()):
            assert torch.equal(p, q)


def test_version5_and_version6_checkpoints_are_not_interchangeable(tmp_path):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    seed_everything(13)
    legacy = AlternatingTrainer(
        cases=[case],
        contact_net=ContactNet(width=8, depth=1, time_reference_s=0.01),
        air_net=AirNet(width=8, depth=1, time_reference_s=0.01),
        config=_config(autonomous_shock=False, n_shock_data=0),
        output_dir=tmp_path / "legacy",
    )
    legacy.step()
    legacy_path = legacy.save(tmp_path / "legacy" / "last.pt")
    autonomous = _trainer(tmp_path / "auto", case)
    with pytest.raises(TrainingError, match="version-5"):
        autonomous.load(legacy_path)

    autonomous.step()
    auto_path = autonomous.save(tmp_path / "auto" / "last.pt")
    seed_everything(13)
    legacy_again = AlternatingTrainer(
        cases=[case],
        contact_net=ContactNet(width=8, depth=1, time_reference_s=0.01),
        air_net=AirNet(width=8, depth=1, time_reference_s=0.01),
        config=_config(autonomous_shock=False, n_shock_data=0),
        output_dir=tmp_path / "legacy2",
    )
    with pytest.raises(TrainingError, match="autonomous shock branch"):
        legacy_again.load(auto_path)


def test_predict_autonomous_cli_runs_without_a_cache_or_reference(tmp_path):
    config_path = tmp_path / "autonomous_smoke.yaml"
    config_path.write_text(
        """
contact_air:
  version: 2
  precursor:
    material_source: unverified_config_defaults
    material_source_verified: false
    epsilon_denominator_factor: 200.0
    shock_model: strong
    v_max: 100.0
    integration_limit: 200
    root_tolerance: 1.0e-12
    jwl: {A: 3.7120e11, B: 3.7471e09, C: null, R1: 4.15, R2: 0.95, omega: 0.30, rho_tnt: 1630.0}
    detonation: {velocity: 6930.0, cj_pressure: 2.1e10, cj_density: 2200.0}
    air: {density: 1.225, pressure: 101320.0, gamma: 1.4}
  contact_interval:
    pure_product_threshold: 0.95
    pure_air_threshold: 0.95
    min_pure_air_cells: 1
    event_search_window_s: 1.0e-5
    geometry_tolerance_m: 1.0e-9
  shock_detection:
    relative_prominence: 4.0
    transition_cells: 1
    min_cells_from_contact: 1
    min_pressure_jump_fraction: 1.0e-2
  cases:
    - {case_id: tnt_50mm, role: train, charge_radius_m: 0.05, synthetic: true, n_frames: 11, n_radial: 1600}
  networks:
    dtype: float64
    time_input: legacy
    time_reference_s: 0.01
    contact_output: bounded_rs
    contact: {width: 8, depth: 1}
    air: {width: 8, depth: 1}
    shock: {width: 8, depth: 1, time_features: linear, quadrature_nodes: 16}
  sampling: {n_pde: 8, n_ic: 4, n_right: 4, n_data: 8, n_contact: 6, n_shock_data: 4}
  training:
    autonomous_shock: true
    loops: 1
    learning_rate: 1.0e-3
    shock_learning_rate: 2.0e-3
    n_schedule: 1
    log_every: 0
    checkpoint_every: 0
    validate_every: 0
    seed: 17
  validation: {holdout_fraction: 0.3, data_points: 8, contact_points: 6}
  tolerances: {ambient_pressure_pa: 101320.0, ambient_density_kg_m3: 1.225}
""",
        encoding="utf-8",
    )
    out = tmp_path / "run"
    code = cli_main([
        "train", "--config", str(config_path), "--max-loops", "1",
        "--output-dir", str(out),
    ])
    assert code == 0
    checkpoint = out / "last.pt"
    prediction = tmp_path / "prediction.npz"
    code = cli_main([
        "predict-autonomous", "--config", str(config_path),
        "--checkpoint", str(checkpoint), "--case", "tnt_50mm",
        "--t-end", "0.000036", "--n-times", "8", "--n-zeta", "8",
        "--output", str(prediction),
    ])
    assert code == 0
    with np.load(prediction, allow_pickle=False) as archive:
        assert str(archive["trajectory_source"]) == "predicted"
        assert "shock_radius" in archive.files
        assert np.all(np.asarray(archive["shock_radius"]) > 0.05)
        scope = json.loads(str(archive["prediction_data_scope"]))
        assert "target shock trajectory" in scope["not_loaded"]
    report = tmp_path / "evaluation.json"
    code = cli_main([
        "evaluate-autonomous", "--config", str(config_path),
        "--prediction", str(prediction), "--output", str(report),
        "--checkpoint", str(checkpoint),
    ])
    assert code == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["trajectory_source"] == "predicted"
    assert payload["shock_reference"] is None
    assert payload["pde_residuals"] is not None


def _joint_config(**overrides):
    values = dict(
        n_pde=8, n_ic=4, n_right=4, n_data=8, n_contact=6,
        loops=3, learning_rate=1.0e-3, shock_learning_rate=2.0e-3,
        log_every=0, checkpoint_every=0, validate_every=0, seed=11,
        validation_holdout_fraction=0.0, validation_data_points=0,
        validation_contact_points=0,
    )
    values.update(overrides)
    return TrainConfig(**values)


def _joint_trainer(tmp_path, case, *, config, shock_net):
    seed_everything(int(config.seed))
    contact = ContactNet(
        width=8, depth=1, time_reference_s=0.01,
        contact_output="bounded_rs",
    )
    air = AirNet(width=8, depth=1, time_reference_s=0.01)
    shock = _shock() if shock_net else None
    return AlternatingTrainer(
        cases=[case],
        contact_net=contact,
        air_net=air,
        shock_net=shock,
        config=config,
        output_dir=tmp_path,
        sampling_streams=SamplingStreams.from_seed(int(config.seed)),
    )


def test_joint_air_contact_losses_detach_the_predicted_shock(tmp_path):
    """The old air/contact losses must not update ShockNet."""
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    trainer = _joint_trainer(
        tmp_path / "joint", case,
        config=_joint_config(
            autonomous_shock=True, n_shock_data=4, training_mode="joint",
        ),
        shock_net=True,
    )
    trainer.opt_air.zero_grad(set_to_none=True)
    trainer.opt_contact.zero_grad(set_to_none=True)
    trainer.opt_shock.zero_grad(set_to_none=True)
    case_batch = trainer._batches()[0]
    flow, contact = trainer._joint_terms(
        case_batch[0], case_batch[1], lambda_pde=0.1, lambda_data=0.9,
    )
    (flow.total + contact.total).backward()
    assert all(
        parameter.grad is None for parameter in trainer.shock_net.parameters()
    )
    assert any(
        parameter.grad is not None
        for parameter in trainer.air_net.parameters()
    )
    assert any(
        parameter.grad is not None
        for parameter in trainer.contact_net.parameters()
    )


def test_unified_shock_loss_updates_air_contact_and_shock(tmp_path):
    """In the unified mode the shock loss is not detached from the fields."""
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    trainer = _joint_trainer(
        tmp_path / "joint", case,
        config=_joint_config(
            autonomous_shock=True, n_shock_data=4, training_mode="joint",
        ),
        shock_net=True,
    )
    for net in (trainer.air_net, trainer.contact_net, trainer.shock_net):
        for parameter in net.parameters():
            parameter.grad = None
    case_batch = trainer._batches()[0]
    terms = trainer.shock_stage_terms(
        case_batch[0], case_batch[1], detach_air_contact=False,
    )
    shock_total = combine_shock(
        ic=terms["shock_ic"], data=terms["shock_data"],
        rh=terms["rh"], pde=terms["pde"],
        ic_weight=1.0, data_weight=1.0, rh_weight=1.0, pde_weight=1.0,
    )
    shock_total.total.backward()
    for name, net in (
        ("AirNet", trainer.air_net),
        ("ContactNet", trainer.contact_net),
        ("ShockNet", trainer.shock_net),
    ):
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert grads, f"{name} received no shock-loss gradient"
        assert any(bool(g.abs().sum() > 0) for g in grads), (
            f"{name} shock-loss gradient is all zero"
        )
        assert all(bool(torch.isfinite(g).all()) for g in grads)


def test_unified_joint_step_records_three_components(tmp_path):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    trainer = _joint_trainer(
        tmp_path / "joint", case,
        config=_joint_config(
            autonomous_shock=True, n_shock_data=4, training_mode="joint",
        ),
        shock_net=True,
    )
    shock_before = [
        value.detach().clone() for value in trainer.shock_net.parameters()
    ]
    record = trainer.step()
    assert record["training_mode"] == "joint"
    assert record["unified_loss"] is True
    assert record["shock_stage_update"] == "applied"
    assert math.isclose(
        record["total_loss"],
        record["air_loss"] + record["contact_loss"] + record["shock_loss"],
        rel_tol=1.0e-12, abs_tol=1.0e-15,
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            shock_before, trainer.shock_net.parameters()
        )
    )


def test_old_joint_shock_requires_a_shock_data_budget():
    with pytest.raises(TrainingError, match="n_shock_data"):
        _joint_config(
            training_mode="joint", autonomous_shock=True, n_shock_data=0,
        )


def test_old_joint_shock_checkpoint_rejects_a_different_stage_mode(tmp_path):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    integrated = _joint_trainer(
        tmp_path / "integrated", case,
        config=_joint_config(
            autonomous_shock=True, n_shock_data=4,
            training_mode="joint",
        ),
        shock_net=True,
    )
    integrated.step()
    path = integrated.save(tmp_path / "old_joint_shock.pt")
    alternating = _joint_trainer(
        tmp_path / "alternating", case,
        config=_joint_config(
            autonomous_shock=True, n_shock_data=4,
            training_mode="alternating",
        ),
        shock_net=True,
    )
    with pytest.raises(TrainingError, match="training_mode"):
        alternating.load(path)


def test_joint_boundary_ic_terms_can_be_enabled(tmp_path):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    trainer = _joint_trainer(
        tmp_path / "joint", case,
        config=_joint_config(
            autonomous_shock=True, n_shock_data=4, training_mode="joint",
            air_ic_weight=1.0, contact_ic_weight=1.0,
        ),
        shock_net=True,
    )
    case_batch = trainer._batches()[0]
    flow, contact = trainer._joint_terms(
        case_batch[0], case_batch[1], lambda_pde=0.1, lambda_data=0.9,
    )
    assert flow.counts.get("ic", 0) > 0
    assert contact.counts.get("contact_ic", 0) > 0
    assert flow.parts.get("ic", 0.0) >= 0.0
    assert contact.parts.get("contact_ic", 0.0) >= 0.0


def test_evaluate_batch_reports_predicted_shock_error():
    """The report must use the supplied predicted branch, not measured R_s."""
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    batch = sample_case_batch(
        case, n_pde=0, n_ic=0, n_right=0, n_data=8, n_contact=8,
        n_shock_data=0,
    )
    contact = ContactNet(
        width=8, depth=1, time_reference_s=0.01,
        contact_output="bounded_rs",
    )
    air = AirNet(width=8, depth=1, time_reference_s=0.01)
    offset = 1.0e-3

    def shock_fn(t):
        radius, speed = case.shock_tensors(t.reshape(-1))
        return ShockFields(
            radius=(radius + offset).reshape(-1, 1),
            speed=speed.reshape(-1, 1),
            mach=torch.full_like(radius.reshape(-1, 1), 2.0),
        )

    report = evaluate_batch(
        case, batch, contact, air,
        settings=EvaluationSettings(
            min_air_field_coverage=0.0,
            min_contact_evaluable_coverage=0.0,
        ),
        shock_fn=shock_fn,
    )
    assert report["shock"]["shock_n"] > 0
    assert report["shock"]["shock_rmse_Rsep"] == pytest.approx(
        offset / float(case.length_scale), rel=1.0e-12
    )


def test_experiment_trainer_validation_passes_the_predicted_shock(monkeypatch):
    """Validation/model selection must not fall back to measured R_s."""
    from spherical_blast_pinn.contact_air import experiment_trainer as module

    captured = {}

    def fake_evaluate_batch(case, batch, contact, air, **kwargs):
        captured.update(kwargs)
        captured["case"] = case
        return {"fake": True}

    def fake_aggregate(reports, settings):
        assert reports == [{"fake": True}]
        return {
            "score": None, "evaluable": False, "qualified": False,
            "reason": "fake", "gate": None,
        }

    monkeypatch.setattr(module, "evaluate_batch", fake_evaluate_batch)
    monkeypatch.setattr(module, "aggregate_reports", fake_aggregate)

    trainer = object.__new__(module.ExperimentTrainer)
    case = SimpleNamespace(case_id="r050")
    trainer._validation = [SimpleNamespace(case_id="r050", batch=object())]
    trainer.validation_cases = [case]
    trainer.contact_net = object()
    trainer.air_net = object()
    trainer.shock_net = object()  # non-None: autonomous validation path
    trainer.evaluation_settings = EvaluationSettings()
    trainer._time_input = lambda _case: None
    trainer.last_validation_report = None

    result = trainer.evaluate()
    assert result["reason"] == "fake"
    assert captured["case"] is case
    assert callable(captured["shock_fn"])
    assert captured["time_input"] is None


def test_contact_ic_weight_can_decay_after_a_warmup(tmp_path):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    trainer = _joint_trainer(
        tmp_path / "decay", case,
        config=_joint_config(
            autonomous_shock=True, n_shock_data=4, training_mode="joint",
            contact_ic_weight=1.0, contact_ic_decay_start=100,
            contact_ic_decay_end=200, contact_ic_floor=0.1,
        ),
        shock_net=True,
    )
    trainer.loop = 0
    assert trainer._contact_ic_weight() == pytest.approx(1.0)
    trainer.loop = 100
    assert trainer._contact_ic_weight() == pytest.approx(1.0)
    trainer.loop = 150
    assert trainer._contact_ic_weight() == pytest.approx(0.55)
    trainer.loop = 200
    assert trainer._contact_ic_weight() == pytest.approx(0.1)
    trainer.loop = 500
    assert trainer._contact_ic_weight() == pytest.approx(0.1)


def test_contact_ic_decay_needs_both_endpoints():
    with pytest.raises(TrainingError, match="given together"):
        _config(contact_ic_weight=1.0, contact_ic_decay_start=100)
    with pytest.raises(TrainingError, match="0 <= start < end"):
        _config(
            contact_ic_weight=1.0,
            contact_ic_decay_start=200,
            contact_ic_decay_end=100,
        )


def test_contact_smooth_term_can_be_enabled(tmp_path):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=800)
    trainer = _joint_trainer(
        tmp_path / "smooth", case,
        config=_joint_config(
            autonomous_shock=True, n_shock_data=4, training_mode="joint",
            contact_smooth_weight=1.0, contact_smooth_points=32,
        ),
        shock_net=True,
    )
    trainer.opt_air.zero_grad(set_to_none=True)
    trainer.opt_contact.zero_grad(set_to_none=True)
    trainer.opt_shock.zero_grad(set_to_none=True)
    case_batch = trainer._batches()[0]
    flow, contact = trainer._joint_terms(
        case_batch[0], case_batch[1], lambda_pde=0.1, lambda_data=0.9,
    )
    assert contact.counts.get("contact_smooth") == 32
    assert contact.parts.get("contact_smooth", -1.0) >= 0.0
    assert contact.parts.get("contact_smooth_weight") == pytest.approx(1.0)
    stage_terms = trainer.contact_stage_terms(case_batch[0], case_batch[1])
    stage_contact = trainer._combine_contact_plan(
        terms=stage_terms, lambda_pde=0.1, lambda_data=0.9,
    )
    assert stage_contact.counts.get("contact_smooth") == 32
    assert stage_contact.parts.get("contact_smooth_weight") == pytest.approx(
        1.0
    )
    (flow.total + contact.total).backward()
    assert all(
        parameter.grad is None for parameter in trainer.shock_net.parameters()
    )
