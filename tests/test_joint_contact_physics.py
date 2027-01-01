"""Joint configuration and gradient paths, using synthetic data only."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from spherical_blast_pinn.contact_air import cli
from spherical_blast_pinn.contact_air.testing import synthetic_case_for
from spherical_blast_pinn.contact_air.trainer import (
    AlternatingTrainer, TermPlan, TrainConfig, TrainingError, seed_everything,
)


def _joint(tmp_path, mode="full", **overrides):
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/r50_legacy.yaml"
    section = cli._section(cli.load_config(path))
    config = cli._train_config(section, loops=2)
    assert config.training_mode == "joint" and config.joint_contact_physics
    config = replace(config, n_pde=8, n_data=16, n_contact=6, n_ic=4, n_right=4)
    seed_everything(11)
    contact, air = cli._networks(section)
    return AlternatingTrainer(
        cases=[synthetic_case_for(0.05, case_id="fixture", n_frames=11, n_radial=1600)],
        contact_net=contact, air_net=air, config=replace(config, **overrides),
        output_dir=tmp_path, term_plan=TermPlan.for_mode(mode),
    )


def _gradient(loss, net):
    gradients = torch.autograd.grad(
        loss, tuple(net.parameters()), allow_unused=True, retain_graph=True
    )
    return torch.cat([g.flatten() for g in gradients if g is not None])


def test_joint_initial_condition_weights_scale_actual_losses_and_logs(tmp_path):
    trainer = _joint(
        tmp_path,
        air_ic_weight=0.1,
        contact_ic_weight=0.2,
    )
    record = trainer.joint_step()
    assert record["effective_weights"]["air_ic"] == pytest.approx(0.1)
    assert record["effective_weights"]["contact_ic"] == pytest.approx(0.2)
    assert record["term_contributions"]["air"]["ic"] == pytest.approx(
        0.1 * record["air_parts"]["ic"]
    )
    assert record["term_contributions"]["contact"]["ic"] == pytest.approx(
        0.2 * record["contact_parts"]["contact_ic"]
    )


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_initial_condition_weights_must_be_finite_and_nonnegative(value):
    with pytest.raises(TrainingError, match="initial-condition weight"):
        TrainConfig(air_ic_weight=value)
    with pytest.raises(TrainingError, match="initial-condition weight"):
        TrainConfig(contact_ic_weight=value)


def test_full_joint_shares_one_pde_and_keeps_other_flow_terms_isolated(tmp_path):
    trainer = _joint(tmp_path, joint_pde_paths="shared")
    case, batch = trainer._batches()[0]
    flow, contact = trainer._joint_terms(case, batch, lambda_pde=0.4, lambda_data=0.6)
    baseline, _ = trainer._joint_terms(case, batch, lambda_pde=0, lambda_data=0.6)
    residual = sum(flow.parts[f"pde_{key}_normalised"] for key in ("mass", "momentum", "energy"))
    assert float((flow.total - baseline.total).detach()) == pytest.approx(0.4 * residual)
    assert contact.total.item() == pytest.approx(
        contact.parts["contact_data"] * 0.6
        + contact.parts["contact_ic"]
    )
    assert _gradient(baseline.total, trainer.contact_net).count_nonzero() == 0
    for net in (trainer.air_net, trainer.contact_net):
        grad = _gradient(flow.total - baseline.total, net)
        assert torch.isfinite(grad).all() and grad.count_nonzero() > 0


def test_r50_contact_losses_use_charge_radius_without_moving_initial_target(tmp_path):
    trainer = _joint(tmp_path, "no_pde")
    case, batch = trainer._batches()[0]
    _, terms = trainer._joint_terms(case, batch, lambda_pde=0.0, lambda_data=1.0)

    def radius(times):
        t = times.reshape(-1, 1)
        return trainer.contact_net(
            t, *trainer._contact_inputs(case, t), trainer._closures[case.case_id],
            time_input=case.time_input, create_graph=False,
        ).radius.detach().flatten()

    r0 = case.charge_radius_m
    target = case.precursor["Rc0"]
    assert r0 != pytest.approx(target)
    assert case.length_scale == pytest.approx(r0)
    initial = radius(batch.t_contact.new_full((1,), case.t0)).item()
    assert terms.parts["contact_ic"] == pytest.approx(((initial - target) / r0) ** 2)
    pred = radius(batch.t_contact)
    distance = ((batch.low_contact.flatten() - pred).relu()
                + (pred - batch.up_contact.flatten()).relu())
    assert distance.max() > 0
    assert terms.parts["contact_data"] == pytest.approx((distance / r0).square().mean().item())


@pytest.mark.parametrize("mode,physics", [("data_only", "full"), ("full", "data_only")])
def test_joint_data_only_has_no_physics(tmp_path, mode, physics):
    record = _joint(tmp_path, mode, physics_terms=physics).step()
    assert not record["shared_pde"]
    assert not record["air_ic_active"] and "ic" not in record["air_parts"]
    assert "contact_ic" not in record["contact_parts"]
    assert "air.pde_points" not in record["counts"]


def test_joint_checkpoint_preserves_objective_and_rejects_mismatch(tmp_path):
    trainer = _joint(tmp_path)
    record = trainer.step()
    assert not record["shared_pde"] and record["counts"]["contact.contact_ic"] == 1
    assert record["total_loss"] == pytest.approx(record["air_loss"] + record["contact_loss"])
    path = trainer.save(tmp_path / "joint.pt")
    resumed = _joint(tmp_path)
    resumed.load(path)
    assert resumed.step()["total_loss"] == pytest.approx(trainer.step()["total_loss"])
    old = _joint(tmp_path, joint_pde_paths="shared")
    with pytest.raises(TrainingError, match="joint_pde_paths"):
        old.load(path)
    legacy = torch.load(path, weights_only=False)
    del legacy["config"]["joint_contact_physics"]
    torch.save(legacy, path)
    with pytest.raises(TrainingError, match="joint_contact_physics"):
        resumed.load(path)


def test_joint_air_ic_matches_precursor_and_only_updates_air(tmp_path):
    trainer = _joint(tmp_path)
    assert trainer.config.joint_air_ic_source == "precursor"
    case, batch = trainer._batches()[0]
    assert batch.t_data.numel() == trainer.config.n_data
    assert torch.all(batch.t_data > case.t0)
    assert torch.all(batch.t_ic == case.t0)
    flow, _ = trainer._joint_terms(case, batch, lambda_pde=0.4, lambda_data=0.6)
    # Same networks and same batch. Only the independent IC term changes.
    trainer.config = replace(trainer.config, joint_air_ic_source="observations")
    baseline, _ = trainer._joint_terms(case, batch, lambda_pde=0.4, lambda_data=0.6)
    assert "ic" not in baseline.parts
    assert flow.counts["ic"] == trainer.config.n_ic
    fields = trainer.air_net(
        batch.zeta_ic[:, None], batch.t_ic[:, None], trainer._scales[case.case_id],
        time_input=case.time_input,
    )
    expected = sum(
        ((pred / case.precursor[key] - 1) ** 2).mean()
        for pred, key in ((fields.density, "rho_a_sep"), (fields.velocity, "u_a_sep"),
                          (fields.pressure, "p_a_sep"))
    )
    delta = flow.total - baseline.total
    assert delta.item() == pytest.approx(expected.item())
    assert flow.parts["ic"] == pytest.approx(expected.item())
    grad = _gradient(delta, trainer.air_net)
    assert torch.isfinite(grad).all() and grad.count_nonzero() > 0
    torch.testing.assert_close(grad, _gradient(expected, trainer.air_net))
    assert all(g is None for g in torch.autograd.grad(
        delta, tuple(trainer.contact_net.parameters()), allow_unused=True
    ))


def test_air_ic_source_checkpoint_and_first_frame_sampling(tmp_path):
    trainer = _joint(tmp_path)
    record = trainer.step()
    assert record["air_ic_active"] and record["air_parts"]["ic"] > 0
    assert record["counts"]["air.ic"] == trainer.config.n_ic
    old = _joint(tmp_path, joint_air_ic_source="observations")
    case, batch = old._batches()[0]
    assert batch.t_data.numel() == old.config.n_data + old.config.n_ic
    assert (batch.t_data == case.t0).sum() >= old.config.n_ic
    path = old.save(tmp_path / "legacy.pt")
    payload = torch.load(path, weights_only=False)
    del payload["config"]["joint_air_ic_source"]
    torch.save(payload, path)
    old.load(path)
    with pytest.raises(TrainingError, match="joint_air_ic_source"):
        trainer.load(path)


def test_joint_air_ic_cannot_silently_disappear(tmp_path):
    with pytest.raises(TrainingError, match="n_ic"):
        _joint(tmp_path, n_ic=0).step()
    with pytest.raises(TrainingError, match="joint_air_ic_source"):
        _joint(tmp_path, joint_air_ic_source="invalid")


def test_separate_paths_isolate_both_networks_without_doubling_gradients(tmp_path):
    trainer = _joint(tmp_path)
    assert trainer.config.joint_pde_paths == "separate"
    case, batch = trainer._batches()[0]
    def terms(weight):
        return trainer._joint_terms(case, batch, lambda_pde=weight, lambda_data=0.6)
    air, contact = terms(0.4)
    air0, contact0 = terms(0.0)
    for loss, zero, target, other in (
        (air, air0, trainer.air_net, trainer.contact_net),
        (contact, contact0, trainer.contact_net, trainer.air_net),
    ):
        assert loss.counts["pde_points"] == batch.n_pde
        assert all(g is None for g in torch.autograd.grad(
            loss.total, tuple(other.parameters()), allow_unused=True, retain_graph=True
        ))
        grad = _gradient(loss.total - zero.total, target)
        assert torch.isfinite(grad).all() and grad.count_nonzero() > 0
    trainer.config = replace(trainer.config, joint_pde_paths="shared")
    shared_air, shared_contact = terms(0.4)
    for net, local in ((trainer.air_net, air), (trainer.contact_net, contact)):
        torch.testing.assert_close(
            _gradient(local.total, net),
            _gradient(shared_air.total + shared_contact.total, net),
        )


def test_ordinary_r50_train_is_not_a_controlled_matrix_entry():
    root = Path(__file__).resolve().parents[1]
    section = cli.load_config(
        root / "tests/fixtures/r50_legacy.yaml"
    ).values["contact_air"]
    assert "experiments" not in section
    controlled = cli.load_config(
        root / "configs/contact_air/experiments/controlled.yaml"
    ).values["contact_air"]
    assert controlled["experiments"]["protocol"] == "controlled_fixed_physical_v4"
    assert controlled["training"]["loops"] == 6600


def test_main_joint_direct_time_and_cosine_weights():
    from spherical_blast_pinn.contact_air.losses import schedule_weights

    path = Path(__file__).resolve().parents[1] / "tests/fixtures/r50_legacy.yaml"
    section = cli._section(cli.load_config(path))
    config = cli._train_config(section, loops=None)
    contact, _ = cli._networks(section)
    assert contact.net[0].in_features == 1
    assert contact.describe()["contact_output"] == "bounded_rs"
    # schedule_weights returns (PDE, data). The second stage holds the endpoint.
    horizon = config.n_schedule
    assert 0 < horizon <= config.loops
    assert schedule_weights(0, horizon) == pytest.approx((0.1, 0.9))
    assert schedule_weights(horizon / 2, horizon) == pytest.approx((0.4, 0.6))
    assert schedule_weights(horizon, horizon) == pytest.approx((0.7, 0.3))
    assert schedule_weights(config.loops, horizon) == pytest.approx((0.7, 0.3))


def test_zscore_rejects_missing_or_inconsistent_statistics(tmp_path):
    from spherical_blast_pinn.contact_air.models import AirNet, ModelError

    with pytest.raises(ModelError, match="training time statistics"):
        AirNet(time_input_mode="zscore").scaled_time(torch.zeros(1))
    trainer = _joint(tmp_path)
    path = trainer.save(tmp_path / "invalid.pt")
    payload = torch.load(path, weights_only=False)
    payload["air_net"]["time_stats"][0] += 1
    torch.save(payload, path)
    with pytest.raises(cli.CommandError, match="time statistics"):
        cli._load_checkpoint(path, trainer.contact_net, trainer.air_net)
    with pytest.raises(TrainingError, match="time statistics"):
        trainer.load(path)


def test_field_zscore_keeps_masks_and_excludes_unused_initial_labels():
    import numpy as np
    from spherical_blast_pinn.contact_air.trainer import _training_field_statistics

    case = synthetic_case_for(0.05, case_id="fixture", n_frames=11, n_radial=1600)
    obs = case.observations
    obs.valid_density[::3] = False
    obs.density[~obs.valid_density] = np.nan
    stats = _training_field_statistics([case], include_initial=False)
    for key, attr in (("rho", "density"), ("u", "velocity"), ("p", "pressure")):
        mask = (obs.time > case.t0) & (obs.time <= case.t_end) & getattr(obs, "valid_" + attr)
        values = getattr(obs, attr)[mask]
        assert stats[key]["n"] == values.size
        z = (values - stats[key]["mean"]) / stats[key]["std"]
        assert z.mean() == pytest.approx(0, abs=1e-12)
        assert z.std() == pytest.approx(1)
    obs.pressure[:] = 1.0
    with pytest.raises(TrainingError, match="standard deviation for p"):
        _training_field_statistics([case], include_initial=False)


def test_field_zscore_decoding_and_data_loss(tmp_path):
    from spherical_blast_pinn.contact_air.losses import air_data_loss, data_coordinates

    trainer = _joint(tmp_path)
    case, batch = trainer._batches()[0]
    air = trainer.air_net
    scales = trainer._scales[case.case_id]
    zero = torch.zeros(
        (1, 1), dtype=torch.float64,
        device=air.field_stats.device,
    )
    fields = air._decode(zero, zero, zero, scales)
    for i, value in enumerate((fields.density, fields.velocity, fields.pressure)):
        torch.testing.assert_close(value.squeeze(), air.field_stats[i, 0])
    t = batch.t_data.reshape(-1, 1)
    contact = trainer.contact_net(
        t, *trainer._contact_inputs(case, batch.t_data), trainer._closures[case.case_id],
        time_input=case.time_input, create_graph=False,
    )
    zeta, inside, _ = data_coordinates(
        radius=batch.radius_data, t=batch.t_data, contact=contact, case=case,
    )
    fields = air(zeta, t, scales, time_input=case.time_input)
    frozen = air.forward_functional(zeta, t, scales, time_input=case.time_input)
    loss = air_data_loss(air, batch, case, scales, contact, pressure_loss="linear")
    for i, (key, attr) in enumerate((("rho", "density"), ("u", "velocity"), ("p", "pressure"))):
        pred = getattr(fields, attr)
        torch.testing.assert_close(pred, getattr(frozen, attr))
        mask = inside.flatten() & getattr(batch, "valid_" + key).flatten()
        target = getattr(batch, key + "_data").flatten()[mask]
        mean, std = air.field_stats[i]
        err = (pred.flatten()[mask] - mean) / std - (target - mean) / std
        assert loss.parts["data_" + key] == pytest.approx(err.square().mean().item())
    assert (fields.density > 0).all() and (fields.pressure > 0).all()
    assert trainer.config.pressure_data_loss == "linear"
    flow, _ = trainer._joint_terms(case, batch, lambda_pde=0.4, lambda_data=0.6)
    assert flow.parts["data_p"] == pytest.approx(loss.parts["data_p"])
    log_loss = air_data_loss(air, batch, case, scales, contact, pressure_loss="log")
    assert flow.parts["data_p"] != pytest.approx(log_loss.parts["data_p"])
    mask = inside.flatten() & batch.valid_p.flatten()
    err = (fields.pressure.flatten()[mask].clamp_min(1).log()
           - batch.p_data.flatten()[mask].clamp_min(case.ambient_pressure).log())
    assert log_loss.parts["data_p"] == pytest.approx(err.square().mean().item())


def test_field_zscore_rejects_corrupt_statistics(tmp_path):
    trainer = _joint(tmp_path)
    path = trainer.save(tmp_path / "bad_field.pt")
    payload = torch.load(path, weights_only=False)
    payload["air_net"]["field_stats"][2, 1] = 0
    torch.save(payload, path)
    with pytest.raises(cli.CommandError, match="field statistics"):
        cli._load_checkpoint(path, trainer.contact_net, trainer.air_net)
    with pytest.raises(TrainingError, match="field statistics"):
        trainer.load(path)


def test_r50_mse_refuses_log_pressure_resume(tmp_path):
    legacy = _joint(tmp_path, pressure_data_loss="log")
    path = legacy.save(tmp_path / "log_pressure.pt")
    with pytest.raises(TrainingError, match="pressure_data_loss"):
        _joint(tmp_path).load(path)


@pytest.mark.parametrize("limit", [1, 3])
def test_contact_frame_limit_includes_first_without_overflow(tmp_path, limit):
    trainer = _joint(tmp_path)
    trainer.config = replace(trainer.config, n_contact=limit)
    for _ in range(12):
        case, batch = trainer._batches()[0]
        assert batch.t_contact.numel() == limit
        assert batch.t_contact.unique().numel() == limit
        assert batch.t_contact.min().item() == pytest.approx(case.t0)
