"""Joint configuration and gradient paths, using synthetic data only."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from spherical_blast_pinn.contact_air import cli
from spherical_blast_pinn.contact_air.testing import synthetic_case_for
from spherical_blast_pinn.contact_air.trainer import (
    AlternatingTrainer, TermPlan, TrainingError, seed_everything,
)


def _joint(tmp_path, mode="full", **overrides):
    path = Path(__file__).resolve().parents[1] / "configs/contact_air/r50_joint.yaml"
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


def test_full_joint_shares_one_pde_and_keeps_other_flow_terms_isolated(tmp_path):
    trainer = _joint(tmp_path, joint_pde_paths="shared")
    case, batch = trainer._batches()[0]
    flow, contact = trainer._joint_terms(case, batch, lambda_pde=0.4, lambda_data=0.6)
    baseline, _ = trainer._joint_terms(case, batch, lambda_pde=0, lambda_data=0.6)
    residual = sum(flow.parts[f"pde_{key}_normalised"] for key in ("mass", "momentum", "energy"))
    assert float((flow.total - baseline.total).detach()) == pytest.approx(0.4 * residual)
    assert contact.total.item() == pytest.approx(
        contact.parts["contact_data"] + contact.parts["contact_ic"]
    )
    assert _gradient(baseline.total, trainer.contact_net).count_nonzero() == 0
    for net in (trainer.air_net, trainer.contact_net):
        grad = _gradient(flow.total - baseline.total, net)
        assert torch.isfinite(grad).all() and grad.count_nonzero() > 0


def test_r50_contact_losses_use_charge_radius_without_moving_initial_target(tmp_path):
    trainer = _joint(tmp_path, "no_pde")
    case, batch = trainer._batches()[0]
<<<<<<< HEAD
=======
    assert trainer.config.contact_normalization == "charge_radius"
    assert trainer.config.contact_loss_shape == "quadratic"
    assert trainer.config.contact_loss_beta == pytest.approx(1.0)
    assert trainer.config.contact_ic_normalization == "charge_radius"
>>>>>>> 69cccb22a6a0653b2c85fbe8c4d01b8580229581
    _, terms = trainer._joint_terms(case, batch, lambda_pde=0.0, lambda_data=1.0)

    def radius(times):
        t = times.reshape(-1, 1)
        return trainer.contact_net(
            t, *trainer._contact_inputs(case, t), trainer._closures[case.case_id],
            time_input=case.time_input, create_graph=False,
        ).radius.detach().flatten()

    r0 = case.charge_radius_m
    target = case.precursor["Rc0"]
    assert r0 != pytest.approx(target) and r0 != pytest.approx(case.length_scale)
    initial = radius(batch.t_contact.new_full((1,), case.t0)).item()
    assert terms.parts["contact_ic"] == pytest.approx(((initial - target) / r0) ** 2)
    pred = radius(batch.t_contact)
    distance = ((batch.low_contact.flatten() - pred).relu()
                + (pred - batch.up_contact.flatten()).relu())
    assert distance.max() > 0
    assert terms.parts["contact_data"] == pytest.approx((distance / r0).square().mean().item())
<<<<<<< HEAD
=======


def test_r50_refuses_legacy_contact_ic_scale_on_resume(tmp_path):
    old = _joint(tmp_path, contact_ic_normalization="separation_radius")
    path = old.save(tmp_path / "old_scale.pt")
    payload = torch.load(path, weights_only=False)
    del payload["config"]["contact_ic_normalization"]
    torch.save(payload, path)
    old.load(path)
    with pytest.raises(TrainingError, match="contact_ic_normalization"):
        _joint(tmp_path).load(path)


def test_initial_position_is_independent_of_interval_data_and_pde(tmp_path):
    trainer = _joint(tmp_path, "no_pde", contact_data_weight=0.0)
    case, batch = trainer._batches()[0]
    flow, contact = trainer._joint_terms(case, batch, lambda_pde=0.4, lambda_data=0.6)
    assert "pde_points" not in flow.counts
    assert contact.counts["contact_ic"] == 1
    assert contact.total.item() == pytest.approx(contact.parts["contact_ic"])
    grad = _gradient(contact.total, trainer.contact_net)
    assert torch.isfinite(grad).all() and grad.count_nonzero() > 0
    assert all(g is None for g in torch.autograd.grad(
        flow.total, tuple(trainer.contact_net.parameters()), allow_unused=True
    ))
>>>>>>> 69cccb22a6a0653b2c85fbe8c4d01b8580229581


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


def test_r50_frame_split_and_ordinary_train_entry(tmp_path, monkeypatch):
    import json
    import numpy as np
    from spherical_blast_pinn.contact_air import experiment_cli as runner, experiments as ex
    from spherical_blast_pinn.contact_air.data import save_case

    root = Path(__file__).resolve().parents[1]
    config = cli.load_config(root / "configs/contact_air/r50_joint.yaml")
    section = config.values["contact_air"]
    settings = ex.SplitSettings.from_mapping(section["experiments"])
    assert settings.as_dict()["fractions"] == {"train": 0.7, "validation": 0.15, "test": 0.15}
    assert section["experiments"]["split_on_train"]
    split = ex.build_frame_split(np.arange(983), settings)
    assert split["frame_counts"] == {"train": 683, "validation": 150, "test": 150}
    assert split["block_counts"] == {"train": 69, "validation": 15, "test": 15}

    # Supply an in-memory fixture at the case-loader seam. Production runs
    # still reject synthetic data in the controlled experiment CLI.
    case = synthetic_case_for(0.05, case_id="r50_full", n_frames=41, n_radial=1600)
    cache = tmp_path / "fixture.npz"
    save_case(case, cache)
    monkeypatch.setattr(runner, "_load_cases", lambda *a, **kw: [case])
    section["cases"][0]["cache"] = str(cache)
    section["experiments"].update(block_frames=1, validation_max_points_per_case=32,
                                   test_max_points_per_case=32)
    section["training"].update(loops=2, first_stage_loops=1, validate_every=1)
    section["sampling"].update(n_pde=8, n_ic=4, n_right=4, n_data=32, n_contact=50)
    path = config.save(tmp_path / "split.yaml")
    run = tmp_path / "run"
    train = ["train", "--config", str(path), "--output-dir", str(run)]
    assert cli.main(train) == 0
    manifest_path = run / "split/split_manifest.npz"
    manifest = ex.load_manifest(manifest_path)
    def read(name):
        return json.loads((run / name).read_text(encoding="utf-8"))
    times = case.contact.times[manifest.case_array(case.case_id, "contact_train")]
    stats = read("run_metadata.json")["time_statistics"]
    assert stats == pytest.approx({
        "n_frames": times.size, "ddof": 0, "mean_s": times.mean(), "std_s": times.std(),
    })
    assert times.size < case.contact.times.size
    contact, air = cli._networks(section)
    cli._load_checkpoint(run / "last.pt", contact, air)
    assert air.field_normalization == "zscore"
    rows = manifest.case_array(case.case_id, "air_budget_rows::" + ex.budget_key(1.0))
    field_stats = read("run_metadata.json")["field_statistics"]
    for i, (key, attr) in enumerate((("rho", "density"), ("u", "velocity"), ("p", "pressure"))):
        valid = getattr(case.observations, "valid_" + attr)[rows]
        values = getattr(case.observations, attr)[rows[valid]]
        assert field_stats[key] == pytest.approx({
            "mean": values.mean(), "std": values.std(), "n": values.size, "ddof": 0,
        })
        np.testing.assert_allclose(
            air.field_stats[i].detach().cpu().numpy(),
            [values.mean(), values.std()],
        )
    t = torch.tensor(times, dtype=torch.float64, requires_grad=True)
    for net in (contact, air):
        assert net.time_input_mode == "zscore"
        net_t = t.detach().to(
            next(net.parameters()).device
        ).clone().requires_grad_(True)
        scaled = net.scaled_time(net_t, case.time_input)
        torch.testing.assert_close(
            scaled, (net_t - times.mean()) / times.std()
        )
        assert scaled.mean().item() == pytest.approx(0, abs=1e-12)
        assert scaled.std(unbiased=False).item() == pytest.approx(1)
        derivative, = torch.autograd.grad(scaled.sum(), net_t)
        torch.testing.assert_close(
            derivative, torch.full_like(net_t, 1 / times.std())
        )
    metadata = read("run_metadata.json")
<<<<<<< HEAD
    normalization = metadata["data_accounting"]["normalisation"]
    assert normalization["air_fields"] == normalization["time_input"] == "zscore"
    assert normalization["contact_interval"] == "charge_radius_quadratic"
    assert normalization["contact_ic"] == "charge_radius_theory"
=======
    assert metadata["contact_normalization"] == "charge_radius"
    assert metadata["contact_ic_normalization"] == "charge_radius"
    assert metadata["contact_loss_shape"] == "quadratic"
    assert metadata["contact_loss_beta"] == pytest.approx(1.0)
    normalization = metadata["data_accounting"]["normalisation"]
    assert normalization["air_fields"] == normalization["time_input"] == "zscore"
    assert normalization["contact_interval"] == "charge_radius"
    assert normalization["contact_ic"] == "charge_radius"
>>>>>>> 69cccb22a6a0653b2c85fbe8c4d01b8580229581
    assert not metadata["data_accounting"]["air_labels"]["initial_observations_in_pool"]
    validation_history = [
        json.loads(line)
        for line in (run / "validation_history.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    assert [record["loop"] for record in validation_history] == [1]
    assert all(record["qualified"] for record in validation_history)
    assert all(record["cases"] for record in validation_history)
    assert read("run_status.json")["state"] == "paused"
    assert not (run / "validation_final_epoch.json").exists()
    assert not (run / "test_final_epoch.json").exists()
    test = ["evaluate-split", "--config", str(path), "--manifest", str(manifest_path),
            "--experiment-dir", str(run), "--split", "test", "--protocol", "final_epoch"]
    assert cli.main(test) != 0
    assert cli.main(train + ["--resume", str(run / "last.pt")]) == 0
    assert read("run_status.json")["state"] == "completed"
    validation_history = [
        json.loads(line)
        for line in (run / "validation_history.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    assert [record["loop"] for record in validation_history] == [1, 2]
    assert read("run_metadata.json")["manifest_digest"] == manifest.metadata["manifest_digest"]
    assert not (run / "test_final_epoch.json").exists()
    access = read("label_access.json")
    assert access["visited_unique_air_rows"] == access["visited_budget_rows"]
    assert access["visited_common_initial_rows"] == 0
    assert access["visited_contact_frames"] == access["allowed_contact_frames"]
    assert read("run_metadata.json")["term_plan"]["contact_stage"]["interface"] == "not_computed"
    assert cli.main(test) == 0
    assert cli.main(test[:-2]) == 0
    assert read("test_final_epoch.json")["split"] == "test"
    # The table builder must accept the real final report and reject stale
    # reports, even when the file is still stored under the expected name.
    from scripts import build_experiment_results as results

    identity = read("experiment_identity.json")
    spec = dict(identity["core"], target_loops=2)
    report_path = run / "test_final_epoch.json"
    report = read(report_path.name)

    def check():
        return results._checked_report(
            report_path, "test", spec, {}, manifest, identity, run,
        )

    assert check()["checkpoint_loop"] == 2
    for key, bad in (
        ("checkpoint_loop", 1), ("evaluation_protocol", "other"),
        ("experiment_id", "other"), ("manifest_digest", "other"),
        ("split", "validation"), ("checkpoint_role", "intermediate"),
        ("evaluation_rows", 0), ("checkpoint_sha256", "other"),
    ):
        report_path.write_text(json.dumps({**report, key: bad}), encoding="utf-8")
        with pytest.raises(ValueError):
            check()
    report_path.write_text(json.dumps(report), encoding="utf-8")
    checkpoint_path = run / "last.pt"
    original = checkpoint_path.read_bytes()
    checkpoint_path.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="checkpoint content changed"):
        check()
    checkpoint_path.write_bytes(original)
    # Refusing a backwards resume must leave the completed run intact.
    protected = ["run_status.json", "run_overrides.json", "last.pt", "train_log.jsonl"]
    before = {name: (run / name).read_bytes() for name in protected}
    assert cli.main(train + ["--resume", str(run / "last.pt"), "--max-loops", "1"]) != 0
    assert before == {name: (run / name).read_bytes() for name in protected}


def test_main_joint_direct_time_and_cosine_weights():
    from spherical_blast_pinn.contact_air.losses import schedule_weights

    path = Path(__file__).resolve().parents[1] / "configs/contact_air/r50_joint.yaml"
    section = cli._section(cli.load_config(path))
    config = cli._train_config(section, loops=None)
    contact, _ = cli._networks(section)
    assert contact.net[0].in_features == 1
    assert contact.describe()["contact_output"] == "shifted_positive_softplus"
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
