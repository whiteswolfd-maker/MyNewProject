"""Controlled-experiment contracts: fixed split, pools, modes and resume.

All cases here are small synthetic engineering fixtures.  They prove the
mechanics of disjointness, nesting, parity, disabled-term skipping, fixed
evaluation and resume identity; they are not TNT accuracy results.
"""
from __future__ import annotations

import argparse
import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from spherical_blast_pinn.contact_air import experiment_trainer as et
from spherical_blast_pinn.contact_air import experiments as ex
from spherical_blast_pinn.contact_air import trainer as trainer_module
from spherical_blast_pinn.contact_air.data import save_case
from spherical_blast_pinn.contact_air import experiment_cli
from spherical_blast_pinn.contact_air.experiment_eval import (
    EvaluationSettings,
    _frame_mean_relative_l2,
    evaluate_batch,
    report_coverage_status,
    selection_from_report,
)
from spherical_blast_pinn.contact_air.experiment_trainer import ExperimentTrainer
from spherical_blast_pinn.contact_air.models import (
    AirFields,
    AirNet,
    ContactNet,
    ModelError,
)
from spherical_blast_pinn.contact_air.sampling import (
    SamplingStreams,
    sample_case_batch,
)
from spherical_blast_pinn.contact_air.testing import synthetic_case_for
from spherical_blast_pinn.contact_air.trainer import (
    AlternatingTrainer,
    TermPlan,
    TrainConfig,
    TrainingError,
    ValidationSample,
    seed_everything,
)


ROOT = Path(__file__).resolve().parent.parent


def _settings(**overrides) -> ex.SplitSettings:
    values = dict(
        split_seed=11,
        subset_seed=12,
        validation_seed=13,
        test_seed=14,
        diagnostic_seed=15,
        block_frames=1,
        min_candidate_frames=6,
        validation_max_points_per_case=40,
        test_max_points_per_case=40,
    )
    values.update(overrides)
    return ex.SplitSettings(**values)


def _setup(
    tmp_path: Path, *, n_frames: int = 21, n_radial: int = 400,
    **settings_overrides,
):
    case = synthetic_case_for(
        0.05, case_id="tnt_50mm", n_frames=n_frames, n_radial=n_radial
    )
    cache = tmp_path / "cache.npz"
    save_case(case, cache)
    settings = _settings(**settings_overrides)
    code = ex.code_fingerprint(ROOT)
    manifest = ex.build_manifest(
        [case], settings,
        cache_paths={"tnt_50mm": str(cache)},
        config={"sha256": "test-config"},
        code=code,
        repo_root=ROOT,
    )
    return case, cache, settings, manifest, code


def _pooled(case, manifest, *, budget=0.10, gap=False):
    return ex.training_case(case, manifest, budget=budget, gap=gap)


def _fixed_validation(case, manifest):
    return ex.make_fixed_batch(
        case,
        manifest.case_array(case.case_id, "air_validation_eval_rows"),
        manifest.case_array(case.case_id, "contact_validation"),
    )


def _identity(
    *, case, cache, settings, manifest, mode, budget, train_seed,
    loops, init_seed, sampling_seed, gap=False, tag="x",
):
    seed_everything(init_seed)
    contact = ContactNet(width=8, depth=1, time_input_mode="legacy")
    air = AirNet(width=8, depth=1, time_input_mode="legacy")
    config = TrainConfig(
        n_pde=8, n_ic=4, n_right=4, n_data=8, n_contact=6,
        loops=loops, learning_rate=1.0e-3, log_every=0,
        checkpoint_every=0, validate_every=0, seed=sampling_seed,
        validation_holdout_fraction=0.0, validation_data_points=0,
        validation_contact_points=0,
    )
    init_sha = ex.parameter_fingerprint({"contact": contact, "air": air})
    signature = ex.training_signature(
        config, networks={"contact": contact, "air": air},
        time_input={"mode": "legacy"},
    )
    identity = ex.build_identity(
        experiment=f"test-{tag}", case_id=case.case_id,
        cache_sha256=ex.file_sha256(cache),
        manifest_digest=manifest.metadata["manifest_digest"],
        mode=mode, budget=budget, train_seed=train_seed,
        init_seed=init_seed, sampling_seed=sampling_seed,
        settings=settings, signature=signature,
        term_plan=TermPlan.for_mode(mode).as_dict(),
        initial_parameter_sha256=init_sha,
        loops=loops, gap=gap, code=ex.code_fingerprint(ROOT),
        config_sha256="test-config", config_path="test",
    )
    return contact, air, config, identity, init_sha


def _trainer(
    tmp_path, *, case, cache, settings, manifest, mode, budget=0.10,
    train_seed=7, loops=2, init_seed=7, sampling_seed=7, gap=False,
    evaluation=None, validate_every=0, log_every=0,
):
    contact, air, config, identity, init_sha = _identity(
        case=case, cache=cache, settings=settings, manifest=manifest,
        mode=mode, budget=budget, train_seed=train_seed, loops=loops,
        init_seed=init_seed, sampling_seed=sampling_seed, gap=gap,
        tag=f"{mode}-{budget}-{train_seed}",
    )
    config.log_every = log_every
    config.validate_every = validate_every
    train_case = _pooled(case, manifest, budget=budget, gap=gap)
    val_case = ex.validation_case(case)
    val_batch = _fixed_validation(case, manifest)
    masks = {
        "rho": case.observations.valid_density,
        "u": case.observations.valid_velocity,
        "p": case.observations.valid_pressure,
    }
    tracker = ex.LabelAccessTracker(
        case.case_id, case.observations.size, case.contact.times.size,
        valid_masks=masks,
    )
    trainer = ExperimentTrainer(
        identity=identity,
        initial_parameter_sha256=init_sha,
        evaluation_settings=evaluation or EvaluationSettings(),
        access_tracker=tracker,
        term_plan=TermPlan.for_mode(mode),
        sampling_streams=SamplingStreams.from_seed(sampling_seed),
        fixed_validation=[ValidationSample(case.case_id, val_batch)],
        cases=[train_case],
        contact_net=contact,
        air_net=air,
        config=config,
        output_dir=tmp_path / f"run-{mode}-{train_seed}-{budget}",
        external_validation_cases=[val_case],
    )
    return trainer


# ---------------------------------------------------------------------------
# 1-2: split disjointness and budget nesting
# ---------------------------------------------------------------------------
def test_train_validation_test_are_disjoint_and_time_stratified(tmp_path):
    case, _cache, _settings_value, manifest, _code = _setup(tmp_path)
    frame_split = manifest.case_array(case.case_id, "frame_split")
    frames = {
        name: set(np.flatnonzero(frame_split == code).tolist())
        for name, code in ex.SPLIT_CODES.items()
    }
    assert frames["train"] and frames["validation"] and frames["test"]
    assert not frames["train"] & frames["validation"]
    assert not frames["train"] & frames["test"]
    assert not frames["validation"] & frames["test"]
    rows = {
        name: set(manifest.case_array(
            case.case_id,
            {"train": "air_candidate_rows", "validation": "air_validation_rows",
             "test": "air_test_rows"}[name],
        ).tolist())
        for name in ("train", "validation", "test")
    }
    assert not rows["train"] & rows["validation"]
    assert not rows["train"] & rows["test"]
    assert not rows["validation"] & rows["test"]
    contacts = {
        name: set(manifest.case_array(
            case.case_id, f"contact_{name}"
        ).tolist())
        for name in ("train", "validation", "test")
    }
    assert not contacts["train"] & contacts["validation"]
    assert not contacts["train"] & contacts["test"]
    assert not contacts["validation"] & contacts["test"]
    strata = manifest.case_entry(case.case_id)["frame_split"]["strata"]
    assert len(strata) == 3
    assert all(value["train"] > 0 for value in strata)
    assert all(value["validation"] > 0 for value in strata)
    assert all(value["test"] > 0 for value in strata)


def test_budgets_are_nested_with_accurate_counts(tmp_path):
    case, _cache, _settings_value, manifest, _code = _setup(tmp_path)
    pools = {
        key: set(manifest.case_array(case.case_id, f"air_budget_rows::{key}").tolist())
        for key in ("0.10", "0.50", "1.00")
    }
    assert pools["0.10"] <= pools["0.50"] <= pools["1.00"]
    candidate = set(manifest.case_array(case.case_id, "air_candidate_rows").tolist())
    assert pools["1.00"] <= candidate
    labels = manifest.case_entry(case.case_id)["labels"]["air_budget"]
    expected_sensors = {"0.10": 10, "0.50": 50, "1.00": 100}
    for key, rows in pools.items():
        assert labels[key]["rows"] == len(rows)
        assert labels[key]["sensor_count"] == expected_sensors[key]
        sensors = manifest.case_array(
            case.case_id, f"air_budget_sensor_ids::{key}"
        )
        radii = manifest.case_array(
            case.case_id, f"air_budget_sensor_radii_m::{key}"
        )
        assert sensors.size == radii.size == expected_sensors[key]
        assert np.all(np.diff(radii) > 0.0)
    common = set(manifest.case_array(
        case.case_id, "air_common_initial_rows"
    ).tolist())
    assert not common & candidate
    for rows in pools.values():
        assert not common & rows


# ---------------------------------------------------------------------------
# 3-4: training only from the fixed pool; fixed test points
# ---------------------------------------------------------------------------
def test_repeated_training_sampling_stays_inside_the_fixed_pool(tmp_path):
    case, _cache, _settings_value, manifest, _code = _setup(tmp_path)
    train_case = _pooled(case, manifest, budget=0.10)
    allowed = set(manifest.case_array(
        case.case_id, "air_budget_rows::0.10"
    ).tolist()) | set(manifest.case_array(
        case.case_id, "air_common_initial_rows"
    ).tolist())
    contact_allowed = set(manifest.case_array(
        case.case_id, "contact_train"
    ).tolist())
    generator = torch.Generator().manual_seed(99)
    streams = SamplingStreams.from_seed(99)
    for _ in range(40):
        batch = sample_case_batch(
            train_case, n_pde=4, n_ic=2, n_right=2, n_data=8,
            n_contact=3, streams=streams,
        )
        if batch.data_row_index is not None:
            assert set(np.asarray(batch.data_row_index).tolist()) <= allowed
        if batch.contact_row_index is not None:
            assert set(np.asarray(batch.contact_row_index).tolist()) <= contact_allowed


def test_matrix_has_one_run_per_observation_and_mode(tmp_path):
    case, _cache, settings, manifest, _code = _setup(tmp_path)
    matrix = ex.build_matrix(
        case_id=case.case_id,
        manifest_digest=manifest.metadata["manifest_digest"],
        settings=settings, modes=["ann", "no_pde", "full"],
        train_seed=7, output_root=tmp_path / "matrix", target_loops=2,
    )
    assert matrix["counts"]["official"] == 9
    assert "train_seeds" not in matrix
    assert {
        (item["mode"], item["budget_key"])
        for item in matrix["official"]
    } == {
        (mode, budget)
        for mode in ("ann", "no_pde", "full")
        for budget in ("0.10", "0.50", "1.00")
    }
    batch_a = ex.fixed_batch_for_split(case, manifest, "test")
    batch_b = ex.fixed_batch_for_split(case, manifest, "test")
    assert torch.equal(batch_a.t_data, batch_b.t_data)
    assert torch.equal(batch_a.radius_data, batch_b.radius_data)
    assert np.array_equal(
        np.asarray(batch_a.data_row_index), np.asarray(batch_b.data_row_index)
    )


# ---------------------------------------------------------------------------
# 5-8: mode parity, term participation, isolation
# ---------------------------------------------------------------------------
def test_formal_modes_share_the_main_pinn_architecture_and_6600_loops():
    from spherical_blast_pinn.contact_air import cli

    config = cli.load_config(
        ROOT / "configs/contact_air/experiments/r50_controlled.yaml"
    )
    section = cli._section(config)
    assert section["experiments"]["modes"] == ["ann", "no_pde", "full"]
    assert section["training"]["loops"] == 6600
    assert section["training"]["n_schedule"] == 3300
    assert section["training"]["training_mode"] == "joint"
    assert section["networks"]["contact"]["depth"] == 6
    assert section["networks"]["contact"]["width"] == 100
    assert section["networks"]["air"]["depth"] == 10
    assert section["networks"]["air"]["width"] == 64
    assert section["networks"]["air"]["field_normalization"] == "zscore"
    assert section["sampling"] == {
        "n_pde": 2048, "n_ic": 64, "n_right": 512,
        "n_data": 512, "n_contact": 983,
    }
    plan = TermPlan.for_mode("ann")
    assert plan.data and plan.contact_data
    assert not any((plan.pde, plan.interface, plan.air_ic, plan.right,
                    plan.contact_ic))


def test_relative_l2_is_per_frame_then_mean():
    target = np.asarray([1.0, 1.0, 3.0, 4.0])
    prediction = np.asarray([2.0, 1.0, 0.0, 4.0])
    frame = np.asarray([0, 0, 1, 1])
    evaluable = np.ones(4, dtype=bool)
    result = _frame_mean_relative_l2(
        prediction=prediction, target=target,
        evaluable=evaluable, frame_index=frame,
    )
    expected = np.mean([
        np.sqrt(1.0) / np.sqrt(2.0),
        np.sqrt(9.0) / np.sqrt(25.0),
    ])
    assert result["relative_l2"] == pytest.approx(expected)
    assert result["relative_l2_frames"] == 2


def test_validation_score_uses_only_mean_air_relative_l2():
    fields = {
        name: {
            "reference_valid": 10,
            "evaluable": 10,
            "coverage": 1.0,
            "relative_l2": value,
        }
        for name, value in (("rho", 0.1), ("u", 0.2), ("p", 0.3))
    }
    report = {
        "air": {"fields": fields},
        "contact": {
            "requested": 4,
            "evaluable": 4,
            "evaluable_coverage": 1.0,
            "violation_rmse": 999.0,
        },
    }
    selection = selection_from_report(
        report,
        EvaluationSettings(),
    )
    assert selection["qualified"] is True
    assert selection["score"] == pytest.approx(0.2)
    with pytest.raises(Exception):
        EvaluationSettings(score="mean_relative_l2_plus_contact_violation")


def test_same_seed_modes_share_initial_weights_and_batches(tmp_path):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    trainers = {
        mode: _trainer(
            tmp_path, case=case, cache=cache, settings=settings,
            manifest=manifest, mode=mode, budget=0.10, train_seed=7,
            init_seed=7, sampling_seed=7,
        )
        for mode in ("ann", "no_pde", "full")
    }
    reference = trainers["ann"]
    for mode, trainer in trainers.items():
        assert all(
            torch.equal(a, b)
            for a, b in zip(
                reference.contact_net.parameters(), trainer.contact_net.parameters()
            )
        )
        assert all(
            torch.equal(a, b)
            for a, b in zip(
                reference.air_net.parameters(), trainer.air_net.parameters()
            )
        )
    batches = {mode: trainer._batches() for mode, trainer in trainers.items()}
    for name in (
        "t_data", "radius_data", "rho_data", "u_data", "p_data",
        "t_contact", "low_contact", "up_contact", "t_pde", "zeta_pde",
        "t_ic", "t_right",
    ):
        expected = getattr(batches["ann"][0][1], name)
        for mode in ("no_pde", "full"):
            assert torch.equal(expected, getattr(batches[mode][0][1], name))


def test_disabling_pde_keeps_ic_boundary_and_required_interface(tmp_path):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    records = {}
    for mode in ("ann", "no_pde", "full"):
        trainer = _trainer(
            tmp_path, case=case, cache=cache, settings=settings,
            manifest=manifest, mode=mode,
        )
        records[mode] = trainer.step()
    ann = records["ann"]["air_parts"]
    assert "pde_mass" not in ann
    assert "ic" not in ann
    assert "right" not in ann
    assert "data_rho" in ann
    contact_terms = {
        mode: {
            key: value
            for key, value in trainer.contact_stage_terms(
                trainer.cases[0], trainer._batches()[0][1]
            ).items()
        }
        for mode, trainer in {
            mode: _trainer(
                tmp_path, case=case, cache=cache, settings=settings,
                manifest=manifest, mode=mode,
            )
            for mode in ("ann", "no_pde", "full")
        }.items()
    }
    assert contact_terms["ann"]["contact_ic"] is None
    assert contact_terms["ann"]["interface"] is None
    assert contact_terms["no_pde"]["contact_ic"] is not None
    assert contact_terms["no_pde"]["interface"] is not None
    assert contact_terms["full"]["contact_ic"] is not None
    assert contact_terms["full"]["interface"] is not None
    assert records["no_pde"]["air_parts"].get("interface") is not None
    assert "pde_mass" not in records["no_pde"]["air_parts"]


def test_disabled_terms_are_not_computed(tmp_path, monkeypatch):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    trainer = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="ann",
    )

    def boom(*args, **kwargs):
        raise AssertionError("a disabled term was computed")

    with monkeypatch.context() as patch:
        patch.setattr(trainer_module, "pde_loss", boom)
        patch.setattr(trainer_module, "interface_loss", boom)
        patch.setattr(trainer_module, "air_ic_loss", boom)
        patch.setattr(trainer_module, "right_loss", boom)
        patch.setattr(trainer_module, "contact_ic_loss", boom)
        trainer.step()  # ann computes no physical term

    trainer_b = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="no_pde",
    )
    with monkeypatch.context() as patch:
        patch.setattr(trainer_module, "pde_loss", boom)
        trainer_b.step()  # no_pde may compute the interface, never the PDE


def test_two_optimizers_and_stage_isolation_in_mode_a(tmp_path):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    trainer = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="ann",
    )
    contact_before = [p.detach().clone() for p in trainer.contact_net.parameters()]
    air_before = [p.detach().clone() for p in trainer.air_net.parameters()]
    trainer._air_update(trainer._batches())
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            contact_before, trainer.contact_net.parameters()
        )
    ) is False
    assert any(
        not torch.equal(before, after)
        for before, after in zip(air_before, trainer.air_net.parameters())
    )
    air_after = [p.detach().clone() for p in trainer.air_net.parameters()]
    trainer.contact_update(
        trainer._batches(), lambda_pde=0.5, lambda_data=0.5
    )
    assert all(
        torch.equal(before, after)
        for before, after in zip(air_after, trainer.air_net.parameters())
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            contact_before, trainer.contact_net.parameters()
        )
    )
    assert trainer.opt_contact.state and trainer.opt_air.state


def test_zero_gradient_stage_is_recorded_and_the_step_is_skipped(tmp_path):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    trainer = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="ann",
    )
    contact_before = [p.detach().clone() for p in trainer.contact_net.parameters()]
    air_before = [p.detach().clone() for p in trainer.air_net.parameters()]

    def zero(*args, **kwargs):
        return "zero_gradient"

    trainer._check_target_gradients = zero  # type: ignore[method-assign]
    record = trainer.step()
    assert record["air_stage_update"] == "zero_gradient"
    assert record["contact_stage_update"] == "zero_gradient"
    assert all(
        torch.equal(a, b)
        for a, b in zip(contact_before, trainer.contact_net.parameters())
    )
    assert all(
        torch.equal(a, b)
        for a, b in zip(air_before, trainer.air_net.parameters())
    )
    assert trainer.loop == 1


def test_zero_gradient_is_distinguished_from_disconnected_graph():
    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros(2, dtype=torch.float64)
            )

    target, other = Dummy(), Dummy()
    target.weight.grad = torch.zeros_like(target.weight)
    other.weight.grad = None
    status = AlternatingTrainer._check_target_gradients(
        types.SimpleNamespace(allow_zero_gradient_stage=True),
        target, other, stage="test",
    )
    assert status == "zero_gradient"
    with pytest.raises(TrainingError):
        AlternatingTrainer._check_target_gradients(
            types.SimpleNamespace(allow_zero_gradient_stage=False),
            target, other, stage="test",
        )
    target.weight.grad = None
    with pytest.raises(TrainingError):
        AlternatingTrainer._check_target_gradients(
            types.SimpleNamespace(allow_zero_gradient_stage=True),
            target, other, stage="test",
        )
    target.weight.grad = torch.tensor([float("nan"), 0.0], dtype=torch.float64)
    with pytest.raises(TrainingError):
        AlternatingTrainer._check_target_gradients(
            types.SimpleNamespace(allow_zero_gradient_stage=True),
            target, other, stage="test",
        )


# ---------------------------------------------------------------------------
# 9-11: no test access, domain preservation, coverage reporting
# ---------------------------------------------------------------------------
def test_training_never_evaluates_the_test_split(tmp_path, monkeypatch):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    trainer = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="full", validate_every=1,
    )
    test_rows = set(manifest.case_array(
        case.case_id, "air_test_eval_rows"
    ).tolist())
    seen = []
    real = et.evaluate_batch

    def spy(case_arg, batch_arg, *args, **kwargs):
        seen.append(set(np.asarray(batch_arg.data_row_index).tolist()))
        return real(case_arg, batch_arg, *args, **kwargs)

    monkeypatch.setattr(et, "evaluate_batch", spy)
    trainer.train(loops=1)
    assert seen
    assert all(not (rows & test_rows) for rows in seen)


def test_label_filtering_does_not_shorten_the_solve_domain(tmp_path):
    case, _cache, _settings_value, manifest, _code = _setup(tmp_path)
    train_case = _pooled(case, manifest, budget=0.10)
    assert train_case.t_end == case.t_end
    assert train_case.t0 == case.t0
    assert np.array_equal(train_case.shock.times, case.shock.times)
    assert np.array_equal(
        train_case.shock.radii, case.shock.radii, equal_nan=True
    )
    assert np.array_equal(train_case.shock.valid, case.shock.valid)
    assert train_case.contact.times.max() <= case.contact.times.max()
    streams = SamplingStreams.from_seed(5)
    for _ in range(10):
        batch = sample_case_batch(
            train_case, n_pde=8, n_ic=2, n_right=0, n_data=4,
            n_contact=2, streams=streams,
        )
        if batch.t_pde.numel():
            assert float(batch.t_pde.min()) >= case.t0
            assert float(batch.t_pde.max()) <= case.t_end


def test_out_of_domain_and_non_finite_predictions_are_reported(tmp_path, monkeypatch):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    trainer = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="full",
    )
    batch = ex.fixed_batch_for_split(case, manifest, "test")
    # Push a block of rows outside any possible (R_c, R_s) domain.
    radius = batch.radius_data.clone()
    radius[: max(1, radius.numel() // 4)] += 100.0
    batch.radius_data = radius
    report = evaluate_batch(
        case, batch, trainer.contact_net, trainer.air_net,
        settings=EvaluationSettings(),
    )
    assert report["air"]["out_of_domain_total"] > 0
    assert report["air"]["coverage"] < 1.0
    assert report["air"]["evaluable"] < report["air"]["reference_valid"]
    assert all(
        entry["out_of_domain"] > 0
        for entry in report["air"]["fields"].values()
    )
    contact_report = report["contact"]
    assert contact_report["requested"] == contact_report["reference_frames"]
    assert (
        contact_report["below_interval"]
        + contact_report["inside_interval"]
        + contact_report["above_interval"]
        == contact_report["evaluable"]
    )
    assert contact_report["evaluable_coverage"] == pytest.approx(
        contact_report["evaluable"] / contact_report["requested"]
    )
    assert contact_report["violation_mae"] == pytest.approx(
        contact_report["violation_mean"]
    )
    assert (
        contact_report["violation_mae_mm"]
        <= contact_report["violation_p95_mm"]
        <= contact_report["violation_max_mm"]
    )

    def fake_forward(self, zeta, t, scales, *, time_input=None):
        nan = torch.full_like(zeta, float("nan"))
        return AirFields(
            density=nan, velocity=nan, pressure=nan, specific_energy=nan
        )

    monkeypatch.setattr(AirNet, "forward", fake_forward)
    report_nan = evaluate_batch(
        case, ex.fixed_batch_for_split(case, manifest, "test"),
        trainer.contact_net, trainer.air_net,
        settings=EvaluationSettings(),
    )
    assert report_nan["air"]["non_finite_total"] > 0
    assert report_nan["air"]["evaluable"] == 0
    assert report_nan["air"]["coverage"] == 0.0


def test_model_evaluation_failure_is_counted_separately(tmp_path, monkeypatch):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    trainer = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="full",
    )

    def fail_forward(*_args, **_kwargs):
        raise ModelError("no valid contact domain in this evaluation chunk")

    monkeypatch.setattr(ContactNet, "forward", fail_forward)
    batch = ex.fixed_batch_for_split(case, manifest, "validation")
    report = evaluate_batch(
        case, batch, trainer.contact_net, trainer.air_net,
        settings=EvaluationSettings(),
    )
    assert report["air"]["out_of_domain_total"] == 0
    assert report["air"]["evaluation_failure_total"] > 0
    assert report["air"]["evaluable"] == 0
    assert all(
        entry["evaluation_failure"] == entry["reference_valid"]
        for entry in report["air"]["fields"].values()
    )
    assert report["contact"]["evaluation_failure"] == report["contact"]["requested"]
    assert report["contact"]["evaluable"] == 0
    assert report["contact"]["violation_mae"] is None


def test_contact_metrics_are_null_when_no_frame_is_evaluable(tmp_path):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    trainer = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="full",
    )
    batch = ex.make_fixed_batch(
        case,
        manifest.case_array(case.case_id, "air_validation_eval_rows"),
        [],
    )
    report = evaluate_batch(
        case, batch, trainer.contact_net, trainer.air_net,
        settings=EvaluationSettings(),
    )
    contact = report["contact"]
    assert contact["requested"] == 0
    assert contact["evaluable"] == 0
    for key in (
        "violation_mae", "violation_rmse", "violation_p95",
        "violation_max", "violation_mae_mm", "violation_rmse_mm",
        "violation_p95_mm", "violation_max_mm",
    ):
        assert contact[key] is None


# ---------------------------------------------------------------------------
# 12-14: checkpoint identity, segmented resume, RNG invariance
# ---------------------------------------------------------------------------
def test_mismatched_experiment_checkpoint_cannot_resume(tmp_path):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    trainer = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="ann", train_seed=7,
    )
    path = trainer.save(tmp_path / "model.pt")
    other = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="full", train_seed=7,
    )
    with pytest.raises(TrainingError):
        other.load(path)
    other_budget = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="ann", train_seed=7, budget=0.50,
    )
    with pytest.raises(TrainingError):
        other_budget.load(path)
    other_seed = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="ann", train_seed=8,
    )
    with pytest.raises(TrainingError):
        other_seed.load(path)


def test_segmented_resume_matches_continuous_training(tmp_path):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    continuous = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="ann", train_seed=7, loops=4,
    )
    continuous.train()
    segmented = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="ann", train_seed=7, loops=4,
    )
    segmented.train(loops=2)
    mid = segmented.save(tmp_path / "mid.pt")
    resumed = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="ann", train_seed=7, loops=4,
    )
    resumed.load(mid)
    resumed.train()
    for left, right in (
        (continuous.contact_net, resumed.contact_net),
        (continuous.air_net, resumed.air_net),
    ):
        assert all(
            torch.equal(a, b)
            for a, b in zip(left.parameters(), right.parameters())
        )
    assert continuous.loop == resumed.loop == 4
    assert (
        continuous.access_tracker.air_draws
        == resumed.access_tracker.air_draws
    )
    assert torch.equal(
        continuous.sampling_streams.data.get_state(),
        resumed.sampling_streams.data.get_state(),
    )


def test_logging_and_validation_do_not_change_the_training_rng(tmp_path):
    case, cache, settings, manifest, _code = _setup(tmp_path)
    quiet = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="full", log_every=0, validate_every=0,
    )
    loud = _trainer(
        tmp_path, case=case, cache=cache, settings=settings,
        manifest=manifest, mode="full", log_every=1, validate_every=1,
    )
    quiet.train(loops=2)
    loud.train(loops=2)
    for left, right in (
        (quiet.contact_net, loud.contact_net),
        (quiet.air_net, loud.air_net),
    ):
        assert all(
            torch.equal(a, b)
            for a, b in zip(left.parameters(), right.parameters())
        )
    assert torch.equal(
        quiet.sampling_streams.contact.get_state(),
        loud.sampling_streams.contact.get_state(),
    )


# ---------------------------------------------------------------------------
# manifest checks, audit and gap
# ---------------------------------------------------------------------------
def test_manifest_digest_and_fingerprint_mismatches_are_rejected(tmp_path):
    case, cache, _settings_value, manifest, code = _setup(tmp_path)
    assert ex.check_manifest(
        manifest, [case], cache_paths={"tnt_50mm": str(cache)},
        config_sha256="test-config", code=code,
    )["ok"]
    tampered = ex.SplitManifest(
        metadata=dict(manifest.metadata), arrays=dict(manifest.arrays),
    )
    tampered.arrays["tnt_50mm::air_candidate_rows"] = np.concatenate([
        tampered.arrays["tnt_50mm::air_candidate_rows"],
        np.asarray([0], dtype=np.int64),
    ])
    assert not ex.check_manifest(
        tampered, [case], cache_paths={"tnt_50mm": str(cache)},
        config_sha256="test-config", code=code,
    )["ok"]
    assert not ex.check_manifest(
        manifest, [case], cache_paths={"tnt_50mm": str(cache)},
        config_sha256="different-config", code=code,
    )["ok"]
    assert not ex.check_manifest(
        manifest, [case], cache_paths={"tnt_50mm": str(cache)},
        config_sha256="test-config", code={"vcs": "different"},
    )["ok"]


def test_audit_flags_synthetic_fixtures(tmp_path):
    case, cache, _settings_value, _manifest, _code = _setup(tmp_path)
    report = ex.audit_case(
        case, cache_path=cache, standard_path=None, role="train",
    )
    assert report["ok"] is False
    assert any("synthetic" in message for message in report["problems"])


def test_gap_manifest_removes_a_fixed_physical_radius_interval(tmp_path):
    case, _cache, settings, manifest, _code = _setup(
        tmp_path, n_frames=61, n_radial=800,
        gap_radius_quantile_range=(0.4, 0.6),
    )
    gap = manifest.case_array(case.case_id, "gap_test_rows")
    outside_test = manifest.case_array(case.case_id, "gap_outside_test_rows")
    test_eval = manifest.case_array(case.case_id, "air_test_eval_rows")
    gap_train = manifest.case_array(case.case_id, "gap_train_rows")
    removed_train = manifest.case_array(case.case_id, "gap_removed_train_rows")
    full_train = manifest.case_array(case.case_id, "air_budget_rows::1.00")
    assert set(gap.tolist()) | set(outside_test.tolist()) == set(test_eval.tolist())
    assert not set(gap.tolist()) & set(outside_test.tolist())
    assert set(gap_train.tolist()) | set(removed_train.tolist()) == set(
        full_train.tolist()
    )
    assert not set(gap_train.tolist()) & set(removed_train.tolist())
    labels = manifest.case_entry(case.case_id)["labels"]
    lo, hi = labels["gap"]["radius_range_m"]
    radius = case.observations.radius
    assert np.all((radius[gap] >= lo) & (radius[gap] <= hi))
    assert np.all((radius[outside_test] < lo) | (radius[outside_test] > hi))
    assert np.all((radius[removed_train] >= lo) & (radius[removed_train] <= hi))
    assert np.all((radius[gap_train] < lo) | (radius[gap_train] > hi))
    val_raw = manifest.case_array(case.case_id, "air_validation_rows_raw")
    val_in_gap = manifest.case_array(case.case_id, "air_validation_rows_in_gap")
    val_rows = manifest.case_array(case.case_id, "air_validation_rows")
    val_eval = manifest.case_array(case.case_id, "air_validation_eval_rows")
    assert set(val_rows.tolist()) | set(val_in_gap.tolist()) == set(
        val_raw.tolist()
    )
    assert not set(val_rows.tolist()) & set(val_in_gap.tolist())
    assert np.all((radius[val_in_gap] >= lo) & (radius[val_in_gap] <= hi))
    assert np.all((radius[val_eval] < lo) | (radius[val_eval] > hi))
    assert labels["air_validation_rows_in_gap"] == int(val_in_gap.size)
    assert labels["gap"]["validation_rows_excluded"] == int(val_in_gap.size)
    assert labels["gap"]["validation_rows_outside_gap"] == int(val_rows.size)
    gap_case = ex.training_case(case, manifest, budget=1.0, gap=True)
    allowed = set(gap_train.tolist()) | set(manifest.case_array(
        case.case_id, "air_common_initial_rows"
    ).tolist())
    assert gap_case.t_end == case.t_end
    gap_origins = set(
        np.asarray(gap_case.observations.origin_index).tolist()
    )
    assert not gap_origins & set(gap.tolist())
    assert gap_origins <= allowed
    gap_batch = ex.fixed_batch_for_split(case, manifest, "gap")
    assert int(gap_batch.t_data.numel()) == int(gap.size)
    assert int(gap_batch.t_contact.numel()) == 0


def _write_checkpoint(
    path: Path, *, loop: int, target_loops: int, core_sha256: str,
    experiment_id: str, case_id: str,
) -> None:
    torch.save({
        "format": "spherical_blast_pinn.contact_air_checkpoint",
        "version": 6,
        "loop": int(loop),
        "config": {"loops": int(target_loops), "seed": 7},
        "experiment": {
            "core": {
                "experiment_id": experiment_id,
                "case_id": case_id,
                "loops": int(target_loops),
            },
            "core_sha256": core_sha256,
        },
        "case_ids": [case_id],
    }, path)


def _fake_report(
    *, case_id, experiment_id, manifest_digest, identity_core, mode,
    budget, seed, split, rows, contact_rows, checkpoint=None,
    checkpoint_sha256=None, checkpoint_loop=1, checkpoint_target_loops=2,
    selected=True, coverage=1.0, gap_removed=None,
):
    fields = {
        name: {
            "requested": rows, "reference_valid": rows, "in_domain": rows,
            "evaluable": int(rows * coverage),
            "out_of_domain": rows - int(rows * coverage),
            "non_finite_prediction": 0,
            "coverage": coverage,
            "rmse": 0.1, "mae": 0.1, "max_abs": 0.2,
            "relative_l2": 0.3,
        }
        for name in ("rho", "u", "p")
    }
    complete = coverage >= 1.0 - 1.0e-12
    report = {
        "schema_version": 1,
        "case_id": case_id,
        "experiment_id": experiment_id,
        "manifest_digest": manifest_digest,
        "experiment_identity_core_sha256": identity_core,
        "split": split,
        "mode": mode,
        "budget_fraction": budget,
        "train_seed": seed,
        "evaluation_rows": rows,
        "contact_rows": contact_rows,
        "evaluation_protocol": "final_epoch",
        "evaluation_rule_version": "4",
        "checkpoint_role": "final" if split != "validation" else None,
        "checkpoint": checkpoint,
        "checkpoint_loop": checkpoint_loop if split != "validation" else None,
        "checkpoint_sha256": (
            checkpoint_sha256 if split != "validation" else None
        ),
        "checkpoint_internal_loop": (
            checkpoint_loop if split != "validation" else None
        ),
        "checkpoint_target_loops": (
            checkpoint_target_loops if split != "validation" else None
        ),
        "checkpoint_experiment_core_sha256": (
            identity_core if split != "validation" else None
        ),
        "air": {
            "requested": rows,
            "reference_valid": rows * 3,
            "evaluable": int(rows * coverage) * 3,
            "coverage": coverage,
            "out_of_domain_total": rows - int(rows * coverage),
            "non_finite_total": 0,
            "fields": fields,
        },
        "contact": {
            "requested": contact_rows,
            "evaluable": contact_rows,
            "inside_interval": contact_rows,
            "coverage": 1.0 if contact_rows else None,
            "evaluable_coverage": 1.0 if contact_rows else None,
            "violation_mean": 0.0 if contact_rows else None,
            "violation_rmse": 0.0 if contact_rows else None,
            "violation_max": 0.0 if contact_rows else None,
            "cells_rmse": 0.0 if contact_rows else None,
        },
        "metrics": {
            "rho_rmse": 0.1, "u_rmse": 0.1, "p_rmse": 0.1,
            "rho_mae": 0.1, "u_mae": 0.1, "p_mae": 0.1,
            "contact_violation_mean": 0.0 if contact_rows else None,
            "contact_violation_rmse": 0.0 if contact_rows else None,
            "contact_violation_max": 0.0 if contact_rows else None,
        },
        "selection": {
            "qualified": True,
            "score": 0.3,
            "raw_score": 0.3,
            "gate_reasons": [],
            "coverage_complete": complete,
            "coverage_reasons": [] if complete else ["partial coverage"],
            "partial_coverage": not complete,
        },
    }
    if split == "gap":
        report["gap"] = {"removed_rows": gap_removed}
    return report


def test_partial_coverage_is_reported_but_does_not_mask_rl2_score():
    partial = {
        "air": {
            "fields": {
                name: {
                    "reference_valid": 100, "evaluable": 95, "coverage": 0.95,
                    "rmse": 0.01, "relative_l2": 0.2,
                }
                for name in ("rho", "u", "p")
            }
        },
        "contact": {"requested": 0, "evaluable": 0},
    }
    status = report_coverage_status(partial)
    assert status["complete"] is False
    selection = selection_from_report(
        partial, EvaluationSettings(),
    )
    assert selection["qualified"] is True
    assert selection["coverage_complete"] is False
    assert selection["partial_coverage"] is True
    assert selection["score"] == pytest.approx(0.2)


def test_report_identity_verification_rejects_wrong_report(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_checkpoint(
        run_dir / "last.pt", loop=1, target_loops=2,
        core_sha256="core-1", experiment_id="exp-1", case_id="c",
    )
    checkpoint_sha = ex.file_sha256(run_dir / "last.pt")
    spec = {
        "experiment_id": "exp-1", "case_id": "c", "mode": "full",
        "budget_fraction": 0.1, "budget_key": "0.10", "train_seed": 7,
        "target_loops": 2,
    }
    plan = {"manifest_digest": "manifest-1"}
    identity = {"core_sha256": "core-1"}
    good = _fake_report(
        case_id="c", experiment_id="exp-1", manifest_digest="manifest-1",
        identity_core="core-1", mode="full", budget=0.1, seed=7,
        split="test", rows=10, contact_rows=2,
        checkpoint=str(run_dir / "last.pt"),
        checkpoint_sha256=checkpoint_sha, checkpoint_loop=1,
        checkpoint_target_loops=2, selected=False,
    )
    assert experiment_cli._verify_report_identity(
        good, spec=spec, plan=plan, identity=identity, run_dir=run_dir,
        split="test", expected_rows=10, expected_contact_rows=2,
        require_selected=True,
    ) == []
    mutations = [
        ("case_id", "other-case"),
        ("experiment_id", "wrong-exp"),
        ("manifest_digest", "wrong-manifest"),
        ("split", "validation"),
        ("mode", "ann"),
        ("budget_fraction", 0.01),
        ("train_seed", 99),
        ("evaluation_rows", 11),
        ("contact_rows", 3),
        ("evaluation_protocol", "fixed_budget"),
        ("checkpoint", str(tmp_path / "other.pt")),
        ("checkpoint_loop", None),
        ("checkpoint_loop", 2),
        ("checkpoint_sha256", "not-the-file-hash"),
        ("checkpoint_target_loops", 3),
    ]
    for key, value in mutations:
        report = dict(good)
        report[key] = value
        problems = experiment_cli._verify_report_identity(
            report, spec=spec, plan=plan, identity=identity, run_dir=run_dir,
            split="test", expected_rows=10, expected_contact_rows=2,
            require_selected=True,
        )
        assert problems, key
        # Updating the final training state after evaluation invalidates the report.
    _write_checkpoint(
            run_dir / "last.pt", loop=2, target_loops=2,
        core_sha256="core-1", experiment_id="exp-1", case_id="c",
    )
    problems = experiment_cli._verify_report_identity(
        good, spec=spec, plan=plan, identity=identity, run_dir=run_dir,
        split="test", expected_rows=10, expected_contact_rows=2,
        require_selected=True,
    )
    assert any("content changed" in problem for problem in problems)
    _write_checkpoint(
        run_dir / "best.pt", loop=1, target_loops=2,
        core_sha256="core-1", experiment_id="exp-1", case_id="c",
    )
    no_flag = dict(good)
    no_flag["checkpoint_sha256"] = ex.file_sha256(run_dir / "best.pt")
    no_flag["selection"] = {"qualified": True}
    assert experiment_cli._verify_report_identity(
        no_flag, spec=spec, plan=plan, identity=identity, run_dir=run_dir,
        split="test", expected_rows=10, expected_contact_rows=2,
        require_selected=True,
    )


def test_run_health_rejects_fake_completed_runs(tmp_path):
    spec = {
        "experiment_id": "exp-1", "case_id": "c", "target_loops": 2,
    }
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_json(run_dir / "run_status.json", {
        "experiment_id": "exp-1", "state": "completed",
        "best_available": True,
    })
    health = experiment_cli._run_health(run_dir, spec)
    assert health["complete"] is False
    assert health["hard_failure"] is True
    assert any("identity" in problem for problem in health["problems"])

    identity = {
        "core": {
            "experiment_id": "exp-1", "case_id": "c", "loops": 2,
        },
        "core_sha256": "core",
    }
    metadata = {
        "identity": identity, "loops_completed": 2, "target_loop": 2,
    }
    _write_json(run_dir / "experiment_identity.json", identity)
    _write_json(run_dir / "run_metadata.json", metadata)
    _write_checkpoint(
        run_dir / "last.pt", loop=2, target_loops=2,
        core_sha256="core", experiment_id="exp-1", case_id="c",
    )
    _write_checkpoint(
        run_dir / "best.pt", loop=1, target_loops=2,
        core_sha256="core", experiment_id="exp-1", case_id="c",
    )
    health = experiment_cli._run_health(run_dir, spec)
    assert health["complete"] is True
    assert health["hard_failure"] is False

    metadata["loops_completed"] = 1
    _write_json(run_dir / "run_metadata.json", metadata)
    _write_checkpoint(
        run_dir / "last.pt", loop=1, target_loops=2,
        core_sha256="core", experiment_id="exp-1", case_id="c",
    )
    health = experiment_cli._run_health(run_dir, spec)
    assert health["complete"] is False
    assert health["can_resume"] is True
    assert health["hard_failure"] is False

    # A formal plan asking for 6600 loops must reject a 2-loop test run left in
    # the same output directory, even though its own metadata says 2/2.
    formal_spec = dict(spec, target_loops=6600)
    health = experiment_cli._run_health(run_dir, formal_spec)
    assert health["complete"] is False
    assert health["hard_failure"] is True
    assert any("6600" in problem for problem in health["problems"])

    # A one-byte checkpoint is not a checkpoint.
    metadata["loops_completed"] = 2
    _write_json(run_dir / "run_metadata.json", metadata)
    (run_dir / "last.pt").write_bytes(b"x")
    health = experiment_cli._run_health(run_dir, spec)
    assert health["complete"] is False
    assert health["hard_failure"] is True
    assert any("cannot be loaded" in problem for problem in health["problems"])


def test_final_epoch_summary_rejects_missing_final_report(tmp_path):
    case, _cache, settings, manifest, _code = _setup(
        tmp_path, n_frames=61, n_radial=800,
        gap_radius_quantile_range=(0.4, 0.6),
    )
    manifest_path = tmp_path / "manifest.npz"
    ex.save_manifest(manifest, manifest_path)
    manifest = ex.load_manifest(manifest_path)
    case_id = case.case_id
    identity_core = "core-hash"
    spec = {
        "experiment_id": "gap-exp", "case_id": case_id,
        "mode": "ann", "budget_fraction": 1.0,
        "budget_key": "1.00", "train_seed": 7, "target_loops": 1,
        "gap": True, "output_dir": str(tmp_path / "run"),
    }
    plan = {
        "case_id": case_id,
        "manifest_digest": manifest.metadata["manifest_digest"],
        "manifest_path": str(manifest_path),
        "output_root": str(tmp_path),
        "gap_radius_quantile_range": [0.4, 0.6],
        "official": [spec],
        "pilot": [],
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    run_dir = Path(spec["output_dir"])
    run_dir.mkdir()
    _write_json(run_dir / "experiment_identity.json", {
        "core": {
            "experiment_id": "gap-exp", "case_id": case_id,
            "mode": "ann", "budget_key": "1.00",
            "train_seed": 7, "loops": 1,
            "manifest_digest": plan["manifest_digest"],
        },
        "core_sha256": identity_core,
    })
    _write_json(run_dir / "run_status.json", {
        "experiment_id": "gap-exp", "state": "completed",
        "best_available": True,
    })
    _write_checkpoint(
        run_dir / "best.pt", loop=1, target_loops=1,
        core_sha256=identity_core, experiment_id="gap-exp",
        case_id=case_id,
    )
    _write_checkpoint(
        run_dir / "last.pt", loop=1, target_loops=1,
        core_sha256=identity_core, experiment_id="gap-exp",
        case_id=case_id,
    )
    checkpoint_sha = ex.file_sha256(run_dir / "best.pt")
    _write_json(run_dir / "run_metadata.json", {
        "identity": {"core": {
            "experiment_id": "gap-exp", "case_id": case_id, "loops": 1,
        }},
        "loops_completed": 1,
        "target_loop": 1,
    })
    val_rows = int(manifest.case_array(case_id, "air_validation_eval_rows").size)
    val_contact = int(manifest.case_array(case_id, "contact_validation").size)
    test_rows = int(manifest.case_array(case_id, "air_test_eval_rows").size)
    test_contact = int(manifest.case_array(case_id, "contact_test").size)
    gap_rows = int(manifest.case_array(case_id, "gap_test_rows").size)
    gap_removed = int(
        manifest.case_entry(case_id)["labels"]["gap"]["removed_rows"]
    )
    _write_json(run_dir / "validation_report.json", _fake_report(
        case_id=case_id, experiment_id="gap-exp",
        manifest_digest=plan["manifest_digest"], identity_core=identity_core,
        mode="ann", budget=1.0, seed=7, split="validation",
        rows=val_rows, contact_rows=val_contact, selected=None,
    ))
    test_report = _fake_report(
        case_id=case_id, experiment_id="gap-exp",
        manifest_digest=plan["manifest_digest"], identity_core=identity_core,
        mode="ann", budget=1.0, seed=7, split="test",
        rows=test_rows, contact_rows=test_contact,
        checkpoint=str(run_dir / "best.pt"),
        checkpoint_sha256=checkpoint_sha, checkpoint_loop=1,
        checkpoint_target_loops=1, selected=True,
    )
    _write_json(run_dir / "test_report.json", test_report)
    output = tmp_path / "summary.json"
    args = argparse.Namespace(
        plan=str(plan_path), batch="all", output=str(output),
        require_test=False, allow_incomplete=False,
    )
    assert experiment_cli.command_summarize_experiments(args) == 1
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["report_missing"] == ["gap-exp"]


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_fixed_evaluation_rows_are_declared_and_capped(tmp_path):
    case, _cache, _settings_value, manifest, _code = _setup(
        tmp_path, validation_max_points_per_case=17, test_max_points_per_case=13,
    )
    val = manifest.case_array(case.case_id, "air_validation_eval_rows")
    test = manifest.case_array(case.case_id, "air_test_eval_rows")
    assert val.size <= 17
    assert test.size <= 13
    assert set(val.tolist()) <= set(manifest.case_array(
        case.case_id, "air_validation_rows"
    ).tolist())
    assert set(test.tolist()) <= set(manifest.case_array(
        case.case_id, "air_test_rows"
    ).tolist())
