"""Engineering contracts for the fixed-physical controlled protocol.

Every case in this file is synthetic test data.  These checks establish code
behaviour only; they are not physical validation on the TNT experiment.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from spherical_blast_pinn.contact_air import experiment_protocol as protocol
from spherical_blast_pinn.contact_air.data import save_case
from spherical_blast_pinn.contact_air.testing import synthetic_case_for


ROOT = Path(__file__).resolve().parent.parent


def _settings(**overrides) -> protocol.SplitSettings:
    values = dict(
        split_seed=11,
        validation_seed=13,
        test_seed=14,
        diagnostic_seed=15,
        block_frames=1,
        min_candidate_frames=6,
        station_position_tolerance_m=1.0e-10,
        min_station_frames=1,
        station_fractions=(1.0, 0.50, 0.10),
        validation_max_points_per_case=40,
        test_max_points_per_case=40,
        gap_physical_interval_m=(0.15, 0.24),
    )
    values.update(overrides)
    return protocol.SplitSettings(**values)


def _manifest(tmp_path: Path, **overrides):
    case = synthetic_case_for(
        0.05, case_id="tnt_50mm", n_frames=21, n_radial=400
    )
    cache = tmp_path / "cache.npz"
    save_case(case, cache)
    settings = _settings(**overrides)
    manifest = protocol.build_manifest(
        [case],
        settings,
        cache_paths={"tnt_50mm": str(cache)},
        config={"sha256": "test-config"},
        code={"vcs": "test"},
        repo_root=ROOT,
    )
    return case, cache, settings, manifest


def test_station_registry_uses_stable_physical_positions_from_training_only(
    tmp_path,
):
    case, _cache, _settings_value, manifest = _manifest(tmp_path)
    case_id = case.case_id
    positions = manifest.case_array(case_id, "station_positions_m")
    station_ids = manifest.case_array(case_id, "station_ids")
    mapped = manifest.case_array(case_id, "observation_station_index")
    assert positions.ndim == station_ids.ndim == mapped.ndim == 1
    assert positions.size == station_ids.size
    assert np.all(np.diff(positions) > 0.0)
    assert len(set(station_ids.tolist())) == station_ids.size
    registered = mapped >= 0
    np.testing.assert_allclose(
        case.observations.radius[registered],
        positions[mapped[registered]],
        rtol=0.0,
        atol=1.0e-10,
    )
    allowed = manifest.case_array(case_id, "air_candidate_rows")
    assert np.any(mapped[allowed] >= 0)
    entry = manifest.case_entry(case_id)
    assert entry["stations"]["id_source"] == (
        "derived_from_training_physical_positions"
    )
    assert entry["stations"]["training_only"] is True


def test_abc_station_sets_are_strictly_nested_and_counts_are_relative_to_a(
    tmp_path,
):
    case, _cache, _settings_value, manifest = _manifest(tmp_path)
    case_id = case.case_id
    a = manifest.case_array(case_id, "station_indices::1.00")
    b = manifest.case_array(case_id, "station_indices::0.50")
    c = manifest.case_array(case_id, "station_indices::0.10")
    assert set(c).issubset(set(b))
    assert set(b).issubset(set(a))
    assert a.size == manifest.case_array(
        case_id, "station_positions_m"
    ).size
    assert b.size == max(1, int(np.floor(0.50 * a.size + 0.5)))
    assert c.size == max(1, int(np.floor(0.10 * a.size + 0.5)))
    rows = {
        key: set(manifest.case_array(
            case_id, f"air_budget_rows::{key}"
        ).tolist())
        for key in ("1.00", "0.50", "0.10")
    }
    assert rows["0.10"] <= rows["0.50"] <= rows["1.00"]
    candidate = set(manifest.case_array(
        case_id, "air_candidate_rows"
    ).tolist())
    assert rows["1.00"] == candidate


def test_fixed_physical_gap_removes_training_validation_only_by_radius(
    tmp_path,
):
    case, _cache, _settings_value, manifest = _manifest(tmp_path)
    case_id = case.case_id
    lo, hi = 0.15, 0.24
    radius = case.observations.radius
    inside = (radius >= lo) & (radius <= hi)
    full = manifest.case_array(case_id, "air_budget_rows::1.00")
    kept = manifest.case_array(case_id, "gap_train_rows")
    removed = manifest.case_array(case_id, "gap_removed_train_rows")
    assert set(kept).isdisjoint(set(removed))
    assert set(kept) | set(removed) == set(full.tolist())
    assert np.all(~inside[kept])
    assert np.all(inside[removed])
    np.testing.assert_array_equal(
        manifest.case_array(case_id, "gap_membership_mask"),
        inside,
    )
    val = manifest.case_array(case_id, "air_validation_eval_rows")
    assert np.all(~inside[val])
    pre_gap_val = manifest.case_array(
        case_id, "air_validation_rows_before_gap"
    )
    assert set(val.tolist()) <= set(
        manifest.case_array(case_id, "air_validation_rows").tolist()
    )
    assert len(pre_gap_val) >= len(val)
    gap_test = manifest.case_array(case_id, "gap_test_rows")
    outside_test = manifest.case_array(case_id, "gap_outside_test_rows")
    full_test = manifest.case_array(case_id, "air_test_eval_rows")
    assert np.all(inside[gap_test])
    assert np.all(~inside[outside_test])
    np.testing.assert_array_equal(
        np.sort(np.concatenate([gap_test, outside_test])),
        np.sort(full_test),
    )


def test_station_status_separates_missing_invalid_and_gap_removed_observations(
    tmp_path,
):
    case, _cache, _settings_value, manifest = _manifest(tmp_path)
    case_id = case.case_id
    status = manifest.case_array(case_id, "station_frame_status")
    positions = manifest.case_array(case_id, "station_positions_m")
    frame_split = manifest.case_array(case_id, "frame_split")
    training = np.flatnonzero(frame_split == protocol.SPLIT_CODES["train"])
    assert status.shape == (case.contact.times.size, positions.size)
    codes = set(np.unique(status[training]).tolist())
    assert codes <= {
        protocol.STATION_NOT_OBSERVED,
        protocol.STATION_ORIGINAL_INVALID,
        protocol.STATION_VALID,
        protocol.STATION_DUPLICATE_AMBIGUOUS,
    }
    entry = manifest.case_entry(case_id)
    removed = manifest.case_array(case_id, "gap_removed_train_rows")
    assert entry["labels"]["gap"]["removed_rows_are_original_valid"] is True
    valid_any = (
        case.observations.valid_density
        | case.observations.valid_velocity
        | case.observations.valid_pressure
    )
    assert np.all(valid_any[removed])


def test_training_case_and_validation_never_use_each_others_rows(tmp_path):
    case, _cache, _settings_value, manifest = _manifest(tmp_path)
    train = protocol.training_case(case, manifest, budget=0.50)
    allowed = set(manifest.case_array(
        case.case_id, "air_budget_rows::0.50"
    ).tolist())
    initial = set(manifest.case_array(
        case.case_id, "air_common_initial_rows"
    ).tolist())
    assert set(np.asarray(train.observations.origin_index).tolist()) <= (
        allowed | initial
    )
    validation = set(manifest.case_array(
        case.case_id, "air_validation_rows"
    ).tolist())
    assert allowed.isdisjoint(validation)
    assert train.t0 == case.t0 and train.t_end == case.t_end


def test_matrix_has_exactly_the_twelve_fixed_identities(tmp_path):
    case, _cache, settings, manifest = _manifest(tmp_path)
    matrix = protocol.build_matrix(
        case_id=case.case_id,
        manifest_digest=manifest.metadata["manifest_digest"],
        settings=settings,
        train_seed=7,
        output_root=tmp_path / "matrix",
        target_loops=2,
    )
    identifiers = [item["experiment_id"] for item in matrix["official"]]
    assert identifiers == [
        "A1", "A2", "A3",
        "B1", "B2", "B3",
        "C1", "C2", "C3",
        "D1", "D2", "D3",
    ]
    assert len(set(identifiers)) == 12
    assert matrix["counts"]["official"] == 12
    assert matrix["protocol"] == protocol.PROTOCOL_NAME
    assert {
        item["mode"] for item in matrix["official"]
    } == {"full", "no_pde", "ann"}
    assert {
        item["condition"] for item in matrix["official"]
    } == {"A", "B", "C", "D"}


def test_missing_physical_gap_blocks_the_formal_twelve_group_matrix(tmp_path):
    case, _cache, settings, manifest = _manifest(
        tmp_path, gap_physical_interval_m=None
    )
    with pytest.raises(protocol.ExperimentError, match="physical_interval_m"):
        protocol.build_matrix(
            case_id=case.case_id,
            manifest_digest=manifest.metadata["manifest_digest"],
            settings=settings,
            train_seed=7,
            output_root=tmp_path / "matrix",
            target_loops=2,
        )


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"gap": {"enabled": True, "zeta_range": [0.45, 0.55]}}, "zeta_range"),
        ({"budgets": [0.1, 0.5, 1.0]}, "retired"),
    ],
)
def test_old_relative_protocol_configuration_is_rejected(payload, message):
    with pytest.raises(protocol.ExperimentError, match=message):
        protocol.SplitSettings.from_mapping(payload)


def test_old_manifest_and_identity_versions_are_rejected(tmp_path):
    case, cache, _settings_value, manifest = _manifest(tmp_path)
    path = tmp_path / "manifest.npz"
    protocol.save_manifest(manifest, path)
    with np.load(path, allow_pickle=False) as archive:
        members = {name: np.asarray(archive[name]) for name in archive.files}
    metadata = json.loads(str(members["metadata"]))
    metadata["version"] = 3
    members["metadata"] = np.asarray(json.dumps(metadata))
    np.savez_compressed(path, **members)
    with pytest.raises(protocol.ExperimentError, match="version"):
        protocol.load_manifest(path)
    old_identity = {
        "schema_version": 2,
        "protocol": "per_frame_relative_zeta",
    }
    assert protocol.identity_is_current(old_identity) is False
    assert cache.is_file()


def test_per_frame_rl2_uses_one_common_spatial_support_and_exact_formula():
    from spherical_blast_pinn.contact_air.experiment_eval import (
        frame_rl2_records,
    )

    records = frame_rl2_records(
        prediction=np.asarray([11.0, 14.0, 20.0, 5.0]),
        reference=np.asarray([10.0, 10.0, 10.0, 5.0]),
        row_index=np.asarray([101, 102, 103, 104]),
        frame_index=np.asarray([0, 0, 0, 1]),
        time_s=np.asarray([1.0, 1.0, 1.0, 2.0]),
        evaluable=np.asarray([True, True, True, False]),
    )
    by_frame = {row["frame_index"]: row for row in records}
    assert by_frame[0]["rl2_percent"] == pytest.approx(
        100.0 * np.sqrt(1.0 + 16.0 + 100.0) / np.sqrt(300.0)
    )
    assert by_frame[0]["n_common_points"] == 3
    assert by_frame[1]["rl2_percent"] is None
    assert by_frame[1]["reason"] == "no_common_evaluable_points"


def test_two_models_are_compared_only_on_common_original_rows_and_frames():
    from spherical_blast_pinn.contact_air.experiment_eval import (
        common_frame_rl2,
    )

    a = {
        "row_index": np.asarray([1, 2, 3, 4]),
        "frame_index": np.asarray([0, 0, 0, 0]),
        "time_s": np.asarray([1.0, 1.0, 1.0, 1.0]),
        "prediction_rho": np.asarray([100.0, 11.0, 12.0, 99.0]),
        "reference_rho": np.asarray([10.0, 10.0, 10.0, 10.0]),
        "rho_reference_valid": np.asarray([True, True, True, True]),
        "rho_evaluable": np.asarray([True, True, True, False]),
    }
    d = {
        "row_index": np.asarray([4, 2, 3, 5]),
        "frame_index": np.asarray([0, 0, 0, 0]),
        "time_s": np.asarray([1.0, 1.0, 1.0, 1.0]),
        "prediction_rho": np.asarray([1.0, 9.0, 13.0, 1.0]),
        "reference_rho": np.asarray([10.0, 10.0, 10.0, 10.0]),
        "rho_reference_valid": np.asarray([True, True, True, True]),
        "rho_evaluable": np.asarray([True, True, True, True]),
    }
    rows = common_frame_rl2({"A1": a, "D1": d}, variable="rho")
    assert len(rows) == 1
    row = rows[0]
    assert row["common_row_ids"] == [2, 3]
    assert row["n_common_points"] == 2
    assert row["models"]["A1"]["rl2_percent"] == pytest.approx(
        100.0 * np.sqrt(1.0 + 4.0) / np.sqrt(200.0)
    )
    assert row["models"]["D1"]["rl2_percent"] == pytest.approx(
        100.0 * np.sqrt(1.0 + 9.0) / np.sqrt(200.0)
    )


def test_zero_reference_norm_is_null_with_explicit_reason():
    from spherical_blast_pinn.contact_air.experiment_eval import (
        frame_rl2_records,
    )

    row = frame_rl2_records(
        prediction=np.asarray([1.0, 2.0]),
        reference=np.asarray([0.0, 0.0]),
        row_index=np.asarray([1, 2]),
        frame_index=np.asarray([7, 7]),
        time_s=np.asarray([3.0, 3.0]),
        evaluable=np.asarray([True, True]),
    )[0]
    assert row["rl2_percent"] is None
    assert row["reason"] == "zero_reference_norm"


def _three_mode_trainers(
    tmp_path: Path,
    condition: str = "A",
    *,
    force_different_domains: bool = True,
):
    from spherical_blast_pinn.contact_air.models import AirNet, ContactNet
    from spherical_blast_pinn.contact_air.sampling import SamplingStreams
    from spherical_blast_pinn.contact_air.trainer import (
        AlternatingTrainer,
        TermPlan,
        TrainConfig,
        seed_everything,
    )

    tmp_path.mkdir(parents=True, exist_ok=True)
    case, _cache, _settings_value, manifest = _manifest(tmp_path)
    train_case = protocol.training_case(
        case,
        manifest,
        budget=protocol.CONDITION_FRACTIONS[condition],
        gap=condition == "D",
    )
    trainers = {}
    for index, mode in enumerate(("ann", "no_pde", "full")):
        seed_everything(123)
        trainer = AlternatingTrainer(
            cases=[train_case],
            contact_net=ContactNet(width=8, depth=1),
            air_net=AirNet(width=8, depth=1),
            config=TrainConfig(
                n_pde=8,
                n_ic=4,
                n_right=4,
                n_data=48,
                n_contact=6,
                loops=2,
                n_schedule=3300,
                learning_rate=1.0e-3,
                log_every=0,
                checkpoint_every=0,
                validate_every=0,
                seed=77,
                validation_holdout_fraction=0.0,
                validation_data_points=0,
                validation_contact_points=0,
            ),
            output_dir=tmp_path / f"trainer-{mode}",
            term_plan=TermPlan.for_mode(mode),
            sampling_streams=SamplingStreams.from_seed(77),
        )
        # Force genuinely different predicted domains while keeping every
        # prediction finite.  The last parameter is the raw contact-output bias.
        if force_different_domains:
            parameters = list(trainer.contact_net.parameters())
            with torch.no_grad():
                for parameter in parameters:
                    parameter.zero_()
                parameters[-1].fill_((-3.0, 0.0, 1.0)[index])
        trainers[mode] = trainer
    return trainers


def test_dynamic_effective_sets_differ_by_model_and_common_mask_is_intersection(
    tmp_path,
):
    from spherical_blast_pinn.contact_air.experiment_pairing import (
        PairedExperimentTrainer,
    )

    trainers = _three_mode_trainers(tmp_path)
    paired = PairedExperimentTrainer(trainers)
    step = paired.preview()
    actual = {
        mode: {
            field: set(step.model_effective[mode][field]["row_ids"])
            for field in ("rho", "u", "p")
        }
        for mode in trainers
    }
    for field in ("rho", "u", "p"):
        assert len({frozenset(values[field]) for values in actual.values()}) > 1
        expected = set.intersection(*(values[field] for values in actual.values()))
        assert set(
            step.common_mask["tnt_50mm"][field]["row_ids"]
        ) == expected


def test_pairing_step_uses_the_logged_common_mask_in_real_air_losses(tmp_path):
    from spherical_blast_pinn.contact_air.experiment_pairing import (
        PairedExperimentTrainer,
    )

    trainers = _three_mode_trainers(tmp_path)
    paired = PairedExperimentTrainer(trainers)
    records = paired.step()
    expected = {
        mode: {
            field: records[mode]["observation_accounting"]["common_effective"][field][
                "row_ids"
            ]
            for field in ("rho", "u", "p")
        }
        for mode in trainers
    }
    for field in ("rho", "u", "p"):
        assert expected["ann"][field]
        assert expected["ann"][field] == expected["no_pde"][field]
        assert expected["ann"][field] == expected["full"][field]
        for mode, record in records.items():
            assert record["counts"][f"air.data_{field}"] == len(
                expected[mode][field]
            )


def test_all_three_modes_share_the_exact_weight_schedule_for_all_6600_steps():
    from spherical_blast_pinn.contact_air.losses import schedule_weights
    from spherical_blast_pinn.contact_air.trainer import (
        TermPlan,
        controlled_term_weights,
    )

    plans = {mode: TermPlan.for_mode(mode) for mode in ("ann", "no_pde", "full")}
    for loop in range(6600):
        lambda_pde, lambda_data = schedule_weights(loop, 3300)
        if loop == 0:
            assert lambda_data == pytest.approx(0.9)
        if loop >= 3300:
            assert lambda_data == pytest.approx(0.3)
        weights = {}
        for mode, plan in plans.items():
            air, contact = controlled_term_weights(
                plan, lambda_pde=lambda_pde, lambda_data=lambda_data
            )
            assert air["data"] == pytest.approx(lambda_data, abs=1.0e-15)
            assert contact["data"] == pytest.approx(lambda_data, abs=1.0e-15)
            weights[mode] = (air["data"], contact["data"])
            if mode == "ann":
                assert air["pde"] == contact["pde"] == 0.0
                assert air["ic"] == air["interface"] == air["right"] == 0.0
                assert contact["ic"] == contact["interface"] == 0.0
            if mode == "no_pde":
                assert air["pde"] == contact["pde"] == 0.0
            if mode == "full":
                assert air["pde"] == contact["pde"] == pytest.approx(lambda_pde)
        assert weights["ann"] == weights["no_pde"] == weights["full"]


def test_training_statistics_do_not_change_when_held_out_values_are_extreme(
    tmp_path,
):
    from spherical_blast_pinn.contact_air.models import AirNet, ContactNet
    from spherical_blast_pinn.contact_air.trainer import (
        AlternatingTrainer,
        TrainConfig,
    )

    case, _cache, _settings_value, manifest = _manifest(tmp_path)
    held_out = manifest.case_array(case.case_id, "air_validation_rows")
    import copy
    changed = copy.deepcopy(case)
    changed.observations.density[held_out] = 1.0e30
    changed.observations.velocity[held_out] = -1.0e30
    changed.observations.pressure[held_out] = 1.0e30
    config = TrainConfig(
        n_pde=8, n_ic=4, n_right=4, n_data=16, n_contact=6,
        loops=1, learning_rate=1.0e-3, log_every=0,
        checkpoint_every=0, validate_every=0, seed=1,
        validation_holdout_fraction=0.0,
        validation_data_points=0, validation_contact_points=0,
    )
    values = []
    for value in (case, changed):
        trainer = AlternatingTrainer(
            cases=[protocol.training_case(value, manifest, budget=0.50)],
            contact_net=ContactNet(width=8, depth=1),
            air_net=AirNet(width=8, depth=1, field_normalization="zscore"),
            config=config,
            output_dir=tmp_path / f"stats-{len(values)}",
        )
        values.append(trainer.field_statistics)
    assert values[0] == values[1]


def test_same_sampling_seed_gives_identical_original_candidate_rows_for_all_modes(
    tmp_path,
):
    trainers = _three_mode_trainers(tmp_path)
    rows = {
        mode: np.asarray(trainer._batches()[0][1].data_row_index)
        for mode, trainer in trainers.items()
    }
    np.testing.assert_array_equal(rows["ann"], rows["no_pde"])
    np.testing.assert_array_equal(rows["ann"], rows["full"])


def test_synthetic_short_training_runs_all_twelve_conditions_and_three_modes(
    tmp_path,
):
    from spherical_blast_pinn.contact_air.experiment_pairing import (
        PairedExperimentTrainer,
    )

    saved = []
    loops = {}
    for condition in ("A", "B", "C", "D"):
        trainers = _three_mode_trainers(
            tmp_path / condition,
            condition,
            force_different_domains=False,
        )
        paired = PairedExperimentTrainer(trainers)
        records = paired.step()
        for mode, trainer in trainers.items():
            path = trainer.save(
                tmp_path / "short-runs" / f"{condition}{protocol.MODE_BY_NUMBER[mode]}.pt"
            )
            saved.append(path)
            loops[path.name] = trainer.loop
            assert records[mode]["loop"] == 1
            assert records[mode]["effective_weights"]["air_data"] == pytest.approx(
                0.9
            )
            assert records[mode]["effective_weights"]["contact_data"] == pytest.approx(
                0.9
            )
    assert len(saved) == 12
    assert all(path.is_file() for path in saved)
    assert set(loops) == {
        f"{condition}{number}.pt"
        for condition in ("A", "B", "C", "D") for number in (1, 2, 3)
    }


def test_core_model_and_physics_modules_are_byte_identical_to_baseline():
    import subprocess

    # The original repository root predates the active local model. Pin the
    # unchanged production files to audit/time-input-similarity at 1104641.
    protected = {
        "mapping.py": "82e9ac5524fa194d2d6b1b04487943d7aea50d92",
        "one_d.py": "ee51383edd79110f135f0f668cc92609e3332d49",
        "geometry.py": "8ab27444bf4750cc991f0f6d19688731e4be4739",
        "air_shock_emergence.py": "97dd8e78294d80df1b325e03369d23fd40852d0f",
        "sampling.py": "a82d4d945faedea57e2bca8f3499e7a3ba3497c1",
        "losses.py": "4e037db90ea6bead41be2e476fe15f45b974cb4b",
    }
    for name, expected in protected.items():
        path = ROOT / "src/spherical_blast_pinn/contact_air" / name
        actual = subprocess.check_output(
            ["git", "-C", str(ROOT), "hash-object", "--", str(path)], text=True,
        ).strip()
        assert actual == expected, name
