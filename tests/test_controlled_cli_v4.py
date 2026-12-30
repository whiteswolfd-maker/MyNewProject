from __future__ import annotations

import json
from pathlib import Path

import torch

from spherical_blast_pinn.contact_air import experiment_cli as ec
from spherical_blast_pinn.contact_air.data import save_case
from spherical_blast_pinn.contact_air.experiment_eval import (
    EvaluationSettings,
    evaluate_batch,
    per_row_payload,
)
from spherical_blast_pinn.contact_air.experiment_protocol import (
    SplitSettings,
    build_manifest,
    make_fixed_batch,
)
from spherical_blast_pinn.contact_air.models import AirNet, ContactNet
from spherical_blast_pinn.contact_air.testing import synthetic_case_for


ROOT = Path(__file__).resolve().parent.parent


def test_parser_exposes_only_final_epoch_and_rejects_retired_seed_matrix_args():
    from spherical_blast_pinn.contact_air.cli import build_parser

    parser = build_parser()
    base = [
        "evaluate-split", "--config", "config", "--manifest", "manifest",
        "--experiment-dir", "run", "--split", "validation",
    ]
    assert parser.parse_args(base).protocol == "final_epoch"
    try:
        parser.parse_args(base + ["--protocol", "best_validation"])
    except SystemExit:
        pass
    else:
        raise AssertionError("retired validation-selection protocol was accepted")
    plan = parser.parse_args(["plan-experiments", "--config", "config"])
    assert not hasattr(plan, "gap")
    assert not hasattr(plan, "modes")
    assert not hasattr(plan, "budgets")


def test_production_config_has_no_invented_physical_gap_value():
    from spherical_blast_pinn.config import load_config

    config = load_config(
        ROOT / "configs/contact_air/experiments/controlled.yaml"
    )
    section = ec._cli()._section(config)
    settings = ec._split_settings(section)
    assert settings.gap_requested is True
    assert settings.gap_physical_interval_m is None
    assert not (
        ROOT / "configs/contact_air/experiments/r50_controlled.yaml"
    ).exists()
    assert not (
        ROOT / "configs/contact_air/experiments/r50_gap.yaml"
    ).exists()


def test_evaluate_batch_contains_no_composite_or_auxiliary_score_metrics(tmp_path):
    case = synthetic_case_for(
        0.05, case_id="tnt_50mm", n_frames=21, n_radial=400
    )
    cache = tmp_path / "cache.npz"
    save_case(case, cache)
    settings = SplitSettings(
        split_seed=11,
        validation_seed=13,
        test_seed=14,
        diagnostic_seed=15,
        block_frames=1,
        min_candidate_frames=6,
        gap_physical_interval_m=(0.15, 0.24),
        validation_max_points_per_case=20,
        test_max_points_per_case=20,
    )
    manifest = build_manifest(
        [case],
        settings,
        cache_paths={"tnt_50mm": str(cache)},
        config={"sha256": "test"},
        code={"vcs": "test"},
    )
    rows = manifest.case_array(case.case_id, "air_test_eval_rows")
    report = evaluate_batch(
        case,
        make_fixed_batch(case, rows, []),
        ContactNet(width=8, depth=1),
        AirNet(width=8, depth=1),
        settings=EvaluationSettings(),
    )
    assert set(report) >= {"variables", "row_accounting"}
    assert "metrics" not in report
    assert "field_score" not in report
    assert "contact" not in report
    assert "score" not in report
    for variable in ("rho", "u", "p"):
        frames = report["variables"][variable]["frames"]
        assert frames
        assert all("rl2_percent" in row and "frame_index" in row for row in frames)
    payload = per_row_payload(report)
    assert {
        "row_index", "frame_index", "time_s", "radius_m",
        "prediction_rho", "prediction_u", "prediction_p",
        "reference_rho", "reference_u", "reference_p",
        "rho_reference_valid", "u_reference_valid", "p_reference_valid",
        "rho_evaluable", "u_evaluable", "p_evaluable",
    } <= set(payload)


def _write_fake_checkpoint(path: Path, version: int) -> None:
    torch.save({
        "version": version,
        "protocol": "controlled_fixed_physical_v4",
        "loop": 2,
        "experiment": {"core_sha256": "core"},
    }, path)


def test_run_health_rejects_old_or_fake_artifacts_and_accepts_current_final(tmp_path):
    spec = {"experiment_id": "A1", "target_loops": 2}
    run = tmp_path / "A1"
    run.mkdir()
    identity = {
        "schema_version": 3,
        "protocol": "controlled_fixed_physical_v4",
        "experiment_id": "A1",
        "core": {"protocol": "controlled_fixed_physical_v4"},
        "core_sha256": "core",
    }
    (run / "experiment_identity.json").write_text(
        json.dumps(identity), encoding="utf-8"
    )
    (run / "run_status.json").write_text(json.dumps({
        "experiment_id": "A1",
        "state": "completed",
        "target_loop": 2,
        "loops_completed": 2,
    }), encoding="utf-8")
    _write_fake_checkpoint(run / "last.pt", 6)
    assert ec._run_health(run, spec)["complete"] is False
    _write_fake_checkpoint(run / "last.pt", 7)
    assert ec._run_health(run, spec)["complete"] is True
    (run / "last.pt").write_bytes(b"bad")
    assert ec._run_health(run, spec)["complete"] is False
