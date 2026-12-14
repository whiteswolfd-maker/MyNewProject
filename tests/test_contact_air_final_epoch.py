from __future__ import annotations

import pytest

from spherical_blast_pinn.contact_air import experiment_cli as ec
from spherical_blast_pinn.contact_air.experiment_eval import (
    EVALUATION_PROTOCOL_FINAL,
    EvaluationSettings,
    score_from_report,
)


def test_final_epoch_is_the_only_evaluation_protocol():
    from spherical_blast_pinn.contact_air.cli import build_parser

    parser = build_parser()
    args = ["evaluate-split", "--config", "config", "--manifest", "manifest",
            "--experiment-dir", "run", "--split", "validation"]
    assert parser.parse_args(args).protocol == EVALUATION_PROTOCOL_FINAL == "final_epoch"
    with pytest.raises(SystemExit):
        parser.parse_args(args + ["--protocol", "other"])
    with pytest.raises(SystemExit):
        parser.parse_args(args + ["--checkpoint", "arbitrary.pt"])


def test_validation_score_is_only_mean_field_rl2():
    report = {
        "air": {
            "fields": {
                "rho": {"relative_l2": 0.1, "coverage": 0.98},
                "u": {"relative_l2": 0.2, "coverage": 0.98},
                "p": {"relative_l2": 0.3, "coverage": 0.98},
            }
        },
        "contact": {
            "requested": 4,
            "evaluable": 1,
            "evaluable_coverage": 0.25,
            "violation_rmse": 999.0,
        },
    }
    summary = score_from_report(report, EvaluationSettings())
    assert summary["qualified"] is True
    assert summary["score"] == pytest.approx(0.2)
    assert summary["partial_coverage"] is True


def test_checkpoint_path_uses_completed_training_state(tmp_path):
    state = tmp_path / "last.pt"
    state.write_bytes(b"checkpoint")
    assert ec._final_checkpoint_path(tmp_path) == state
    state.unlink()
    (tmp_path / "intermediate.pt").write_bytes(b"checkpoint")
    with pytest.raises(ec.ExperimentCommandError, match="last.pt"):
        ec._final_checkpoint_path(tmp_path)


def test_table_rejects_incomplete_or_duplicated_plan(tmp_path):
    import json
    from scripts import build_experiment_results as results

    path = tmp_path / "plan.json"
    specs = [{"mode": name, "budget_key": "1.00"} for name in results.MODE_ORDER]
    for invalid in (specs[:-1], specs + specs[:1], specs[:-1] + specs[:1]):
        path.write_text(json.dumps({"official": invalid}), encoding="utf-8")
        with pytest.raises(ValueError, match="one run"):
            results._plan_jobs(path, None, gap=True)
    path.write_text(json.dumps({"official": specs, "target_loops": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="formal loops"):
        results._plan_jobs(path, None, gap=True)


def test_common_support_pairs_use_aligned_rows_and_left_minus_right():
    from scripts import build_experiment_results as results

    common = [{
        "condition": "A",
        "region": None,
        "variable": "p",
        "reference_valid": 100,
        "common_rows": 80,
        "common_support_fraction": 0.8,
        "modes": {
            "full": {
                "normalized_rmse_percent": 12.0,
                "normalized_mae_percent": None,
            },
            "no_pde": {
                "normalized_rmse_percent": 10.0,
                "normalized_mae_percent": None,
            },
            "ann": {
                "normalized_rmse_percent": 15.0,
                "normalized_mae_percent": None,
            },
        },
    }]
    pairs = results._common_support_pairs(common)
    by_comparison = {
        row["comparison"]: row for row in pairs
    }
    assert by_comparison["Full PINN - PINN w/o PDE"][
        "difference_percentage_points"
    ] == pytest.approx(2.0)
    assert by_comparison["Full PINN - ANN"][
        "difference_percentage_points"
    ] == pytest.approx(-3.0)
    assert all(row["sign_convention"] == "left_minus_right" for row in pairs)
    assert all(row["common_rows"] == 80 for row in pairs)


def test_validation_contribution_handles_zero_denominator_and_is_data_driven():
    from scripts import analyze_experiment_errors as diagnostics

    unchanged = {
        "mean_rl2_percent": 5.0,
        "rho_rl2_percent": 4.0,
        "u_rl2_percent": 5.0,
        "p_rl2_percent": 6.0,
    }
    contributions = diagnostics._contribution_parts(unchanged, unchanged)
    assert contributions["rho_contribution_percent"] is None
    assert contributions["u_contribution_percent"] is None
    assert contributions["p_contribution_percent"] is None

    before = {
        "mean_rl2_percent": 0.0,
        "rho_rl2_percent": 0.0,
        "u_rl2_percent": 0.0,
        "p_rl2_percent": 0.0,
    }
    after = {
        "mean_rl2_percent": 1.0,
        "rho_rl2_percent": 3.0,
        "u_rl2_percent": 0.0,
        "p_rl2_percent": 0.0,
    }
    contributions = diagnostics._contribution_parts(before, after)
    assert contributions["rho_contribution_percent"] == pytest.approx(100.0)
    assert contributions["u_contribution_percent"] == pytest.approx(0.0)
    assert contributions["p_contribution_percent"] == pytest.approx(0.0)
    assert diagnostics._contribution_text(None) == "NA"
