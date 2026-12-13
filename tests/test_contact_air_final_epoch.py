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


def test_partial_coverage_keeps_metrics_but_excludes_incomplete_pairs():
    from scripts import build_experiment_results as results

    a = dict(condition="A", mode="full", p_rl2_percent=10, p_coverage=0.5,
             u_rl2_percent=2, u_coverage=1)
    b = dict(a, mode="ann", p_coverage=1, u_rl2_percent=4)
    assert [row["metric"] for row in results._paired([a, b])] == ["u_rl2_percent"]
    assert a["p_rl2_percent"] == 10
