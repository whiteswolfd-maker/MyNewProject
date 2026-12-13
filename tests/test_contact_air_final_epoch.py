from __future__ import annotations

import pytest

from spherical_blast_pinn.contact_air import experiment_cli as ec
from spherical_blast_pinn.contact_air.experiment_eval import (
    EVALUATION_PROTOCOL_FINAL,
    EVALUATION_PROTOCOLS,
    EvaluationSettings,
    selection_from_report,
)


def test_final_epoch_is_the_only_evaluation_protocol():
    assert EVALUATION_PROTOCOLS == (EVALUATION_PROTOCOL_FINAL,)


def test_selection_score_is_only_mean_field_rl2():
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
    selection = selection_from_report(report, EvaluationSettings())
    assert selection["qualified"] is True
    assert selection["score"] == pytest.approx(0.2)
    assert selection["partial_coverage"] is True


def test_checkpoint_path_uses_completed_training_state(tmp_path):
    state = tmp_path / "last.pt"
    state.write_bytes(b"checkpoint")
    checkpoint, selected, role = ec._checkpoint_path(
        tmp_path,
        "auto",
        allow_unselected=False,
        protocol=EVALUATION_PROTOCOL_FINAL,
    )
    assert checkpoint == state
    assert selected is False
    assert role == "final"


def test_checkpoint_path_rejects_removed_selection_switch(tmp_path):
    (tmp_path / "last.pt").write_bytes(b"checkpoint")
    with pytest.raises(Exception, match="removed checkpoint-selection"):
        ec._checkpoint_path(
            tmp_path,
            "auto",
            allow_unselected=True,
            protocol=EVALUATION_PROTOCOL_FINAL,
        )
