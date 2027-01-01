from __future__ import annotations

from pathlib import Path

import pytest

from spherical_blast_pinn.contact_air import experiment_cli as ec
from spherical_blast_pinn.contact_air.experiment_eval import (
    EVALUATION_PROTOCOL_FINAL,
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


def test_checkpoint_path_requires_completed_training_and_last_pt(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from spherical_blast_pinn.contact_air import experiment_protocol as protocol
    from spherical_blast_pinn.contact_air.cli import build_parser

    monkeypatch.setattr(ec, "load_manifest", lambda _: SimpleNamespace(
        metadata={"manifest_digest": "test"}
    ))
    args = build_parser().parse_args([
        "evaluate-split", "--config", str(
            Path(__file__).resolve().parents[1]
            / "configs/contact_air/experiments/controlled.yaml"
        ), "--manifest", "manifest", "--experiment-dir", str(tmp_path),
        "--split", "validation",
    ])
    identity = {
        "schema_version": protocol.IDENTITY_SCHEMA_VERSION,
        "protocol": protocol.PROTOCOL_NAME,
        "core": {"protocol": protocol.PROTOCOL_NAME, "loops": 2, "manifest_digest": "test"},
    }
    (tmp_path / "experiment_identity.json").write_text(json.dumps(identity))
    (tmp_path / "intermediate.pt").write_bytes(b"checkpoint")
    with pytest.raises(ec.ExperimentCommandError, match="completed"):
        ec.command_evaluate_split(args)
    (tmp_path / "run_status.json").write_text(json.dumps({
        "state": "completed", "loops_completed": 2,
    }))
    with pytest.raises(ec.ExperimentCommandError, match="last.pt"):
        ec.command_evaluate_split(args)


def test_table_rejects_incomplete_or_duplicated_plan(tmp_path):
    import json
    from scripts import build_experiment_results as results

    path = tmp_path / "plan.json"
    specs = [{"experiment_id": f"{condition}{i}"}
             for condition in "ABCD" for i in (1, 2, 3)]
    for invalid in (specs[:-1], specs + specs[:1], specs[:-1] + specs[:1]):
        path.write_text(json.dumps({"protocol": results.PROTOCOL_NAME, "official": invalid}))
        with pytest.raises(ValueError, match="12-entry"):
            results._load_plan(path)
