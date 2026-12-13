"""Fixed-budget evaluation protocol contracts.

These tests use the same small engineering fixtures as the split tests.  They
prove protocol separation, checkpoint completeness and summary visibility; they
are not TNT accuracy results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from spherical_blast_pinn.contact_air import experiment_cli as ec
from spherical_blast_pinn.contact_air import experiments as ex
from spherical_blast_pinn.contact_air.data import save_case
from spherical_blast_pinn.contact_air.experiment_eval import (
    EVALUATION_PROTOCOL_FIXED_BUDGET,
    EVALUATION_PROTOCOL_SELECTED,
    EVALUATION_RULE_VERSION,
)
from spherical_blast_pinn.contact_air.testing import synthetic_case_for


ROOT = Path(__file__).resolve().parent.parent


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_checkpoint(
    path: Path, *, loop: int, target_loops: int, core_sha256: str,
    experiment_id: str, case_id: str, seed: int = 7,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "spherical_blast_pinn.contact_air_checkpoint",
        "version": 6,
        "loop": int(loop),
        "config": {
            "loops": int(target_loops),
            "seed": int(seed),
            "n_pde": 8,
            "n_data": 8,
            "n_contact": 6,
        },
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


def _setup(tmp_path: Path):
    case = synthetic_case_for(
        0.05, case_id="tnt_50mm", n_frames=21, n_radial=400
    )
    cache = tmp_path / "cache.npz"
    save_case(case, cache)
    settings = ex.SplitSettings(
        split_seed=71,
        subset_seed=72,
        validation_seed=73,
        test_seed=74,
        diagnostic_seed=75,
        block_frames=1,
        min_candidate_frames=6,
        validation_max_points_per_case=40,
        test_max_points_per_case=40,
    )
    manifest = ex.build_manifest(
        [case], settings,
        cache_paths={case.case_id: str(cache)},
        config={"sha256": "candidate-config"},
        code=ex.code_fingerprint(ROOT),
        repo_root=ROOT,
    )
    return case, cache, manifest


def _identity_payload(
    *, case_id: str, experiment_id: str, manifest_digest: str,
    cache_sha256: str, mode: str = "full", seed: int = 7, loops: int = 1,
) -> dict:
    core = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "case_id": case_id,
        "cache_sha256": cache_sha256,
        "manifest_digest": manifest_digest,
        "mode": mode,
        "budget_fraction": 0.10,
        "budget_key": "0.10",
        "train_seed": seed,
        "init_seed": seed,
        "train_sampling_seed": seed,
        "loops": loops,
        "training_signature": {"train_config": {}},
    }
    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "core": core,
        "core_sha256": ex.sha256_text(ex.canonical_json(core)),
        "config_path": "configs/contact_air/r50_joint.yaml",
        "config_sha256": "candidate-config",
        "code": {"vcs": "none"},
    }


def _make_fixed_run(
    tmp_path: Path, *, case, cache, manifest, mode="full", seed=7,
    loops=1, suffix="", include_report=True,
) -> tuple[Path, dict, dict]:
    identifier = f"{case.case_id}__{mode}__air010__seed{seed}{suffix}"
    run_dir = tmp_path / "runs" / identifier
    identity = _identity_payload(
        case_id=case.case_id, experiment_id=identifier,
        manifest_digest=manifest.metadata["manifest_digest"],
        cache_sha256=ex.file_sha256(cache), mode=mode, seed=seed, loops=loops,
    )
    _write_json(run_dir / "experiment_identity.json", identity)
    _write_checkpoint(
        run_dir / "last.pt", loop=loops, target_loops=loops,
        core_sha256=identity["core_sha256"], experiment_id=identifier,
        case_id=case.case_id, seed=seed,
    )
    _write_json(run_dir / "run_metadata.json", {
        "identity": identity,
        "loops_completed": loops,
        "target_loop": loops,
        "wall_time_s": 12.5,
    })
    _write_json(run_dir / "run_status.json", {
        "experiment_id": identifier,
        "state": "completed",
        "best_available": False,
        "target_loop": loops,
        "loops_completed": loops,
    })
    spec = {
        "experiment_id": identifier,
        "case_id": case.case_id,
        "mode": mode,
        "budget_fraction": 0.10,
        "budget_key": "0.10",
        "train_seed": seed,
        "target_loops": loops,
        "gap": False,
        "output_dir": str(run_dir),
        "manifest_digest": manifest.metadata["manifest_digest"],
    }
    return run_dir, identity, spec


def _fixed_report(
    run_dir: Path, identity: dict, spec: dict, manifest,
) -> dict:
    rows = int(manifest.case_array(
        spec["case_id"], "air_validation_eval_rows"
    ).size)
    contact_rows = int(manifest.case_array(
        spec["case_id"], "contact_validation"
    ).size)
    coverage = 0.95
    evaluable = int(round(rows * coverage))
    out = rows - evaluable
    fields = {
        name: {
            "requested": rows, "reference_valid": rows, "in_domain": evaluable,
            "evaluable": evaluable, "out_of_domain": out,
            "non_finite_prediction": 0, "evaluation_failure": 0,
            "other_failure": 0, "coverage": coverage,
            "rmse": 0.1, "mae": 0.1, "max_abs": 0.2,
        }
        for name in ("rho", "u", "p")
    }
    split_identity = ec._split_identity(
        manifest, spec["case_id"], "validation"
    )
    manifest_config = manifest.metadata.get("config", {}) or {}
    config_lineage = {
        "manifest_config_path": manifest_config.get("path"),
        "manifest_config_sha256": manifest_config.get("sha256"),
        "training_config_path": identity.get("config_path"),
        "training_config_sha256": identity.get("config_sha256"),
        "fingerprints_match": (
            manifest_config.get("sha256") == identity.get("config_sha256")
        ),
    }
    evaluation_identity, identity_sha = ec._evaluation_identity(
        protocol=EVALUATION_PROTOCOL_FIXED_BUDGET,
        split="validation",
        split_identity=split_identity,
        checkpoint_role="last",
        selected_by_validation=False,
        target_loops=int(spec["target_loops"]),
    )
    info, problems = ec._inspect_checkpoint(run_dir / "last.pt")
    assert not problems and info is not None
    training = ec._training_identity_snapshot(identity, info)
    checkpoint_sha = ex.file_sha256(run_dir / "last.pt")
    return {
        "schema_version": 1,
        "case_id": spec["case_id"],
        "experiment_id": spec["experiment_id"],
        "manifest_digest": manifest.metadata["manifest_digest"],
        "experiment_identity_core_sha256": identity["core_sha256"],
        "split": "validation",
        "evaluation_protocol": EVALUATION_PROTOCOL_FIXED_BUDGET,
        "evaluation_rule_version": EVALUATION_RULE_VERSION,
        "checkpoint": str(run_dir / "last.pt"),
        "checkpoint_role": "last",
        "checkpoint_loop": int(spec["target_loops"]),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_internal_loop": int(spec["target_loops"]),
        "checkpoint_target_loops": int(spec["target_loops"]),
        "checkpoint_experiment_core_sha256": identity["core_sha256"],
        "selected_by_validation": False,
        "target_loops": int(spec["target_loops"]),
        "training_identity": training,
        "split_identity": split_identity,
        "config_lineage": config_lineage,
        "evaluation_identity": evaluation_identity,
        "evaluation_identity_sha256": identity_sha,
        "mode": spec["mode"],
        "budget_fraction": spec["budget_fraction"],
        "train_seed": spec["train_seed"],
        "evaluation_rows": rows,
        "contact_rows": contact_rows,
        "training_wall_time_s": 12.5,
        "air": {
            "requested": rows,
            "reference_valid": rows * 3,
            "evaluable": evaluable * 3,
            "coverage": coverage,
            "out_of_domain_total": out * 3,
            "non_finite_total": 0,
            "evaluation_failure_total": 0,
            "other_failure_total": 0,
            "fields": fields,
        },
        "contact": {
            "reference_frames": contact_rows,
            "requested": contact_rows,
            "evaluable": contact_rows,
            "evaluable_frames": contact_rows,
            "inside_interval": contact_rows,
            "below_interval": 0,
            "above_interval": 0,
            "non_finite_prediction": 0,
            "evaluation_failure": 0,
            "coverage": 1.0,
            "inside_coverage": 1.0,
            "evaluable_coverage": 1.0,
            "violation_mean": 0.01,
            "violation_mae": 0.01,
            "violation_rmse": 0.02,
            "violation_p95": 0.03,
            "violation_max": 0.04,
            "violation_mean_mm": 1.0,
            "violation_mae_mm": 1.0,
            "violation_rmse_mm": 2.0,
            "violation_p95_mm": 3.0,
            "violation_max_mm": 4.0,
            "cells_rmse": 20.0,
        },
        "metrics": {
            "rho_rmse": 0.1, "u_rmse": 0.1, "p_rmse": 0.1,
            "rho_mae": 0.1, "u_mae": 0.1, "p_mae": 0.1,
            "contact_violation_mean": 0.01,
            "contact_violation_mae": 0.01,
            "contact_violation_rmse": 0.02,
            "contact_violation_p95": 0.03,
            "contact_violation_max": 0.04,
            "contact_violation_coverage": 1.0,
            "contact_evaluable_coverage": 1.0,
        },
        "selection": {
            "qualified": False,
            "score": None,
            "raw_score": 0.2,
            "gate_reasons": ["partial air coverage"],
            "coverage_complete": False,
            "coverage_reasons": ["partial air coverage"],
            "partial_coverage": True,
        },
    }


def test_default_protocol_still_requires_best_and_fixed_budget_uses_last(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_checkpoint(
        run_dir / "last.pt", loop=1, target_loops=1,
        core_sha256="core", experiment_id="exp", case_id="c",
    )
    with pytest.raises(ec.ExperimentCommandError):
        ec._checkpoint_path(
            run_dir, "auto", allow_unselected=False,
            protocol=EVALUATION_PROTOCOL_SELECTED,
        )
    path, selected, role = ec._checkpoint_path(
        run_dir, "auto", allow_unselected=False,
        protocol=EVALUATION_PROTOCOL_FIXED_BUDGET,
    )
    assert path.name == "last.pt"
    assert selected is False
    assert role == "last"
    with pytest.raises(ec.ExperimentCommandError):
        ec._checkpoint_path(
            run_dir, "best.pt", allow_unselected=False,
            protocol=EVALUATION_PROTOCOL_FIXED_BUDGET,
        )
    with pytest.raises(ec.ExperimentCommandError):
        ec._checkpoint_path(
            run_dir, "last.pt", allow_unselected=True,
            protocol=EVALUATION_PROTOCOL_FIXED_BUDGET,
        )


def test_fixed_budget_requires_completed_target_checkpoint(tmp_path):
    case, cache, manifest = _setup(tmp_path)
    run_dir, identity, _spec = _make_fixed_run(
        tmp_path, case=case, cache=cache, manifest=manifest, loops=4000
    )
    state, problems = ec._fixed_budget_run_checks(run_dir, identity)
    assert not problems
    assert state["target_loops"] == 4000
    assert state["loops_completed"] == 4000

    # A two-loop short run is not a 4000-loop fixed-budget result.
    _write_json(run_dir / "run_metadata.json", {
        "identity": identity, "loops_completed": 2, "target_loop": 4000,
        "wall_time_s": 1.0,
    })
    _write_checkpoint(
        run_dir / "last.pt", loop=2, target_loops=4000,
        core_sha256=identity["core_sha256"],
        experiment_id=identity["core"]["experiment_id"],
        case_id=case.case_id,
    )
    _state, problems = ec._fixed_budget_run_checks(run_dir, identity)
    assert any("stopped at loop 2" in problem for problem in problems)
    assert any("internal loop 2" in problem for problem in problems)

    # A corrupt checkpoint is rejected even if metadata says completed.
    _write_json(run_dir / "run_metadata.json", {
        "identity": identity, "loops_completed": 4000, "target_loop": 4000,
        "wall_time_s": 1.0,
    })
    (run_dir / "last.pt").write_bytes(b"x")
    _state, problems = ec._fixed_budget_run_checks(run_dir, identity)
    assert any("cannot be loaded" in problem for problem in problems)

    # Identity mismatch is rejected.
    _write_checkpoint(
        run_dir / "last.pt", loop=4000, target_loops=4000,
        core_sha256="different-core",
        experiment_id=identity["core"]["experiment_id"],
        case_id=case.case_id,
    )
    _state, problems = ec._fixed_budget_run_checks(run_dir, identity)
    assert any("identity hash" in problem for problem in problems)


def test_fixed_budget_report_protocol_and_stale_checkpoint(tmp_path):
    case, cache, manifest = _setup(tmp_path)
    run_dir, identity, spec = _make_fixed_run(
        tmp_path, case=case, cache=cache, manifest=manifest, loops=1
    )
    report = _fixed_report(run_dir, identity, spec, manifest)
    split_identity = ec._split_identity(manifest, case.case_id, "validation")
    plan = {"manifest_digest": manifest.metadata["manifest_digest"]}
    problems = ec._fixed_budget_report_problems(
        report, spec=spec, plan=plan, identity=identity,
        run_dir=run_dir, split_identity=split_identity,
    )
    assert problems == []
    assert ec._verify_report_identity(
        report, spec=spec, plan=plan, identity=identity, run_dir=run_dir,
        split="validation", expected_rows=report["evaluation_rows"],
        expected_contact_rows=report["contact_rows"], require_selected=False,
        expected_protocol=EVALUATION_PROTOCOL_FIXED_BUDGET,
    ) == []

    # The old protocol must not accept a fixed-budget report.
    assert any(
        "fixed_budget" in problem
        for problem in ec._verify_report_identity(
            report, spec=spec, plan=plan, identity=identity, run_dir=run_dir,
            split="validation", expected_rows=report["evaluation_rows"],
            expected_contact_rows=report["contact_rows"], require_selected=False,
            expected_protocol=EVALUATION_PROTOCOL_SELECTED,
        )
    )

    # Replacing the same path's checkpoint invalidates the report.
    _write_checkpoint(
        run_dir / "last.pt", loop=1, target_loops=1,
        core_sha256=identity["core_sha256"],
        experiment_id=identity["core"]["experiment_id"],
        case_id=case.case_id, seed=8,
    )
    problems = ec._fixed_budget_report_problems(
        report, spec=spec, plan=plan, identity=identity,
        run_dir=run_dir, split_identity=split_identity,
    )
    assert any("content changed" in problem for problem in problems)

    # Zero error at zero evaluable rows is forbidden.
    zero = json.loads(json.dumps(report))
    zero["air"]["fields"]["rho"]["evaluable"] = 0
    zero["air"]["fields"]["rho"]["coverage"] = 0.0
    zero["air"]["fields"]["rho"]["rmse"] = 0.0
    zero["air"]["fields"]["rho"]["out_of_domain"] = zero["air"]["fields"]["rho"][
        "reference_valid"
    ]
    problems = ec._report_coverage_problems(zero)
    assert any("RMSE must be null" in problem for problem in problems)


def test_fixed_budget_summary_keeps_partial_and_missing(tmp_path):
    case, cache, manifest = _setup(tmp_path)
    manifest_path = tmp_path / "manifest.npz"
    ex.save_manifest(manifest, manifest_path)
    manifest = ex.load_manifest(manifest_path)
    evaluation_dir = tmp_path / "evaluations"
    evaluation_dir.mkdir()
    run_dir, identity, spec = _make_fixed_run(
        tmp_path, case=case, cache=cache, manifest=manifest, loops=1
    )
    report = _fixed_report(run_dir, identity, spec, manifest)
    report_path = evaluation_dir / f"{spec['experiment_id']}.json"
    _write_json(report_path, report)
    # A foreign test report must not be used by fixed_budget.
    _write_json(run_dir / "test_report.json", {
        "sentinel": "not read by fixed_budget", "metrics": {"rho_rmse": 999.0}
    })
    # A second expected run is missing, and it breaks a contact pair.
    missing_spec = dict(spec)
    missing_spec["experiment_id"] = f"{case.case_id}__supervised__air010__seed7"
    missing_spec["mode"] = "supervised"
    missing_spec["output_dir"] = str(tmp_path / "runs" / missing_spec["experiment_id"])
    failed_spec = dict(spec)
    failed_spec["experiment_id"] = f"{case.case_id}__no_pde__air010__seed7"
    failed_spec["mode"] = "no_pde"
    failed_dir = tmp_path / "runs" / failed_spec["experiment_id"]
    failed_dir.mkdir()
    _write_json(failed_dir / "run_status.json", {
        "experiment_id": failed_spec["experiment_id"],
        "state": "failed",
        "error": "synthetic test failure",
    })
    failed_spec["output_dir"] = str(failed_dir)
    plan = {
        "case_id": case.case_id,
        "manifest_digest": manifest.metadata["manifest_digest"],
        "manifest_path": str(manifest_path),
        "output_root": str(tmp_path),
        "official": [spec, missing_spec, failed_spec],
        "pilot": [],
        "batch_1": [spec, missing_spec, failed_spec],
        "batch_2": [],
    }
    plan_path = tmp_path / "plan.json"
    _write_json(plan_path, plan)
    output = evaluation_dir / "summary.json"
    args = argparse.Namespace(
        plan=str(plan_path), batch="all", protocol=EVALUATION_PROTOCOL_FIXED_BUDGET,
        evaluation_dir=str(evaluation_dir), output=str(output),
        require_test=False, allow_incomplete=True,
    )
    assert ec.command_summarize_experiments(args) == 0
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["evaluation_protocol"] == EVALUATION_PROTOCOL_FIXED_BUDGET
    assert summary["failed"] == [failed_spec["experiment_id"]]
    assert summary["missing"] == [missing_spec["experiment_id"]]
    assert failed_spec["experiment_id"] in summary["report_missing"]
    assert missing_spec["experiment_id"] in summary["report_missing"]
    assert summary["report_valid"] == 1
    assert summary["groups"][0]["n_partial_coverage"] == 1
    assert summary["groups"][0]["n_full_coverage"] == 0
    assert summary["incomplete_pairs"]
    assert any(
        "supervised" in item.get("missing_modes", [])
        for item in summary["incomplete_pairs"]
    )
    assert summary["missing_seeds"]["supervised|0.10"]["missing"] == [7]
    assert summary["report_present"] == 1
    # The fixed summary does not read or expose test metrics.
    assert "999.0" not in output.read_text(encoding="utf-8")
    assert json.loads((run_dir / "test_report.json").read_text())["sentinel"] == (
        "not read by fixed_budget"
    )
    test_args = argparse.Namespace(**vars(args))
    test_args.require_test = True
    with pytest.raises(ec.ExperimentCommandError):
        ec.command_summarize_experiments(test_args)


def test_fixed_report_split_identity_uses_the_original_manifest(tmp_path):
    case, cache, manifest = _setup(tmp_path)
    val_rows = manifest.case_array(case.case_id, "air_validation_eval_rows")
    contact_rows = manifest.case_array(case.case_id, "contact_validation")
    split_identity = ec._split_identity(
        manifest, case.case_id, "validation"
    )
    assert split_identity["air_rows_count"] == val_rows.size
    assert split_identity["air_rows_sha256"] == ex.array_digest(val_rows)
    assert split_identity["contact_rows_count"] == contact_rows.size
    assert split_identity["contact_rows_sha256"] == ex.array_digest(contact_rows)
    # The fixed evaluation only reads these arrays; their bytes are unchanged.
    before = {
        key: np.array(value, copy=True)
        for key, value in manifest.arrays.items()
    }
    ec._split_identity(manifest, case.case_id, "validation")
    assert all(
        np.array_equal(before[key], manifest.arrays[key])
        for key in before
    )


def test_fixed_budget_not_selected_by_validation_and_no_best():
    runs = [
        {
            "experiment_id": "a", "mode": "full", "budget_key": "0.10",
            "train_seed": 1, "report_valid": True,
            "contact": {"requested": 10, "evaluable_coverage": 1.0},
            "metrics": {
                "contact_violation_mae_mm": 1.0,
                "contact_violation_rmse_mm": 2.0,
                "contact_violation_p95_mm": 3.0,
                "contact_violation_max_mm": 4.0,
            },
        },
        {
            "experiment_id": "b", "mode": "supervised", "budget_key": "0.10",
            "train_seed": 1, "report_valid": True,
            "contact": {"requested": 10, "evaluable_coverage": 1.0},
            "metrics": {
                "contact_violation_mae_mm": 1.5,
                "contact_violation_rmse_mm": 2.5,
                "contact_violation_p95_mm": 3.5,
                "contact_violation_max_mm": 4.5,
            },
        },
        {
            "experiment_id": "c", "mode": "no_pde", "budget_key": "0.10",
            "train_seed": 1, "report_valid": True,
            "contact": {"requested": 10, "evaluable_coverage": 1.0},
            "metrics": {
                "contact_violation_mae_mm": 1.2,
                "contact_violation_rmse_mm": 2.2,
                "contact_violation_p95_mm": 3.2,
                "contact_violation_max_mm": 4.2,
            },
        },
    ]
    differences, incomplete = ec._fixed_budget_contact_pairs(runs)
    assert not incomplete
    assert any(
        item["comparison"] == "full - supervised"
        and item["metric"] == "contact_violation_mae_mm"
        and item["value"] == pytest.approx(-0.5)
        for item in differences
    )


def _pair_row(mode, value, budget="1.00", seed=7):
    return {
        "mode": mode, "budget_key": budget, "train_seed": seed,
        "report_valid": True, "score": value,
        "contact": {"requested": 3, "evaluable_coverage": 1.0},
        "metrics": {
            f"contact_violation_{stat}_mm": value
            for stat in ("mae", "rmse", "p95", "max")
        },
    }


def test_data_only_summary_pairs_use_same_budget_and_seed():
    rows = [_pair_row("full", 1), _pair_row("no_pde", 2), _pair_row("data_only", 4)]
    expected = {"full - no_pde": -1, "full - data_only": -3, "no_pde - data_only": -2}
    assert ec._report_labels(rows)["data_only"] == "ANN (data only)"
    assert "supervised" not in ec._report_labels(rows)
    rows.extend([_pair_row("supervised", 9, "0.50", 3), _pair_row("full", 5, "0.50", 3)])
    expected["full - supervised"] = -4
    pairs = ec._paired_differences(rows, "score")["pairs"]
    assert {p["comparison"]: p["values"] for p in pairs} == {
        k: [v] for k, v in expected.items()
    }
    differences, incomplete = ec._fixed_budget_contact_pairs(rows)
    assert not incomplete
    assert len(differences) == 4 * len(expected)
    assert all(p["value"] == expected[p["comparison"]] for p in differences)


def test_data_only_summary_never_substitutes_legacy_supervised():
    rows = [_pair_row("full", 1), _pair_row("supervised", 2), _pair_row("data_only", 4)]
    assert ec._report_labels(rows)["supervised"] != ec._report_labels(rows)["data_only"]
    pairs = ec._paired_differences(rows, "score")["pairs"]
    assert {p["comparison"]: p["values"] for p in pairs} == {
        "full - supervised": [-1], "full - data_only": [-3],
    }
    rows[-1]["report_valid"] = False
    differences, incomplete = ec._fixed_budget_contact_pairs(rows)
    assert {p["comparison"] for p in differences} == {"full - supervised"}
    assert [p["missing_modes"] for p in incomplete] == [["data_only"]]
    assert not ec._paired_differences(
        [_pair_row("full", 1), _pair_row("data_only", 4, seed=8)], "score"
    )["pairs"]
