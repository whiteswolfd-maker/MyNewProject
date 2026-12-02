"""Candidate-config and formal-plan checks for the reuse audit."""
from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from spherical_blast_pinn.config import Config
from spherical_blast_pinn.contact_air import experiment_cli as ec
from spherical_blast_pinn.contact_air import experiments as ex
from spherical_blast_pinn.contact_air.data import save_case
from spherical_blast_pinn.contact_air.testing import synthetic_case_for
from spherical_blast_pinn.contact_air.trainer import TermPlan, seed_everything


ROOT = Path(__file__).resolve().parent.parent
AUDIT_PATH = ROOT / "scripts" / "audit_fixed_budget_reuse.py"
_spec = importlib.util.spec_from_file_location("fixed_budget_audit", AUDIT_PATH)
audit = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(audit)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _candidate_config(
    tmp_path: Path, *, loops: int = 2, contact_weight: float = 1.0,
) -> Config:
    values = {
        "contact_air": {
            "cases": [{
                "case_id": "syncase",
                "role": "train",
                "charge_radius_m": 0.05,
                "cache": str(tmp_path / "cache.npz"),
                "synthetic": True,
            }],
            "networks": {
                "time_input": "legacy",
                "contact": {"width": 8, "depth": 1},
                "air": {"width": 8, "depth": 1},
            },
            "sampling": {
                "n_pde": 8, "n_ic": 4, "n_right": 4,
                "n_data": 8, "n_contact": 6,
            },
            "training": {
                "loops": loops,
                "learning_rate": 1.0e-3,
                "n_schedule": 2,
                "log_every": 0,
                "checkpoint_every": 0,
                "validate_every": 0,
                "seed": 7,
                "gradient_clip": 0.0,
                "training_mode": "alternating",
                "contact_data_weight": contact_weight,
                "contact_normalization": "separation_radius",
                "contact_loss_shape": "quadratic",
            },
            "validation": {
                "holdout_fraction": 0.0, "data_points": 0, "contact_points": 0,
            },
            "experiments": {
                "schema_version": 1,
                "split_seed": 71,
                "subset_seed": 72,
                "validation_seed": 73,
                "test_seed": 74,
                "diagnostic_seed": 75,
                "block_frames": 1,
                "n_strata": 3,
                "fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
                "budgets": [0.10, 1.00],
                "modes": ["supervised", "no_pde", "full"],
                "train_seeds": [7],
                "init_seed_offset": 0,
                "sampling_seed_offset": 100000,
                "validation_max_points_per_case": 40,
                "test_max_points_per_case": 40,
                "min_candidate_frames": 6,
                "selection": {
                    "min_air_field_coverage": 0.0,
                    "min_contact_evaluable_coverage": 0.0,
                    "require_full_coverage": False,
                    "chunk_size": 8192,
                },
                "output_root": str(tmp_path),
                "gap": {"enabled": False, "tau_range": [0.4, 0.6]},
            },
        }
    }
    return Config.from_mapping(
        values, path=tmp_path / "candidate.yaml", root=tmp_path
    )


def _setup(tmp_path: Path, *, loops: int = 2, contact_weight: float = 1.0):
    config = _candidate_config(
        tmp_path, loops=loops, contact_weight=contact_weight
    )
    case = synthetic_case_for(
        0.05, case_id="syncase", n_frames=21, n_radial=120
    )
    cache = tmp_path / "cache.npz"
    save_case(case, cache)
    section = ec._cli()._section(config)
    settings = ec._split_settings(section)
    manifest = ex.build_manifest(
        [case], settings,
        cache_paths={case.case_id: str(cache)},
        config={
            "path": str(config.path),
            "sha256": config.sha256(),
            "root": str(config.root),
        },
        code=ex.code_fingerprint(ROOT),
        repo_root=ROOT,
    )
    manifest_path = tmp_path / "manifest.npz"
    ex.save_manifest(manifest, manifest_path)
    manifest = ex.load_manifest(manifest_path)
    return config, case, cache, manifest, manifest_path


def _make_run(
    tmp_path: Path, *, config, case, cache, manifest, manifest_path,
    mode: str = "full", budget: float = 0.10, seed: int = 7,
    run_loops: int = 2, plan_output_dir: Path | None = None,
):
    section = ec._cli()._section(config)
    payload = ec._experiment_payload(section)
    init_seed = seed + int(payload.get("init_seed_offset", 0))
    sampling_seed = seed + int(payload.get("sampling_seed_offset", 100000))
    identifier = ex.experiment_id(case.case_id, mode, budget, seed)
    run_dir = tmp_path / "runs" / identifier
    training_section = ec._training_section(
        section, sampling_seed=sampling_seed, max_loops=run_loops
    )
    seed_everything(init_seed)
    contact_net, air_net = ec._cli()._networks(training_section)
    init_sha = ex.parameter_fingerprint({
        "contact": contact_net, "air": air_net,
    })
    train_config = ec._cli()._train_config(training_section, None)
    signature = ex.training_signature(
        train_config,
        networks={"contact": contact_net, "air": air_net},
        time_input={
            "mode": contact_net.time_input_mode,
            "divisor": contact_net.similarity_input_divisor,
            "time_reference_s": contact_net.time_reference_s,
            "r0_input_gate": air_net.r0_input_gate,
            "include_r0_contact": contact_net.include_r0_feature,
            "include_r0_air": air_net.include_r0,
        },
    )
    term_plan = TermPlan.for_mode(mode)
    identity = ex.build_identity(
        experiment=identifier,
        case_id=case.case_id,
        cache_sha256=ex.file_sha256(cache),
        manifest_digest=manifest.metadata["manifest_digest"],
        mode=mode,
        budget=budget,
        train_seed=seed,
        init_seed=init_seed,
        sampling_seed=sampling_seed,
        settings=ec._split_settings(section),
        signature=signature,
        term_plan=term_plan.as_dict(),
        initial_parameter_sha256=init_sha,
        loops=run_loops,
        gap=False,
        code=ex.code_fingerprint(ROOT),
        config_sha256=config.sha256(),
        config_path=str(config.path),
        extra={
            "manifest_path": str(manifest_path),
            "cache_path": str(cache),
        },
    )
    _write_json(run_dir / "experiment_identity.json", identity)
    expanded_values = copy.deepcopy(config.values)
    expanded_values["contact_air"] = copy.deepcopy(training_section)
    expanded = Config.from_mapping(
        expanded_values, path=config.path, root=config.root
    )
    expanded.save(run_dir / "expanded_config.yaml")
    checkpoint_config = dataclasses.asdict(train_config)
    torch.save({
        "format": "spherical_blast_pinn.contact_air_checkpoint",
        "version": 5,
        "loop": run_loops,
        "config": checkpoint_config,
        "experiment": identity,
        "case_ids": [case.case_id],
        "contact_net_describe": contact_net.describe(),
        "air_net_describe": air_net.describe(),
        "term_plan": term_plan.as_dict(),
        "initial_parameter_sha256": init_sha,
        "opt_contact": {
            "state": {},
            "param_groups": [{"lr": train_config.learning_rate}],
        },
        "opt_air": {
            "state": {},
            "param_groups": [{"lr": train_config.learning_rate}],
        },
    }, run_dir / "last.pt")
    _write_json(run_dir / "run_metadata.json", {
        "identity": identity,
        "loops_completed": run_loops,
        "target_loop": run_loops,
        "wall_time_s": 1.0,
        "cache_sha256": ex.file_sha256(cache),
        "manifest_digest": manifest.metadata["manifest_digest"],
        "effective_learning_rates": {
            "contact": train_config.learning_rate,
            "air": train_config.learning_rate,
        },
    })
    _write_json(run_dir / "run_status.json", {
        "experiment_id": identifier,
        "state": "completed",
        "best_available": False,
        "target_loop": run_loops,
        "loops_completed": run_loops,
    })
    _write_json(run_dir / "run_overrides.json", {
        "max_loops": None,
        "train_seed": seed,
        "init_seed": init_seed,
        "train_sampling_seed": sampling_seed,
    })
    spec = {
        "experiment_id": identifier,
        "case_id": case.case_id,
        "mode": mode,
        "budget_fraction": budget,
        "budget_key": f"{budget:.2f}",
        "train_seed": seed,
        "init_seed": init_seed,
        "train_sampling_seed": sampling_seed,
        "target_loops": run_loops,
        "gap": False,
        "output_dir": str(plan_output_dir or run_dir),
        "manifest_digest": manifest.metadata["manifest_digest"],
    }
    return run_dir, spec


def _audit_case(
    tmp_path, *, run_loops=2, plan_loops=None, candidate_loops=2,
    contact_weight=1.0, plan_output_dir=None, run_config=None,
):
    config, case, cache, manifest, manifest_path = _setup(
        tmp_path, loops=candidate_loops, contact_weight=contact_weight
    )
    run_dir, spec = _make_run(
        tmp_path, config=run_config or config, case=case, cache=cache,
        manifest=manifest, manifest_path=manifest_path,
        run_loops=run_loops, plan_output_dir=plan_output_dir,
    )
    if plan_loops is not None:
        spec["target_loops"] = plan_loops
    plan = {
        "official": [spec], "pilot": [], "batch_1": [spec], "batch_2": [],
    }
    return audit.audit_runs(
        config=config, manifest=manifest, manifest_path=manifest_path,
        runs_root=tmp_path / "runs", plan=plan,
        formal_config=config, current_code=ex.code_fingerprint(ROOT),
    )


def test_audit_accepts_candidate_and_plan_match(tmp_path):
    payload = _audit_case(tmp_path, run_loops=2, candidate_loops=2)
    run = payload["runs"][0]
    assert run["status"] == "reusable"
    assert run["internal_consistent"] is True
    assert run["candidate_consistent"] is True
    assert payload["summary"]["ok"] is True


def test_audit_rejects_short_run_against_4000_loop_candidate(tmp_path):
    payload = _audit_case(
        tmp_path, run_loops=1, plan_loops=4000, candidate_loops=4000
    )
    run = payload["runs"][0]
    assert run["status"] == "rejected"
    assert run["internal_consistent"] is True
    assert run["candidate_consistent"] is False
    assert any(
        "loops" in problem or "target_loops" in problem
        for problem in run["candidate_problems"]
    )
    assert payload["summary"]["ok"] is False


def test_audit_rejects_internal_consistent_but_different_candidate(tmp_path):
    run_config = _candidate_config(tmp_path, loops=2, contact_weight=1.0)
    payload = _audit_case(
        tmp_path, run_loops=2, candidate_loops=2, contact_weight=2.0,
        run_config=run_config,
    )
    run = payload["runs"][0]
    assert run["status"] == "rejected"
    assert run["internal_consistent"] is True
    assert run["candidate_consistent"] is False
    assert any("training signature" in problem for problem in run["candidate_problems"])


def test_audit_marks_missing_evidence_cannot_verify(tmp_path):
    config, case, cache, manifest, manifest_path = _setup(tmp_path)
    run_dir, spec = _make_run(
        tmp_path, config=config, case=case, cache=cache,
        manifest=manifest, manifest_path=manifest_path,
    )
    (run_dir / "expanded_config.yaml").unlink()
    plan = {
        "official": [spec], "pilot": [], "batch_1": [spec], "batch_2": [],
    }
    payload = audit.audit_runs(
        config=config, manifest=manifest, manifest_path=manifest_path,
        runs_root=tmp_path / "runs", plan=plan,
        formal_config=config, current_code=ex.code_fingerprint(ROOT),
    )
    run = payload["runs"][0]
    assert run["status"] == "cannot_verify"
    assert run["internal_consistent"] is True
    assert run["candidate_consistent"] is False
    assert any(
        "expanded_config" in reason
        for reason in run["cannot_verify_reasons"]
    )


def test_audit_without_plan_is_cannot_verify(tmp_path):
    config, case, cache, manifest, manifest_path = _setup(tmp_path)
    _make_run(
        tmp_path, config=config, case=case, cache=cache,
        manifest=manifest, manifest_path=manifest_path,
    )
    payload = audit.audit_runs(
        config=config, manifest=manifest, manifest_path=manifest_path,
        runs_root=tmp_path / "runs", plan=None,
        formal_config=config, current_code=ex.code_fingerprint(ROOT),
    )
    run = payload["runs"][0]
    assert run["status"] == "cannot_verify"
    assert run["internal_consistent"] is True
    assert run["candidate_consistent"] is False
    assert any(
        "plan" in reason for reason in run["cannot_verify_reasons"]
    )


def test_audit_hashes_cache_bytes_not_only_recorded_strings(tmp_path):
    config, case, cache, manifest, manifest_path = _setup(tmp_path)
    run_dir, spec = _make_run(
        tmp_path, config=config, case=case, cache=cache,
        manifest=manifest, manifest_path=manifest_path,
    )
    # Recorded strings stay identical; the actual file bytes do not.
    with cache.open("ab") as handle:
        handle.write(b"corrupt-after-training")
    plan = {
        "official": [spec], "pilot": [], "batch_1": [spec], "batch_2": [],
    }
    payload = audit.audit_runs(
        config=config, manifest=manifest, manifest_path=manifest_path,
        runs_root=tmp_path / "runs", plan=plan,
        formal_config=config, current_code=ex.code_fingerprint(ROOT),
    )
    run = payload["runs"][0]
    assert run["status"] != "reusable"
    assert run["internal_consistent"] is False
    assert run["checks"]["metadata_cache_matches_actual_bytes"] is False


def test_audit_ignores_output_directory_only_difference(tmp_path):
    other_dir = tmp_path / "other-output"
    payload = _audit_case(
        tmp_path, run_loops=2, candidate_loops=2,
        plan_output_dir=other_dir,
    )
    run = payload["runs"][0]
    assert run["status"] == "reusable"
    assert run["plan_spec"]["output_dir"] == str(other_dir)
