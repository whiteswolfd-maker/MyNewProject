"""CLI commands for the controlled ContactNet/AirNet experiment.

These commands are registered on the single existing parser in
:mod:`spherical_blast_pinn.contact_air.cli`.  No second argument parser and no
second physical model exist here; the commands are thin orchestration around
the split manifest, the existing trainer and the fixed evaluation rows.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ..config import Config, load_config
from .data import CaseData
from .experiment_eval import (
    EvaluationSettings,
    evaluate_batch,
    per_row_payload,
)
from .experiment_trainer import ExperimentTrainer
from .experiments import (
    ExperimentError,
    LabelAccessTracker,
    SplitManifest,
    SplitSettings,
    audit_case,
    build_identity,
    build_manifest,
    build_matrix,
    check_manifest,
    code_fingerprint,
    experiment_id,
    file_sha256,
    fixed_batch_for_split,
    identity_matches,
    load_manifest,
    make_fixed_batch,
    parameter_fingerprint,
    save_manifest,
    training_case,
    training_signature,
    validation_case,
    budget_key,
)
from .sampling import SamplingStreams
from .trainer import (
    EXPERIMENT_MODES,
    TermPlan,
    ValidationSample,
    seed_everything,
)


class ExperimentCommandError(RuntimeError):
    """A controlled-experiment command cannot proceed."""


_MODE_DESCRIPTIONS = {
    "supervised": (
        "same architecture, given initial/boundary conditions and observations; "
        "no PDE residual and no interface-consistency residual.  It still uses "
        "the geometry and output transforms, so it is not a physics-free black box"
    ),
    "no_pde": (
        "same observations, initial/boundary and interface constraints as the "
        "full model, with only the two PDE targets removed"
    ),
    "full": "the complete existing physical model",
}


def _cli():
    from . import cli as module

    return module


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if hasattr(value, "detach"):
        return float(value.detach())
    return str(value)


def _write_json(path: Path | str, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return target


def _read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve(config: Config, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (config.root / path)


def _experiment_payload(section: Mapping[str, Any]) -> dict[str, Any]:
    payload = section.get("experiments")
    if not isinstance(payload, Mapping):
        raise ExperimentCommandError(
            "configuration has no contact_air.experiments block"
        )
    return dict(payload)


def _split_settings(section: Mapping[str, Any]) -> SplitSettings:
    return SplitSettings.from_mapping(_experiment_payload(section))


def _evaluation_settings(section: Mapping[str, Any]) -> EvaluationSettings:
    payload = _experiment_payload(section)
    return EvaluationSettings.from_mapping(payload.get("selection"))


def _output_root(config: Config, section: Mapping[str, Any]) -> Path:
    payload = _experiment_payload(section)
    return _resolve(
        config, payload.get("output_root", "outputs/contact_air_experiments")
    )


def _default_manifest_path(config: Config, section: Mapping[str, Any]) -> Path:
    return _output_root(config, section) / "split" / "split_manifest.npz"


def _case_specs(section: Mapping[str, Any]) -> list[dict[str, Any]]:
    specs = [dict(spec) for spec in section.get("cases", []) or []]
    if not specs:
        raise ExperimentCommandError("contact_air.cases is empty")
    return specs


def _train_specs(
    section: Mapping[str, Any], case_id: str | None = None,
) -> list[dict[str, Any]]:
    specs = [
        spec for spec in _case_specs(section)
        if str(spec.get("role", "train")) == "train"
    ]
    if case_id is not None:
        specs = [spec for spec in specs if str(spec.get("case_id")) == case_id]
    if not specs:
        raise ExperimentCommandError(
            f"no train case matches {case_id!r} in contact_air.cases"
        )
    return specs


def _load_cases(
    config: Config,
    section: Mapping[str, Any],
    specs: Sequence[Mapping[str, Any]],
    *,
    allow_synthetic: bool,
) -> list[CaseData]:
    cli = _cli()
    return [
        cli._make_case(
            section, dict(spec), config, allow_synthetic=allow_synthetic
        )
        for spec in specs
    ]


def _cache_path(config: Config, spec: Mapping[str, Any]) -> Path:
    value = spec.get("cache")
    if not value:
        raise ExperimentCommandError(
            f"case {spec.get('case_id')!r} has no cache; experiments require a "
            "real cache built from a standard 1D source"
        )
    path = _resolve(config, value)
    if not path.is_file():
        raise ExperimentCommandError(f"case cache {path} does not exist")
    return path


def _standard_path(
    config: Config, spec: Mapping[str, Any], case: CaseData,
) -> Path | None:
    value = spec.get("standard")
    if value is None:
        value = case.source.get("source_path")
    if value is None:
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = config.root / path
    return path


def _manifest_config_payload(config: Config) -> dict[str, Any]:
    return {
        "path": str(config.path),
        "sha256": config.sha256(),
        "root": str(config.root),
    }


# ---------------------------------------------------------------------------
# audit-data
# ---------------------------------------------------------------------------
def command_audit_data(args) -> int:
    config = load_config(args.config)
    section = _cli()._section(config)
    specs = _case_specs(section)
    if args.case is not None:
        specs = [spec for spec in specs if str(spec.get("case_id")) == args.case]
        if not specs:
            raise ExperimentCommandError(
                f"no configured case {args.case!r} to audit"
            )
    cases = _load_cases(config, section, specs, allow_synthetic=True)
    rows = []
    for spec, case in zip(specs, cases):
        cache_path = _cache_path(config, spec)
        standard_path = _standard_path(config, spec, case)
        rows.append(audit_case(
            case,
            cache_path=cache_path,
            standard_path=standard_path,
            role=str(spec.get("role", "train")),
        ))
    payload = {
        "schema_version": 1,
        "created_utc": _now(),
        "config": str(args.config),
        "config_sha256": config.sha256(),
        "code": code_fingerprint(config.root),
        "cases": rows,
        "ok": all(row.get("ok") for row in rows),
    }
    output = (
        Path(args.output) if args.output else
        _output_root(config, section) / "audit" / "data_audit.json"
    )
    _write_json(output, payload)
    print(json.dumps({
        key: value for key, value in payload.items() if key != "cases"
    }, indent=2, default=_json_default))
    for row in rows:
        print(json.dumps({
            "case_id": row["case_id"],
            "ok": row["ok"],
            "problems": row["problems"],
            "warnings": row["warnings"],
            "fields": row["fields"],
            "contact": row["contact"],
            "shock": row["shock"],
            "standard_digest_matches": row["standard"].get("digest_matches"),
        }, indent=2, default=_json_default))
    print(f"written: {output}")
    return 0 if payload["ok"] else 1


# ---------------------------------------------------------------------------
# build-split / check-split
# ---------------------------------------------------------------------------
def _build_manifest_from_config(
    config: Config,
    section: Mapping[str, Any],
    specs: Sequence[Mapping[str, Any]],
    settings: SplitSettings,
) -> SplitManifest:
    cases = _load_cases(config, section, specs, allow_synthetic=False)
    cache_paths: dict[str, Path] = {}
    standard_paths: dict[str, Path] = {}
    for spec, case in zip(specs, cases):
        cache_paths[case.case_id] = _cache_path(config, spec)
        standard = _standard_path(config, spec, case)
        if standard is not None:
            standard_paths[case.case_id] = standard
    return build_manifest(
        cases, settings,
        cache_paths={key: str(value) for key, value in cache_paths.items()},
        standard_paths={key: str(value) for key, value in standard_paths.items()},
        config=_manifest_config_payload(config),
        code=code_fingerprint(config.root),
        repo_root=config.root,
    )


def command_build_split(args) -> int:
    config = load_config(args.config)
    section = _cli()._section(config)
    settings = _split_settings(section)
    specs = _train_specs(section, args.case)
    manifest = _build_manifest_from_config(config, section, specs, settings)
    output = (
        Path(args.output) if args.output else _default_manifest_path(config, section)
    )
    save_manifest(manifest, output)
    payload = {
        "manifest": str(output),
        "sidecar": str(output.with_suffix(".json")),
        "manifest_digest": manifest.metadata.get("manifest_digest"),
        "code": manifest.metadata.get("code"),
        "config_sha256": manifest.metadata.get("config", {}).get("sha256"),
        "cases": [
            {
                "case_id": entry["case_id"],
                "solve_range_s": entry["solve_range_s"],
                "frame_split": entry["frame_split"],
                "labels": entry["labels"],
                "initial_condition_rows": entry["initial_condition_rows"],
            }
            for entry in manifest.metadata["cases"]
        ],
    }
    print(json.dumps(payload, indent=2, default=_json_default))
    print(f"written: {output}")
    return 0


def command_check_split(args) -> int:
    config = load_config(args.config)
    section = _cli()._section(config)
    specs = _train_specs(section, args.case)
    cases = _load_cases(config, section, specs, allow_synthetic=False)
    cache_paths = {
        spec["case_id"]: str(_cache_path(config, spec)) for spec in specs
    }
    manifest = load_manifest(args.manifest)
    report = check_manifest(
        manifest, cases,
        cache_paths=cache_paths,
        config_sha256=config.sha256(),
        code=code_fingerprint(config.root),
        require_code_match=not args.allow_code_change,
    )
    output = (
        Path(args.output) if args.output else
        Path(args.manifest).with_name("split_check.json")
    )
    _write_json(output, report)
    print(json.dumps(report, indent=2, default=_json_default))
    print(f"written: {output}")
    return 0 if report["ok"] else 1


# ---------------------------------------------------------------------------
# plan-experiments
# ---------------------------------------------------------------------------
def command_plan_experiments(args) -> int:
    config = load_config(args.config)
    section = _cli()._section(config)
    _require_alternating(section)
    settings = _split_settings(section)
    payload = _experiment_payload(section)
    specs = _train_specs(section, args.case)
    cases = _load_cases(config, section, specs, allow_synthetic=False)
    cache_paths = {
        spec["case_id"]: str(_cache_path(config, spec)) for spec in specs
    }
    manifest_path = (
        Path(args.manifest) if args.manifest else _default_manifest_path(config, section)
    )
    manifest = load_manifest(manifest_path)
    check = check_manifest(
        manifest, cases, cache_paths=cache_paths,
        config_sha256=config.sha256(),
        code=code_fingerprint(config.root),
        require_code_match=not args.allow_code_change,
    )
    if not check["ok"]:
        raise ExperimentCommandError(
            "split manifest does not match the current data/config/code: "
            + "; ".join(check["problems"][:5])
        )
    if len(cases) != 1:
        raise ExperimentCommandError(
            "the controlled matrix plans one case at a time; pass --case when "
            "more than one train case is configured"
        )
    case = cases[0]
    modes = [str(value) for value in payload.get(
        "modes", ["supervised", "no_pde", "full"]
    )]
    seeds = [int(value) for value in payload.get(
        "train_seeds", [20261211, 20261212, 20261213]
    )]
    pilot_block = dict(payload.get("pilot", {}) or {})
    gap = bool(args.gap) or bool(payload.get("gap", {}).get("enabled", False))
    output_root = _output_root(config, section)
    target_loops = int((section.get("training", {}) or {}).get("loops", 0))
    if target_loops <= 0:
        raise ExperimentCommandError(
            "contact_air.training.loops must be positive for a formal plan"
        )
    matrix = build_matrix(
        case_id=case.case_id,
        manifest_digest=manifest.metadata.get("manifest_digest"),
        settings=settings,
        modes=modes,
        train_seeds=seeds,
        output_root=output_root,
        target_loops=target_loops,
        init_seed_offset=int(payload.get("init_seed_offset", 0)),
        sampling_seed_offset=int(payload.get("sampling_seed_offset", 100000)),
        pilot_modes=pilot_block.get("modes", ["supervised", "full"]),
        pilot_budget=float(pilot_block.get("budget", 0.10)),
        pilot_seed=(
            None if pilot_block.get("seed") is None
            else int(pilot_block["seed"])
        ),
        gap=gap,
    )
    matrix.update({
        "config_path": str(args.config),
        "config_sha256": config.sha256(),
        "manifest_path": str(manifest_path),
        "target_loops": target_loops,
        "case_id": case.case_id,
        "gap_tau_range": (
            None if settings.gap_tau_range is None
            else list(settings.gap_tau_range)
        ),
    })
    output = (
        Path(args.output) if args.output else
        output_root / ("matrix_plan_gap.json" if gap else "matrix_plan.json")
    )
    if args.dry_run:
        print(json.dumps(matrix, indent=2, default=_json_default))
        print("dry-run: no matrix file written", file=sys.stderr)
        return 0
    _write_json(output, matrix)
    print(json.dumps({
        "matrix": str(output),
        "counts": matrix["counts"],
        "pilot": [item["experiment_id"] for item in matrix["pilot"]],
        "first_official": [
            item["experiment_id"] for item in matrix["official"][:5]
        ],
        "gap": gap,
    }, indent=2, default=_json_default))
    print(f"written: {output}")
    return 0


# ---------------------------------------------------------------------------
# run-experiment
# ---------------------------------------------------------------------------
def _require_alternating(section: Mapping[str, Any]) -> None:
    training = dict(section.get("training", {}) or {})
    mode = str(training.get("training_mode", "alternating"))
    if mode != "alternating":
        raise ExperimentCommandError(
            f"controlled experiments require training_mode='alternating' "
            f"(current {mode!r}); the joint trainer is a different optimization "
            "path and is not part of this comparison"
        )


def _training_section(
    section: Mapping[str, Any], *, sampling_seed: int, max_loops: int | None,
) -> dict[str, Any]:
    _require_alternating(section)
    updated = copy.deepcopy(dict(section))
    training = dict(updated.get("training", {}) or {})
    training["seed"] = int(sampling_seed)
    if max_loops is not None:
        training["loops"] = int(max_loops)
    updated["training"] = training
    validation = dict(updated.get("validation", {}) or {})
    validation["holdout_fraction"] = 0.0
    validation["data_points"] = 0
    validation["contact_points"] = 0
    updated["validation"] = validation
    return updated


def _status_payload(
    *, experiment: str, state: str, started: str | None = None,
    finished: str | None = None, wall: float | None = None,
    loops: int | None = None, best_available: bool | None = None,
    error: str | None = None, extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment_id": experiment,
        "state": state,
        "started_utc": started,
        "finished_utc": finished,
        "wall_time_s": wall,
        "loops": loops,
        "best_available": best_available,
        "error": error,
        **dict(extra or {}),
    }


def command_run_experiment(args) -> int:
    config = load_config(args.config)
    section = _cli()._section(config)
    settings = _split_settings(section)
    payload = _experiment_payload(section)
    evaluation_settings = _evaluation_settings(section)
    manifest = load_manifest(args.manifest)
    case_id = args.case
    specs = _train_specs(section, case_id)
    if len(specs) != 1:
        raise ExperimentCommandError(
            "run-experiment needs exactly one training case; pass --case"
        )
    spec = specs[0]
    case_id = str(spec["case_id"])
    case = _load_cases(config, section, specs, allow_synthetic=False)[0]
    cache_path = _cache_path(config, spec)
    check = check_manifest(
        manifest, [case], cache_paths={case_id: str(cache_path)},
        config_sha256=config.sha256(),
        code=code_fingerprint(config.root),
        require_code_match=True,
    )
    if not check["ok"]:
        raise ExperimentCommandError(
            "split manifest does not match the current data/config/code: "
            + "; ".join(check["problems"][:5])
        )
    mode = str(args.mode)
    term_plan = TermPlan.for_mode(mode)
    budget = float(args.budget)
    gap = bool(args.gap) or bool(payload.get("gap", {}).get("enabled", False))
    if gap:
        if settings.gap_tau_range is None:
            raise ExperimentCommandError(
                "gap run requested, but contact_air.experiments.gap is disabled"
            )
        if not math.isclose(budget, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ExperimentCommandError(
                "the first gap experiment uses all candidate labels outside the "
                "gap; budget must be 1.00"
            )
    elif budget_key(budget) not in {
        budget_key(value) for value in settings.budgets
    }:
        raise ExperimentCommandError(
            f"budget {budget!r} is not one of the manifest budgets "
            f"{[budget_key(value) for value in settings.budgets]}"
        )
    train_seed = int(args.train_seed)
    init_seed = train_seed + int(payload.get("init_seed_offset", 0))
    sampling_seed = train_seed + int(payload.get("sampling_seed_offset", 100000))
    identifier = experiment_id(case_id, mode, budget, train_seed, gap=gap)
    run_dir = (
        Path(args.output_dir) if args.output_dir
        else _output_root(config, section) / "runs" / identifier
    )
    train_case = training_case(case, manifest, budget=budget, gap=gap)
    val_case = validation_case(case)
    val_batch = make_fixed_batch(
        case,
        manifest.case_array(case_id, "air_validation_eval_rows"),
        manifest.case_array(case_id, "contact_validation"),
    )
    training_section = _training_section(
        section, sampling_seed=sampling_seed, max_loops=args.max_loops
    )
    seed_everything(init_seed)
    contact_net, air_net = _cli()._networks(training_section)
    init_sha = parameter_fingerprint({
        "contact": contact_net, "air": air_net,
    })
    train_config = _cli()._train_config(training_section, None)
    signature = training_signature(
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
    identity = build_identity(
        experiment=identifier,
        case_id=case_id,
        cache_sha256=file_sha256(cache_path),
        manifest_digest=manifest.metadata.get("manifest_digest"),
        mode=mode,
        budget=budget,
        train_seed=train_seed,
        init_seed=init_seed,
        sampling_seed=sampling_seed,
        settings=settings,
        signature=signature,
        term_plan=term_plan.as_dict(),
        initial_parameter_sha256=init_sha,
        loops=int(train_config.loops),
        gap=gap,
        code=code_fingerprint(config.root),
        config_sha256=config.sha256(),
        config_path=str(args.config),
        extra={
            "manifest_path": str(args.manifest),
            "cache_path": str(cache_path),
        },
    )
    # Refuse silent overwrite and verify identity before doing any work.
    run_dir.mkdir(parents=True, exist_ok=True)
    identity_path = run_dir / "experiment_identity.json"
    last_path = run_dir / "last.pt"
    if identity_path.exists():
        saved = _read_json(identity_path)
        matched, problems = identity_matches(saved, identity)
        if not matched:
            raise ExperimentCommandError(
                f"{run_dir}: existing experiment identity does not match this "
                "request; refusing to overwrite: " + "; ".join(problems[:5])
            )
    if last_path.exists() and not args.resume:
        raise ExperimentCommandError(
            f"{last_path} already exists; pass --resume to continue this exact "
            "experiment, or choose a new output directory"
        )
    if args.resume and not last_path.exists():
        raise ExperimentCommandError(
            f"--resume requested but {last_path} does not exist"
        )
    _write_json(identity_path, identity)
    effective_values = copy.deepcopy(config.values)
    effective_values["contact_air"] = copy.deepcopy(training_section)
    effective_config = Config.from_mapping(
        effective_values, path=config.path, root=config.root
    )
    effective_config.save(run_dir / "expanded_config.yaml")
    _write_json(run_dir / "run_overrides.json", {
        "mode": mode,
        "budget_fraction": budget,
        "gap": gap,
        "train_seed": train_seed,
        "init_seed": init_seed,
        "train_sampling_seed": sampling_seed,
        "max_loops": args.max_loops,
        "manifest": str(args.manifest),
        "output_dir": str(run_dir),
    })
    started_utc = _now()
    started = time.perf_counter()
    _write_json(
        run_dir / "run_status.json",
        _status_payload(
            experiment=identifier, state="running", started=started_utc,
            loops=int(train_config.loops),
        ),
    )
    try:
        tracker = LabelAccessTracker(
            case_id, case.observations.size, case.contact.times.size,
            valid_masks={
                "rho": case.observations.valid_density,
                "u": case.observations.valid_velocity,
                "p": case.observations.valid_pressure,
            },
        )
        streams = SamplingStreams.from_seed(sampling_seed)
        trainer = ExperimentTrainer(
            identity=identity,
            initial_parameter_sha256=init_sha,
            evaluation_settings=evaluation_settings,
            access_tracker=tracker,
            term_plan=term_plan,
            sampling_streams=streams,
            fixed_validation=[
                ValidationSample(case_id=case_id, batch=val_batch)
            ],
            cases=[train_case],
            contact_net=contact_net,
            air_net=air_net,
            config=train_config,
            output_dir=run_dir,
            external_validation_cases=[val_case],
        )
    except Exception as error:
        _write_json(
            run_dir / "run_status.json",
            _status_payload(
                experiment=identifier, state="failed",
                started=started_utc, finished=_now(),
                wall=time.perf_counter() - started,
                loops=None, best_available=False,
                error=f"{type(error).__name__}: {error}",
                extra={"traceback": traceback.format_exc()[-8000:]},
            ),
        )
        raise
    log_mode = "a" if args.resume else "w"
    train_log = (run_dir / "train_log.jsonl").open(log_mode, encoding="utf-8")
    validation_log = (run_dir / "validation_history.jsonl").open(
        log_mode, encoding="utf-8"
    )

    def on_loop(record: Mapping[str, Any]) -> None:
        train_log.write(json.dumps(record, default=_json_default) + "\n")
        train_log.flush()

    def on_validation(loop: int, verdict: Mapping[str, Any]) -> None:
        payload_record = {
            "loop": int(loop),
            "score": verdict.get("score"),
            "evaluable": verdict.get("evaluable"),
            "qualified": verdict.get("qualified"),
            "reason": verdict.get("reason"),
            "gate": verdict.get("gate"),
            "cases": [
                {
                    "case_id": case_report.get("case_id"),
                    "metrics": case_report.get("metrics"),
                    "air": case_report.get("air"),
                    "contact": case_report.get("contact"),
                    "selection": case_report.get("selection"),
                }
                for case_report in verdict.get("cases", [])
            ],
        }
        validation_log.write(json.dumps(payload_record, default=_json_default) + "\n")
        validation_log.flush()

    trainer.on_loop = on_loop
    trainer.on_validation = on_validation
    start_loop = 0
    try:
        if args.resume:
            info = trainer.load(last_path)
            start_loop = int(info["loop"])
            print(f"resumed {identifier} at loop {start_loop}")
        result = trainer.train()
        validation = result["last_validation"]
        validation["task_statement"] = (
            "same-condition reconstruction given the measured shock trajectory "
            "Rs(t), dRs/dt; Rs and Ds are common external inputs, not model "
            "predictions"
        )
        validation.update({
            "case_id": case_id,
            "experiment_id": identifier,
            "manifest_digest": manifest.metadata.get("manifest_digest"),
            "experiment_identity_core_sha256": identity["core_sha256"],
            "split": "validation",
            "mode": mode,
            "budget_fraction": budget,
            "train_seed": train_seed,
            "evaluation_rows": int(val_batch.t_data.numel()),
            "contact_rows": int(val_batch.t_contact.numel()),
            "checkpoint": None,
            "selected_by_validation": None,
            "selection_source": (
                "this fixed validation report is the best.pt selection source"
            ),
        })
        _write_json(run_dir / "validation_report.json", validation)
        allowed_rows = manifest.case_array(
            case_id, "gap_train_rows" if gap else f"air_budget_rows::{budget_key(budget)}"
        )
        common_rows = manifest.case_array(case_id, "air_common_initial_rows")
        contact_rows = manifest.case_array(case_id, "contact_train")
        access = tracker.summary(
            allowed_air_rows=allowed_rows,
            common_initial_rows=common_rows,
            allowed_contact_frames=contact_rows,
            case=case,
        )
        _write_json(run_dir / "label_access.json", access)
        manifest_entry = manifest.case_entry(case_id)
        external = manifest_entry.get("external_inputs", {})
        data_accounting = {
            "task": (
                "same-condition reconstruction of the air field and contact "
                "interval GIVEN the measured shock trajectory Rs(t), dRs/dt.  "
                "Rs and Ds are common inputs, not model predictions."
            ),
            "air_labels": {
                "budget_fraction": float(budget),
                "budget_key": budget_key(budget),
                "gap": bool(gap),
                "allowed_unique_rows": int(allowed_rows.size),
                "common_initial_rows": int(common_rows.size),
                "per_field_valid_allowed": {
                    field: access.get(f"allowed_valid_{field}")
                    for field in ("rho", "u", "p")
                },
                "note": (
                    "the fraction refers only to air-field training observation "
                    "records; contact labels, the shock trajectory and initial/"
                    "boundary conditions are common and are not divided by this "
                    "fraction"
                ),
            },
            "contact_labels": {
                "train_frames": int(contact_rows.size),
                "usable_with_shock_slope": int(
                    manifest_entry.get("labels", {}).get("contact_usable", 0)
                ),
                "reference": "measured interval [R_c,low, R_c,up]; no midpoint truth",
            },
            "external_inputs": {
                "shock_trajectory": external.get("shock_trajectory"),
                "right_boundary": external.get("right_boundary"),
                "initial_conditions": external.get("initial_conditions"),
            },
            "normalisation": external.get("normalisation"),
        }
        wall = time.perf_counter() - started
        best_score_value = (
            None
            if trainer.history.best_score is None
            or not math.isfinite(float(trainer.history.best_score))
            else float(trainer.history.best_score)
        )
        best_available = bool(
            (run_dir / "best.pt").is_file() and best_score_value is not None
        )
        effective_weights = {
            "air_pde": None if not term_plan.pde else "scheduled",
            "air_ic": 1.0,
            "air_interface": 1.0 if term_plan.interface else None,
            "air_right": 1.0,
            "air_data": "scheduled",
            "contact_pde": None if not term_plan.pde else "scheduled",
            "contact_ic": 1.0,
            "contact_interface": 1.0 if term_plan.interface else None,
            "contact_data": (
                "lambda_data * contact_data_weight"
                if term_plan.contact_data else None
            ),
            "contact_data_weight": float(train_config.contact_data_weight),
        }
        run_metadata = {
            "schema_version": 1,
            "experiment_id": identifier,
            "identity": identity,
            "experiment_identity_core_sha256": identity["core_sha256"],
            "config_path": str(args.config),
            "config_sha256": config.sha256(),
            "effective_config_sha256": effective_config.sha256(),
            "manifest_path": str(args.manifest),
            "manifest_digest": manifest.metadata.get("manifest_digest"),
            "cache_path": str(cache_path),
            "cache_sha256": file_sha256(cache_path),
            "code": code_fingerprint(config.root),
            "mode": mode,
            "mode_description": _MODE_DESCRIPTIONS[mode],
            "term_plan": term_plan.as_dict(),
            "effective_weights": effective_weights,
            "budget_fraction": budget,
            "gap": gap,
            "gap_tau_range": (
                None if settings.gap_tau_range is None
                else list(settings.gap_tau_range)
            ),
            "train_seed": train_seed,
            "init_seed": init_seed,
            "train_sampling_seed": sampling_seed,
            "split_seed": settings.split_seed,
            "subset_seed": settings.subset_seed,
            "validation_seed": settings.validation_seed,
            "test_seed": settings.test_seed,
            "diagnostic_seed": settings.diagnostic_seed,
            "initial_parameter_sha256": init_sha,
            "start_loop": start_loop,
            "target_loop": int(train_config.loops),
            "loops_completed": int(trainer.loop),
            "wall_time_s": wall,
            "wall_time_scope": (
                "training loop session through the final validation and label "
                "accounting; excludes cache loading and network initialisation"
            ),
            "seconds_per_loop": (
                wall / max(int(trainer.loop) - start_loop, 1)
            ),
            "best_available": best_available,
            "best_score": best_score_value,
            "best_loop": trainer.history.best_loop,
            "validation_reason": validation.get("reason"),
            "effective_learning_rates": trainer.effective_learning_rates(),
            "label_access": access,
            "data_accounting": data_accounting,
            "started_utc": started_utc,
            "finished_utc": _now(),
        }
        _write_json(run_dir / "run_metadata.json", run_metadata)
        _write_json(run_dir / "train_result.json", {
            "loops": int(trainer.loop),
            "start_loop": start_loop,
            "best_score": best_score_value,
            "best_loop": trainer.history.best_loop,
            "last_validation": validation,
            "effective_learning_rates": trainer.effective_learning_rates(),
        })
        _write_json(
            run_dir / "run_status.json",
            _status_payload(
                experiment=identifier, state="completed",
                started=started_utc, finished=_now(), wall=wall,
                loops=int(trainer.loop), best_available=best_available,
                extra={
                    "start_loop": start_loop,
                    "target_loop": int(train_config.loops),
                    "loops_completed": int(trainer.loop),
                    "validation_qualified": bool(validation.get("qualified")),
                    "validation_score": validation.get("score"),
                    "validation_reason": validation.get("reason"),
                },
            ),
        )
        print(json.dumps({
            "experiment_id": identifier,
            "output_dir": str(run_dir),
            "loops": int(trainer.loop),
            "best_available": best_available,
            "best_score": best_score_value,
            "validation": {
                "qualified": validation.get("qualified"),
                "score": validation.get("score"),
                "reason": validation.get("reason"),
            },
        }, indent=2, default=_json_default))
        return 0
    except Exception as error:
        wall = time.perf_counter() - started
        _write_json(
            run_dir / "run_status.json",
            _status_payload(
                experiment=identifier, state="failed",
                started=started_utc, finished=_now(), wall=wall,
                loops=int(trainer.loop), best_available=False,
                error=f"{type(error).__name__}: {error}",
                extra={"traceback": traceback.format_exc()[-8000:]},
            ),
        )
        raise
    finally:
        train_log.close()
        validation_log.close()


# ---------------------------------------------------------------------------
# run-matrix / run-pilot
# ---------------------------------------------------------------------------
def _spec_command(
    plan: Mapping[str, Any], spec: Mapping[str, Any],
    *, max_loops: int | None, resume: bool,
) -> list[str]:
    command = [
        sys.executable, "-m", "spherical_blast_pinn.cli.contact_air",
        "run-experiment",
        "--config", str(plan["config_path"]),
        "--manifest", str(plan["manifest_path"]),
        "--case", str(spec["case_id"]),
        "--mode", str(spec["mode"]),
        "--budget", repr(float(spec["budget_fraction"])),
        "--train-seed", str(int(spec["train_seed"])),
        "--output-dir", str(spec["output_dir"]),
    ]
    if spec.get("gap"):
        command.append("--gap")
    if max_loops is not None:
        command.extend(["--max-loops", str(int(max_loops))])
    if resume:
        command.append("--resume")
    return command


CHECKPOINT_FORMAT = "spherical_blast_pinn.contact_air_checkpoint"
CHECKPOINT_VERSION = 5


def _inspect_checkpoint(
    path: Path,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Load a checkpoint and extract the fields needed for identity checks.

    Existence alone is not completion.  A one-byte or truncated file, a
    checkpoint from another experiment, or a checkpoint whose internal target
    differs from the formal plan must all be rejected.
    """
    problems: list[str] = []
    if not path.is_file():
        return None, [f"checkpoint {path} is missing"]
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        return None, [
            f"checkpoint {path} cannot be loaded: "
            f"{type(error).__name__}: {error}"
        ]
    if not isinstance(payload, Mapping):
        return None, [f"checkpoint {path} payload is not a mapping"]
    if payload.get("format") != CHECKPOINT_FORMAT:
        problems.append(
            f"checkpoint format {payload.get('format')!r} is not "
            f"{CHECKPOINT_FORMAT!r}"
        )
    if payload.get("version") != CHECKPOINT_VERSION:
        problems.append(
            f"checkpoint version {payload.get('version')!r} is not "
            f"{CHECKPOINT_VERSION}"
        )
    experiment = payload.get("experiment")
    if not isinstance(experiment, Mapping):
        problems.append("checkpoint has no experiment identity block")
        experiment = {}
    core = experiment.get("core") if isinstance(experiment, Mapping) else {}
    if not isinstance(core, Mapping):
        problems.append("checkpoint experiment identity has no core mapping")
        core = {}
    config = payload.get("config")
    if not isinstance(config, Mapping):
        problems.append("checkpoint has no config block")
        config = {}
    loop = payload.get("loop")
    if not isinstance(loop, (int, np.integer)) or int(loop) < 0:
        problems.append(f"checkpoint loop {loop!r} is invalid")
    target = config.get("loops")
    if not isinstance(target, (int, np.integer)) or int(target) <= 0:
        problems.append(f"checkpoint target loops {target!r} is invalid")
    case_ids = payload.get("case_ids", [])
    if not isinstance(case_ids, (list, tuple)):
        problems.append("checkpoint case_ids is not a list")
        case_ids = []
    return {
        "payload": payload,
        "loop": None if loop is None else int(loop),
        "target_loops": None if target is None else int(target),
        "experiment": dict(experiment),
        "experiment_core": dict(core),
        "experiment_core_sha256": experiment.get("core_sha256"),
        "case_ids": [str(value) for value in case_ids],
        "seed": config.get("seed"),
    }, problems


def _run_health(
    run_dir: Path, spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Check completion against the formal plan, not just the run's metadata.

    The plan's ``target_loops`` is authoritative.  A short ``--max-loops`` test
    left in a formal output directory must not pass merely because its own
    metadata says ``loops_completed == target_loop``.  Checkpoints must load,
    match the run identity, and carry the planned target as their internal
    ``config.loops``; the checkpoint's own ``loop`` must equal the completed
    loop reported by metadata.
    """
    problems: list[str] = []
    status_path = run_dir / "run_status.json"
    identity_path = run_dir / "experiment_identity.json"
    metadata_path = run_dir / "run_metadata.json"
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    try:
        planned = int(spec.get("target_loops"))
    except (TypeError, ValueError):
        planned = 0
    if planned <= 0:
        problems.append(
            "plan spec has no positive target_loops; regenerate the matrix plan"
        )
    status = _read_json(status_path) if status_path.is_file() else None
    metadata = _read_json(metadata_path) if metadata_path.is_file() else None
    identity = _read_json(identity_path) if identity_path.is_file() else None
    identity_core = (
        identity.get("core", {}) if isinstance(identity, Mapping) else {}
    )
    identity_core_sha = (
        identity.get("core_sha256") if isinstance(identity, Mapping) else None
    )
    identity_ok = identity is not None
    last_ok = last_path.is_file()
    can_resume = bool(identity_ok and last_ok)
    hard_failure = False
    state = None
    loops = target = None
    if status is None:
        problems.append("run_status.json is missing")
        return {
            "complete": False, "problems": problems,
            "can_resume": can_resume, "hard_failure": False,
            "state": None, "loops_completed": None, "target_loop": None,
        }
    state = status.get("state")
    if status.get("experiment_id") != spec.get("experiment_id"):
        problems.append(
            f"run_status experiment_id {status.get('experiment_id')!r} != "
            f"{spec.get('experiment_id')!r}"
        )
    if state == "completed":
        if not identity_ok:
            problems.append("experiment_identity.json is missing or invalid")
        else:
            if identity_core.get("experiment_id") != spec.get("experiment_id"):
                problems.append(
                    "experiment identity experiment_id does not match the plan"
                )
            if str(identity_core.get("case_id")) != str(spec.get("case_id")):
                problems.append(
                    "experiment identity case_id does not match the plan"
                )
            if planned > 0 and int(identity_core.get("loops", -1)) != planned:
                problems.append(
                    "experiment identity target loops "
                    f"{identity_core.get('loops')!r} != plan {planned}"
                )
        if metadata is None:
            problems.append("run_metadata.json is missing or invalid")
        else:
            core = (metadata.get("identity") or {}).get("core", {})
            if core.get("experiment_id") != spec.get("experiment_id"):
                problems.append(
                    "run_metadata identity does not match the experiment id"
                )
            loops = metadata.get("loops_completed")
            target = metadata.get("target_loop")
            if loops is None or target is None:
                problems.append("run_metadata has no loops_completed/target_loop")
            else:
                loops = int(loops)
                target = int(target)
                if target <= 0:
                    problems.append("metadata target_loop is not positive")
                if planned > 0 and target != planned:
                    problems.append(
                        f"metadata target_loop {target} != plan target {planned}"
                    )
                if loops != target:
                    problems.append(
                        f"training stopped at loop {loops}, target {target}"
                    )
        last_info, last_problems = _inspect_checkpoint(last_path)
        problems.extend(last_problems)
        if last_info is not None and not last_problems:
            if planned > 0 and last_info["target_loops"] != planned:
                problems.append(
                    "last.pt internal target loops "
                    f"{last_info['target_loops']!r} != plan {planned}"
                )
            if loops is not None and last_info["loop"] != loops:
                problems.append(
                    f"last.pt internal loop {last_info['loop']!r} != metadata "
                    f"loops_completed {loops}"
                )
            if last_info["experiment_core_sha256"] != identity_core_sha:
                problems.append(
                    "last.pt experiment identity hash does not match "
                    "experiment_identity.json"
                )
            if last_info["experiment_core"].get("experiment_id") != spec.get(
                "experiment_id"
            ):
                problems.append(
                    "last.pt experiment identity does not match the plan"
                )
            if str(spec.get("case_id")) not in last_info["case_ids"]:
                problems.append("last.pt does not contain the planned case")
        if status.get("best_available"):
            best_info, best_problems = _inspect_checkpoint(best_path)
            problems.extend(f"best.pt: {problem}" for problem in best_problems)
            if best_info is not None and not best_problems:
                if planned > 0 and best_info["target_loops"] != planned:
                    problems.append(
                        "best.pt internal target loops "
                        f"{best_info['target_loops']!r} != plan {planned}"
                    )
                if best_info["experiment_core_sha256"] != identity_core_sha:
                    problems.append(
                        "best.pt experiment identity hash does not match "
                        "experiment_identity.json"
                    )
        complete = not problems
        can_resume = bool(
            not complete
            and last_info is not None and not last_problems
            and metadata is not None
            and loops is not None and target is not None and planned > 0
            and target == planned and loops < target
        )
        hard_failure = bool(problems and not can_resume)
        return {
            "complete": complete, "problems": problems,
            "can_resume": can_resume, "hard_failure": hard_failure,
            "state": state, "loops_completed": loops, "target_loop": target,
        }
    # Missing/failed/running status: rerun or resume if a matching checkpoint
    # pair is present; otherwise start from scratch.
    return {
        "complete": False, "problems": problems,
        "can_resume": can_resume, "hard_failure": False,
        "state": state, "loops_completed": loops, "target_loop": target,
    }


def _run_specs(
    plan_path: Path,
    specs: Sequence[Mapping[str, Any]],
    *,
    dry_run: bool,
    max_loops: int | None,
    force: bool,
    stop_on_error: bool,
) -> int:
    plan = _read_json(plan_path)
    missing_targets = [
        str(spec.get("experiment_id")) for spec in specs
        if int(spec.get("target_loops", 0) or 0) <= 0
    ]
    if missing_targets:
        print(
            "plan is missing target_loops for "
            f"{len(missing_targets)} experiment(s); regenerate the matrix plan: "
            + ", ".join(missing_targets[:5])
        )
        return 1
    repo_root = _repo_root()
    output_root = Path(str(plan.get("output_root", "")))
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    driver_log = output_root / "matrix_driver.log"
    driver_log.parent.mkdir(parents=True, exist_ok=True)
    completed: list[str] = []
    failed: list[dict[str, Any]] = []
    skipped: list[str] = []
    missing: list[str] = []
    for spec in specs:
        identifier = str(spec["experiment_id"])
        run_dir = Path(str(spec["output_dir"]))
        if not run_dir.is_absolute():
            run_dir = repo_root / run_dir
        if max_loops is not None and int(max_loops) != int(
            spec["target_loops"]
        ):
            failed.append({
                "experiment_id": identifier,
                "returncode": None,
                "problems": [
                    f"--max-loops {max_loops} != plan target_loops "
                    f"{spec['target_loops']}"
                ],
                "stderr_tail": "",
            })
            print(
                f"[fail] {identifier}: --max-loops {max_loops} does not match "
                f"the formal plan target {spec['target_loops']}"
            )
            if stop_on_error:
                break
            continue
        health = _run_health(run_dir, spec)
        if health["complete"] and not force:
            skipped.append(identifier)
            print(f"[skip] {identifier}: completed and verified")
            continue
        if health["hard_failure"]:
            failed.append({
                "experiment_id": identifier,
                "returncode": None,
                "problems": list(health["problems"]),
                "stderr_tail": "",
            })
            print(
                f"[fail] {identifier}: incomplete/inconsistent completed run: "
                + "; ".join(health["problems"][:3])
            )
            if stop_on_error:
                break
            continue
        resume = bool(health["can_resume"])
        if (
            force and not resume
            and (run_dir / "last.pt").is_file()
            and (run_dir / "experiment_identity.json").is_file()
        ):
            resume = True
        command = _spec_command(
            plan, spec, max_loops=max_loops, resume=resume
        )
        if dry_run:
            print(" ".join(command))
            continue
        env = os.environ.copy()
        source = str(repo_root / "src")
        env["PYTHONPATH"] = (
            source + os.pathsep + env.get("PYTHONPATH", "")
            if env.get("PYTHONPATH") else source
        )
        print(f"[run ] {identifier}")
        result = subprocess.run(
            command, cwd=repo_root, env=env, text=True,
            capture_output=True,
        )
        with driver_log.open("a", encoding="utf-8") as handle:
            handle.write(f"=== {identifier} rc={result.returncode} ===\n")
            handle.write(result.stdout)
            handle.write(result.stderr)
            handle.write("\n")
        if result.returncode == 0:
            post = _run_health(run_dir, spec)
            if post["complete"]:
                completed.append(identifier)
                print(f"[ ok ] {identifier}")
            else:
                failed.append({
                    "experiment_id": identifier,
                    "returncode": 0,
                    "problems": list(post["problems"]),
                    "stderr_tail": result.stderr[-2000:],
                })
                print(
                    f"[fail] {identifier}: process exited 0 but completion "
                    "check failed: " + "; ".join(post["problems"][:3])
                )
                if stop_on_error:
                    break
        else:
            failed.append({
                "experiment_id": identifier,
                "returncode": int(result.returncode),
                "problems": [],
                "stderr_tail": result.stderr[-2000:],
            })
            print(f"[fail] {identifier} rc={result.returncode}")
            if stop_on_error:
                break
    if not dry_run:
        expected = [str(spec["experiment_id"]) for spec in specs]
        done = set(completed) | set(skipped)
        missing = [value for value in expected if value not in done]
        _write_json(
            output_root / "matrix_status.json",
            {
                "schema_version": 1,
                "plan": str(plan_path),
                "created_utc": _now(),
                "expected": expected,
                "completed": completed,
                "skipped_already_complete": skipped,
                "failed": failed,
                "missing": missing,
                "counts": {
                    "expected": len(expected),
                    "completed": len(completed),
                    "skipped": len(skipped),
                    "failed": len(failed),
                    "missing": len(missing),
                },
            },
        )
    return 1 if failed else 0


def command_run_pilot(args) -> int:
    plan = _read_json(args.plan)
    specs = plan.get("pilot", [])
    if not specs:
        raise ExperimentCommandError("the plan has no pilot experiments")
    return _run_specs(
        Path(args.plan), specs,
        dry_run=args.dry_run, max_loops=args.max_loops,
        force=args.force, stop_on_error=args.stop_on_error,
    )


def command_run_matrix(args) -> int:
    plan = _read_json(args.plan)
    if args.batch == "pilot":
        specs = plan.get("pilot", [])
    elif args.batch == "1":
        specs = plan.get("batch_1", [])
    elif args.batch == "2":
        specs = plan.get("batch_2", [])
    else:
        specs = plan.get("official", [])
    if not specs:
        raise ExperimentCommandError(
            f"the plan has no experiments for batch {args.batch!r}"
        )
    if args.max_experiments is not None:
        specs = specs[: int(args.max_experiments)]
    return _run_specs(
        Path(args.plan), specs,
        dry_run=args.dry_run, max_loops=args.max_loops,
        force=args.force, stop_on_error=args.stop_on_error,
    )


# ---------------------------------------------------------------------------
# evaluate-split
# ---------------------------------------------------------------------------
def _checkpoint_path(
    run_dir: Path, value: str, *, allow_unselected: bool,
) -> tuple[Path, bool]:
    if value == "auto":
        best = run_dir / "best.pt"
        if best.is_file():
            return best, True
        raise ExperimentCommandError(
            f"{run_dir}: no validation-qualified best.pt exists.  Refusing to "
            "call last.pt a validation-selected model; pass "
            "--checkpoint last.pt --allow-unselected for an explicitly "
            "unselected diagnostic evaluation."
        )
    path = Path(value)
    if not path.is_absolute():
        path = run_dir / path
    if not path.is_file():
        raise ExperimentCommandError(f"checkpoint {path} does not exist")
    selected = path.name == "best.pt"
    if not selected and not allow_unselected:
        raise ExperimentCommandError(
            f"{path} is not a validation-selected best.pt; pass "
            "--allow-unselected to evaluate it explicitly"
        )
    return path, selected


def command_evaluate_split(args) -> int:
    config = load_config(args.config)
    section = _cli()._section(config)
    settings = _split_settings(section)
    evaluation_settings = _evaluation_settings(section)
    manifest = load_manifest(args.manifest)
    run_dir = Path(args.experiment_dir)
    identity_path = run_dir / "experiment_identity.json"
    if not identity_path.is_file():
        raise ExperimentCommandError(
            f"{run_dir}: no experiment_identity.json"
        )
    identity = _read_json(identity_path)
    core = identity.get("core", {})
    if core.get("manifest_digest") != manifest.metadata.get("manifest_digest"):
        raise ExperimentCommandError(
            "the experiment identity was produced from a different split manifest"
        )
    if args.split in ("test", "gap"):
        status_path = run_dir / "run_status.json"
        status = _read_json(status_path) if status_path.is_file() else None
        if (
            status is None or status.get("state") != "completed"
        ) and not args.allow_incomplete:
            raise ExperimentCommandError(
                f"{run_dir}: the run is not completed.  The independent test/gap "
                "evaluation must wait until training and model selection are "
                "finished; pass --allow-incomplete only for a diagnostic."
            )
    case_id = str(core.get("case_id"))
    specs = _train_specs(section, case_id)
    if len(specs) != 1:
        raise ExperimentCommandError(
            f"case {case_id!r} is not uniquely configured"
        )
    case = _load_cases(config, section, specs, allow_synthetic=False)[0]
    current_cache_sha = file_sha256(_cache_path(config, specs[0]))
    if core.get("cache_sha256") != current_cache_sha:
        raise ExperimentCommandError(
            "the experiment was trained on a different cache; current cache "
            f"sha256 {current_cache_sha!r}, identity {core.get('cache_sha256')!r}"
        )
    batch = fixed_batch_for_split(case, manifest, args.split)
    checkpoint, selected = _checkpoint_path(
        run_dir, args.checkpoint, allow_unselected=args.allow_unselected
    )
    contact_net, air_net = _cli()._networks(section)
    payload = _cli()._load_checkpoint(Path(checkpoint), contact_net, air_net)
    saved = payload.get("experiment")
    if not isinstance(saved, Mapping):
        raise ExperimentCommandError(
            f"{checkpoint}: checkpoint has no experiment identity block"
        )
    matched, problems = identity_matches(saved, identity)
    if not matched:
        raise ExperimentCommandError(
            f"{checkpoint}: experiment identity mismatch: "
            + "; ".join(problems[:5])
        )
    checkpoint_info, checkpoint_problems = _inspect_checkpoint(Path(checkpoint))
    if checkpoint_problems or checkpoint_info is None:
        raise ExperimentCommandError(
            f"{checkpoint}: checkpoint inspection failed: "
            + "; ".join(checkpoint_problems[:5])
        )
    if checkpoint_info["loop"] != payload.get("loop"):
        raise ExperimentCommandError(
            f"{checkpoint}: internal loop {checkpoint_info['loop']!r} != "
            f"loaded loop {payload.get('loop')!r}"
        )
    if checkpoint_info["experiment_core_sha256"] != identity.get("core_sha256"):
        raise ExperimentCommandError(
            f"{checkpoint}: internal experiment identity does not match "
            "experiment_identity.json"
        )
    planned_loops = int((identity.get("core") or {}).get("loops", -1))
    if checkpoint_info["target_loops"] != planned_loops:
        raise ExperimentCommandError(
            f"{checkpoint}: internal target loops "
            f"{checkpoint_info['target_loops']!r} != identity {planned_loops}"
        )
    if case.case_id not in checkpoint_info["case_ids"]:
        raise ExperimentCommandError(
            f"{checkpoint}: checkpoint does not contain case {case.case_id!r}"
        )
    checkpoint_sha256 = file_sha256(checkpoint)
    started = time.perf_counter()
    report = evaluate_batch(
        case, batch, contact_net, air_net,
        settings=evaluation_settings,
        include_pde=args.include_pde_diagnostic,
        pde_points=int(args.pde_points),
        diagnostic_seed=int(settings.diagnostic_seed),
    )
    elapsed = time.perf_counter() - started
    row_payload = per_row_payload(report)
    report.pop("_per_row", None)
    report.update({
        "split": str(args.split),
        "experiment_id": core.get("experiment_id"),
        "experiment_identity_core_sha256": identity.get("core_sha256"),
        "manifest_digest": manifest.metadata.get("manifest_digest"),
        "checkpoint": str(checkpoint),
        "checkpoint_loop": checkpoint_info["loop"],
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_internal_loop": checkpoint_info["loop"],
        "checkpoint_target_loops": checkpoint_info["target_loops"],
        "checkpoint_experiment_core_sha256": (
            checkpoint_info["experiment_core_sha256"]
        ),
        "selected_by_validation": bool(selected),
        "mode": core.get("mode"),
        "budget_fraction": core.get("budget_fraction"),
        "train_seed": core.get("train_seed"),
        "evaluation_wall_time_s": elapsed,
        "evaluation_rows": int(batch.t_data.numel()),
        "contact_rows": int(batch.t_contact.numel()),
        "task_statement": (
            "same-condition reconstruction given the measured shock trajectory "
            "Rs(t), dRs/dt; Rs and Ds are common external inputs, not model "
            "predictions"
        ),
        "note": (
            "test/validation rows are fixed by the split manifest; each model "
            "uses its own predicted contact radius for the coordinate mapping"
        ),
    })
    if args.split == "gap":
        gap_meta = manifest.case_entry(case_id)["labels"].get("gap") or {}
        report["gap"] = dict(gap_meta)
        report["note"] = (
            "continuous missing air-observation reconstruction inside the fixed "
            "tau interval.  The measured shock trajectory, training-side contact "
            "labels, initial and boundary conditions remain available; this is "
            "not blind extrapolation and not total-information removal."
        )
    default_name = {
        "validation": "validation_reevaluation.json",
        "test": "test_report.json",
        "gap": "gap_report.json",
    }[args.split]
    output = (
        Path(args.output) if args.output else run_dir / default_name
    )
    _write_json(output, report)
    sidecar = output.with_name(output.stem + "_per_row.npz")
    if row_payload:
        np.savez_compressed(sidecar, **row_payload)
    print(json.dumps(report, indent=2, default=_json_default))
    print(f"written: {output}")
    if row_payload:
        print(f"written: {sidecar}")
    return 0


# ---------------------------------------------------------------------------
# summarize-experiments
# ---------------------------------------------------------------------------
_METRIC_NAMES = (
    "rho_rmse", "u_rmse", "p_rmse", "rho_mae", "u_mae", "p_mae",
    "contact_violation_mean", "contact_violation_rmse",
    "contact_violation_max",
)
_COVERAGE_NAMES = (
    "air_coverage", "rho_coverage", "u_coverage", "p_coverage",
    "contact_evaluable_coverage", "contact_violation_coverage",
)


def _verify_report_identity(
    report: Mapping[str, Any],
    *,
    spec: Mapping[str, Any],
    plan: Mapping[str, Any],
    identity: Mapping[str, Any],
    run_dir: Path,
    split: str,
    expected_rows: int | None,
    expected_contact_rows: int | None,
    expected_gap_removed: int | None = None,
    require_selected: bool = True,
) -> list[str]:
    """Reject a report that does not belong to this exact experiment/split."""
    problems: list[str] = []
    if str(report.get("case_id")) != str(spec.get("case_id")):
        problems.append(
            f"case_id {report.get('case_id')!r} != {spec.get('case_id')!r}"
        )
    if report.get("experiment_id") != spec.get("experiment_id"):
        problems.append(
            f"experiment_id {report.get('experiment_id')!r} != "
            f"{spec.get('experiment_id')!r}"
        )
    if report.get("manifest_digest") != plan.get("manifest_digest"):
        problems.append(
            f"manifest_digest {report.get('manifest_digest')!r} != plan "
            f"{plan.get('manifest_digest')!r}"
        )
    if report.get("experiment_identity_core_sha256") != identity.get("core_sha256"):
        problems.append("experiment identity core hash does not match")
    if str(report.get("split")) != split:
        problems.append(f"split {report.get('split')!r} != {split!r}")
    if str(report.get("mode")) != str(spec.get("mode")):
        problems.append(
            f"mode {report.get('mode')!r} != {spec.get('mode')!r}"
        )
    try:
        budget_matches = math.isclose(
            float(report.get("budget_fraction")),
            float(spec.get("budget_fraction")),
            rel_tol=0.0, abs_tol=1.0e-12,
        )
    except (TypeError, ValueError):
        budget_matches = False
    if not budget_matches:
        problems.append(
            f"budget_fraction {report.get('budget_fraction')!r} != "
            f"{spec.get('budget_fraction')!r}"
        )
    if int(report.get("train_seed", -1)) != int(spec.get("train_seed", -2)):
        problems.append(
            f"train_seed {report.get('train_seed')!r} != "
            f"{spec.get('train_seed')!r}"
        )
    if expected_rows is not None:
        if int(report.get("evaluation_rows", -1)) != int(expected_rows):
            problems.append(
                f"evaluation_rows {report.get('evaluation_rows')!r} != "
                f"{int(expected_rows)}"
            )
    if expected_contact_rows is not None:
        if int(report.get("contact_rows", -1)) != int(expected_contact_rows):
            problems.append(
                f"contact_rows {report.get('contact_rows')!r} != "
                f"{int(expected_contact_rows)}"
            )
    selection = report.get("selection")
    if not isinstance(selection, Mapping):
        cases = report.get("cases")
        if isinstance(cases, list) and cases and isinstance(
            cases[0].get("selection"), Mapping
        ):
            selection = cases[0]["selection"]
    if not isinstance(selection, Mapping):
        problems.append("report has no selection/coverage block")
    elif "coverage_complete" not in selection:
        problems.append(
            "report has no coverage_complete flag; re-run the fixed evaluation"
        )
    if require_selected:
        if report.get("selected_by_validation") is not True:
            problems.append("report was not produced from a validation-selected model")
        expected_checkpoint = (run_dir / "best.pt").resolve()
        checkpoint = Path(str(report.get("checkpoint", "")))
        candidates = [checkpoint]
        if not checkpoint.is_absolute():
            candidates.extend([run_dir / checkpoint, _repo_root() / checkpoint])
        resolved = False
        for candidate in candidates:
            try:
                if candidate.resolve() == expected_checkpoint:
                    resolved = True
                    break
            except OSError:
                continue
        if not resolved:
            problems.append(
                f"checkpoint {report.get('checkpoint')!r} is not {expected_checkpoint}"
            )
        if not expected_checkpoint.is_file():
            problems.append(f"expected checkpoint {expected_checkpoint} is missing")
        if report.get("checkpoint_loop") is None:
            problems.append("report has no checkpoint_loop")
        recorded_sha = report.get("checkpoint_sha256")
        if not recorded_sha:
            problems.append(
                "report has no checkpoint_sha256; re-evaluate the split with "
                "the current checkpoint"
            )
        current_sha = file_sha256(expected_checkpoint)
        if recorded_sha and recorded_sha != current_sha:
            problems.append(
                "checkpoint content changed since this report was produced "
                f"(recorded {recorded_sha}, current {current_sha})"
            )
        try:
            planned_loops = int(spec.get("target_loops"))
        except (TypeError, ValueError):
            planned_loops = 0
        if planned_loops <= 0:
            problems.append("plan spec has no positive target_loops")
        if expected_checkpoint.is_file():
            info, checkpoint_problems = _inspect_checkpoint(expected_checkpoint)
            problems.extend(
                f"checkpoint: {problem}" for problem in checkpoint_problems
            )
            if info is not None and not checkpoint_problems:
                if info["loop"] != report.get("checkpoint_loop"):
                    problems.append(
                        f"report checkpoint_loop {report.get('checkpoint_loop')!r} "
                        f"!= checkpoint internal loop {info['loop']!r}"
                    )
                if planned_loops > 0 and info["target_loops"] != planned_loops:
                    problems.append(
                        "checkpoint internal target loops "
                        f"{info['target_loops']!r} != plan {planned_loops}"
                    )
                if info["experiment_core_sha256"] != identity.get("core_sha256"):
                    problems.append(
                        "checkpoint internal experiment identity does not match "
                        "the run identity"
                    )
                if info["experiment_core"].get("experiment_id") != spec.get(
                    "experiment_id"
                ):
                    problems.append(
                        "checkpoint internal experiment_id does not match the plan"
                    )
                if str(spec.get("case_id")) not in info["case_ids"]:
                    problems.append(
                        "checkpoint does not contain the planned case"
                    )
                if report.get("checkpoint_internal_loop") not in (
                    None, info["loop"]
                ):
                    problems.append(
                        "report checkpoint_internal_loop does not match the file"
                    )
                if report.get("checkpoint_target_loops") not in (
                    None, info["target_loops"]
                ):
                    problems.append(
                        "report checkpoint_target_loops does not match the file"
                    )
    if expected_gap_removed is not None:
        gap = report.get("gap") or {}
        if int(gap.get("removed_rows", -1)) != int(expected_gap_removed):
            problems.append(
                f"gap removed_rows {gap.get('removed_rows')!r} != "
                f"{int(expected_gap_removed)}"
            )
    return problems


def _flatten_report(report: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(report, Mapping):
        return {}
    if isinstance(report.get("cases"), list) and report["cases"]:
        # Aggregate validation report from ExperimentTrainer.evaluate.  The
        # controlled matrix has one training case; keep its report and carry
        # the aggregate selection verdict.
        case_report = dict(report["cases"][0])
        if isinstance(report.get("selection"), Mapping):
            selection = dict(report["selection"])
        elif isinstance(case_report.get("selection"), Mapping) and (
            "coverage_complete" in case_report["selection"]
        ):
            selection = dict(case_report["selection"])
        else:
            selection = {
                "score": report.get("score"),
                "qualified": report.get("qualified"),
                "coverage_complete": report.get("coverage_complete"),
                "coverage_reasons": report.get("coverage_reasons", []),
                "partial_coverage": report.get("partial_coverage"),
            }
        case_report["selection"] = selection
        report = case_report
    metrics = dict(report.get("metrics", {}) or {})
    air = report.get("air", {}) or {}
    contact = report.get("contact", {}) or {}
    fields = air.get("fields", {}) or {}
    selection = report.get("selection", {}) or {}
    result = {name: metrics.get(name) for name in _METRIC_NAMES}
    result.update({
        "air_coverage": air.get("coverage"),
        "rho_coverage": fields.get("rho", {}).get("coverage"),
        "u_coverage": fields.get("u", {}).get("coverage"),
        "p_coverage": fields.get("p", {}).get("coverage"),
        "contact_evaluable_coverage": contact.get("evaluable_coverage"),
        "contact_violation_coverage": contact.get("coverage"),
        "rho_reference_valid": fields.get("rho", {}).get("reference_valid"),
        "u_reference_valid": fields.get("u", {}).get("reference_valid"),
        "p_reference_valid": fields.get("p", {}).get("reference_valid"),
        "selection_score": selection.get("score"),
        "qualified": selection.get("qualified"),
        "coverage_complete": selection.get("coverage_complete"),
        "coverage_reasons": selection.get("coverage_reasons", []),
        "partial_coverage": selection.get("partial_coverage"),
        "reference_valid": air.get("reference_valid"),
        "evaluable": air.get("evaluable"),
        "requested": air.get("requested"),
        "out_of_domain_total": air.get("out_of_domain_total"),
        "non_finite_total": air.get("non_finite_total"),
    })
    return result


def _summary_group(
    runs: Sequence[Mapping[str, Any]], key: str,
) -> dict[str, Any]:
    values = [
        run.get(key) for run in runs
        if run.get(key) is not None and isinstance(run.get(key), (int, float))
    ]
    values = [float(value) for value in values]
    if not values:
        return {"n": 0, "mean": None, "std": None, "values": []}
    mean = sum(values) / len(values)
    variance = (
        sum((value - mean) ** 2 for value in values) / len(values)
        if len(values) > 1 else 0.0
    )
    return {
        "n": len(values),
        "mean": mean,
        "std": math.sqrt(variance),
        "values": values,
    }


def _paired_differences(
    runs: Sequence[Mapping[str, Any]], metric: str,
) -> dict[str, Any]:
    by_key = {
        (run["budget_key"], run["train_seed"], run["mode"]): run
        for run in runs
    }
    pairs = (("full", "supervised"), ("full", "no_pde"), ("no_pde", "supervised"))
    output: list[dict[str, Any]] = []
    for budget in sorted({run["budget_key"] for run in runs}):
        for left, right in pairs:
            differences = []
            for seed in sorted({run["train_seed"] for run in runs}):
                left_run = by_key.get((budget, seed, left))
                right_run = by_key.get((budget, seed, right))
                if not left_run or not right_run:
                    continue
                left_value = left_run.get(metric)
                right_value = right_run.get(metric)
                if left_value is None or right_value is None:
                    continue
                differences.append(float(left_value) - float(right_value))
            if not differences:
                continue
            output.append({
                "budget_key": budget,
                "comparison": f"{left} - {right}",
                "metric": metric,
                "n": len(differences),
                "mean_difference": sum(differences) / len(differences),
                "std_difference": (
                    math.sqrt(sum(
                        (value - sum(differences) / len(differences)) ** 2
                        for value in differences
                    ) / len(differences))
                    if len(differences) > 1 else 0.0
                ),
                "values": differences,
                "note": "descriptive paired difference; no significance claim",
            })
    return {"metric": metric, "pairs": output}


def _supplementary_common_subset(
    runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Common-evaluable-row RMSE across all available test reports.

    This is explicitly supplementary: the primary test rows are fixed, but the
    intersection is model-dependent and must never replace the fixed test set.
    """
    groups: dict[str, list[tuple[str, dict[str, np.ndarray]]]] = {}
    for run in runs:
        if not run.get("summarizable") or not run.get("test_valid"):
            continue
        path = run.get("test_per_row")
        if not path or not Path(path).is_file():
            continue
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: np.asarray(archive[name]) for name in archive.files}
        groups.setdefault(str(run["budget_key"]), []).append(
            (str(run["experiment_id"]), arrays)
        )
    result: dict[str, Any] = {}
    for budget, items in groups.items():
        if len(items) < 2:
            continue
        field_report: dict[str, Any] = {}
        for field in ("rho", "u", "p"):
            common = None
            for _identifier, arrays in items:
                error = arrays.get(f"{field}_error")
                if error is None:
                    common = None
                    break
                rows = arrays["row_index"][np.isfinite(error)]
                common = set(rows.tolist()) if common is None else (
                    common & set(rows.tolist())
                )
            if not common:
                field_report[field] = {"n": 0, "rmse": None}
                continue
            rows = np.asarray(sorted(common), dtype=np.int64)
            squared: list[np.ndarray] = []
            for _identifier, arrays in items:
                index = {int(row): i for i, row in enumerate(arrays["row_index"])}
                values = np.asarray([
                    arrays[f"{field}_error"][index[int(row)]] for row in rows
                ])
                squared.append(values * values)
            rmse = float(np.sqrt(np.mean(np.concatenate(squared))))
            field_report[field] = {"n": int(rows.size), "rmse": rmse}
        result[budget] = field_report
    return {
        "supplementary": True,
        "not_a_replacement_for_the_fixed_test_set": True,
        "note": (
            "the intersection of per-model evaluable test rows is model-dependent; "
            "it is reported only as a supplementary coverage-sensitivity check"
        ),
        "budgets": result,
    }


def command_summarize_experiments(args) -> int:
    plan = _read_json(args.plan)
    expected = plan.get("official", [])
    if args.batch == "pilot":
        expected = plan.get("pilot", [])
    elif args.batch == "1":
        expected = plan.get("batch_1", [])
    elif args.batch == "2":
        expected = plan.get("batch_2", [])
    if not expected:
        raise ExperimentCommandError("the plan contains no expected experiments")
    manifest_path = Path(str(plan.get("manifest_path", "")))
    if not manifest_path.is_absolute():
        manifest_path = _repo_root() / manifest_path
    manifest = load_manifest(manifest_path) if manifest_path.is_file() else None
    case_id = plan.get("case_id")
    expected_validation_rows = expected_validation_contact = None
    expected_test_rows = expected_test_contact = None
    expected_gap_rows = expected_gap_removed = None
    manifest_problems: list[str] = []
    if manifest is None:
        manifest_problems.append(
            f"split manifest {manifest_path} is missing; report identity "
            "cannot be verified"
        )
    elif manifest.metadata.get("manifest_digest") != plan.get("manifest_digest"):
        manifest_problems.append(
            "plan manifest_digest does not match the manifest file"
        )
    else:
        try:
            expected_validation_rows = int(manifest.case_array(
                case_id, "air_validation_eval_rows"
            ).size)
            expected_validation_contact = int(manifest.case_array(
                case_id, "contact_validation"
            ).size)
            expected_test_rows = int(manifest.case_array(
                case_id, "air_test_eval_rows"
            ).size)
            expected_test_contact = int(manifest.case_array(
                case_id, "contact_test"
            ).size)
            if f"{case_id}::gap_test_rows" in manifest.arrays:
                expected_gap_rows = int(manifest.case_array(
                    case_id, "gap_test_rows"
                ).size)
                expected_gap_removed = int(
                    manifest.case_entry(case_id)["labels"]["gap"]["removed_rows"]
                )
        except ExperimentError as error:
            manifest_problems.append(str(error))
    missing_plan_targets = [
        str(spec.get("experiment_id")) for spec in expected
        if int(spec.get("target_loops", 0) or 0) <= 0
    ]
    if missing_plan_targets:
        manifest_problems.append(
            "plan has no positive target_loops for "
            f"{len(missing_plan_targets)} experiment(s); regenerate the plan"
        )
    runs: list[dict[str, Any]] = []
    missing: list[str] = []
    failed: list[str] = []
    integrity_failures: list[dict[str, Any]] = []
    completion_failures: list[dict[str, Any]] = []
    for spec in expected:
        identifier = str(spec["experiment_id"])
        run_dir = Path(str(spec["output_dir"]))
        if not run_dir.is_absolute():
            run_dir = _repo_root() / run_dir
        status_path = run_dir / "run_status.json"
        identity_path = run_dir / "experiment_identity.json"
        validation_path = run_dir / "validation_report.json"
        test_path = run_dir / "test_report.json"
        test_rows_path = run_dir / "test_report_per_row.npz"
        gap_path = run_dir / "gap_report.json"
        status = _read_json(status_path) if status_path.is_file() else None
        identity = _read_json(identity_path) if identity_path.is_file() else None
        identity_problem = None
        if identity is None:
            identity_problem = "missing experiment_identity.json"
        else:
            core = identity.get("core", {})
            expected_fields = {
                "case_id": spec.get("case_id"),
                "mode": spec.get("mode"),
                "budget_key": spec.get("budget_key"),
                "train_seed": spec.get("train_seed"),
                "manifest_digest": plan.get("manifest_digest"),
            }
            for key, expected_value in expected_fields.items():
                if core.get(key) != expected_value:
                    identity_problem = (
                        f"identity {key}={core.get(key)!r}, plan expects "
                        f"{expected_value!r}"
                    )
                    break
        completion_problems: list[str] = []
        if status is None:
            missing.append(identifier)
            state = "missing"
        elif status.get("state") == "failed":
            failed.append(identifier)
            state = "failed"
        elif identity_problem is not None:
            failed.append(identifier)
            state = "identity_mismatch"
        elif status.get("state") == "completed":
            health = _run_health(run_dir, spec)
            completion_problems = list(health["problems"])
            if health["complete"]:
                state = "completed"
            else:
                state = "completed_incomplete"
                completion_failures.append({
                    "experiment_id": identifier,
                    "problems": completion_problems,
                })
                if identifier not in failed:
                    failed.append(identifier)
        else:
            missing.append(identifier)
            state = str(status.get("state", "unknown"))
        validation_report = (
            _read_json(validation_path) if validation_path.is_file() else None
        )
        test_report = (
            _read_json(test_path) if test_path.is_file() else None
        )
        gap_report = (
            _read_json(gap_path) if gap_path.is_file() else None
        )
        report_problems: list[str] = []
        if validation_report is not None:
            if identity is None:
                report_problems.append(
                    "validation: report present but experiment identity is missing"
                )
            else:
                report_problems.extend(
                    f"validation: {problem}"
                    for problem in _verify_report_identity(
                        validation_report, spec=spec, plan=plan,
                        identity=identity, run_dir=run_dir,
                        split="validation",
                        expected_rows=expected_validation_rows,
                        expected_contact_rows=expected_validation_contact,
                        require_selected=False,
                    )
                )
        if test_report is not None:
            if identity is None:
                report_problems.append(
                    "test: report present but experiment identity is missing"
                )
            else:
                report_problems.extend(
                    f"test: {problem}"
                    for problem in _verify_report_identity(
                        test_report, spec=spec, plan=plan,
                        identity=identity, run_dir=run_dir, split="test",
                        expected_rows=expected_test_rows,
                        expected_contact_rows=expected_test_contact,
                        require_selected=True,
                    )
                )
        if gap_report is not None:
            if identity is None:
                report_problems.append(
                    "gap: report present but experiment identity is missing"
                )
            else:
                report_problems.extend(
                    f"gap: {problem}"
                    for problem in _verify_report_identity(
                        gap_report, spec=spec, plan=plan,
                        identity=identity, run_dir=run_dir, split="gap",
                        expected_rows=expected_gap_rows,
                        expected_contact_rows=0,
                        expected_gap_removed=expected_gap_removed,
                        require_selected=True,
                    )
                )
        if report_problems:
            integrity_failures.append({
                "experiment_id": identifier,
                "problems": report_problems,
            })
            if identifier not in failed:
                failed.append(identifier)
        validation = _flatten_report(validation_report)
        test = _flatten_report(test_report)
        gap_metrics = _flatten_report(gap_report)
        validation_valid = validation_report is not None and not any(
            problem.startswith("validation:") for problem in report_problems
        )
        test_valid = test_report is not None and not any(
            problem.startswith("test:") for problem in report_problems
        )
        gap_valid = gap_report is not None and not any(
            problem.startswith("gap:") for problem in report_problems
        )
        best_available = bool(status.get("best_available")) if status else False
        validation_complete = bool(
            validation_valid
            and validation.get("coverage_complete")
            and best_available
        )
        test_complete = bool(test_valid and test.get("coverage_complete"))
        gap_complete = bool(gap_valid and gap_metrics.get("coverage_complete"))
        gap_expected = bool(spec.get("gap"))
        summarizable = bool(
            state == "completed"
            and identity_problem is None
            and not report_problems
            and not completion_problems
        )
        runs.append({
            "experiment_id": identifier,
            "case_id": spec.get("case_id"),
            "mode": spec.get("mode"),
            "budget_key": spec.get("budget_key"),
            "train_seed": spec.get("train_seed"),
            "status": state,
            "summarizable": summarizable,
            "best_available": best_available,
            "run_status": status,
            "identity_problem": identity_problem,
            "completion_problems": completion_problems,
            "report_problems": report_problems,
            "validation": validation,
            "validation_valid": validation_valid,
            "validation_complete": validation_complete,
            "test": test,
            "test_available": test_report is not None,
            "test_valid": test_valid,
            "test_complete": test_complete,
            "test_expected": True,
            "validation_report": str(validation_path) if validation_path.is_file() else None,
            "test_report": str(test_path) if test_path.is_file() else None,
            "test_per_row": (
                str(test_rows_path) if test_rows_path.is_file() else None
            ),
            "gap": gap_metrics,
            "gap_available": gap_report is not None,
            "gap_valid": gap_valid,
            "gap_complete": gap_complete,
            "gap_expected": gap_expected,
            "gap_report": str(gap_path) if gap_path.is_file() else None,
        })
    groups: list[dict[str, Any]] = []
    group_keys = sorted({
        (run["mode"], run["budget_key"]) for run in runs
        if run["summarizable"]
    })
    for mode, budget in group_keys:
        members = [
            run for run in runs
            if run["summarizable"]
            and run["mode"] == mode and run["budget_key"] == budget
        ]
        validation_rows = [
            run["validation"] for run in members if run["validation_complete"]
        ]
        test_rows = [
            run["test"] for run in members if run["test_complete"]
        ]
        gap_rows = [
            run["gap"] for run in members if run["gap_complete"]
        ]
        groups.append({
            "mode": mode,
            "budget_key": budget,
            "n": len(members),
            "expected": sum(
                1 for spec in expected
                if spec.get("mode") == mode and spec.get("budget_key") == budget
            ),
            "n_validation_complete": len(validation_rows),
            "n_test_complete": len(test_rows),
            "n_gap_complete": len(gap_rows),
            "validation_partial": [
                run["experiment_id"] for run in members
                if not run["validation_complete"]
            ],
            "test_partial": [
                run["experiment_id"] for run in members
                if run["test_available"] and not run["test_complete"]
            ],
            "gap_partial": [
                run["experiment_id"] for run in members
                if run["gap_available"] and not run["gap_complete"]
            ],
            "validation": {
                name: _summary_group(validation_rows, name)
                for name in _METRIC_NAMES
            },
            "validation_coverage": {
                name: _summary_group(validation_rows, name)
                for name in _COVERAGE_NAMES
            },
            "test": {
                name: _summary_group(test_rows, name)
                for name in _METRIC_NAMES
            },
            "test_coverage": {
                name: _summary_group(test_rows, name)
                for name in _COVERAGE_NAMES
            },
            "gap": {
                name: _summary_group(gap_rows, name)
                for name in _METRIC_NAMES
            },
            "per_seed": [
                {
                    "train_seed": run["train_seed"],
                    "validation_complete": run["validation_complete"],
                    "test_complete": run["test_complete"],
                    "gap_complete": run["gap_complete"],
                    "validation": run["validation"],
                    "test": run["test"],
                    "gap": run["gap"],
                }
                for run in members
            ],
        })
    metric_runs = [
        {
            **run["validation"],
            "experiment_id": run["experiment_id"],
            "mode": run["mode"],
            "budget_key": run["budget_key"],
            "train_seed": run["train_seed"],
        }
        for run in runs if run["summarizable"] and run["validation_complete"]
    ]
    paired = [
        _paired_differences(metric_runs, name)
        for name in ("rho_rmse", "u_rmse", "p_rmse", "contact_violation_rmse")
    ]
    test_metric_runs = [
        {
            **run["test"],
            "experiment_id": run["experiment_id"],
            "mode": run["mode"],
            "budget_key": run["budget_key"],
            "train_seed": run["train_seed"],
        }
        for run in runs
        if run["summarizable"] and run["test_available"]
        and run["test_valid"] and run["test_complete"]
    ]
    paired_test = [
        _paired_differences(test_metric_runs, name)
        for name in ("rho_rmse", "u_rmse", "p_rmse", "contact_violation_rmse")
    ]
    partial_coverage_runs: list[dict[str, Any]] = []
    for run in runs:
        if not run["summarizable"]:
            continue
        checks = [
            ("validation", True, run["validation_complete"]),
            ("test", True, run["test_complete"]),
            ("gap", run["gap_expected"], run["gap_complete"]),
        ]
        for split, expected_split, complete in checks:
            if expected_split and not complete:
                reasons = list(run[split].get("coverage_reasons") or [])
                if not reasons:
                    reasons = [
                        "report missing or invalid; partial coverage cannot "
                        "enter the primary comparison"
                    ]
                partial_coverage_runs.append({
                    "experiment_id": run["experiment_id"],
                    "mode": run["mode"],
                    "budget_key": run["budget_key"],
                    "train_seed": run["train_seed"],
                    "split": split,
                    "reasons": reasons,
                    "coverage": {
                        "air": run[split].get("air_coverage"),
                        "rho": run[split].get("rho_coverage"),
                        "u": run[split].get("u_coverage"),
                        "p": run[split].get("p_coverage"),
                        "contact": run[split].get("contact_evaluable_coverage"),
                    },
                })
    test_missing = [
        run["experiment_id"] for run in runs
        if run["summarizable"] and not run["test_available"]
    ]
    gap_missing = [
        run["experiment_id"] for run in runs
        if run["summarizable"] and run["gap_expected"]
        and not run["gap_available"]
    ]
    no_qualified_best = [
        run["experiment_id"] for run in runs
        if run["summarizable"] and not run["best_available"]
    ]
    payload = {
        "schema_version": 1,
        "created_utc": _now(),
        "plan": str(args.plan),
        "case_id": plan.get("case_id"),
        "manifest_digest": plan.get("manifest_digest"),
        "manifest_path": str(manifest_path),
        "manifest_problems": manifest_problems,
        "mode_descriptions": dict(_MODE_DESCRIPTIONS),
        "expected": len(expected),
        "completed": sum(1 for run in runs if run["status"] == "completed"),
        "summarizable": sum(1 for run in runs if run["summarizable"]),
        "failed": failed,
        "missing": missing,
        "test_missing": test_missing,
        "gap_missing": gap_missing,
        "no_qualified_best": no_qualified_best,
        "integrity_failures": integrity_failures,
        "completion_failures": completion_failures,
        "partial_coverage_runs": partial_coverage_runs,
        "coverage_policy": (
            "Only runs with full coverage (evaluable == reference-valid for "
            "every field and full contact evaluability) enter the primary "
            "validation/test/gap means, standard deviations and paired "
            "differences.  Partial-coverage results are listed separately and "
            "may only be compared on the supplementary common-evaluable subset."
        ),
        "runs": runs,
        "groups": groups,
        "paired_validation_differences": paired,
        "paired_test_differences": paired_test,
        "supplementary_common_evaluable_subset": _supplementary_common_subset(runs),
        "note": (
            "No preset conclusion is encoded.  A valid outcome may be no "
            "advantage, a local advantage, or a failed training run.  Seed "
            "variation is training variation under one fixed split, not "
            "independent-case uncertainty.  Test rows are never used for model "
            "selection."
        ),
    }
    output = (
        Path(args.output) if args.output else
        Path(str(plan.get("output_root", "outputs/contact_air_experiments")))
        / "experiment_summary.json"
    )
    if not output.is_absolute():
        output = _repo_root() / output
    _write_json(output, payload)
    print(json.dumps({
        "expected": payload["expected"],
        "completed": payload["completed"],
        "failed": payload["failed"],
        "missing": payload["missing"],
        "groups": [
            {
                "mode": group["mode"],
                "budget_key": group["budget_key"],
                "n": group["n"],
                "expected": group["expected"],
                "validation_rho_rmse": group["validation"]["rho_rmse"],
                "validation_u_rmse": group["validation"]["u_rmse"],
                "validation_p_rmse": group["validation"]["p_rmse"],
                "test_rho_rmse": group["test"]["rho_rmse"],
                "test_u_rmse": group["test"]["u_rmse"],
                "test_p_rmse": group["test"]["p_rmse"],
            }
            for group in groups
        ],
    }, indent=2, default=_json_default))
    print(f"written: {output}")
    if test_missing:
        print(f"test reports pending for {len(test_missing)} completed run(s)")
    if gap_missing:
        print(f"gap reports pending for {len(gap_missing)} gap run(s)")
    if no_qualified_best:
        print(
            f"{len(no_qualified_best)} completed run(s) have no "
            "validation-qualified best.pt; they are excluded from the primary "
            "comparison"
        )
    if manifest_problems:
        print(
            "manifest verification failed: " + "; ".join(manifest_problems)
        )
    if integrity_failures:
        print(
            f"refusing to summarize {len(integrity_failures)} run(s) with "
            "report identity/coverage-integrity failures"
        )
    failure = bool(failed or missing or gap_missing)
    if completion_failures:
        print(
            f"refusing to summarize {len(completion_failures)} completed run(s) "
            "with missing/inconsistent completion state"
        )
    if integrity_failures or completion_failures or manifest_problems:
        # Identity/integrity/completion failures are never suppressed by
        # --allow-incomplete.
        return 1
    if args.require_test and (test_missing or gap_missing):
        return 1
    if failure and not args.allow_incomplete:
        return 1
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def register(subparsers: Any) -> None:
    audit = subparsers.add_parser("audit-data")
    audit.add_argument("--config", required=True)
    audit.add_argument("--case", default=None)
    audit.add_argument("--output", default=None)

    build = subparsers.add_parser("build-split")
    build.add_argument("--config", required=True)
    build.add_argument("--case", default=None)
    build.add_argument("--output", default=None)

    check = subparsers.add_parser("check-split")
    check.add_argument("--config", required=True)
    check.add_argument("--manifest", required=True)
    check.add_argument("--case", default=None)
    check.add_argument("--output", default=None)
    check.add_argument("--allow-code-change", action="store_true")

    plan = subparsers.add_parser("plan-experiments")
    plan.add_argument("--config", required=True)
    plan.add_argument("--manifest", default=None)
    plan.add_argument("--case", default=None)
    plan.add_argument("--output", default=None)
    plan.add_argument("--gap", action="store_true")
    plan.add_argument("--dry-run", action="store_true")
    plan.add_argument("--allow-code-change", action="store_true")

    run = subparsers.add_parser("run-experiment")
    run.add_argument("--config", required=True)
    run.add_argument("--manifest", required=True)
    run.add_argument("--case", default=None)
    run.add_argument("--mode", required=True, choices=EXPERIMENT_MODES)
    run.add_argument("--budget", type=float, required=True)
    run.add_argument("--train-seed", type=int, required=True)
    run.add_argument("--output-dir", default=None)
    run.add_argument("--gap", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--max-loops", type=int, default=None)

    pilot = subparsers.add_parser("run-pilot")
    pilot.add_argument("--plan", required=True)
    pilot.add_argument("--dry-run", action="store_true")
    pilot.add_argument("--max-loops", type=int, default=None)
    pilot.add_argument("--force", action="store_true")
    pilot.add_argument("--stop-on-error", action="store_true")

    matrix = subparsers.add_parser("run-matrix")
    matrix.add_argument("--plan", required=True)
    matrix.add_argument(
        "--batch", choices=("all", "1", "2", "pilot"), default="all"
    )
    matrix.add_argument("--max-experiments", type=int, default=None)
    matrix.add_argument("--dry-run", action="store_true")
    matrix.add_argument("--max-loops", type=int, default=None)
    matrix.add_argument("--force", action="store_true")
    matrix.add_argument("--stop-on-error", action="store_true")

    evaluate = subparsers.add_parser("evaluate-split")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--experiment-dir", required=True)
    evaluate.add_argument(
        "--split", required=True, choices=("validation", "test", "gap")
    )
    evaluate.add_argument("--checkpoint", default="auto")
    evaluate.add_argument("--allow-unselected", action="store_true")
    evaluate.add_argument("--allow-incomplete", action="store_true")
    evaluate.add_argument("--include-pde-diagnostic", action="store_true")
    evaluate.add_argument("--pde-points", type=int, default=2048)
    evaluate.add_argument("--output", default=None)

    summary = subparsers.add_parser("summarize-experiments")
    summary.add_argument("--plan", required=True)
    summary.add_argument(
        "--batch", choices=("all", "1", "2", "pilot"), default="all"
    )
    summary.add_argument("--output", default=None)
    summary.add_argument("--require-test", action="store_true")
    summary.add_argument("--allow-incomplete", action="store_true")


def dispatch(args) -> int | None:
    handlers = {
        "audit-data": command_audit_data,
        "build-split": command_build_split,
        "check-split": command_check_split,
        "plan-experiments": command_plan_experiments,
        "run-experiment": command_run_experiment,
        "run-pilot": command_run_pilot,
        "run-matrix": command_run_matrix,
        "evaluate-split": command_evaluate_split,
        "summarize-experiments": command_summarize_experiments,
    }
    handler = handlers.get(args.command)
    if handler is None:
        return None
    return handler(args)


__all__ = ["dispatch", "register"]
