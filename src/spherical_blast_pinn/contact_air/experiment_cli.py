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
    EVALUATION_PROTOCOL_FINAL,
    EVALUATION_RULE_VERSION,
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
    array_digest,
    audit_case,
    build_identity,
    build_manifest,
    build_matrix,
    canonical_json,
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
    sha256_text,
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
    "ann": (
        "same ContactNet/AirNet architecture and shared input/output transforms, "
        "trained only on air observations and contact interval labels.  PDE, "
        "interface, initial-condition and shock-RH losses are not computed"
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
    return EvaluationSettings.from_mapping(payload.get("evaluation"))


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
        "modes", ["ann", "no_pde", "full"]
    )]
    train_seed = int((section.get("training", {}) or {}).get("seed", 0))
    if train_seed == 0:
        raise ExperimentCommandError(
            "contact_air.training.seed must provide the internal "
            "reproducibility state"
        )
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
        train_seed=train_seed,
        output_root=output_root,
        target_loops=target_loops,
        init_seed_offset=int(payload.get("init_seed_offset", 0)),
        sampling_seed_offset=int(payload.get("sampling_seed_offset", 100000)),
        gap=gap,
    )
    matrix.update({
        "config_path": str(args.config),
        "config_sha256": config.sha256(),
        "manifest_path": str(manifest_path),
        "target_loops": target_loops,
        "case_id": case.case_id,
        "gap_radius_range_m": (
            None if settings.gap_radius_range_m is None
            else list(settings.gap_radius_range_m)
        ),
        "gap_radius_quantile_range": (
            None if settings.gap_radius_quantile_range is None
            else list(settings.gap_radius_quantile_range)
        ),
    })
    output = (
        Path(args.output) if args.output else
        output_root / (
            "matrix_plan_gap_final.json" if gap else "matrix_plan_final.json"
        )
    )
    if args.dry_run:
        print(json.dumps(matrix, indent=2, default=_json_default))
        print("dry-run: no matrix file written", file=sys.stderr)
        return 0
    _write_json(output, matrix)
    print(json.dumps({
        "matrix": str(output),
        "counts": matrix["counts"],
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
    allow_joint = bool(
        (dict(section.get("experiments", {}) or {})).get("allow_joint", False)
    )
    if mode != "alternating" and not allow_joint:
        raise ExperimentCommandError(
            f"controlled experiments require training_mode='alternating' "
            f"(current {mode!r}); joint runs require experiments.allow_joint=true"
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
    loops: int | None = None,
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
        "error": error,
        **dict(extra or {}),
    }


def train_with_split(args, config, section, specs) -> int:
    """Keep the normal train command while using the controlled split pipeline."""
    if len(specs) != 1:
        raise ExperimentCommandError("split_on_train requires exactly one training case")
    training = section["training"]
    directory = (Path(args.output_dir) if args.output_dir else
                 _resolve(config, section["output_dir"]))
    path = directory / "split" / "split_manifest.npz"
    if not path.is_file():
        if args.resume:
            raise ExperimentCommandError(f"missing original split manifest: {path}")
        manifest = _build_manifest_from_config(config, section, specs, _split_settings(section))
        save_manifest(manifest, path)
    # The planned total is part of the run identity. A pause at an earlier
    # absolute loop must not make the resumed run a different experiment.
    planned = int(training["loops"])
    stop = args.max_loops
    if stop is None:
        stop = planned if args.resume else int(training.get("first_stage_loops", planned))
    if not 0 < stop <= planned:
        raise ExperimentCommandError(f"requested stop must be between 1 and {planned}")
    return command_run_experiment(argparse.Namespace(
        config=args.config, manifest=str(path), case=specs[0]["case_id"],
        mode=training.get("physics_terms", "full"), budget=1.0, gap=False,
        output_dir=str(directory),
        max_loops=None, resume=bool(args.resume), train_options=args, stop_at=stop,
    ))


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
        if (
            settings.gap_radius_range_m is None
            and settings.gap_radius_quantile_range is None
        ):
            raise ExperimentCommandError(
                "gap run requested, but contact_air.experiments.gap is disabled"
            )
        if not math.isclose(budget, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ExperimentCommandError(
                "the spatial-gap experiment uses all 100 fixed sensors outside "
                "the gap; budget must be 1.00"
            )
    elif budget_key(budget) not in {
        budget_key(value) for value in settings.budgets
    }:
        raise ExperimentCommandError(
            f"budget {budget!r} is not one of the manifest budgets "
            f"{[budget_key(value) for value in settings.budgets]}"
        )
    train_seed = int((section.get("training", {}) or {}).get("seed", 0))
    if train_seed == 0:
        raise ExperimentCommandError(
            "contact_air.training.seed must provide the internal "
            "reproducibility state"
        )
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
    train_options = getattr(args, "train_options", None)
    if train_options is not None and train_options.contact_data_weight is not None:
        training_section["training"]["contact_data_weight"] = train_options.contact_data_weight
    train_config = _cli()._train_config(training_section, None)
    signature = training_signature(
        train_config,
        networks={"contact": contact_net, "air": air_net},
        time_input={
            "mode": contact_net.time_input_mode,
            "divisor": contact_net.similarity_input_divisor,
            "time_reference_s": contact_net.time_reference_s,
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
        term_plan=term_plan.as_dict(joint=train_config.joint_pde_paths == "separate"),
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
    if args.resume and train_options is not None:
        last_path = Path(train_options.resume)
    if args.resume and not last_path.exists():
        raise ExperimentCommandError(
            f"--resume requested but {last_path} does not exist"
        )
    started_utc = _now()
    started = time.perf_counter()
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
        start_loop = 0
        if args.resume:
            info = trainer.load(last_path)
            start_loop = int(info["loop"])
            print(f"resumed {identifier} at loop {start_loop}")
        if train_options is not None:
            _cli()._apply_lr_overrides(trainer, train_options)
        stop_at = getattr(args, "stop_at", None)
        if stop_at is not None and stop_at < start_loop:
            raise ExperimentCommandError(
                f"requested stop {stop_at} is below checkpoint loop {start_loop}"
            )
    except Exception as error:
        if args.resume:
            raise
        _write_json(
            run_dir / "run_status.json",
            _status_payload(
                experiment=identifier, state="failed",
                started=started_utc, finished=_now(),
                wall=time.perf_counter() - started,
                loops=None,
                error=f"{type(error).__name__}: {error}",
                extra={"traceback": traceback.format_exc()[-8000:]},
            ),
        )
        raise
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
        "max_loops": getattr(args, "stop_at", args.max_loops),
        "manifest": str(args.manifest),
        "output_dir": str(run_dir),
    })
    _write_json(
        run_dir / "run_status.json",
        _status_payload(
            experiment=identifier, state="running", started=started_utc,
            loops=int(train_config.loops),
        ),
    )
    log_mode = "a" if args.resume else "w"
    train_log = (run_dir / "train_log.jsonl").open(log_mode, encoding="utf-8")
    validation_log = (run_dir / "validation_history.jsonl").open(
        log_mode, encoding="utf-8"
    )

    def on_loop(record: Mapping[str, Any]) -> None:
        train_log.write(json.dumps(record, default=_json_default) + "\n")
        train_log.flush()

    def on_validation(loop: int, verdict: Mapping[str, Any]) -> None:
        # Persist the complete validation report, not only the scalar score.
        # This is monitoring history; no checkpoint is selected from it.
        record = {"loop": int(loop), **dict(verdict)}
        validation_log.write(
            json.dumps(record, default=_json_default) + "\n"
        )
        validation_log.flush()

    trainer.on_loop = on_loop
    trainer.on_validation = on_validation
    try:
        result = trainer.train(loops=getattr(args, "stop_at", None))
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
            "evaluation_scope": (
                "final-loop validation monitoring; no validation checkpoint "
                "selection is performed"
            ),
        })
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
                "initial_observations_in_pool": train_config.joint_air_ic_source == "observations",
                "valid_rows_for_field_statistics": (
                    {key: item["n"] for key, item in trainer.field_statistics.items()}
                    if trainer.field_statistics is not None else None
                ),
                "per_field_valid_allowed": {
                    field: access.get(f"allowed_valid_{field}")
                    for field in ("rho", "u", "p")
                },
                "note": (
                    "the fraction is a count of fixed physical-radius sensors "
                    "(100/50/10), not a fraction of cache rows.  A sensor missing "
                    "at a time is omitted rather than replaced.  Contact labels, "
                    "the shock trajectory, training times and initial/boundary "
                    "conditions are common across the sensor budgets"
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
            "normalisation": {
                **identity["core"]["normalisation"],
                "physical_reference": external.get("normalisation"),
            },
        }
        wall = time.perf_counter() - started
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
        if train_config.training_mode == "joint":
            effective_weights.update({
                "air_ic": 1.0 if (term_plan.air_ic and train_config.joint_air_ic_source == "precursor") else None,
                "air_right": 1.0 if term_plan.right else None,
                "air_data": 1.0 if mode == "ann" else "scheduled",
                "contact_interface": None,
                "contact_ic": 1.0 if term_plan.contact_ic and train_config.joint_contact_physics else None,
                "contact_pde": "scheduled" if term_plan.pde and train_config.joint_contact_physics else None,
                "contact_data": "contact_data_weight",
            })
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
            "device": str(next(contact_net.parameters()).device),
            "torch_cuda": torch.version.cuda,
            "cuda_device_name": (
                torch.cuda.get_device_name(next(contact_net.parameters()).device)
                if next(contact_net.parameters()).device.type == "cuda" else None
            ),
            "term_plan": term_plan.as_dict(joint=train_config.joint_pde_paths == "separate"),
            "effective_weights": effective_weights,
            "budget_fraction": budget,
            "gap": gap,
            "gap_radius_range_m": (
                None if settings.gap_radius_range_m is None
                else list(settings.gap_radius_range_m)
            ),
            "gap_radius_quantile_range": (
                None if settings.gap_radius_quantile_range is None
                else list(settings.gap_radius_quantile_range)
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
            "training_mode": train_config.training_mode,
            "joint_pde_paths": train_config.joint_pde_paths,
            "joint_air_ic_source": train_config.joint_air_ic_source,
            "contact_normalization": train_config.contact_normalization,
            "contact_ic_normalization": train_config.contact_ic_normalization,
            "contact_loss_shape": train_config.contact_loss_shape,
            "contact_loss_beta": float(train_config.contact_loss_beta),
            "contact_smooth_l1_delta": float(
                train_config.contact_smooth_l1_delta
            ),
            "pressure_data_loss": train_config.pressure_data_loss,
            "lr_schedule": train_config.lr_schedule,
            "min_learning_rate": float(train_config.min_learning_rate),
            "lr_decay_loops": int(train_config.lr_decay_loops),
            "gradient_clip": float(train_config.gradient_clip),
            "joint_contact_physics": train_config.joint_contact_physics,
            "cli_learning_rate": getattr(train_options, "learning_rate", None),
            "cli_contact_learning_rate": getattr(train_options, "contact_learning_rate", None),
            "time_statistics": trainer.time_statistics,
            "field_statistics": trainer.field_statistics,
            "frame_counts": manifest_entry["frame_split"]["frame_counts"],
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
            "validation_reason": validation.get("reason"),
            "effective_learning_rates": trainer.effective_learning_rates(),
            "label_access": access,
            "data_accounting": data_accounting,
            "started_utc": started_utc,
            "finished_utc": _now(),
        }
        _write_json(run_dir / "run_metadata.json", run_metadata)
        _write_json(run_dir / "training_summary.json", {
            "loops": int(trainer.loop),
            **({"history": result["history"]} if train_options is not None else {}),
            "start_loop": start_loop,
            "last_validation": validation,
            "effective_learning_rates": trainer.effective_learning_rates(),
        })
        _write_json(
            run_dir / "run_status.json",
            _status_payload(
                experiment=identifier,
                state="completed" if trainer.loop == train_config.loops else "paused",
                started=started_utc, finished=_now(), wall=wall,
                loops=int(trainer.loop),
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
                loops=int(trainer.loop),
                error=f"{type(error).__name__}: {error}",
                extra={"traceback": traceback.format_exc()[-8000:]},
            ),
        )
        raise
    finally:
        train_log.close()
        validation_log.close()


# ---------------------------------------------------------------------------
# run-matrix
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
CHECKPOINT_VERSION = 6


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


def command_run_matrix(args) -> int:
    plan = _read_json(args.plan)
    specs = plan.get("official", [])
    if not specs:
        raise ExperimentCommandError(
            "the plan contains no official experiments"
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
def _final_checkpoint_path(run_dir: Path) -> Path:
    """The final state is the only checkpoint used for formal evaluation."""
    path = run_dir / "last.pt"
    if not path.is_file():
        raise ExperimentCommandError(
            f"{path} does not exist; final_epoch needs a completed training "
            "state at the planned loop budget"
        )
    return path


def _split_identity(
    manifest: SplitManifest, case_id: str, split: str,
) -> dict[str, Any]:
    """Stable identity of the fixed evaluation rows used by one split."""
    if split == "validation":
        rows_name = "air_validation_eval_rows"
        contact_name = "contact_validation"
    elif split == "test":
        rows_name = "air_test_eval_rows"
        contact_name = "contact_test"
    elif split == "gap":
        rows_name = "gap_test_rows"
        contact_name = None
    else:
        raise ExperimentCommandError(f"unknown split {split!r}")
    rows = manifest.case_array(case_id, rows_name)
    contact = (
        np.zeros(0, dtype=np.int64)
        if contact_name is None
        else manifest.case_array(case_id, contact_name)
    )
    entry = manifest.case_entry(case_id)
    result = {
        "manifest_digest": manifest.metadata.get("manifest_digest"),
        "manifest_config_sha256": (
            manifest.metadata.get("config", {}) or {}
        ).get("sha256"),
        "case_id": case_id,
        "split": split,
        "split_settings": manifest.metadata.get("settings"),
        "air_rows_name": rows_name,
        "air_rows_count": int(rows.size),
        "air_rows_sha256": array_digest(np.asarray(rows, dtype=np.int64)),
        "contact_rows_name": contact_name,
        "contact_rows_count": int(contact.size),
        "contact_rows_sha256": array_digest(
            np.asarray(contact, dtype=np.int64)
        ),
        "frame_ids_sha256": array_digest(
            manifest.case_array(case_id, "frame_ids")
        ),
        "contact_ids_sha256": array_digest(
            manifest.case_array(case_id, "contact_ids")
        ),
        "frame_times_sha256": array_digest(
            manifest.case_array(case_id, "frame_times_model_s")
        ),
        "data_cache_sha256": entry.get("cache_sha256"),
        "shock_trajectory_sha256": entry.get("shock_trajectory_sha256"),
    }
    return result


def _evaluation_identity(
    *,
    protocol: str,
    split: str,
    split_identity: Mapping[str, Any],
    checkpoint_role: str,
    target_loops: int,
) -> tuple[dict[str, Any], str]:
    if protocol != EVALUATION_PROTOCOL_FINAL:
        raise ExperimentCommandError(f"unknown evaluation protocol {protocol!r}")
    selection_rule = (
        "single completed model at the declared final loop; no checkpoint "
        "selection and no test-derived tuning"
    )
    payload = {
        "schema_version": 1,
        "protocol": protocol,
        "rule_version": EVALUATION_RULE_VERSION,
        "split": split,
        "split_identity": dict(split_identity),
        "checkpoint_role": checkpoint_role,
        "target_loops": int(target_loops),
        "selection_rule": selection_rule,
        "coverage_definition": (
            "coverage = evaluable / reference_valid for each air field; "
            "contact evaluable_coverage = finite predictions / requested "
            "frames.  Out-of-domain, non-finite and evaluation-failure rows "
            "remain in the denominator and are counted separately."
        ),
        "metric_definitions": {
            "air": (
                "primary metric is the unweighted mean over frames of "
                "||pred-target||_2/||target||_2 for rho/u/p separately; "
                "fixed-scale normalized RMSE and MAE are auxiliary and conditional "
                "on the evaluable subset"
            ),
            "contact": (
                "interval violation distance to [low, up]; no midpoint truth; "
                "normalized and millimetre values; MAE/RMSE/P95/max"
            ),
        },
    }
    return payload, sha256_text(canonical_json(payload))


def _training_identity_snapshot(
    identity: Mapping[str, Any], checkpoint_info: Mapping[str, Any],
) -> dict[str, Any]:
    core = identity.get("core", {}) or {}
    checkpoint_payload = checkpoint_info.get("payload", {}) or {}
    checkpoint_config = checkpoint_payload.get("config", {}) or {}
    signature = core.get("training_signature", {}) or {}
    train_config = signature.get("train_config", {}) or {}
    checkpoint_config_fields = {
        key: checkpoint_config.get(key)
        for key in (
            "n_pde", "n_ic", "n_right", "n_data", "n_contact", "loops",
            "learning_rate", "n_schedule", "seed", "gradient_clip",
            "contact_data_weight", "contact_normalization", "contact_ic_normalization",
            "contact_loss_shape", "contact_loss_beta", "training_mode",
        )
    }
    return {
        "experiment_id": core.get("experiment_id"),
        "case_id": core.get("case_id"),
        "mode": core.get("mode"),
        "budget_fraction": core.get("budget_fraction"),
        "budget_key": core.get("budget_key"),
        "train_seed": core.get("train_seed"),
        "init_seed": core.get("init_seed"),
        "train_sampling_seed": core.get("train_sampling_seed"),
        "target_loops": core.get("loops"),
        "manifest_digest": core.get("manifest_digest"),
        "cache_sha256": core.get("cache_sha256"),
        "experiment_identity_core_sha256": identity.get("core_sha256"),
        "checkpoint_experiment_core_sha256": checkpoint_info.get(
            "experiment_core_sha256"
        ),
        "training_signature_sha256": sha256_text(canonical_json(signature)),
        "checkpoint_config_sha256": sha256_text(
            canonical_json(checkpoint_config)
        ),
        "checkpoint_config": checkpoint_config_fields,
        "identity_config_sha256": identity.get("config_sha256"),
        "identity_config_path": identity.get("config_path"),
        "identity_code_sha256": sha256_text(
            canonical_json(identity.get("code", {}))
        ),
        "checkpoint_loop": checkpoint_info.get("loop"),
        "checkpoint_target_loops": checkpoint_info.get("target_loops"),
        "train_config_from_identity": {
            key: train_config.get(key)
            for key in (
                "loops", "seed", "contact_data_weight",
                "contact_normalization", "contact_ic_normalization", "contact_loss_shape",
                "training_mode",
            )
        },
    }


def _final_epoch_run_checks(
    run_dir: Path, identity: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Verify that final_epoch uses a completed planned final checkpoint.

    Coverage is deliberately not checked here: partial air coverage is a
    prediction/evaluation fact, not evidence that training stopped early.
    """
    problems: list[str] = []
    core = identity.get("core", {}) or {}
    target = core.get("loops")
    if not isinstance(target, (int, np.integer)) or int(target) <= 0:
        return {}, ["experiment identity has no positive target loops"]
    target = int(target)
    status_path = run_dir / "run_status.json"
    metadata_path = run_dir / "run_metadata.json"
    last_path = run_dir / "last.pt"
    status = _read_json(status_path) if status_path.is_file() else None
    metadata = _read_json(metadata_path) if metadata_path.is_file() else None
    if status is None:
        problems.append("run_status.json is missing")
    else:
        if status.get("state") != "completed":
            problems.append(
                f"run_status state is {status.get('state')!r}, not 'completed'"
            )
        if status.get("experiment_id") != core.get("experiment_id"):
            problems.append("run_status experiment_id does not match identity")
        for key in ("target_loop", "loops_completed"):
            value = status.get(key)
            if value is not None and int(value) != target:
                problems.append(
                    f"run_status {key} {value!r} != target {target}"
                )
    loops_completed = None
    if metadata is None:
        problems.append("run_metadata.json is missing")
    else:
        metadata_identity = metadata.get("identity")
        if isinstance(metadata_identity, Mapping):
            if metadata_identity.get("core_sha256") != identity.get("core_sha256"):
                problems.append(
                    "run_metadata identity core hash does not match "
                    "experiment_identity.json"
                )
            metadata_core = metadata_identity.get("core", {}) or {}
            if metadata_core.get("experiment_id") != core.get("experiment_id"):
                problems.append(
                    "run_metadata identity experiment_id does not match"
                )
        else:
            problems.append("run_metadata has no identity block")
        loops_completed_raw = metadata.get("loops_completed")
        target_raw = metadata.get("target_loop")
        if loops_completed_raw is None or target_raw is None:
            problems.append("run_metadata has no loops_completed/target_loop")
        else:
            loops_completed = int(loops_completed_raw)
            if int(target_raw) != target:
                problems.append(
                    f"run_metadata target_loop {target_raw!r} != {target}"
                )
            if loops_completed != target:
                problems.append(
                    f"training stopped at loop {loops_completed}, target {target}"
                )
    info, inspect_problems = _inspect_checkpoint(last_path)
    problems.extend(inspect_problems)
    if info is not None and not inspect_problems:
        if info["loop"] != target:
            problems.append(
                f"last.pt internal loop {info['loop']!r} != target {target}"
            )
        if info["target_loops"] != target:
            problems.append(
                "last.pt internal target loops "
                f"{info['target_loops']!r} != target {target}"
            )
        if loops_completed is not None and info["loop"] != loops_completed:
            problems.append(
                f"last.pt internal loop {info['loop']!r} != metadata "
                f"loops_completed {loops_completed}"
            )
        if info["experiment_core_sha256"] != identity.get("core_sha256"):
            problems.append(
                "last.pt experiment identity hash does not match "
                "experiment_identity.json"
            )
        if info["experiment_core"].get("experiment_id") != core.get(
            "experiment_id"
        ):
            problems.append(
                "last.pt experiment identity does not match the run"
            )
        if str(core.get("case_id")) not in info["case_ids"]:
            problems.append("last.pt does not contain the run's case")
        checkpoint_config = info["payload"].get("config", {}) or {}
        if checkpoint_config.get("seed") != core.get("train_sampling_seed"):
            problems.append(
                "last.pt checkpoint seed does not match the training "
                "sampling seed in the experiment identity"
            )
        train_config = (
            core.get("training_signature", {}) or {}
        ).get("train_config", {}) or {}
        for key in (
            "n_pde", "n_ic", "n_right", "n_data", "n_contact", "loops",
            "learning_rate", "n_schedule", "contact_data_weight",
            "contact_normalization", "contact_ic_normalization", "contact_loss_shape", "training_mode",
        ):
            if key in train_config and checkpoint_config.get(key) != train_config[key]:
                problems.append(
                    f"last.pt config {key}={checkpoint_config.get(key)!r} "
                    f"does not match identity {train_config[key]!r}"
                )
    return {
        "target_loops": target,
        "loops_completed": loops_completed,
        "checkpoint_info": info,
        "status": status,
        "metadata": metadata,
        "wall_time_s": (
            None if metadata is None else metadata.get("wall_time_s")
        ),
    }, problems


def _report_coverage_problems(report: Mapping[str, Any]) -> list[str]:
    """Check that coverage counts partition the reference rows exactly."""
    problems: list[str] = []
    air = report.get("air", {}) or {}
    fields = air.get("fields", {}) or {}
    for name in ("rho", "u", "p"):
        entry = fields.get(name, {}) or {}
        reference = int(entry.get("reference_valid", 0) or 0)
        evaluable = int(entry.get("evaluable", 0) or 0)
        out = int(entry.get("out_of_domain", 0) or 0)
        nonfinite = int(entry.get("non_finite_prediction", 0) or 0)
        failure = int(entry.get("evaluation_failure", 0) or 0)
        other = int(entry.get("other_failure", 0) or 0)
        if evaluable + out + nonfinite + failure + other != reference:
            problems.append(
                f"{name} coverage counts do not partition reference_valid: "
                f"{evaluable}+{out}+{nonfinite}+{failure}+{other} != {reference}"
            )
        expected = (evaluable / reference) if reference else None
        recorded = entry.get("coverage")
        if expected is None:
            if recorded is not None:
                problems.append(f"{name} coverage must be null without references")
        elif recorded is None or not math.isclose(
            float(recorded), expected, rel_tol=0.0, abs_tol=1.0e-12
        ):
            problems.append(
                f"{name} coverage {recorded!r} != {expected!r}"
            )
        if evaluable == 0 and entry.get("rmse") is not None:
            problems.append(f"{name} RMSE must be null when evaluable is zero")
        if evaluable == 0 and entry.get("mae") is not None:
            problems.append(f"{name} MAE must be null when evaluable is zero")
    contact = report.get("contact", {}) or {}
    requested = int(contact.get("requested", 0) or 0)
    evaluable = int(contact.get("evaluable", 0) or 0)
    nonfinite = int(contact.get("non_finite_prediction", 0) or 0)
    failure = int(contact.get("evaluation_failure", 0) or 0)
    if evaluable + nonfinite + failure != requested:
        problems.append(
            "contact evaluable/non-finite/failure counts do not partition "
            f"requested frames: {evaluable}+{nonfinite}+{failure} != {requested}"
        )
    below = int(contact.get("below_interval", 0) or 0)
    inside = int(contact.get("inside_interval", 0) or 0)
    above = int(contact.get("above_interval", 0) or 0)
    if below + inside + above != evaluable:
        problems.append(
            "contact below/inside/above counts do not partition evaluable "
            f"frames: {below}+{inside}+{above} != {evaluable}"
        )
    if requested:
        expected_evaluable = evaluable / requested
        recorded = contact.get("evaluable_coverage")
        if recorded is None or not math.isclose(
            float(recorded), expected_evaluable,
            rel_tol=0.0, abs_tol=1.0e-12,
        ):
            problems.append(
                "contact evaluable_coverage "
                f"{recorded!r} != {expected_evaluable!r}"
            )
        expected_inside = inside / requested
        recorded_inside = contact.get("coverage")
        if recorded_inside is None or not math.isclose(
            float(recorded_inside), expected_inside,
            rel_tol=0.0, abs_tol=1.0e-12,
        ):
            problems.append(
                f"contact inside coverage {recorded_inside!r} != "
                f"{expected_inside!r}"
            )
    if evaluable == 0:
        for key in (
            "violation_mae", "violation_rmse", "violation_p95",
            "violation_max", "violation_mae_mm", "violation_rmse_mm",
            "violation_p95_mm", "violation_max_mm",
        ):
            if contact.get(key) is not None:
                problems.append(
                    f"contact {key} must be null when evaluable is zero"
                )
    return problems


def _final_epoch_report_problems(
    report: Mapping[str, Any],
    *,
    spec: Mapping[str, Any],
    plan: Mapping[str, Any],
    identity: Mapping[str, Any],
    run_dir: Path,
    split_identity: Mapping[str, Any],
) -> list[str]:
    problems: list[str] = []
    if report.get("evaluation_protocol") != EVALUATION_PROTOCOL_FINAL:
        problems.append(
            "evaluation_protocol is not "
            f"{EVALUATION_PROTOCOL_FINAL!r}"
        )
    if report.get("checkpoint_role") != "final":
        problems.append("checkpoint_role is not 'final'")
    try:
        target = int(spec.get("target_loops"))
    except (TypeError, ValueError):
        target = 0
    if target <= 0:
        problems.append("plan spec has no positive target_loops")
    if int(report.get("target_loops", -1)) != target:
        problems.append(
            f"report target_loops {report.get('target_loops')!r} != plan {target}"
        )
    if report.get("evaluation_rule_version") != EVALUATION_RULE_VERSION:
        problems.append(
            f"evaluation rule version {report.get('evaluation_rule_version')!r} "
            f"!= {EVALUATION_RULE_VERSION!r}"
        )
    checkpoint = Path(str(report.get("checkpoint", "")))
    candidates = [checkpoint]
    if not checkpoint.is_absolute():
        candidates.extend([run_dir / checkpoint, _repo_root() / checkpoint])
    expected_checkpoint = (run_dir / "last.pt").resolve()
    resolved = any(
        candidate.resolve() == expected_checkpoint
        for candidate in candidates
        if candidate.exists() or candidate.is_absolute()
    )
    if not resolved:
        problems.append(
            f"checkpoint {report.get('checkpoint')!r} is not {expected_checkpoint}"
        )
    if not expected_checkpoint.is_file():
        problems.append(f"expected checkpoint {expected_checkpoint} is missing")
    recorded_sha = report.get("checkpoint_sha256")
    if not recorded_sha:
        problems.append("report has no checkpoint_sha256")
    current_sha = file_sha256(expected_checkpoint)
    if recorded_sha and recorded_sha != current_sha:
        problems.append(
            "checkpoint content changed since this report was produced "
            f"(recorded {recorded_sha}, current {current_sha})"
        )
    if report.get("checkpoint_loop") != target:
        problems.append(
            f"report checkpoint_loop {report.get('checkpoint_loop')!r} != "
            f"target {target}"
        )
    if report.get("checkpoint_internal_loop") != target:
        problems.append(
            "report checkpoint_internal_loop "
            f"{report.get('checkpoint_internal_loop')!r} != target {target}"
        )
    if report.get("checkpoint_target_loops") != target:
        problems.append(
            "report checkpoint_target_loops "
            f"{report.get('checkpoint_target_loops')!r} != target {target}"
        )
    if report.get("checkpoint_experiment_core_sha256") != identity.get(
        "core_sha256"
    ):
        problems.append("checkpoint experiment identity hash mismatch")
    recorded_split = report.get("split_identity")
    if not isinstance(recorded_split, Mapping):
        problems.append("report has no split_identity")
    else:
        if sha256_text(canonical_json(recorded_split)) != sha256_text(
            canonical_json(split_identity)
        ):
            problems.append("report split_identity does not match the manifest")
    lineage = report.get("config_lineage")
    if not isinstance(lineage, Mapping):
        problems.append("report has no config_lineage")
    else:
        if lineage.get("manifest_config_sha256") != split_identity.get(
            "manifest_config_sha256"
        ):
            problems.append(
                "config_lineage manifest fingerprint does not match the manifest"
            )
        if lineage.get("training_config_sha256") != identity.get(
            "config_sha256"
        ):
            problems.append(
                "config_lineage training fingerprint does not match the run "
                "identity"
            )
        recorded_match = lineage.get("fingerprints_match")
        expected_match = (
            lineage.get("manifest_config_sha256")
            == lineage.get("training_config_sha256")
        )
        if recorded_match is not None and bool(recorded_match) != bool(
            expected_match
        ):
            problems.append(
                "config_lineage fingerprints_match is inconsistent"
            )
    recorded_eval = report.get("evaluation_identity")
    recorded_eval_sha = report.get("evaluation_identity_sha256")
    if not isinstance(recorded_eval, Mapping):
        problems.append("report has no evaluation_identity")
    elif recorded_eval_sha != sha256_text(canonical_json(recorded_eval)):
        problems.append("report evaluation identity hash is inconsistent")
    else:
        expected_eval, expected_eval_sha = _evaluation_identity(
            protocol=EVALUATION_PROTOCOL_FINAL,
            split=str(report.get("split")),
            split_identity=split_identity,
            checkpoint_role="final",
            target_loops=target,
        )
        if recorded_eval_sha != expected_eval_sha:
            problems.append(
                "report evaluation identity does not match this protocol/split"
            )
    training = report.get("training_identity")
    if not isinstance(training, Mapping):
        problems.append("report has no training_identity")
    else:
        core = identity.get("core", {}) or {}
        if training.get("experiment_identity_core_sha256") != identity.get(
            "core_sha256"
        ):
            problems.append("training identity core hash mismatch")
        if training.get("target_loops") != target:
            problems.append("training identity target loops mismatch")
        for key in (
            "experiment_id", "case_id", "mode", "budget_key", "train_seed",
            "manifest_digest", "cache_sha256",
        ):
            if training.get(key) != core.get(key):
                problems.append(
                    f"training identity {key} does not match the run identity"
                )
        if training.get("checkpoint_experiment_core_sha256") != identity.get(
            "core_sha256"
        ):
            problems.append(
                "training identity checkpoint core hash does not match the run"
            )
    problems.extend(_report_coverage_problems(report))
    # Re-check metadata/checkpoint completion; coverage is not part of this.
    state, state_problems = _final_epoch_run_checks(run_dir, identity)
    problems.extend(f"final_epoch state: {problem}" for problem in state_problems)
    checkpoint_info = state.get("checkpoint_info")
    if checkpoint_info is not None and isinstance(training, Mapping):
        expected_training = _training_identity_snapshot(identity, checkpoint_info)
        if sha256_text(canonical_json(training)) != sha256_text(
            canonical_json(expected_training)
        ):
            problems.append(
                "training_identity does not match the current checkpoint's "
                "identity/config"
            )
    return list(dict.fromkeys(problems))


def command_evaluate_split(args) -> int:
    config = load_config(args.config)
    section = _cli()._section(config)
    settings = _split_settings(section)
    evaluation_settings = _evaluation_settings(section)
    manifest = load_manifest(args.manifest)
    protocol = args.protocol
    if protocol != EVALUATION_PROTOCOL_FINAL:
        raise ExperimentCommandError(f"unknown evaluation protocol {protocol!r}")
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
    final_state, final_problems = _final_epoch_run_checks(run_dir, identity)
    if final_problems:
        raise ExperimentCommandError(
            "final_epoch completeness check failed: "
            + "; ".join(final_problems[:8])
        )
    if args.split in ("test", "gap"):
        status_path = run_dir / "run_status.json"
        status = _read_json(status_path) if status_path.is_file() else None
        if (
            status is None or status.get("state") != "completed"
        ):
            raise ExperimentCommandError(
                f"{run_dir}: the run is not completed.  The independent test/gap "
                "evaluation must wait until the fixed training budget is finished."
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
    checkpoint = _final_checkpoint_path(run_dir)
    checkpoint_role = "final"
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
    if checkpoint_info["loop"] != planned_loops:
        raise ExperimentCommandError(
            f"{checkpoint}: final checkpoint loop "
            f"{checkpoint_info['loop']!r} != target {planned_loops}"
        )
    metadata_loops = final_state.get("loops_completed")
    if metadata_loops != planned_loops:
        raise ExperimentCommandError(
            f"{checkpoint}: metadata loops_completed {metadata_loops!r} != "
            f"target {planned_loops}"
        )
    if case.case_id not in checkpoint_info["case_ids"]:
        raise ExperimentCommandError(
            f"{checkpoint}: checkpoint does not contain case {case.case_id!r}"
        )
    checkpoint_sha256 = file_sha256(checkpoint)
    split_identity = _split_identity(manifest, case.case_id, str(args.split))
    manifest_config = manifest.metadata.get("config", {}) or {}
    training_config_sha = identity.get("config_sha256")
    config_lineage = {
        "manifest_config_path": manifest_config.get("path"),
        "manifest_config_sha256": manifest_config.get("sha256"),
        "training_config_path": identity.get("config_path"),
        "training_config_sha256": training_config_sha,
        "fingerprints_match": (
            manifest_config.get("sha256") == training_config_sha
        ),
        "note": (
            "the evaluation uses the original immutable split manifest.  A "
            "different training config fingerprint is recorded here, never "
            "hidden by rewriting the manifest or the training identity."
        ),
    }
    evaluation_identity, evaluation_identity_sha256 = _evaluation_identity(
        protocol=protocol,
        split=str(args.split),
        split_identity=split_identity,
        checkpoint_role=checkpoint_role,
        target_loops=planned_loops,
    )
    training_identity = _training_identity_snapshot(
        identity, checkpoint_info
    )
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
    if args.split == "gap":
        outside_rows = manifest.case_array(case_id, "gap_outside_test_rows")
        inside_rows = manifest.case_array(case_id, "gap_test_rows")
        full_rows = np.sort(np.concatenate([inside_rows, outside_rows]))
        outside_batch = make_fixed_batch(case, outside_rows, [])
        full_batch = make_fixed_batch(case, full_rows, [])
        outside_report = evaluate_batch(
            case, outside_batch, contact_net, air_net,
            settings=evaluation_settings, include_pde=False,
        )
        full_report = evaluate_batch(
            case, full_batch, contact_net, air_net,
            settings=evaluation_settings, include_pde=False,
        )
        for auxiliary in (outside_report, full_report):
            auxiliary.pop("_per_row", None)
        inside_snapshot = copy.deepcopy(report)
        report["regions"] = {
            "inside_gap": inside_snapshot,
            "outside_gap": outside_report,
            "full_test_evaluation_set": full_report,
            "note": (
                "inside_gap is the primary D-set metric.  outside_gap and "
                "full_test_evaluation_set are separate fixed subsets; none is "
                "used for training or tuning."
            ),
        }
    report.update({
        "split": str(args.split),
        "experiment_id": core.get("experiment_id"),
        "experiment_identity_core_sha256": identity.get("core_sha256"),
        "manifest_digest": manifest.metadata.get("manifest_digest"),
        "evaluation_protocol": protocol,
        "evaluation_rule_version": EVALUATION_RULE_VERSION,
        "checkpoint": str(checkpoint),
        "checkpoint_role": checkpoint_role,
        "checkpoint_loop": checkpoint_info["loop"],
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_internal_loop": checkpoint_info["loop"],
        "checkpoint_target_loops": checkpoint_info["target_loops"],
        "checkpoint_experiment_core_sha256": (
            checkpoint_info["experiment_core_sha256"]
        ),
        "target_loops": planned_loops,
        "training_identity": training_identity,
        "split_identity": split_identity,
        "config_lineage": config_lineage,
        "evaluation_identity": evaluation_identity,
        "evaluation_identity_sha256": evaluation_identity_sha256,
        "mode": core.get("mode"),
        "budget_fraction": core.get("budget_fraction"),
        "evaluation_wall_time_s": elapsed,
        "training_wall_time_s": final_state.get("wall_time_s"),
        "evaluation_rows": int(batch.t_data.numel()),
        "contact_rows": int(batch.t_contact.numel()),
        "task_statement": (
            "same-condition reconstruction given the measured shock trajectory "
            "Rs(t), dRs/dt; Rs and Ds are common external inputs, not model "
            "predictions"
        ),
        "note": (
            "test/validation rows are fixed by the split manifest; each model "
            "uses its own predicted contact radius for the coordinate mapping. "
            "final_epoch evaluates the completed model at the declared training "
            "budget. Partial coverage remains in the fixed reference denominator "
            "and is reported separately, never filled with zero error."
        ),
    })
    if args.split == "gap":
        gap_meta = manifest.case_entry(case_id)["labels"].get("gap") or {}
        report["gap"] = dict(gap_meta)
        report["note"] = (
            "continuous missing air-observation reconstruction inside one fixed "
            "physical-radius interval.  The measured shock trajectory, "
            "training-side contact labels, initial and boundary conditions remain "
            "available; this is not blind extrapolation and not total-information "
            "removal."
        )
    default_name = {
        "validation": "validation_final_epoch.json",
        "test": "test_final_epoch.json",
        "gap": "gap_final_epoch.json",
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
    run.add_argument("--output-dir", default=None)
    run.add_argument("--gap", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--max-loops", type=int, default=None)

    matrix = subparsers.add_parser("run-matrix")
    matrix.add_argument("--plan", required=True)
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
    evaluate.add_argument(
        "--protocol",
        choices=(EVALUATION_PROTOCOL_FINAL,),
        default=EVALUATION_PROTOCOL_FINAL,
        help=(
            "final_epoch: evaluate the completed model at the declared "
            "training budget"
        ),
    )
    evaluate.add_argument("--include-pde-diagnostic", action="store_true")
    evaluate.add_argument("--pde-points", type=int, default=2048)
    evaluate.add_argument("--output", default=None)

def dispatch(args) -> int | None:
    handlers = {
        "audit-data": command_audit_data,
        "build-split": command_build_split,
        "check-split": command_check_split,
        "plan-experiments": command_plan_experiments,
        "run-experiment": command_run_experiment,
        "run-matrix": command_run_matrix,
        "evaluate-split": command_evaluate_split,
    }
    handler = handlers.get(args.command)
    if handler is None:
        return None
    return handler(args)


__all__ = ["dispatch", "register"]
