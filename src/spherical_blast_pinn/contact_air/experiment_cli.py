"""CLI for the fixed-physical controlled experiment protocol.

The commands orchestrate existing data, networks, losses and trainer.  They
do not implement physics and the ordinary ``train`` command is not an
experiment-matrix entry point.
"""
from __future__ import annotations

import argparse
import copy
import csv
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
    EvaluationSettings,
    evaluate_batch,
    per_row_payload,
)
from .experiment_protocol import (
    CONDITIONS,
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
    file_sha256,
    fixed_batch_for_split,
    identity_is_current,
    identity_matches,
    load_manifest,
    make_fixed_batch,
    parameter_fingerprint,
    save_manifest,
    training_case,
    training_signature,
    validation_case,
)
from .experiment_trainer import ExperimentTrainer
from .sampling import SamplingStreams
from .trainer import (
    TermPlan,
    ValidationSample,
    seed_everything,
)


class ExperimentCommandError(RuntimeError):
    """A controlled-experiment command cannot proceed."""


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
    return path if path.is_absolute() else config.root / path


def _experiment_payload(section: Mapping[str, Any]) -> dict[str, Any]:
    payload = section.get("experiments")
    if not isinstance(payload, Mapping):
        raise ExperimentCommandError("configuration has no experiments block")
    return dict(payload)


def _split_settings(section: Mapping[str, Any]) -> SplitSettings:
    payload = _experiment_payload(section)
    if payload.get("protocol") != "controlled_fixed_physical_v4":
        raise ExperimentCommandError(
            "contact_air.experiments.protocol must be "
            "'controlled_fixed_physical_v4'"
        )
    return SplitSettings.from_mapping(payload)


def _evaluation_settings(section: Mapping[str, Any]) -> EvaluationSettings:
    return EvaluationSettings.from_mapping(
        _experiment_payload(section).get("evaluation")
    )


def _output_root(config: Config, section: Mapping[str, Any]) -> Path:
    return _resolve(
        config,
        _experiment_payload(section).get(
            "output_root", "outputs/controlled_experiment_v4"
        ),
    )


def _default_manifest_path(config: Config, section: Mapping[str, Any]) -> Path:
    return _output_root(config, section) / "split" / "split_manifest.npz"


def _case_specs(section: Mapping[str, Any]) -> list[dict[str, Any]]:
    specs = [dict(value) for value in section.get("cases", []) or []]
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
        raise ExperimentCommandError(f"no train case matches {case_id!r}")
    return specs


def _load_cases(
    config: Config,
    section: Mapping[str, Any],
    specs: Sequence[Mapping[str, Any]],
    *,
    allow_synthetic: bool,
) -> list[CaseData]:
    return [
        _cli()._make_case(
            section, dict(spec), config, allow_synthetic=allow_synthetic
        )
        for spec in specs
    ]


def _cache_path(config: Config, spec: Mapping[str, Any]) -> Path:
    value = spec.get("cache")
    if not value:
        raise ExperimentCommandError(
            f"case {spec.get('case_id')!r} has no cache"
        )
    path = _resolve(config, value)
    if not path.is_file():
        raise ExperimentCommandError(f"case cache {path} does not exist")
    return path


def _standard_path(
    config: Config, spec: Mapping[str, Any], case: CaseData,
) -> Path | None:
    value = spec.get("standard", case.source.get("source_path"))
    if value is None:
        return None
    path = Path(str(value))
    return path if path.is_absolute() else config.root / path


def _manifest_config_payload(config: Config) -> dict[str, Any]:
    return {
        "path": str(config.path),
        "sha256": config.sha256(),
        "root": str(config.root),
    }


def command_audit_data(args) -> int:
    """Run the preserved read-only data-integrity audit."""
    config = load_config(args.config)
    section = _cli()._section(config)
    specs = _case_specs(section)
    if args.case is not None:
        specs = [spec for spec in specs if spec.get("case_id") == args.case]
        if not specs:
            raise ExperimentCommandError(f"no configured case {args.case!r}")
    cases = _load_cases(config, section, specs, allow_synthetic=True)
    rows = [
        audit_case(
            case,
            cache_path=_cache_path(config, spec),
            standard_path=_standard_path(config, spec, case),
            role=str(spec.get("role", "train")),
        )
        for spec, case in zip(specs, cases)
    ]
    payload = {
        "schema_version": 2,
        "created_utc": _now(),
        "config_sha256": config.sha256(),
        "code": code_fingerprint(config.root),
        "cases": rows,
        "ok": all(row["ok"] for row in rows),
    }
    output = (
        Path(args.output) if args.output
        else _output_root(config, section) / "audit" / "data_audit.json"
    )
    _write_json(output, payload)
    print(json.dumps(payload, indent=2, default=_json_default))
    return 0 if payload["ok"] else 1


def _build_manifest_from_config(
    config: Config,
    section: Mapping[str, Any],
    specs: Sequence[Mapping[str, Any]],
    settings: SplitSettings,
) -> SplitManifest:
    cases = _load_cases(config, section, specs, allow_synthetic=False)
    caches = {
        case.case_id: str(_cache_path(config, spec))
        for spec, case in zip(specs, cases)
    }
    standards = {}
    for spec, case in zip(specs, cases):
        path = _standard_path(config, spec, case)
        if path is not None:
            standards[case.case_id] = str(path)
    return build_manifest(
        cases,
        settings,
        cache_paths=caches,
        standard_paths=standards,
        config=_manifest_config_payload(config),
        code=code_fingerprint(config.root),
        repo_root=config.root,
    )


def command_build_split(args) -> int:
    config = load_config(args.config)
    section = _cli()._section(config)
    manifest = _build_manifest_from_config(
        config,
        section,
        _train_specs(section, args.case),
        _split_settings(section),
    )
    output = (
        Path(args.output) if args.output
        else _default_manifest_path(config, section)
    )
    save_manifest(manifest, output)
    print(json.dumps({
        "manifest": str(output),
        "version": manifest.metadata["version"],
        "protocol": manifest.metadata["protocol"],
        "manifest_digest": manifest.metadata["manifest_digest"],
        "cases": [
            {
                "case_id": entry["case_id"],
                "stations": entry["stations"],
                "labels": entry["labels"],
            }
            for entry in manifest.metadata["cases"]
        ],
    }, indent=2, default=_json_default))
    return 0


def command_check_split(args) -> int:
    config = load_config(args.config)
    section = _cli()._section(config)
    specs = _train_specs(section, args.case)
    cases = _load_cases(config, section, specs, allow_synthetic=False)
    caches = {
        spec["case_id"]: str(_cache_path(config, spec)) for spec in specs
    }
    manifest = load_manifest(args.manifest)
    report = check_manifest(
        manifest,
        cases,
        cache_paths=caches,
        config_sha256=config.sha256(),
        code=code_fingerprint(config.root),
        require_code_match=not args.allow_code_change,
    )
    output = (
        Path(args.output) if args.output
        else Path(args.manifest).with_name("split_check.json")
    )
    _write_json(output, report)
    print(json.dumps(report, indent=2, default=_json_default))
    return 0 if report["ok"] else 1


def command_plan_experiments(args) -> int:
    config = load_config(args.config)
    section = _cli()._section(config)
    settings = _split_settings(section)
    specs = _train_specs(section, args.case)
    cases = _load_cases(config, section, specs, allow_synthetic=False)
    if len(cases) != 1:
        raise ExperimentCommandError("formal matrix requires exactly one train case")
    caches = {
        spec["case_id"]: str(_cache_path(config, spec)) for spec in specs
    }
    manifest_path = (
        Path(args.manifest) if args.manifest
        else _default_manifest_path(config, section)
    )
    manifest = load_manifest(manifest_path)
    check = check_manifest(
        manifest,
        cases,
        cache_paths=caches,
        config_sha256=config.sha256(),
        code=code_fingerprint(config.root),
        require_code_match=not args.allow_code_change,
    )
    if not check["ok"]:
        raise ExperimentCommandError(
            "split manifest does not match data/config/code: "
            + "; ".join(check["problems"][:8])
        )
    payload = _experiment_payload(section)
    training = dict(section.get("training", {}) or {})
    train_seed = int(training.get("seed", 0))
    target_loops = int(training.get("loops", 0))
    if train_seed == 0 or target_loops <= 0:
        raise ExperimentCommandError(
            "training.seed and training.loops must provide the internal "
            "reproducibility state and fixed budget"
        )
    matrix = build_matrix(
        case_id=cases[0].case_id,
        manifest_digest=manifest.metadata["manifest_digest"],
        settings=settings,
        train_seed=train_seed,
        output_root=_output_root(config, section),
        target_loops=target_loops,
        init_seed_offset=int(payload.get("init_seed_offset", 0)),
        sampling_seed_offset=int(payload.get("sampling_seed_offset", 100000)),
    )
    matrix.update({
        "config_path": str(args.config),
        "config_sha256": config.sha256(),
        "manifest_path": str(manifest_path),
    })
    output = (
        Path(args.output) if args.output
        else _output_root(config, section) / "matrix_plan_v4.json"
    )
    if args.dry_run:
        print(json.dumps(matrix, indent=2, default=_json_default))
        return 0
    _write_json(output, matrix)
    print(json.dumps({
        "matrix": str(output),
        "counts": matrix["counts"],
        "ids": [item["experiment_id"] for item in matrix["official"]],
    }, indent=2))
    return 0


def _find_spec(plan: Mapping[str, Any], identifier: str) -> dict[str, Any]:
    matches = [
        dict(item) for item in plan.get("official", [])
        if item.get("experiment_id") == identifier
    ]
    if len(matches) != 1:
        raise ExperimentCommandError(
            f"plan must contain exactly one spec for {identifier!r}"
        )
    return matches[0]


def _training_section(
    section: Mapping[str, Any], *, sampling_seed: int,
) -> dict[str, Any]:
    updated = copy.deepcopy(dict(section))
    training = dict(updated.get("training", {}) or {})
    training["seed"] = int(sampling_seed)
    updated["training"] = training
    validation = dict(updated.get("validation", {}) or {})
    validation.update(holdout_fraction=0.0, data_points=0, contact_points=0)
    updated["validation"] = validation
    return updated


def _prepare_trainer(
    *,
    config_path: str | Path,
    manifest_path: str | Path,
    plan_path: str | Path,
    identifier: str,
    output_dir: str | Path | None,
    resume: bool,
) -> tuple[dict[str, Any], Path, ExperimentTrainer, dict[str, Any]]:
    config = load_config(config_path)
    section = _cli()._section(config)
    settings = _split_settings(section)
    manifest = load_manifest(manifest_path)
    plan = _read_json(plan_path)
    spec = _find_spec(plan, identifier)
    condition = str(spec["condition"])
    mode = str(spec["mode"])
    case_specs = _train_specs(section, spec["case_id"])
    if len(case_specs) != 1:
        raise ExperimentCommandError("experiment requires exactly one case")
    full_case = _load_cases(
        config, section, case_specs, allow_synthetic=False
    )[0]
    cache_path = _cache_path(config, case_specs[0])
    check = check_manifest(
        manifest,
        [full_case],
        cache_paths={full_case.case_id: str(cache_path)},
        config_sha256=config.sha256(),
        code=code_fingerprint(config.root),
        require_code_match=True,
    )
    if not check["ok"]:
        raise ExperimentCommandError(
            "manifest mismatch: " + "; ".join(check["problems"][:8])
        )
    is_gap = condition == "D"
    train_view = training_case(
        full_case,
        manifest,
        budget=float(spec["station_fraction"]),
        gap=is_gap,
    )
    validation_view = validation_case(full_case)
    validation_batch = fixed_batch_for_split(
        full_case, manifest, "validation", gap=is_gap
    )
    train_seed = int(spec["train_seed"])
    init_seed = int(spec["init_seed"])
    sampling_seed = int(spec["train_sampling_seed"])
    training_section = _training_section(
        section, sampling_seed=sampling_seed
    )
    seed_everything(init_seed)
    contact_net, air_net = _cli()._networks(training_section)
    init_sha = parameter_fingerprint({"contact": contact_net, "air": air_net})
    train_config = _cli()._train_config(training_section, None)
    if int(train_config.loops) != int(spec["target_loops"]):
        raise ExperimentCommandError(
            "training.loops differs from the immutable matrix target"
        )
    term_plan = TermPlan.for_mode(mode)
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
        condition=condition,
        mode=mode,
        case_id=full_case.case_id,
        cache_sha256=file_sha256(cache_path),
        manifest_digest=manifest.metadata["manifest_digest"],
        train_seed=train_seed,
        init_seed=init_seed,
        sampling_seed=sampling_seed,
        settings=settings,
        signature=signature,
        term_plan=term_plan.as_dict(),
        initial_parameter_sha256=init_sha,
        loops=int(spec["target_loops"]),
        code=code_fingerprint(config.root),
        config_sha256=config.sha256(),
        config_path=str(config_path),
        extra={"cache_path": str(cache_path)},
    )
    run_dir = (
        Path(output_dir) if output_dir else Path(spec["output_dir"])
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    identity_path = run_dir / "experiment_identity.json"
    if identity_path.is_file():
        matched, problems = identity_matches(
            _read_json(identity_path), identity
        )
        if not matched:
            raise ExperimentCommandError(
                "existing identity does not match: " + "; ".join(problems)
            )
    if (run_dir / "last.pt").is_file() and not resume:
        raise ExperimentCommandError(
            f"{run_dir / 'last.pt'} exists; pass --resume"
        )
    _write_json(identity_path, identity)
    tracker = LabelAccessTracker(
        full_case.case_id,
        full_case.observations.size,
        full_case.contact.times.size,
        valid_masks={
            "rho": full_case.observations.valid_density,
            "u": full_case.observations.valid_velocity,
            "p": full_case.observations.valid_pressure,
        },
    )
    trainer = ExperimentTrainer(
        identity=identity,
        initial_parameter_sha256=init_sha,
        evaluation_settings=_evaluation_settings(section),
        access_tracker=tracker,
        term_plan=term_plan,
        sampling_streams=SamplingStreams.from_seed(sampling_seed),
        fixed_validation=[
            ValidationSample(case_id=full_case.case_id, batch=validation_batch)
        ],
        cases=[train_view],
        contact_net=contact_net,
        air_net=air_net,
        config=train_config,
        output_dir=run_dir,
        external_validation_cases=[validation_view],
    )
    selected = (
        np.asarray(
            manifest.case_array(
                full_case.case_id,
                "gap_train_rows" if is_gap
                else f"air_budget_rows::{float(spec['station_fraction']):.2f}",
            ),
            dtype=np.int64,
        )
    )
    metadata = {
        "experiment_id": identifier,
        "condition": condition,
        "mode": mode,
        "spec": spec,
        "identity": identity,
        "manifest": manifest,
        "case": full_case,
        "trainer": trainer,
        "selected_rows": selected,
        "run_dir": run_dir,
    }
    return identity, run_dir, trainer, metadata


def command_run_experiment(args) -> int:
    identity, run_dir, trainer, meta = _prepare_trainer(
        config_path=args.config,
        manifest_path=args.manifest,
        plan_path=args.plan,
        identifier=args.experiment_id,
        output_dir=args.output_dir,
        resume=bool(args.resume),
    )
    plan = _read_json(args.plan)
    spec = _find_spec(plan, args.experiment_id)
    started_utc = _now()
    started = time.perf_counter()
    last_path = run_dir / "last.pt"
    start_loop = 0
    try:
        if args.resume:
            info = trainer.load(last_path)
            start_loop = int(info["loop"])
        else:
            _write_json(run_dir / "experiment_identity.json", identity)
        log_mode = "a" if args.resume else "w"
        train_log = (run_dir / "train_log.jsonl").open(log_mode, encoding="utf-8")
        validation_log = (
            run_dir / "validation_history.jsonl"
        ).open(log_mode, encoding="utf-8")

        def on_loop(record):
            train_log.write(json.dumps(record, default=_json_default) + "\n")
            train_log.flush()

        def on_validation(loop, verdict):
            validation_log.write(
                json.dumps({"loop": int(loop), **verdict}, default=_json_default)
                + "\n"
            )
            validation_log.flush()

        trainer.on_loop = on_loop
        trainer.on_validation = on_validation
        result = trainer.train()
        validation = result["last_validation"]
        access = trainer.access_tracker.summary(
            allowed_air_rows=meta["selected_rows"],
            common_initial_rows=meta["manifest"].case_array(
                meta["case"].case_id, "air_common_initial_rows"
            ),
            allowed_contact_frames=meta["manifest"].case_array(
                meta["case"].case_id, "contact_train"
            ),
            case=meta["case"],
        )
        _write_json(run_dir / "label_access.json", access)
        wall = time.perf_counter() - started
        metadata = {
            "schema_version": 3,
            "experiment_id": args.experiment_id,
            "identity": identity,
            "manifest_digest": meta["manifest"].metadata["manifest_digest"],
            "mode": spec["mode"],
            "condition": spec["condition"],
            "constant_configuration": {
                "architecture": identity["core"]["training_signature"]["networks"],
                "optimizer": {
                    "name": "Adam",
                    "learning_rate": trainer.config.learning_rate,
                    "min_learning_rate": trainer.config.min_learning_rate,
                    "schedule": trainer.config.lr_schedule,
                    "decay_loops": trainer.config.lr_decay_loops,
                },
                "air_data_weight": {
                    "function": "schedule_weights",
                    "initial": 0.9,
                    "final": 0.3,
                    "schedule_length": trainer.config.n_schedule,
                    "all_modes_equal": True,
                },
                "contact_data_weight": "same schedule_weights lambda_data",
                "initial_parameter_sha256": identity["core"][
                    "initial_parameter_sha256"
                ],
                "time_statistics": trainer.time_statistics,
                "field_statistics": trainer.field_statistics,
            },
            "training_pairing_conflict": identity["core"][
                "training_pairing_conflict"
            ],
            "target_loop": int(trainer.config.loops),
            "loops_completed": int(trainer.loop),
            "start_loop": start_loop,
            "device": str(next(trainer.contact_net.parameters()).device),
            "wall_time_s": wall,
            "validation_reason": validation.get("reason"),
            "effective_learning_rates": trainer.effective_learning_rates(),
            "label_access": access,
            "started_utc": started_utc,
            "finished_utc": _now(),
        }
        _write_json(run_dir / "run_metadata.json", metadata)
        _write_json(run_dir / "run_status.json", {
            "experiment_id": args.experiment_id,
            "state": (
                "completed" if trainer.loop == trainer.config.loops
                else "paused"
            ),
            "target_loop": int(trainer.config.loops),
            "loops_completed": int(trainer.loop),
            "finished_utc": _now(),
        })
        print(json.dumps({
            "experiment_id": args.experiment_id,
            "loops_completed": trainer.loop,
            "output_dir": str(run_dir),
        }, indent=2))
        return 0
    except Exception as error:
        _write_json(run_dir / "run_status.json", {
            "experiment_id": args.experiment_id,
            "state": "failed",
            "loops_completed": int(trainer.loop),
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc()[-6000:],
        })
        raise
    finally:
        if "train_log" in locals():
            train_log.close()
            validation_log.close()


def _run_health(run_dir: Path, spec: Mapping[str, Any]) -> dict[str, Any]:
    problems: list[str] = []
    status_path = run_dir / "run_status.json"
    identity_path = run_dir / "experiment_identity.json"
    checkpoint_path = run_dir / "last.pt"
    if not status_path.is_file():
        problems.append("run_status.json is missing")
        status = {}
    else:
        status = _read_json(status_path)
    if not identity_path.is_file():
        problems.append("experiment_identity.json is missing")
        identity = {}
    else:
        identity = _read_json(identity_path)
        if not identity_is_current(identity):
            problems.append("run identity is from a retired protocol")
        if identity.get("experiment_id") != spec.get("experiment_id"):
            problems.append("run identity experiment_id differs from plan")
    target = int(spec.get("target_loops", 0) or 0)
    loops = int(status.get("loops_completed", -1) or -1)
    if status.get("state") != "completed":
        problems.append(f"run state is {status.get('state')!r}, not 'completed'")
    if target <= 0 or loops != target:
        problems.append(f"loops_completed {loops} != target {target}")
    if status.get("target_loop") != target:
        problems.append("run_status target_loop differs from plan")
    checkpoint_ok = False
    if checkpoint_path.is_file():
        try:
            payload = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            checkpoint_ok = (
                payload.get("version") == 7
                and payload.get("protocol") == identity.get("protocol")
                and int(payload.get("loop", -1)) == target
                and payload.get("experiment", {}).get("core_sha256")
                == identity.get("core_sha256")
            )
        except Exception as error:
            problems.append(f"checkpoint cannot be loaded: {error}")
    else:
        problems.append("last.pt is missing")
    if checkpoint_path.is_file() and not checkpoint_ok:
        problems.append("checkpoint protocol/loop/identity is not final")
    complete = not problems and checkpoint_ok
    return {
        "complete": complete,
        "problems": problems,
        "can_resume": bool(
            not complete and checkpoint_path.is_file()
            and identity_is_current(identity) and loops < target
        ),
        "hard_failure": bool(problems and not complete),
    }


def _spec_command(
    plan: Mapping[str, Any], spec: Mapping[str, Any], *, resume: bool,
) -> list[str]:
    command = [
        sys.executable, "-m", "spherical_blast_pinn.contact_air.cli",
        "run-experiment",
        "--config", str(plan["config_path"]),
        "--manifest", str(plan["manifest_path"]),
        "--plan", str(plan["plan_path"]),
        "--experiment-id", str(spec["experiment_id"]),
    ]
    if resume:
        command.append("--resume")
    return command


def command_run_matrix(args) -> int:
    plan_path = Path(args.plan)
    plan = _read_json(plan_path)
    plan["plan_path"] = str(plan_path)
    specs = list(plan.get("official", []))
    if len(specs) != 12 or {
        item["experiment_id"] for item in specs
    } != {
        "A1", "A2", "A3", "B1", "B2", "B3",
        "C1", "C2", "C3", "D1", "D2", "D3",
    }:
        raise ExperimentCommandError("formal plan is not the exact 12-group matrix")
    root = _repo_root()
    output_root = Path(plan["output_root"])
    if not output_root.is_absolute():
        output_root = root / output_root
    results = []
    for spec in specs:
        run_dir = Path(spec["output_dir"])
        if not run_dir.is_absolute():
            run_dir = root / run_dir
        health = _run_health(run_dir, spec)
        if health["complete"]:
            results.append({"experiment_id": spec["experiment_id"], "state": "skip"})
            continue
        if args.dry_run:
            print(" ".join(_spec_command(plan, spec, resume=health["can_resume"])))
            continue
        env = os.environ.copy()
        env["PYTHONPATH"] = str(root / "src")
        completed = subprocess.run(
            _spec_command(plan, spec, resume=health["can_resume"]),
            cwd=root, env=env, text=True, capture_output=True,
        )
        state = "completed" if completed.returncode == 0 else "failed"
        results.append({
            "experiment_id": spec["experiment_id"],
            "state": state,
            "returncode": completed.returncode,
            "stderr_tail": completed.stderr[-2000:],
        })
        if completed.returncode and args.stop_on_error:
            break
    if not args.dry_run:
        _write_json(output_root / "matrix_status.json", {
            "schema_version": 2,
            "protocol": plan["protocol"],
            "results": results,
            "complete": all(item["state"] in ("completed", "skip") for item in results)
                        and len(results) == 12,
        })
    return 1 if any(item["state"] == "failed" for item in results) else 0


def _split_region_rows(
    manifest: SplitManifest, case_id: str, split: str, *, gap: bool,
) -> np.ndarray:
    if split == "validation":
        return manifest.case_array(
            case_id,
            "air_validation_eval_rows" if gap
            else "air_validation_eval_rows_before_gap",
        )
    if split == "test":
        return manifest.case_array(case_id, "air_test_eval_rows")
    if split == "gap":
        return manifest.case_array(case_id, "gap_test_rows")
    raise ExperimentCommandError(f"unknown split {split!r}")


def _per_row_table(
    payload: Mapping[str, np.ndarray],
    *,
    manifest: SplitManifest,
    case: CaseData,
    experiment_id: str,
    region_id: str,
) -> list[dict[str, Any]]:
    rows = np.asarray(payload["row_index"], dtype=np.int64)
    station_index = manifest.case_array(
        case.case_id, "observation_station_index"
    )
    station_ids = manifest.case_array(case.case_id, "station_ids")
    station_positions = manifest.case_array(case.case_id, "station_positions_m")
    removed = manifest.case_array(case.case_id, "gap_removed_train_reason") > 0
    is_gap_experiment = experiment_id.startswith("D")
    records = []
    for position, row in enumerate(rows):
        index = int(station_index[int(row)])
        original_valid = bool(
            payload["rho_reference_valid"][position]
            or payload["u_reference_valid"][position]
            or payload["p_reference_valid"][position]
        )
        state = (
            "removed_by_fixed_gap_training_only"
            if is_gap_experiment and removed[int(row)] else
            ("original_valid" if original_valid else "original_invalid")
        )
        records.append({
            "experiment_id": experiment_id,
            "region_id": region_id,
            "original_row_id": int(row),
            "frame_index": int(payload["frame_index"][position]),
            "time_s": float(payload["time_s"][position]),
            "station_id": (
                str(station_ids[index]) if index >= 0 else ""
            ),
            "physical_position_m": (
                float(station_positions[index]) if index >= 0 else ""
            ),
            "reference_rho": float(payload["reference_rho"][position]),
            "prediction_rho": float(payload["prediction_rho"][position]),
            "reference_u": float(payload["reference_u"][position]),
            "prediction_u": float(payload["prediction_u"][position]),
            "reference_p": float(payload["reference_p"][position]),
            "prediction_p": float(payload["prediction_p"][position]),
            "rho_reference_valid": bool(payload["rho_reference_valid"][position]),
            "u_reference_valid": bool(payload["u_reference_valid"][position]),
            "p_reference_valid": bool(payload["p_reference_valid"][position]),
            "rho_evaluable": bool(payload["rho_evaluable"][position]),
            "u_evaluable": bool(payload["u_evaluable"][position]),
            "p_evaluable": bool(payload["p_evaluable"][position]),
            "observation_status": state,
            "removed_by_fixed_gap": bool(
                is_gap_experiment and removed[int(row)]
            ),
        })
    return records


def _write_region_files(
    *,
    report: Mapping[str, Any],
    payload: Mapping[str, np.ndarray],
    output_stem: Path,
    manifest: SplitManifest,
    case: CaseData,
    experiment_id: str,
    region_id: str,
) -> tuple[Path, Path]:
    csv_path = output_stem.with_name(output_stem.name + "_per_row.csv")
    npz_path = output_stem.with_name(output_stem.name + "_per_row.npz")
    rows = _per_row_table(
        payload,
        manifest=manifest,
        case=case,
        experiment_id=experiment_id,
        region_id=region_id,
    )
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    np.savez_compressed(
        npz_path,
        **{key: np.asarray(value) for key, value in payload.items()},
    )
    frame_path = output_stem.with_name(output_stem.name + "_per_frame_RL2.csv")
    with frame_path.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = (
            "experiment_id", "region_id", "variable", "frame_index",
            "time_s", "rl2_percent", "status", "reason",
            "n_common_points", "row_ids_sha256",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for variable in ("rho", "u", "p"):
            for record in report["variables"][variable]["frames"]:
                writer.writerow({
                    "experiment_id": experiment_id,
                    "region_id": region_id,
                    "variable": variable,
                    **record,
                })
    return csv_path, frame_path


def command_evaluate_split(args) -> int:
    config = load_config(args.config)
    section = _cli()._section(config)
    manifest = load_manifest(args.manifest)
    run_dir = Path(args.experiment_dir)
    identity_path = run_dir / "experiment_identity.json"
    if not identity_path.is_file():
        raise ExperimentCommandError("run has no experiment_identity.json")
    identity = _read_json(identity_path)
    if not identity_is_current(identity):
        raise ExperimentCommandError("run identity belongs to a retired protocol")
    core = identity.get("core", {})
    if core.get("manifest_digest") != manifest.metadata.get("manifest_digest"):
        raise ExperimentCommandError("run and manifest identities differ")
    status_path = run_dir / "run_status.json"
    status = _read_json(status_path) if status_path.is_file() else {}
    target = int(core.get("loops", -1))
    if status.get("state") != "completed" or status.get("loops_completed") != target:
        raise ExperimentCommandError(
            "formal evaluation requires the completed declared final loop"
        )
    checkpoint = run_dir / "last.pt"
    if not checkpoint.is_file():
        raise ExperimentCommandError("final last.pt is missing")
    try:
        payload = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )
    except Exception as error:
        raise ExperimentCommandError(f"cannot load final checkpoint: {error}") from error
    if (
        payload.get("version") != 7
        or payload.get("protocol") != identity.get("protocol")
        or int(payload.get("loop", -1)) != target
    ):
        raise ExperimentCommandError("checkpoint is not the current protocol final state")
    saved_identity = payload.get("experiment", {})
    matched, problems = identity_matches(saved_identity, identity)
    if not matched:
        raise ExperimentCommandError(
            "checkpoint identity mismatch: " + "; ".join(problems)
        )
    case_id = str(core["case_id"])
    specs = _train_specs(section, case_id)
    if len(specs) != 1:
        raise ExperimentCommandError("run case is not uniquely configured")
    case = _load_cases(config, section, specs, allow_synthetic=False)[0]
    contact_net, air_net = _cli()._networks(section)
    _cli()._load_checkpoint(checkpoint, contact_net, air_net)
    settings = _evaluation_settings(section)
    gap = core.get("condition") == "D"

    def evaluate_rows(rows: np.ndarray, contacts: np.ndarray, region: str):
        batch = make_fixed_batch(case, rows, contacts)
        report = evaluate_batch(
            case, batch, contact_net, air_net,
            settings=settings, include_pde=False,
        )
        row_payload = per_row_payload(report)
        report.pop("_per_row", None)
        report.update({
            "experiment_id": core["experiment_id"],
            "experiment_identity_core_sha256": identity["core_sha256"],
            "manifest_digest": manifest.metadata["manifest_digest"],
            "evaluation_protocol": EVALUATION_PROTOCOL_FINAL,
            "checkpoint_role": "final",
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": file_sha256(checkpoint),
            "checkpoint_loop": target,
            "split": args.split,
            "region_id": region,
            "mode": core["mode"],
            "condition": core["condition"],
        })
        return report, row_payload

    contacts = (
        np.zeros(0, dtype=np.int64)
        if args.split == "gap"
        else manifest.case_array(
            case_id,
            "contact_validation" if args.split == "validation"
            else "contact_test",
        )
    )
    rows = _split_region_rows(
        manifest, case_id, args.split, gap=gap
    )
    region_id = (
        "gap_inside" if args.split == "gap"
        else ("validation" if args.split == "validation" else "complete_test")
    )
    report, row_payload = evaluate_rows(rows, contacts, region_id)
    output = (
        Path(args.output) if args.output
        else run_dir / f"{args.split}_final_epoch.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    # Stable labels are attached without changing the per-row JSON schema.
    station_index = manifest.case_array(case_id, "observation_station_index")
    station_ids = manifest.case_array(case_id, "station_ids")
    station_positions = manifest.case_array(case_id, "station_positions_m")
    for payload_value in [row_payload]:
        mapped = station_index[np.asarray(payload_value["row_index"], dtype=np.int64)]
        payload_value["station_id"] = np.asarray([
            str(station_ids[index]) if index >= 0 else ""
            for index in mapped
        ])
        payload_value["physical_position_m"] = np.asarray([
            float(station_positions[index]) if index >= 0 else np.nan
            for index in mapped
        ])
        payload_value["experiment_id"] = np.full(len(mapped), core["experiment_id"])
        payload_value["region_id"] = np.full(len(mapped), region_id)
    _write_region_files(
        report=report,
        payload=row_payload,
        output_stem=output.with_suffix(""),
        manifest=manifest,
        case=case,
        experiment_id=core["experiment_id"],
        region_id=region_id,
    )
    if args.split == "gap":
        inside = manifest.case_array(case_id, "gap_test_rows")
        outside = manifest.case_array(case_id, "gap_outside_test_rows")
        full = np.sort(np.concatenate([inside, outside]))
        regions = {"inside_gap": copy.deepcopy(report)}
        for key, values, label in (
            ("outside_gap", outside, "gap_outside"),
            ("full_test_evaluation_set", full, "full_test"),
        ):
            region_report, region_payload = evaluate_rows(
                values, np.zeros(0, dtype=np.int64), label
            )
            mapped = station_index[
                np.asarray(region_payload["row_index"], dtype=np.int64)
            ]
            region_payload["station_id"] = np.asarray([
                str(station_ids[index]) if index >= 0 else ""
                for index in mapped
            ])
            region_payload["physical_position_m"] = np.asarray([
                float(station_positions[index]) if index >= 0 else np.nan
                for index in mapped
            ])
            region_payload["experiment_id"] = np.full(
                len(mapped), core["experiment_id"]
            )
            region_payload["region_id"] = np.full(len(mapped), label)
            regions[key] = region_report
            _write_region_files(
                report=region_report,
                payload=region_payload,
                output_stem=output.with_name(
                    output.stem + f"__{label}"
                ),
                manifest=manifest,
                case=case,
                experiment_id=core["experiment_id"],
                region_id=label,
            )
        report["regions"] = regions
    _write_json(output, report)
    print(f"written: {output}")
    return 0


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
    plan.add_argument("--allow-code-change", action="store_true")
    plan.add_argument("--dry-run", action="store_true")

    run = subparsers.add_parser("run-experiment")
    run.add_argument("--config", required=True)
    run.add_argument("--manifest", required=True)
    run.add_argument("--plan", required=True)
    run.add_argument("--experiment-id", required=True)
    run.add_argument("--output-dir", default=None)
    run.add_argument("--resume", action="store_true")

    matrix = subparsers.add_parser("run-matrix")
    matrix.add_argument("--plan", required=True)
    matrix.add_argument("--dry-run", action="store_true")
    matrix.add_argument("--stop-on-error", action="store_true")

    evaluate = subparsers.add_parser("evaluate-split")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--experiment-dir", required=True)
    evaluate.add_argument(
        "--split", required=True, choices=("validation", "test", "gap")
    )
    evaluate.add_argument(
        "--protocol", choices=(EVALUATION_PROTOCOL_FINAL,),
        default=EVALUATION_PROTOCOL_FINAL,
    )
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
    return None if handler is None else handler(args)


__all__ = ["dispatch", "register"]
