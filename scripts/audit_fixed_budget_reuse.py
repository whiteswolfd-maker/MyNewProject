#!/usr/bin/env python
"""Read-only audit of completed runs for the fixed-budget evaluation protocol.

The audit keeps two conclusions separate:

* ``internal_consistent``: run status, metadata, checkpoint and actual cache /
  manifest bytes agree with each other;
* ``candidate_consistent``: those records also match the candidate effective
  training configuration and the formal plan spec.

A run is reusable only when both are true and all required evidence is present.
Missing evidence is ``cannot_verify``; it is never treated as "no mismatch
found".  The script never loads a test label, never changes a checkpoint and
never starts training.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from spherical_blast_pinn.config import Config, load_config  # noqa: E402
from spherical_blast_pinn.contact_air import experiment_cli as ec  # noqa: E402
from spherical_blast_pinn.contact_air.experiments import (  # noqa: E402
    canonical_json,
    code_fingerprint,
    file_sha256,
    load_manifest,
    sha256_text,
    training_signature,
)
from spherical_blast_pinn.contact_air.trainer import (  # noqa: E402
    TermPlan,
    seed_everything,
)


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            output.update(flatten(item, name))
        else:
            output[name] = item
    return output


def config_delta(
    left: Mapping[str, Any], right: Mapping[str, Any],
) -> list[dict[str, Any]]:
    flat_left = flatten(left)
    flat_right = flatten(right)
    rows = []
    for key in sorted(set(flat_left) | set(flat_right)):
        if flat_left.get(key) != flat_right.get(key):
            rows.append({
                "key": key,
                "old": flat_left.get(key),
                "new": flat_right.get(key),
            })
    return rows


def _resolved(value: Any, *, base: Path | None = None) -> str | None:
    if value in (None, ""):
        return None
    path = Path(str(value))
    if not path.is_absolute() and base is not None:
        path = base / path
    return str(path.resolve())


def _normalise_core(core: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(core)
    for key in ("manifest_path", "cache_path"):
        if result.get(key) is not None:
            result[key] = _resolved(result[key])
    return result


def _plan_specs(plan: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {}
    if not plan:
        return specs
    for section in ("official", "pilot", "batch_1", "batch_2"):
        for raw in plan.get(section, []) or []:
            spec = dict(raw)
            identifier = str(spec.get("experiment_id"))
            if not identifier:
                continue
            previous = specs.get(identifier)
            if previous is not None and canonical_json(previous) != canonical_json(
                spec
            ):
                previous["_conflicting_plan_spec"] = True
                specs[identifier] = previous
            else:
                specs[identifier] = spec
    return specs


def _expected_candidate(
    *,
    config: Config,
    manifest: Mapping[str, Any],
    manifest_path: Path,
    candidate_cache_path: Path,
    spec: Mapping[str, Any],
    current_code: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Build the identity expected from the candidate config and plan spec."""
    problems: list[str] = []
    cannot: list[str] = []
    cli = ec._cli()
    section = cli._section(config)
    settings = ec._split_settings(section)
    payload = ec._experiment_payload(section)
    config_loops = int((section.get("training", {}) or {}).get("loops", 0))
    if config_loops <= 0:
        cannot.append("candidate training.loops is not positive")
    mode = str(spec.get("mode", ""))
    if mode not in {str(value) for value in payload.get(
        "modes", ["supervised", "no_pde", "full"]
    )}:
        problems.append(f"plan/candidate mode {mode!r} is not configured")
    try:
        budget = float(spec.get("budget_fraction"))
    except (TypeError, ValueError):
        problems.append("plan spec has no numeric budget_fraction")
        budget = 0.0
    budget_keys = {
        f"{float(value):.2f}" for value in payload.get(
            "budgets", [0.01, 0.10, 1.00]
        )
    }
    if f"{budget:.2f}" not in budget_keys:
        problems.append(
            f"plan/candidate budget {budget!r} is not configured"
        )
    try:
        train_seed = int(spec.get("train_seed"))
    except (TypeError, ValueError):
        problems.append("plan spec has no integer train_seed")
        train_seed = 0
    candidate_seeds = {
        int(value) for value in payload.get(
            "train_seeds", [20261211, 20261212, 20261213]
        )
    }
    if train_seed not in candidate_seeds:
        problems.append(
            f"plan/candidate train seed {train_seed} is not configured"
        )
    try:
        target_loops = int(spec.get("target_loops", config_loops))
    except (TypeError, ValueError):
        problems.append("plan spec target_loops is not an integer")
        target_loops = 0
    if target_loops <= 0:
        cannot.append("plan spec has no positive target_loops")
    if config_loops > 0 and target_loops != config_loops:
        problems.append(
            "plan target_loops does not match candidate training.loops "
            f"({target_loops} != {config_loops})"
        )
    init_seed = int(
        spec.get(
            "init_seed",
            train_seed + int(payload.get("init_seed_offset", 0)),
        )
    )
    sampling_seed = int(
        spec.get(
            "train_sampling_seed",
            train_seed + int(payload.get("sampling_seed_offset", 100000)),
        )
    )
    gap = bool(spec.get("gap", False))
    if gap:
        cannot.append("fixed-budget audit does not support gap plans")
    if problems or cannot:
        return {}, problems, cannot
    training_section = ec._training_section(
        section, sampling_seed=sampling_seed, max_loops=target_loops
    )
    seed_everything(init_seed)
    contact_net, air_net = cli._networks(training_section)
    init_sha = ec.parameter_fingerprint(
        {"contact": contact_net, "air": air_net}
    )
    train_config = cli._train_config(training_section, None)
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
    term_plan = TermPlan.for_mode(mode)
    expected_identity = ec.build_identity(
        experiment=str(spec.get("experiment_id")),
        case_id=str(spec.get("case_id")),
        cache_sha256=file_sha256(candidate_cache_path),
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
        loops=target_loops,
        gap=gap,
        code=dict(current_code),
        config_sha256=config.sha256(),
        config_path=str(Path(config.path).resolve()),
        extra={
            "manifest_path": str(manifest_path.resolve()),
            "cache_path": str(candidate_cache_path.resolve()),
        },
    )
    return {
        "mode": mode,
        "budget": budget,
        "train_seed": train_seed,
        "init_seed": init_seed,
        "sampling_seed": sampling_seed,
        "target_loops": target_loops,
        "config_loops": config_loops,
        "candidate_config_sha256": config.sha256(),
        "candidate_config_path": str(Path(config.path).resolve()),
        "identity": expected_identity,
        "core": expected_identity["core"],
        "train_config": dataclasses.asdict(train_config),
        "training_signature": signature,
        "initial_parameter_sha256": init_sha,
        "term_plan": term_plan.as_dict(),
        "contact_describe": contact_net.describe(),
        "air_describe": air_net.describe(),
        "expected_learning_rate": float(train_config.learning_rate),
    }, problems, cannot


def _compare_core(
    actual: Mapping[str, Any], expected: Mapping[str, Any],
) -> list[str]:
    problems: list[str] = []
    actual_n = _normalise_core(actual)
    expected_n = _normalise_core(expected)
    # Paths are provenance, not training settings.  Their file bytes/digests
    # are checked separately; a moved output/cache path is not a scheme change.
    ignored = {"manifest_path", "cache_path"}
    for key in sorted(set(expected_n) - ignored):
        if key not in actual_n:
            problems.append(f"identity core lacks {key!r}")
        elif actual_n[key] != expected_n[key]:
            problems.append(
                f"identity core {key}={actual_n[key]!r} != candidate "
                f"{expected_n[key]!r}"
            )
    for key in sorted(set(actual_n) - set(expected_n) - ignored):
        problems.append(f"identity core has unexpected field {key!r}")
    return problems


def _checkpoint_candidate_checks(
    *,
    payload: Mapping[str, Any],
    expected: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> tuple[dict[str, bool], list[str], list[str]]:
    checks: dict[str, bool] = {}
    problems: list[str] = []
    cannot: list[str] = []
    expected_config = expected["train_config"]
    checkpoint_config = payload.get("config")
    if not isinstance(checkpoint_config, Mapping):
        cannot.append("checkpoint has no internal config block")
        checkpoint_config = {}
    config_problems = []
    for key, value in expected_config.items():
        if key not in checkpoint_config:
            config_problems.append(f"checkpoint config lacks {key!r}")
        elif checkpoint_config.get(key) != value:
            config_problems.append(
                f"checkpoint config {key}={checkpoint_config.get(key)!r} != "
                f"candidate {value!r}"
            )
    for key in sorted(set(checkpoint_config) - set(expected_config)):
        config_problems.append(
            f"checkpoint config has unexpected field {key!r}"
        )
    checks["checkpoint_config_matches_candidate"] = not config_problems
    problems.extend(config_problems)
    checks["checkpoint_initial_parameter_matches"] = (
        payload.get("initial_parameter_sha256")
        == expected["initial_parameter_sha256"]
    )
    if not checks["checkpoint_initial_parameter_matches"]:
        problems.append("checkpoint initial parameter fingerprint mismatch")
    checks["checkpoint_term_plan_matches"] = (
        payload.get("term_plan") == expected["term_plan"]
    )
    if not checks["checkpoint_term_plan_matches"]:
        problems.append("checkpoint term plan mismatch")
    checks["checkpoint_network_describe_matches"] = (
        payload.get("contact_net_describe") == expected["contact_describe"]
        and payload.get("air_net_describe") == expected["air_describe"]
    )
    if not checks["checkpoint_network_describe_matches"]:
        problems.append("checkpoint network description mismatch")
    expected_lr = expected["expected_learning_rate"]
    opt_lrs = []
    for name in ("opt_contact", "opt_air"):
        optimizer = payload.get(name)
        if not isinstance(optimizer, Mapping) or not optimizer.get(
            "param_groups"
        ):
            cannot.append(f"checkpoint has no usable {name} state")
            continue
        for group in optimizer.get("param_groups", []):
            opt_lrs.append(float(group.get("lr", "nan")))
    checks["optimizer_present_and_lr_matches"] = bool(opt_lrs) and all(
        value == expected_lr for value in opt_lrs
    )
    if opt_lrs and not checks["optimizer_present_and_lr_matches"]:
        problems.append(
            f"optimizer learning rates {opt_lrs!r} != candidate {expected_lr!r}"
        )
    effective = metadata.get("effective_learning_rates") or {}
    if effective:
        checks["metadata_learning_rate_matches"] = (
            float(effective.get("contact", float("nan"))) == expected_lr
            and float(effective.get("air", float("nan"))) == expected_lr
        )
        if not checks["metadata_learning_rate_matches"]:
            problems.append("metadata effective learning rate mismatch")
    else:
        cannot.append("run_metadata has no effective_learning_rates")
    return checks, problems, cannot


def audit_one_run(
    *,
    run_dir: Path,
    config: Config,
    manifest: Any,
    manifest_path: Path,
    plan_spec: Mapping[str, Any] | None,
    current_code: Mapping[str, Any],
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    problems_internal: list[str] = []
    problems_candidate: list[str] = []
    cannot_internal: list[str] = []
    cannot_candidate: list[str] = []
    expected: dict[str, Any] = {}
    identity_path = run_dir / "experiment_identity.json"
    metadata_path = run_dir / "run_metadata.json"
    status_path = run_dir / "run_status.json"
    overrides_path = run_dir / "run_overrides.json"
    expanded_path = run_dir / "expanded_config.yaml"
    checkpoint_path = run_dir / "last.pt"
    if not identity_path.is_file():
        return {
            "run_dir": str(run_dir),
            "experiment_id": None,
            "status": "cannot_verify",
            "internal_consistent": False,
            "candidate_consistent": False,
            "reusable_for_fixed_budget": False,
            "internal_problems": ["experiment_identity.json is missing"],
            "candidate_problems": [],
            "cannot_verify_reasons": ["experiment_identity.json is missing"],
            "cannot_verify_internal": ["experiment_identity.json is missing"],
            "cannot_verify_candidate": [],
            "reasons": ["cannot_verify: experiment_identity.json is missing"],
        }
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    core = identity.get("core", {}) or {}
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file() else None
    )
    status = (
        json.loads(status_path.read_text(encoding="utf-8"))
        if status_path.is_file() else None
    )
    overrides = (
        json.loads(overrides_path.read_text(encoding="utf-8"))
        if overrides_path.is_file() else None
    )
    if metadata is None:
        cannot_internal.append("run_metadata.json is missing")
    if overrides is None:
        cannot_candidate.append("run_overrides.json is missing")
    if status is None:
        problems_internal.append("run_status.json is missing")
    elif status.get("state") != "completed":
        problems_internal.append(
            f"run_status state is {status.get('state')!r}, not completed"
        )
    fixed_state, fixed_problems = ec._fixed_budget_run_checks(
        run_dir, identity
    )
    problems_internal.extend(fixed_problems)
    checkpoint_info, checkpoint_problems = ec._inspect_checkpoint(
        checkpoint_path
    )
    problems_internal.extend(checkpoint_problems)
    payload = (checkpoint_info or {}).get("payload", {}) or {}
    if checkpoint_info is not None and not checkpoint_problems:
        if checkpoint_info["loop"] != core.get("loops"):
            problems_internal.append(
                f"checkpoint loop {checkpoint_info['loop']!r} != identity "
                f"loops {core.get('loops')!r}"
            )
        if checkpoint_info["experiment_core_sha256"] != identity.get("core_sha256"):
            problems_internal.append("checkpoint identity hash mismatch")
        if checkpoint_info["experiment_core"].get("experiment_id") != core.get(
            "experiment_id"
        ):
            problems_internal.append("checkpoint experiment_id mismatch")
        if str(core.get("case_id")) not in checkpoint_info["case_ids"]:
            problems_internal.append("checkpoint does not contain the run case")
    # Actual cache bytes, not just recorded strings.
    actual_cache_path = _resolved(
        core.get("cache_path")
        or (metadata or {}).get("cache_path")
    )
    actual_cache_sha = (
        file_sha256(actual_cache_path) if actual_cache_path else None
    )
    checks: dict[str, bool] = {
        "status_completed": status is not None
        and status.get("state") == "completed",
        "metadata_identity_core_matches": bool(
            metadata
            and (metadata.get("identity") or {}).get("core_sha256")
            == identity.get("core_sha256")
        ),
        "metadata_cache_matches_actual_bytes": bool(
            metadata
            and actual_cache_sha is not None
            and metadata.get("cache_sha256") == actual_cache_sha
            and core.get("cache_sha256") == actual_cache_sha
        ),
        "identity_manifest_matches_provided_manifest": (
            core.get("manifest_digest")
            == manifest.metadata.get("manifest_digest")
        ),
        "metadata_manifest_matches_provided_manifest": bool(
            metadata
            and metadata.get("manifest_digest")
            == manifest.metadata.get("manifest_digest")
        ),
        "checkpoint_loadable": not checkpoint_problems,
        "fixed_budget_state_valid": not fixed_problems,
    }
    if actual_cache_sha is None:
        cannot_internal.append(
            "run cache file is missing/unreadable; cannot verify data bytes"
        )
    if not checks["metadata_cache_matches_actual_bytes"]:
        problems_internal.append(
            "metadata/core cache SHA does not match actual cache bytes"
        )
    # Provided manifest and the run's recorded manifest path both matter.
    provided_digest = manifest.digest()
    if core.get("manifest_digest") != provided_digest:
        problems_internal.append(
            "run identity manifest digest != provided manifest digest"
        )
    run_manifest_path = _resolved(core.get("manifest_path"))
    run_manifest_digest = None
    if run_manifest_path is None or not Path(run_manifest_path).is_file():
        cannot_internal.append(
            "run manifest path is missing; cannot verify original manifest bytes"
        )
    else:
        try:
            run_manifest = load_manifest(run_manifest_path)
            run_manifest_digest = run_manifest.metadata.get("manifest_digest")
        except Exception as error:
            cannot_internal.append(
                f"run manifest cannot be loaded: {type(error).__name__}: {error}"
            )
        if run_manifest_digest is not None and (
            run_manifest_digest != core.get("manifest_digest")
        ):
            problems_internal.append(
                "run manifest file digest != run identity manifest digest"
            )
    # Candidate cache path and actual bytes.
    section = ec._cli()._section(config)
    case_id = str(core.get("case_id"))
    specs = ec._train_specs(section, case_id)
    candidate_cache_path = None
    if len(specs) == 1:
        try:
            candidate_cache_path = ec._cache_path(config, specs[0])
        except Exception as error:
            cannot_candidate.append(
                f"candidate cache path is unavailable: {error}"
            )
    else:
        cannot_candidate.append(
            f"candidate config does not uniquely define case {case_id!r}"
        )
    candidate_cache_sha = (
        file_sha256(candidate_cache_path)
        if candidate_cache_path is not None else None
    )
    if candidate_cache_sha is None and candidate_cache_path is not None:
        cannot_candidate.append("candidate cache file is missing/unreadable")
    checks["candidate_cache_bytes_match"] = bool(
        candidate_cache_sha is not None
        and core.get("cache_sha256") == candidate_cache_sha
    )
    if candidate_cache_path is not None and not checks["candidate_cache_bytes_match"]:
        problems_candidate.append(
            "candidate cache bytes do not match the run cache identity"
        )
    # Plan spec is mandatory for a reusable conclusion.
    if plan_spec is None:
        cannot_candidate.append(
            "no matching formal plan spec; candidate/plan reuse cannot be proven"
        )
    elif plan_spec.get("_conflicting_plan_spec"):
        cannot_candidate.append(
            "formal plan has conflicting specs for this experiment_id"
        )
    if not expanded_path.is_file():
        cannot_candidate.append("expanded_config.yaml is missing")
    expanded = None
    if expanded_path.is_file():
        try:
            expanded = load_config(expanded_path)
        except Exception as error:
            cannot_candidate.append(
                f"expanded_config.yaml cannot be loaded: "
                f"{type(error).__name__}: {error}"
            )
    if plan_spec is not None and candidate_cache_path is not None:
        try:
            expected, candidate_problems, candidate_cannot = _expected_candidate(
                config=config,
                manifest=manifest,
                manifest_path=manifest_path,
                candidate_cache_path=candidate_cache_path,
                spec=plan_spec,
                current_code=current_code,
            )
        except Exception as error:
            expected = {}
            candidate_problems = []
            candidate_cannot = [
                f"candidate training identity cannot be reconstructed: "
                f"{type(error).__name__}: {error}"
            ]
        problems_candidate.extend(candidate_problems)
        cannot_candidate.extend(candidate_cannot)
        if expected:
            checks["candidate_config_sha_matches"] = (
                identity.get("config_sha256")
                == expected["candidate_config_sha256"]
            )
            if not checks["candidate_config_sha_matches"]:
                problems_candidate.append(
                    "run config fingerprint does not match the candidate config"
                )
            checks["candidate_core_matches"] = not _compare_core(
                core, expected["core"]
            )
            problems_candidate.extend(_compare_core(core, expected["core"]))
            checks["candidate_training_signature_matches"] = (
                core.get("training_signature")
                == expected["training_signature"]
            )
            if not checks["candidate_training_signature_matches"]:
                problems_candidate.append(
                    "run training signature does not match the candidate "
                    "effective training settings"
                )
            if expanded is not None:
                expanded_section = ec._cli()._section(expanded)
                expanded_config = ec._cli()._train_config(
                    expanded_section, None
                )
                expanded_networks = ec._cli()._networks(expanded_section)
                expanded_signature = training_signature(
                    expanded_config,
                    networks={
                        "contact": expanded_networks[0],
                        "air": expanded_networks[1],
                    },
                    time_input={
                        "mode": expanded_networks[0].time_input_mode,
                        "divisor": (
                            expanded_networks[0].similarity_input_divisor
                        ),
                        "time_reference_s": (
                            expanded_networks[0].time_reference_s
                        ),
                        "r0_input_gate": expanded_networks[1].r0_input_gate,
                        "include_r0_contact": (
                            expanded_networks[0].include_r0_feature
                        ),
                        "include_r0_air": expanded_networks[1].include_r0,
                    },
                )
                checks["expanded_config_matches_candidate"] = (
                    expanded_signature == expected["training_signature"]
                )
                if not checks["expanded_config_matches_candidate"]:
                    problems_candidate.append(
                        "expanded_config.yaml effective training settings do "
                        "not match the candidate config/plan"
                    )
            if checkpoint_info is not None and not checkpoint_problems:
                checkpoint_checks, checkpoint_problems_candidate, checkpoint_cannot = (
                    _checkpoint_candidate_checks(
                        payload=payload, expected=expected, metadata=metadata or {}
                    )
                )
                checks.update(checkpoint_checks)
                problems_candidate.extend(checkpoint_problems_candidate)
                cannot_candidate.extend(checkpoint_cannot)
            checks["plan_spec_matches"] = (
                str(plan_spec.get("case_id")) == case_id
                and str(plan_spec.get("mode")) == str(core.get("mode"))
                and str(plan_spec.get("budget_key"))
                == str(core.get("budget_key"))
                and int(plan_spec.get("train_seed", -1))
                == int(core.get("train_seed", -2))
                and int(plan_spec.get("target_loops", -1))
                == int(core.get("loops", -2))
            )
            if not checks["plan_spec_matches"]:
                problems_candidate.append(
                    "run identity does not match the formal plan spec"
                )
            if overrides is not None:
                max_loops = overrides.get("max_loops")
                if max_loops is not None and int(max_loops) != int(
                    plan_spec.get("target_loops", -1)
                ):
                    problems_candidate.append(
                        f"run CLI max_loops={max_loops!r} is not the formal "
                        "plan target"
                    )
    cannot_verify = cannot_internal + cannot_candidate
    internal_checks = (
        "status_completed",
        "metadata_identity_core_matches",
        "metadata_cache_matches_actual_bytes",
        "identity_manifest_matches_provided_manifest",
        "metadata_manifest_matches_provided_manifest",
        "checkpoint_loadable",
        "fixed_budget_state_valid",
    )
    internal_consistent = bool(
        not problems_internal and not cannot_internal
        and all(checks.get(key) for key in internal_checks)
    )
    candidate_consistent = bool(
        plan_spec is not None and expected
        and not problems_candidate and not cannot_candidate
    )
    reusable = bool(internal_consistent and candidate_consistent)
    if cannot_verify:
        status_value = "cannot_verify"
    elif reusable:
        status_value = "reusable"
    else:
        status_value = "rejected"
    reasons = (
        [f"cannot_verify: {value}" for value in cannot_verify]
        + [f"candidate: {value}" for value in problems_candidate]
        + [f"internal: {value}" for value in problems_internal]
    )
    return {
        "run_dir": str(run_dir),
        "experiment_id": core.get("experiment_id"),
        "case_id": core.get("case_id"),
        "mode": core.get("mode"),
        "budget_key": core.get("budget_key"),
        "train_seed": core.get("train_seed"),
        "target_loops": core.get("loops"),
        "status": status_value,
        "internal_consistent": internal_consistent,
        "candidate_consistent": candidate_consistent,
        "reusable_for_fixed_budget": reusable,
        "internal_problems": problems_internal,
        "candidate_problems": problems_candidate,
        "cannot_verify_reasons": cannot_verify,
        "cannot_verify_internal": cannot_internal,
        "cannot_verify_candidate": cannot_candidate,
        "reasons": reasons,
        "checks": checks,
        "actual": {
            "config_sha256": identity.get("config_sha256"),
            "manifest_digest": core.get("manifest_digest"),
            "cache_sha256": core.get("cache_sha256"),
            "actual_cache_sha256": actual_cache_sha,
            "checkpoint_sha256": file_sha256(checkpoint_path),
            "checkpoint_loop": (checkpoint_info or {}).get("loop"),
            "checkpoint_target_loops": (checkpoint_info or {}).get(
                "target_loops"
            ),
            "checkpoint_config": payload.get("config"),
            "init_seed": core.get("init_seed"),
            "train_sampling_seed": core.get("train_sampling_seed"),
            "loops": core.get("loops"),
        },
        "expected_candidate": {
            "config_sha256": (
                expected.get("candidate_config_sha256") if expected else None
            ),
            "config_path": (
                expected.get("candidate_config_path") if expected else None
            ),
            "mode": expected.get("mode") if expected else None,
            "budget_fraction": expected.get("budget") if expected else None,
            "train_seed": expected.get("train_seed") if expected else None,
            "init_seed": expected.get("init_seed") if expected else None,
            "train_sampling_seed": (
                expected.get("sampling_seed") if expected else None
            ),
            "target_loops": (
                expected.get("target_loops") if expected else None
            ),
            "training_signature_sha256": (
                sha256_text(canonical_json(expected["training_signature"]))
                if expected else None
            ),
            "identity_core_sha256": (
                expected["identity"].get("core_sha256")
                if expected else None
            ),
        },
        "plan_spec": None if plan_spec is None else dict(plan_spec),
        "checkpoint_problems": checkpoint_problems,
        "fixed_budget_problems": fixed_problems,
    }


def audit_runs(
    *,
    config: Config,
    manifest: Any,
    manifest_path: Path,
    runs_root: Path,
    plan: Mapping[str, Any] | None,
    formal_config: Config | None = None,
    current_code: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    current_code = dict(current_code or code_fingerprint(ROOT))
    specs = _plan_specs(plan)
    run_dirs = sorted(
        path for path in Path(runs_root).iterdir() if path.is_dir()
    )
    cases = []
    for run_dir in run_dirs:
        identity_path = run_dir / "experiment_identity.json"
        if not identity_path.is_file():
            continue
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        identifier = str(identity.get("core", {}).get("experiment_id"))
        cases.append(audit_one_run(
            run_dir=run_dir,
            config=config,
            manifest=manifest,
            manifest_path=Path(manifest_path),
            plan_spec=specs.get(identifier),
            current_code=current_code,
        ))
    reusable = [case for case in cases if case["status"] == "reusable"]
    rejected = [case for case in cases if case["status"] == "rejected"]
    cannot = [case for case in cases if case["status"] == "cannot_verify"]
    payload = {
        "schema_version": 2,
        "read_only": True,
        "no_test_labels_read": True,
        "no_training_started": True,
        "candidate_config": {
            "path": str(config.path),
            "sha256": config.sha256(),
        },
        "formal_config": (
            None if formal_config is None else {
                "path": str(formal_config.path),
                "sha256": formal_config.sha256(),
            }
        ),
        "formal_to_candidate_config_delta": (
            [] if formal_config is None else config_delta(
                formal_config.values, config.values
            )
        ),
        "code": {
            "current": current_code,
            "manifest_code": manifest.metadata.get("code"),
            "manifest_matches_current": (
                manifest.metadata.get("code") == current_code
            ),
            "note": (
                "code fingerprint differences are recorded but do not by "
                "themselves rewrite or invalidate a training checkpoint."
            ),
        },
        "manifest": {
            "path": str(manifest_path),
            "digest": manifest.metadata.get("manifest_digest"),
            "config_path": (manifest.metadata.get("config") or {}).get("path"),
            "config_sha256": (manifest.metadata.get("config") or {}).get(
                "sha256"
            ),
        },
        "plan": None if plan is None else {
            "sha256": sha256_text(canonical_json(plan)),
            "n_specs": len(specs),
        },
        "runs": cases,
        "summary": {
            "n": len(cases),
            "internal_consistent": sum(
                1 for case in cases if case.get("internal_consistent")
            ),
            "candidate_consistent": sum(
                1 for case in cases if case.get("candidate_consistent")
            ),
            "reusable": len(reusable),
            "rejected": len(rejected),
            "cannot_verify": len(cannot),
            "reusable_ids": [case["experiment_id"] for case in reusable],
            "rejected_ids": [case["experiment_id"] for case in rejected],
            "cannot_verify_ids": [case["experiment_id"] for case in cannot],
            "ok": len(reusable) == len(cases) and len(cases) > 0,
        },
        "note": (
            "internal_consistent and candidate_consistent are separate.  "
            "Missing evidence is cannot_verify, not reuse.  No checkpoint, "
            "manifest, config or run identity was modified."
        ),
    }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--formal-config",
        default="configs/contact_air/experiments/r50_controlled.yaml",
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument(
        "--plan",
        default=None,
        help=(
            "formal matrix/evaluation plan; a matching spec is required for "
            "a reusable verdict"
        ),
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    formal_path = Path(args.formal_config)
    if not formal_path.is_absolute():
        formal_path = ROOT / formal_path
    formal = load_config(formal_path) if formal_path.is_file() else None
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest = load_manifest(manifest_path)
    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = ROOT / runs_root
    plan = None
    if args.plan:
        plan_path = Path(args.plan)
        if not plan_path.is_absolute():
            plan_path = ROOT / plan_path
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    payload = audit_runs(
        config=config,
        manifest=manifest,
        manifest_path=manifest_path,
        runs_root=runs_root,
        plan=plan,
        formal_config=formal,
        current_code=code_fingerprint(ROOT),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print(f"written: {output}")
    return 0 if payload["summary"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
