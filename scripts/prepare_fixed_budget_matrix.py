#!/usr/bin/env python
"""Prepare a candidate split manifest and the complete 27-run fixed-budget plan.

The parent manifest is never rewritten.  The candidate manifest keeps every
parent array byte-identical, records the parent digest/config/code and current
candidate config/code, and gets a new digest.  Existing runs remain associated
with their original training manifest; the plan records that lineage
explicitly.  No training is started here.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from spherical_blast_pinn.config import load_config  # noqa: E402
from spherical_blast_pinn.contact_air import experiment_cli as ec  # noqa: E402
from spherical_blast_pinn.contact_air.experiments import (  # noqa: E402
    SplitManifest,
    array_digest,
    build_matrix,
    check_manifest,
    code_fingerprint,
    file_sha256,
    load_manifest,
    save_manifest,
)
import audit_fixed_budget_reuse as reuse_audit  # noqa: E402


def _load_cases_for_config(config):
    section = ec._cli()._section(config)
    specs = ec._train_specs(section)
    cases = ec._load_cases(config, section, specs, allow_synthetic=False)
    cache_paths = {
        spec["case_id"]: str(ec._cache_path(config, spec)) for spec in specs
    }
    return section, cases, cache_paths


def build_candidate_manifest(
    *,
    config_path: str,
    parent_path: str,
    candidate_path: str,
    formal_config_path: str | None,
) -> tuple[Any, dict[str, Any]]:
    config = load_config(config_path)
    parent_file = Path(parent_path)
    if not parent_file.is_absolute():
        parent_file = ROOT / parent_file
    parent = load_manifest(parent_file)
    current_code = code_fingerprint(ROOT)
    section, cases, cache_paths = _load_cases_for_config(config)
    parent_config = (parent.metadata.get("config") or {}).get("sha256")
    parent_check = check_manifest(
        parent, cases,
        cache_paths=cache_paths,
        config_sha256=parent_config,
        code=current_code,
        require_code_match=False,
    )
    if not parent_check["ok"]:
        raise SystemExit(
            "parent manifest/data check failed: "
            + "; ".join(parent_check["problems"][:8])
        )
    arrays = {
        key: copy.deepcopy(value) for key, value in parent.arrays.items()
    }
    parent_array_digests = {
        str(key): array_digest(value) for key, value in parent.arrays.items()
    }
    parent_metadata = copy.deepcopy(parent.metadata)
    parent_metadata.pop("manifest_digest", None)
    parent_metadata.pop("created_utc", None)
    parent_block = {
        "manifest_path": str(parent_file.resolve()),
        "manifest_file_sha256": file_sha256(parent_file),
        "manifest_digest": parent.metadata.get("manifest_digest"),
        "config": copy.deepcopy(parent.metadata.get("config")),
        "code": copy.deepcopy(parent.metadata.get("code")),
        "metadata_without_digest_sha256": reuse_audit.sha256_text(
            reuse_audit.canonical_json(parent_metadata)
        ),
        "arrays_sha256": parent_array_digests,
        "arrays_unchanged": True,
        "split_identity": {
            "frame_ids_sha256": parent_array_digests.get(
                f"{cases[0].case_id}::frame_ids"
            ),
            "contact_ids_sha256": parent_array_digests.get(
                f"{cases[0].case_id}::contact_ids"
            ),
            "frame_times_model_sha256": parent_array_digests.get(
                f"{cases[0].case_id}::frame_times_model_s"
            ),
            "air_validation_eval_rows_sha256": parent_array_digests.get(
                f"{cases[0].case_id}::air_validation_eval_rows"
            ),
            "contact_validation_sha256": parent_array_digests.get(
                f"{cases[0].case_id}::contact_validation"
            ),
            "air_test_eval_rows_sha256": parent_array_digests.get(
                f"{cases[0].case_id}::air_test_eval_rows"
            ),
            "contact_test_sha256": parent_array_digests.get(
                f"{cases[0].case_id}::contact_test"
            ),
        },
    }
    metadata = copy.deepcopy(parent.metadata)
    metadata["created_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["config"] = {
        "path": str(config.path),
        "sha256": config.sha256(),
        "root": str(config.root),
    }
    metadata["code"] = current_code
    metadata["parent"] = parent_block
    metadata.pop("manifest_digest", None)
    candidate = SplitManifest(metadata=metadata, arrays=arrays)
    candidate.metadata["manifest_digest"] = candidate.digest()
    candidate_output = Path(candidate_path)
    if not candidate_output.is_absolute():
        candidate_output = ROOT / candidate_output
    if candidate_output.exists():
        existing = load_manifest(candidate_output)
        if existing.metadata.get("parent", {}).get(
            "manifest_digest"
        ) != parent.metadata.get("manifest_digest"):
            raise SystemExit(
                f"candidate manifest {candidate_output} exists with different "
                "parent provenance; refusing to overwrite"
            )
        candidate = existing
    else:
        save_manifest(candidate, candidate_output)
    candidate_check = check_manifest(
        candidate, cases,
        cache_paths=cache_paths,
        config_sha256=config.sha256(),
        code=current_code,
        require_code_match=True,
    )
    if not candidate_check["ok"]:
        raise SystemExit(
            "candidate manifest check failed: "
            + "; ".join(candidate_check["problems"][:8])
        )
    for key in sorted(set(parent.arrays) | set(candidate.arrays)):
        if key not in parent.arrays or key not in candidate.arrays:
            raise SystemExit(f"candidate/parent array set differs at {key!r}")
        if parent_array_digests[key] != array_digest(candidate.arrays[key]):
            raise SystemExit(f"candidate array {key!r} differs from parent")
    return candidate, {
        "candidate_manifest_path": str(candidate_output.resolve()),
        "candidate_manifest_digest": candidate.metadata.get("manifest_digest"),
        "parent_manifest_path": str(parent_file.resolve()),
        "parent_manifest_digest": parent.metadata.get("manifest_digest"),
        "parent_check_warnings": parent_check.get("warnings", []),
        "candidate_check": candidate_check,
        "config": config,
        "section": section,
        "cases": cases,
        "cache_paths": cache_paths,
    }


def build_complete_plan(
    *,
    config,
    candidate,
    candidate_manifest_path: Path,
    parent_manifest_path: Path,
    output_root: Path,
    runs_root: Path,
    formal_config_path: str | None,
) -> dict[str, Any]:
    section = ec._cli()._section(config)
    payload = ec._experiment_payload(section)
    settings = ec._split_settings(section)
    specs = ec._train_specs(section)
    if len(specs) != 1:
        raise SystemExit("candidate config must define exactly one train case")
    target_loops = int((section.get("training", {}) or {}).get("loops", 0))
    if target_loops <= 0:
        raise SystemExit("candidate training.loops must be positive")
    matrix = build_matrix(
        case_id=str(specs[0]["case_id"]),
        manifest_digest=str(candidate.metadata["manifest_digest"]),
        settings=settings,
        modes=payload.get("modes", ["supervised", "no_pde", "full"]),
        train_seeds=payload.get("train_seeds", [20261211, 20261212, 20261213]),
        output_root=str(output_root),
        target_loops=target_loops,
        init_seed_offset=int(payload.get("init_seed_offset", 0)),
        sampling_seed_offset=int(payload.get("sampling_seed_offset", 100000)),
        pilot_modes=(payload.get("pilot", {}) or {}).get(
            "modes", ["supervised", "full"]
        ),
        pilot_budget=float((payload.get("pilot", {}) or {}).get("budget", 0.10)),
        pilot_seed=(payload.get("pilot", {}) or {}).get("seed"),
        gap=False,
    )
    matrix.update({
        "config_path": str(config.path),
        "config_sha256": config.sha256(),
        "manifest_path": str(candidate_manifest_path),
        "manifest_digest": candidate.metadata["manifest_digest"],
        "candidate_manifest_path": str(candidate_manifest_path),
        "candidate_manifest_digest": candidate.metadata["manifest_digest"],
        "parent_manifest_path": str(parent_manifest_path),
        "parent_manifest_digest": candidate.metadata["parent"]["manifest_digest"],
        "parent_manifest_file_sha256": candidate.metadata["parent"][
            "manifest_file_sha256"
        ],
        "target_loops": target_loops,
        "case_id": str(specs[0]["case_id"]),
        "gap_tau_range": None,
        "note": (
            "complete 27-run fixed-budget plan.  Existing runs use their "
            "original parent manifest; pending runs use the candidate manifest.  "
            "No old identity is rewritten."
        ),
    })
    # Audit existing runs against the parent manifest; the candidate manifest
    # is byte-identical for all split/label/evaluation arrays.
    parent = load_manifest(parent_manifest_path)
    audit_payload = reuse_audit.audit_runs(
        config=config,
        manifest=parent,
        manifest_path=parent_manifest_path,
        runs_root=runs_root,
        plan=matrix,
        formal_config=(
            load_config(formal_config_path) if formal_config_path else config
        ),
        current_code=code_fingerprint(ROOT),
    )
    audit_by_id = {
        run["experiment_id"]: run for run in audit_payload["runs"]
    }
    reusable_ids = set(audit_payload["summary"]["reusable_ids"])
    seen: dict[str, dict[str, Any]] = {}
    for group in ("official", "pilot", "batch_1", "batch_2"):
        for raw in matrix.get(group, []) or []:
            spec = dict(raw)
            identifier = str(spec["experiment_id"])
            if identifier in seen:
                continue
            spec["candidate_manifest_digest"] = candidate.metadata[
                "manifest_digest"
            ]
            run_dir = Path(str(spec["output_dir"]))
            identity_path = run_dir / "experiment_identity.json"
            if identity_path.is_file():
                identity = json.loads(identity_path.read_text(encoding="utf-8"))
                training_digest = (identity.get("core", {}) or {}).get(
                    "manifest_digest"
                )
                audit_run = audit_by_id.get(identifier)
                if (
                    training_digest == candidate.metadata["parent"][
                        "manifest_digest"
                    ]
                    and audit_run is not None
                    and audit_run.get("reusable_for_fixed_budget")
                ):
                    spec.update({
                        "training_manifest_digest": training_digest,
                        "evaluation_manifest_digest": training_digest,
                        "reuse_status": "verified_reusable",
                        "original_manifest_path": str(parent_manifest_path),
                        "original_training_identity": str(identity_path),
                        "checkpoint_sha256": audit_run.get("actual", {}).get(
                            "checkpoint_sha256"
                        ),
                        "reuse_audit_status": audit_run.get("status"),
                    })
                else:
                    spec.update({
                        "training_manifest_digest": training_digest,
                        "evaluation_manifest_digest": candidate.metadata[
                            "manifest_digest"
                        ],
                        "reuse_status": "identity_conflict",
                        "original_training_identity": str(identity_path),
                        "reuse_audit_status": (
                            None if audit_run is None
                            else audit_run.get("status")
                        ),
                    })
            else:
                spec.update({
                    "training_manifest_digest": candidate.metadata[
                        "manifest_digest"
                    ],
                    "evaluation_manifest_digest": candidate.metadata[
                        "manifest_digest"
                    ],
                    "reuse_status": "pending_training",
                })
            seen[identifier] = spec
    reuse_map = {identifier: spec for identifier, spec in seen.items()}
    for group in ("official", "pilot", "batch_1", "batch_2"):
        updated = []
        for raw in matrix.get(group, []) or []:
            identifier = str(raw["experiment_id"])
            updated.append(reuse_map[identifier])
        matrix[group] = updated
    counts = {
        "expected": len(seen),
        "reusable": sum(
            1 for spec in seen.values()
            if spec["reuse_status"] == "verified_reusable"
        ),
        "pending_training": sum(
            1 for spec in seen.values()
            if spec["reuse_status"] == "pending_training"
        ),
        "identity_conflicts": sum(
            1 for spec in seen.values()
            if spec["reuse_status"] == "identity_conflict"
        ),
    }
    matrix["reuse_summary"] = counts
    matrix["audit"] = audit_payload["summary"]
    if counts != {
        "expected": 27, "reusable": 3,
        "pending_training": 24, "identity_conflicts": 0,
    }:
        raise SystemExit(
            "plan does not match the required 3 reusable / 24 pending / "
            f"0 conflict split: {counts}"
        )
    return matrix


def dry_run_status(
    *,
    plan: Mapping[str, Any],
    config,
    parent_manifest_path: Path,
    runs_root: Path,
) -> dict[str, Any]:
    parent = load_manifest(parent_manifest_path)
    audit_payload = reuse_audit.audit_runs(
        config=config,
        manifest=parent,
        manifest_path=parent_manifest_path,
        runs_root=runs_root,
        plan=plan,
        formal_config=config,
        current_code=code_fingerprint(ROOT),
    )
    reusable = set(audit_payload["summary"]["reusable_ids"])
    expected = []
    seen = set()
    for raw in plan.get("official", []) or []:
        identifier = str(raw["experiment_id"])
        if identifier in seen:
            continue
        seen.add(identifier)
        run_dir = Path(str(raw["output_dir"]))
        identity_path = run_dir / "experiment_identity.json"
        if identity_path.is_file():
            status = (
                "verified_reusable" if identifier in reusable
                else "identity_conflict"
            )
        else:
            status = "pending_training"
        expected.append({
            "experiment_id": identifier,
            "status": status,
            "output_dir": str(run_dir),
        })
    counts = {
        "expected": len(expected),
        "reusable": sum(
            1 for item in expected if item["status"] == "verified_reusable"
        ),
        "pending_training": sum(
            1 for item in expected if item["status"] == "pending_training"
        ),
        "identity_conflicts": sum(
            1 for item in expected if item["status"] == "identity_conflict"
        ),
    }
    return {
        "dry_run": True,
        "counts": counts,
        "runs": expected,
        "audit": audit_payload["summary"],
        "ok": counts == {
            "expected": 27, "reusable": 3,
            "pending_training": 24, "identity_conflicts": 0,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--parent-manifest", required=True)
    parser.add_argument("--candidate-manifest", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--formal-config", default=None)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="read existing plan/candidate and print the 3/24/0 status only",
    )
    args = parser.parse_args()
    parent_path = Path(args.parent_manifest)
    if not parent_path.is_absolute():
        parent_path = ROOT / parent_path
    candidate_path = Path(args.candidate_manifest)
    if not candidate_path.is_absolute():
        candidate_path = ROOT / candidate_path
    plan_path = Path(args.plan)
    if not plan_path.is_absolute():
        plan_path = ROOT / plan_path
    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = ROOT / runs_root
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    config = load_config(args.config)
    if args.dry_run:
        if not candidate_path.is_file() or not plan_path.is_file():
            raise SystemExit("candidate manifest and plan must exist for dry-run")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        status = dry_run_status(
            plan=plan, config=config,
            parent_manifest_path=parent_path, runs_root=runs_root,
        )
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0 if status["ok"] else 1
    if candidate_path.exists() or plan_path.exists():
        raise SystemExit(
            "candidate manifest or plan already exists; refusing to overwrite"
        )
    candidate, context = build_candidate_manifest(
        config_path=args.config,
        parent_path=str(parent_path),
        candidate_path=str(candidate_path),
        formal_config_path=args.formal_config,
    )
    plan = build_complete_plan(
        config=config,
        candidate=candidate,
        candidate_manifest_path=candidate_path,
        parent_manifest_path=parent_path,
        output_root=output_root,
        runs_root=runs_root,
        formal_config_path=args.formal_config,
    )
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(
        json.dumps(plan, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    status = dry_run_status(
        plan=plan, config=config,
        parent_manifest_path=parent_path, runs_root=runs_root,
    )
    print(json.dumps({
        "candidate_manifest": context["candidate_manifest_path"],
        "candidate_manifest_digest": context["candidate_manifest_digest"],
        "parent_manifest": context["parent_manifest_path"],
        "parent_manifest_digest": context["parent_manifest_digest"],
        "plan": str(plan_path),
        "dry_run": status,
    }, indent=2, ensure_ascii=False, default=str))
    return 0 if status["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
