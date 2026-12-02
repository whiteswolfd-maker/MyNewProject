#!/usr/bin/env python
"""Read-only audit of completed runs for the fixed-budget evaluation protocol.

It never loads a test label, never changes a checkpoint and never starts
training.  The output records the actual training config, the original
manifest/data identity, the checkpoint internal config and the config-fingerprint
delta that the diagnostic runner had to acknowledge.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from spherical_blast_pinn.config import load_config  # noqa: E402
from spherical_blast_pinn.contact_air import experiment_cli as ec  # noqa: E402
from spherical_blast_pinn.contact_air.experiments import (  # noqa: E402
    code_fingerprint,
    file_sha256,
    load_manifest,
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


def config_delta(left: Mapping[str, Any], right: Mapping[str, Any]) -> list[dict[str, Any]]:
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--formal-config",
        default="configs/contact_air/experiments/r50_controlled.yaml",
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    formal = load_config(args.formal_config)
    manifest = load_manifest(args.manifest)
    current_code = code_fingerprint(ROOT)
    manifest_digest = manifest.metadata.get("manifest_digest")
    manifest_config = manifest.metadata.get("config", {}) or {}
    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = ROOT / runs_root
    split_identity = ec._split_identity(
        manifest, str(manifest.metadata.get("cases", [{}])[0].get("case_id")),
        "validation",
    ) if manifest.metadata.get("cases") else None
    cases = []
    for run_dir in sorted(path for path in runs_root.iterdir() if path.is_dir()):
        identity_path = run_dir / "experiment_identity.json"
        if not identity_path.is_file():
            continue
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        core = identity.get("core", {}) or {}
        metadata_path = run_dir / "run_metadata.json"
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.is_file() else {}
        )
        status_path = run_dir / "run_status.json"
        status = (
            json.loads(status_path.read_text(encoding="utf-8"))
            if status_path.is_file() else {}
        )
        fixed_state, fixed_problems = ec._fixed_budget_run_checks(
            run_dir, identity
        )
        checkpoint_info, checkpoint_problems = ec._inspect_checkpoint(
            run_dir / "last.pt"
        )
        payload = (checkpoint_info or {}).get("payload", {}) or {}
        checkpoint_config = payload.get("config", {}) or {}
        expanded_path = run_dir / "expanded_config.yaml"
        expanded = load_config(expanded_path) if expanded_path.is_file() else None
        train_config = (
            (core.get("training_signature", {}) or {}).get("train_config", {})
            or {}
        )
        key_checks = {
            key: {
                "identity": train_config.get(key),
                "checkpoint": checkpoint_config.get(key),
                "match": train_config.get(key) == checkpoint_config.get(key),
            }
            for key in (
                "loops", "learning_rate", "n_pde", "n_ic", "n_right",
                "n_data", "n_contact", "contact_data_weight",
                "contact_normalization", "contact_loss_shape", "training_mode",
            )
        }
        checks = {
            "status_completed": status.get("state") == "completed",
            "identity_manifest_matches_file": (
                core.get("manifest_digest") == manifest_digest
            ),
            "metadata_manifest_matches_file": (
                metadata.get("manifest_digest") == manifest_digest
            ),
            "metadata_cache_matches_current": (
                metadata.get("cache_sha256") == core.get("cache_sha256")
            ),
            "metadata_identity_core_matches": (
                (metadata.get("identity", {}) or {}).get("core_sha256")
                == identity.get("core_sha256")
            ),
            "fixed_budget_state_valid": not fixed_problems,
            "checkpoint_loadable": not checkpoint_problems,
            "checkpoint_identity_matches": (
                (checkpoint_info or {}).get("experiment_core_sha256")
                == identity.get("core_sha256")
            ),
            "checkpoint_config_matches_training_identity": all(
                value["match"] for value in key_checks.values()
            ),
            "best_pt_exists": (run_dir / "best.pt").is_file(),
            "test_report_exists": (run_dir / "test_report.json").is_file(),
            "gap_report_exists": (run_dir / "gap_report.json").is_file(),
        }
        reusable = all(
            checks[name] for name in (
                "status_completed",
                "identity_manifest_matches_file",
                "metadata_manifest_matches_file",
                "metadata_cache_matches_current",
                "metadata_identity_core_matches",
                "fixed_budget_state_valid",
                "checkpoint_loadable",
                "checkpoint_identity_matches",
                "checkpoint_config_matches_training_identity",
            )
        )
        cases.append({
            "run_dir": str(run_dir),
            "experiment_id": core.get("experiment_id"),
            "case_id": core.get("case_id"),
            "mode": core.get("mode"),
            "budget_key": core.get("budget_key"),
            "train_seed": core.get("train_seed"),
            "target_loops": core.get("loops"),
            "status": status.get("state"),
            "best_available": status.get("best_available"),
            "best_pt_exists": checks["best_pt_exists"],
            "checkpoint_sha256": file_sha256(run_dir / "last.pt"),
            "checkpoint_internal_loop": (checkpoint_info or {}).get("loop"),
            "checkpoint_internal_target_loops": (
                (checkpoint_info or {}).get("target_loops")
            ),
            "checkpoint_config": {
                key: checkpoint_config.get(key)
                for key in (
                    "loops", "seed", "contact_data_weight",
                    "contact_normalization", "contact_loss_shape",
                    "training_mode",
                )
            },
            "checkpoint_config_matches_identity": key_checks,
            "identity_config_path": identity.get("config_path"),
            "identity_config_sha256": identity.get("config_sha256"),
            "expanded_config_sha256": (
                None if expanded is None else expanded.sha256()
            ),
            "manifest_config_path": manifest_config.get("path"),
            "manifest_config_sha256": manifest_config.get("sha256"),
            "manifest_digest": manifest_digest,
            "cache_sha256": core.get("cache_sha256"),
            "code": identity.get("code"),
            "identity_code_matches_current": (
                identity.get("code") == current_code
            ),
            "label_access": metadata.get("label_access"),
            "wall_time_s": metadata.get("wall_time_s"),
            "checks": checks,
            "fixed_budget_problems": fixed_problems,
            "checkpoint_problems": checkpoint_problems,
            "reusable_for_fixed_budget": reusable,
            "missing_evidence": [
                key for key, value in checks.items()
                if not value and key not in (
                    "best_pt_exists", "test_report_exists", "gap_report_exists",
                )
            ],
        })
    payload = {
        "schema_version": 1,
        "read_only": True,
        "no_test_labels_read": True,
        "no_training_started": True,
        "candidate_config": {
            "path": str(args.config),
            "sha256": config.sha256(),
        },
        "formal_config": {
            "path": str(args.formal_config),
            "sha256": formal.sha256(),
        },
        "formal_to_candidate_config_delta": config_delta(
            formal.values, config.values
        ),
        "code": {
            "current": current_code,
            "manifest_code": manifest.metadata.get("code"),
            "manifest_matches_current": (
                manifest.metadata.get("code") == current_code
            ),
            "note": (
                "the source tree changed after the training runs because this "
                "task added evaluation/summary logic.  The manifest code "
                "fingerprint therefore differs from the current tree; this does "
                "not change any checkpoint or split array.  A future formal "
                "training matrix must rebuild the manifest with the current "
                "code fingerprint, not silently disable the check."
            ),
        },
        "manifest": {
            "path": str(args.manifest),
            "digest": manifest_digest,
            "config_path": manifest_config.get("path"),
            "config_sha256": manifest_config.get("sha256"),
            "data_identity_matches_run_identity": all(
                case["checks"]["identity_manifest_matches_file"] for case in cases
            ),
            "split_identity": split_identity,
        },
        "runs": cases,
        "summary": {
            "n": len(cases),
            "reusable": sum(
                1 for case in cases if case["reusable_for_fixed_budget"]
            ),
            "need_rerun": [
                case["experiment_id"] for case in cases
                if not case["reusable_for_fixed_budget"]
            ],
        },
        "note": (
            "The original manifest records the formal config fingerprint; the "
            "runs record the candidate config fingerprint.  The delta is listed "
            "above.  Fixed-budget evaluation uses the original immutable split "
            "and data identity, not a renamed or rewritten checkpoint."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print(f"written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
