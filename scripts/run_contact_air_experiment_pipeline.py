"""Thin orchestration for the controlled ContactNet/AirNet experiment.

This script does not implement physics, splits or training.  It only invokes
the single authoritative CLI (``python -m spherical_blast_pinn.cli.contact_air``)
in the required order.  Every stage can also be run directly with the CLI; this
wrapper exists so a long session does not depend on remembering the order.

Stages
------
audit   read-only data/cache/standard audit
split   build the versioned split manifest, then check it
plan    write the experiment matrix (dry-run first)
matrix  run the official matrix in the plan's order
test    evaluate the fixed test split for every completed official run
summary summarize completed/failed/missing and paired differences
all     audit -> split -> plan (the long matrix is deliberately not
        started by ``all``; call ``--stage matrix`` explicitly)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"


def _config_paths(config: Path) -> tuple[Path, Path]:
    sys.path.insert(0, str(SOURCE))
    from spherical_blast_pinn.config import load_config

    loaded = load_config(config)
    section = loaded.section("contact_air")
    payload = dict(section.get("experiments", {}) or {})
    root = Path(str(payload.get("output_root", "outputs/contact_air_experiments")))
    if not root.is_absolute():
        root = loaded.root / root
    return root / "split" / "split_manifest.npz", root / "matrix_plan.json"


def _run(command: list[str], dry_run: bool) -> int:
    print(" ".join(command))
    if dry_run:
        return 0
    environment = os.environ.copy()
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        str(SOURCE) + os.pathsep + existing if existing else str(SOURCE)
    )
    result = subprocess.run(
        command, cwd=ROOT, text=True, env=environment
    )
    return int(result.returncode)


def _cli(*args: str) -> list[str]:
    return [sys.executable, "-m", "spherical_blast_pinn.cli.contact_air", *args]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stage",
        choices=("audit", "split", "plan", "matrix", "test", "summary", "all"),
        required=True,
    )
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--plan", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--require-test", action="store_true")
    args = parser.parse_args(argv)
    config = Path(args.config)
    if not config.is_absolute():
        config = ROOT / config
    default_manifest, default_plan = _config_paths(config)
    manifest = Path(args.manifest) if args.manifest else default_manifest
    plan = Path(args.plan) if args.plan else default_plan

    def stage_audit() -> int:
        return _run(_cli("audit-data", "--config", str(config)), args.dry_run)

    def stage_split() -> int:
        code = _run(_cli("build-split", "--config", str(config)), args.dry_run)
        if code:
            return code
        return _run(
            _cli(
                "check-split", "--config", str(config),
                "--manifest", str(manifest),
            ),
            args.dry_run,
        )

    def stage_plan() -> int:
        code = _run(
            _cli(
                "plan-experiments", "--config", str(config),
                "--manifest", str(manifest), "--dry-run",
            ),
            args.dry_run,
        )
        if code:
            return code
        return _run(
            _cli(
                "plan-experiments", "--config", str(config),
                "--manifest", str(manifest), "--output", str(plan),
            ),
            args.dry_run,
        )

    def stage_matrix() -> int:
        return _run(
            _cli("run-matrix", "--plan", str(plan), "--batch", "all"),
            args.dry_run,
        )

    def stage_test() -> int:
        if not plan.is_file():
            raise SystemExit(f"matrix plan {plan} does not exist")
        payload: dict[str, Any] = json.loads(plan.read_text(encoding="utf-8"))
        for spec in payload.get("official", []):
            run_dir = Path(str(spec["output_dir"]))
            if not run_dir.is_absolute():
                run_dir = ROOT / run_dir
            required_checkpoint = "last.pt"
            if not (run_dir / required_checkpoint).is_file():
                print(
                    f"[skip] {spec['experiment_id']}: "
                    f"no {required_checkpoint}"
                )
                continue
            splits = ["validation", "test"]
            if bool(spec.get("gap")):
                splits.append("gap")
            for split in splits:
                code = _run(
                    _cli(
                        "evaluate-split", "--config", str(config),
                        "--manifest", str(manifest),
                        "--experiment-dir", str(run_dir),
                        "--split", split, "--protocol", "final_epoch",
                    ),
                    args.dry_run,
                )
                if code:
                    return code
        return 0

    def stage_summary() -> int:
        command = _cli(
            "summarize-experiments", "--plan", str(plan),
            "--protocol", "final_epoch",
        )
        if args.require_test:
            command.append("--require-test")
        return _run(command, args.dry_run)

    stages = {
        "audit": stage_audit,
        "split": stage_split,
        "plan": stage_plan,
        "matrix": stage_matrix,
        "test": stage_test,
        "summary": stage_summary,
    }
    if args.stage == "all":
        for name in ("audit", "split", "plan"):
            print(f"\n=== {name} ===")
            code = stages[name]()
            if code:
                return code
        return 0
    return stages[args.stage]()


if __name__ == "__main__":
    raise SystemExit(main())
