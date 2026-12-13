#!/usr/bin/env python3
"""Evaluate the completed final model in one immutable experiment plan."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from spherical_blast_pinn.contact_air import experiment_cli  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


@dataclass(frozen=True)
class EvalJob:
    spec: dict[str, Any]
    split: str
    run_dir: Path
    output: Path


def _evaluate(
    *, job: EvalJob, config: Path, manifest: Path, log_dir: Path,
) -> dict[str, Any]:
    health = experiment_cli._run_health(job.run_dir, job.spec)
    if not health["complete"]:
        return {
            "experiment_id": job.spec["experiment_id"],
            "split": job.split,
            "state": "failed_incomplete_run",
            "returncode": 2,
            "problems": list(health["problems"]),
        }
    job.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / (
        f"{job.spec['experiment_id']}__{job.split}.log"
    )
    command = [
        sys.executable, "-m", "spherical_blast_pinn.contact_air.cli",
        "evaluate-split",
        "--config", str(config),
        "--manifest", str(manifest),
        "--experiment-dir", str(job.run_dir),
        "--split", job.split,
        "--protocol", "final_epoch",
        "--output", str(job.output),
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SRC)
    environment["OMP_NUM_THREADS"] = "2"
    environment["MKL_NUM_THREADS"] = "2"
    environment["OPENBLAS_NUM_THREADS"] = "2"
    with log_path.open("w", encoding="utf-8") as stream:
        stream.write(" ".join(command) + "\n")
        stream.flush()
        completed = subprocess.run(
            command, cwd=ROOT, env=environment,
            stdout=stream, stderr=subprocess.STDOUT, text=True,
        )
    return {
        "experiment_id": job.spec["experiment_id"],
        "split": job.split,
        "state": "completed" if completed.returncode == 0 else "failed",
        "returncode": int(completed.returncode),
        "report": str(job.output),
        "log": str(log_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--evaluation-root", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    config = _resolve(args.config)
    manifest = _resolve(args.manifest)
    plan_path = _resolve(args.plan)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    output_root = _resolve(
        args.evaluation_root
        if args.evaluation_root is not None
        else Path(str(plan["output_root"])) / "evaluations" / "final_epoch"
    )
    jobs: list[EvalJob] = []
    for spec in plan.get("official", []):
        run_dir = _resolve(spec["output_dir"])
        splits = ["validation", "test"]
        if bool(spec.get("gap")):
            splits.append("gap")
        for split in splits:
            jobs.append(EvalJob(
                spec=dict(spec),
                split=split,
                run_dir=run_dir,
                output=output_root / split / f"{spec['experiment_id']}.json",
            ))
    if not jobs:
        raise SystemExit("the plan contains no official runs")
    if args.dry_run:
        for job in jobs:
            print(job.spec["experiment_id"], job.split, "->", job.output)
        return 0
    log_dir = output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=int(args.workers)
    ) as executor:
        futures = {
            executor.submit(
                _evaluate, job=job, config=config,
                manifest=manifest, log_dir=log_dir,
            ): job
            for job in jobs
        }
        for future in concurrent.futures.as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as error:  # pragma: no cover - driver guard
                result = {
                    "experiment_id": job.spec["experiment_id"],
                    "split": job.split,
                    "state": "failed",
                    "returncode": -1,
                    "error": f"{type(error).__name__}: {error}",
                }
            results.append(result)
            print(
                f"[{result['state']}] {result['experiment_id']} "
                f"{result['split']}"
            )
    failed = [item for item in results if item["returncode"] != 0]
    payload = {
        "schema_version": 1,
        "created_utc": _now(),
        "plan": str(plan_path),
        "config": str(config),
        "manifest": str(manifest),
        "evaluation_root": str(output_root),
        "workers": int(args.workers),
        "expected": len(jobs),
        "completed": len(results) - len(failed),
        "failed": failed,
        "results": sorted(
            results, key=lambda item: (
                str(item["experiment_id"]), str(item["split"])
            )
        ),
    }
    status_path = output_root / "evaluation_driver_status.json"
    status_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"driver status: {status_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
