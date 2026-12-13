#!/usr/bin/env python3
"""Run one immutable experiment plan with a bounded worker pool.

The official CLI remains the only training implementation.  This script only
starts independent ``run-experiment`` subprocesses for plan entries, resumes an
existing matching run when possible, and writes a machine-readable driver log.
"""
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


@dataclass(frozen=True)
class Job:
    index: int
    spec: dict[str, Any]
    run_dir: Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _job_state(job: Job) -> tuple[str, bool]:
    if not job.run_dir.is_dir():
        return "new", False
    health = experiment_cli._run_health(job.run_dir, job.spec)
    if health["complete"]:
        return "completed", False
    if health["can_resume"] and (job.run_dir / "last.pt").is_file():
        return "resume", True
    if health["hard_failure"]:
        return "failed", False
    return "new", False


def _run_job(
    *, job: Job, config: Path, manifest: Path, log_dir: Path,
    threads_per_worker: int,
) -> dict[str, Any]:
    state, resume = _job_state(job)
    if state == "completed":
        return {
            "experiment_id": job.spec["experiment_id"],
            "state": "skipped_completed",
            "returncode": 0,
        }
    if state == "failed":
        return {
            "experiment_id": job.spec["experiment_id"],
            "state": "failed_existing_identity",
            "returncode": 2,
        }
    job.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job.index:02d}_{job.spec['experiment_id']}.log"
    command = [
        sys.executable,
        "-m",
        "spherical_blast_pinn.contact_air.cli",
        "run-experiment",
        "--config", str(config),
        "--manifest", str(manifest),
        "--case", str(job.spec["case_id"]),
        "--mode", str(job.spec["mode"]),
        "--budget", repr(float(job.spec["budget_fraction"])),
        "--train-seed", str(job.spec["train_seed"]),
        "--output-dir", str(job.run_dir),
    ]
    if resume:
        command.append("--resume")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SRC)
    thread_count = str(int(threads_per_worker))
    environment["OMP_NUM_THREADS"] = thread_count
    environment["MKL_NUM_THREADS"] = thread_count
    environment["OPENBLAS_NUM_THREADS"] = thread_count
    started = _now()
    with log_path.open("w", encoding="utf-8") as stream:
        stream.write(" ".join(command) + "\n")
        stream.flush()
        completed = subprocess.run(
            command, cwd=ROOT, env=environment,
            stdout=stream, stderr=subprocess.STDOUT, text=True,
        )
    final_state, _ = _job_state(job)
    return {
        "experiment_id": job.spec["experiment_id"],
        "state": "completed" if final_state == "completed" else "failed",
        "returncode": int(completed.returncode),
        "resumed": bool(resume),
        "started_utc": started,
        "finished_utc": _now(),
        "log": str(log_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--output", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    if args.threads_per_worker < 1:
        raise SystemExit("--threads-per-worker must be positive")
    config = _resolve(args.config)
    manifest = _resolve(args.manifest)
    plan_path = _resolve(args.plan)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    official = list(plan.get("official", []))
    if not official:
        raise SystemExit("the experiment plan contains no official runs")
    jobs = [
        Job(
            index=index,
            spec=dict(spec),
            run_dir=_resolve(spec["output_dir"]),
        )
        for index, spec in enumerate(official)
    ]
    if args.dry_run:
        for job in jobs:
            state, resume = _job_state(job)
            print(
                f"{job.index:02d} {job.spec['experiment_id']} "
                f"{state}{' --resume' if resume else ''}"
            )
        return 0
    log_dir = plan_path.parent / "parallel_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=int(args.workers)
    ) as executor:
        futures = {
            executor.submit(
                _run_job, job=job, config=config,
                manifest=manifest, log_dir=log_dir,
                threads_per_worker=int(args.threads_per_worker),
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
                    "state": "failed",
                    "returncode": -1,
                    "error": f"{type(error).__name__}: {error}",
                }
            results.append(result)
            print(
                f"[{result['state']}] {result['experiment_id']} "
                f"(rc={result['returncode']})"
            )
    results.sort(key=lambda item: str(item["experiment_id"]))
    failed = [
        item for item in results
        if item["returncode"] != 0 or item["state"] != "completed"
        and item["state"] != "skipped_completed"
    ]
    output = (
        _resolve(args.output) if args.output
        else plan_path.with_name(plan_path.stem + "_parallel_status.json")
    )
    payload = {
        "schema_version": 1,
        "created_utc": _now(),
        "config": str(config),
        "manifest": str(manifest),
        "plan": str(plan_path),
        "workers": int(args.workers),
        "threads_per_worker": int(args.threads_per_worker),
        "expected": len(jobs),
        "completed": sum(
            item["state"] in ("completed", "skipped_completed")
            for item in results
        ),
        "failed": [item["experiment_id"] for item in failed],
        "results": results,
    }
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"driver status: {output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
