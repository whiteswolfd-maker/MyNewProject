#!/usr/bin/env python3
"""Build the single-run 12-combination thesis result tables."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from spherical_blast_pinn.contact_air import experiment_cli as ec  # noqa: E402
from spherical_blast_pinn.contact_air.experiment_eval import EVALUATION_PROTOCOL_FINAL  # noqa: E402

FORMAL_LOOPS = 6600
MODE_ORDER = ("ann", "no_pde", "full")
MODE_LABEL = {
    "ann": "ANN",
    "no_pde": "PINN w/o PDE",
    "full": "Full PINN",
}
MODE_NUMBER = {"full": 1, "no_pde": 2, "ann": 3}
BUDGET_LABEL = {
    "0.10": "C: 10% fixed sensors",
    "0.50": "B: 50% fixed sensors",
    "1.00": "A: 100% fixed sensors",
}
REGION_LABEL = {
    "inside_gap": "D: gap inside",
    "outside_gap": "D: gap outside",
    "full_test_evaluation_set": "D: full test set",
}
RL2_FIELDS = (
    "rho_rl2_percent",
    "u_rl2_percent",
    "p_rl2_percent",
)


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def _metric(report: dict[str, Any], name: str) -> Any:
    return (report.get("metrics") or {}).get(name)


def _region_report(
    report: dict[str, Any], region: str | None,
) -> dict[str, Any]:
    if region is None:
        return report
    value = (report.get("regions") or {}).get(region)
    if not isinstance(value, dict):
        raise ValueError(f"report has no region {region!r}")
    return value


def _extract(
    report: dict[str, Any], region: str | None = None,
) -> dict[str, Any]:
    source = _region_report(report, region)
    air = source.get("air") or {}
    fields = air.get("fields") or {}
    contact = source.get("contact") or {}
    result = {
        "rho_rl2_percent": _metric(source, "rho_relative_l2_percent"),
        "u_rl2_percent": _metric(source, "u_relative_l2_percent"),
        "p_rl2_percent": _metric(source, "p_relative_l2_percent"),
        "rho_rmse": _metric(source, "rho_rmse"),
        "u_rmse": _metric(source, "u_rmse"),
        "p_rmse": _metric(source, "p_rmse"),
        "rho_mae": _metric(source, "rho_mae"),
        "u_mae": _metric(source, "u_mae"),
        "p_mae": _metric(source, "p_mae"),
        "air_coverage": air.get("coverage"),
        "rho_coverage": (fields.get("rho") or {}).get("coverage"),
        "u_coverage": (fields.get("u") or {}).get("coverage"),
        "p_coverage": (fields.get("p") or {}).get("coverage"),
        "out_of_domain_total": air.get("out_of_domain_total"),
        "non_finite_total": air.get("non_finite_total"),
        "evaluation_failure_total": air.get("evaluation_failure_total"),
        "contact_interval_hit_rate": contact.get("coverage"),
        "contact_evaluable_coverage": contact.get("evaluable_coverage"),
        "contact_mae_mm": contact.get("violation_mae_mm"),
        "contact_rmse_mm": contact.get("violation_rmse_mm"),
    }
    values = [result[name] for name in RL2_FIELDS]
    result["mean_air_rl2_percent"] = (
        float(sum(float(value) for value in values) / 3.0)
        if all(value is not None and math.isfinite(float(value))
               for value in values)
        else None
    )
    return result


def _checked_report(path, split, spec, plan, manifest, identity, run_dir):
    report = _read(path)
    case_id = spec["case_id"]
    rows = ec._split_identity(manifest, case_id, split)
    expected = {
        "experiment_id": spec["experiment_id"], "case_id": case_id,
        "manifest_digest": spec["manifest_digest"], "split": split,
        "mode": spec["mode"], "budget_fraction": spec["budget_fraction"],
        "experiment_identity_core_sha256": identity["core_sha256"],
        "evaluation_protocol": EVALUATION_PROTOCOL_FINAL,
        "checkpoint_role": "final", "checkpoint_loop": spec["target_loops"],
        "evaluation_rows": rows["air_rows_count"],
        "contact_rows": rows["contact_rows_count"],
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"{path}: {key} must be {value!r}, got {report.get(key)!r}")
    if split == "gap":
        gap = manifest.case_entry(case_id)["labels"]["gap"]
        if report.get("gap") != gap:
            raise ValueError(f"{path}: gap metadata does not match the manifest")
        for region, count in (
            ("inside_gap", rows["air_rows_count"]),
            ("outside_gap", gap["outside_test_rows"]),
            ("full_test_evaluation_set", gap["test_rows_evaluated"]),
        ):
            block = _region_report(report, region)
            if block["air"]["requested"] != count or ec._report_coverage_problems(block):
                raise ValueError(f"{path}: inconsistent {region} coverage")
        if _extract(report, "inside_gap") != _extract(report):
            raise ValueError(f"{path}: inside_gap metrics disagree with the gap report")
    problems = ec._final_epoch_report_problems(
        report, spec=spec, plan=plan, identity=identity,
        run_dir=run_dir, split_identity=rows,
    )
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return report


def _plan_jobs(
    plan_path: Path, evaluation_root: Path | None, *, gap: bool,
) -> list[dict[str, Any]]:
    plan = _read(plan_path)
    specs = plan["official"]
    expected = {(mode, key) for mode in MODE_ORDER
                for key in (("1.00",) if gap else BUDGET_LABEL)}
    actual = {(spec["mode"], spec["budget_key"]) for spec in specs}
    if actual != expected or len(specs) != len(expected):
        raise ValueError(f"{plan_path}: expected one run per observation/model combination")
    if plan["target_loops"] != FORMAL_LOOPS:
        raise ValueError(f"{plan_path}: expected {FORMAL_LOOPS} formal loops")
    manifest = ec.load_manifest(_resolve(plan["manifest_path"]))
    digest = manifest.digest()
    if digest != plan["manifest_digest"] or digest != manifest.metadata["manifest_digest"]:
        raise ValueError(f"{plan_path}: split manifest digest mismatch")
    root = evaluation_root or (
        _resolve(plan["output_root"]) / "evaluations" / EVALUATION_PROTOCOL_FINAL
    )
    jobs: list[dict[str, Any]] = []
    for spec in specs:
        identifier = str(spec["experiment_id"])
        run_dir = _resolve(spec["output_dir"])
        identity = _read(run_dir / "experiment_identity.json")
        core = identity["core"]
        if (spec["gap"] is not gap or spec["case_id"] != plan["case_id"]
                or spec["manifest_digest"] != digest
                or spec["target_loops"] != plan["target_loops"]
                or core["loops"] != spec["target_loops"]
                or float(spec["budget_key"]) != spec["budget_fraction"]
                or identity["core_sha256"] != ec.sha256_text(ec.canonical_json(core))):
            raise ValueError(f"{identifier}: run identity disagrees with the plan")
        for key in ("experiment_id", "case_id", "manifest_digest", "gap", "mode",
                    "budget_key", "budget_fraction", "init_seed", "train_seed",
                    "train_sampling_seed"):
            if core[key] != spec[key]:
                raise ValueError(f"{identifier}: identity mismatch for {key}")
        metadata = _read(run_dir / "run_metadata.json")
        reports = {
            split: _checked_report(
                root / split / f"{identifier}.json", split, spec, plan,
                manifest, identity, run_dir,
            )
            for split in (("validation", "test", "gap") if gap else ("validation", "test"))
        }
        jobs.append({
            "plan_path": str(plan_path),
            "plan": plan,
            "spec": dict(spec),
            "gap": None,
            **reports,
            "training_wall_time_s": metadata.get("wall_time_s"),
            "device": metadata.get("device"),
            "cuda_device_name": metadata.get("cuda_device_name"),
        })
    return jobs


def _condition_label(job: dict[str, Any]) -> str:
    spec = job["spec"]
    if bool(spec.get("gap")):
        return REGION_LABEL["inside_gap"]
    return BUDGET_LABEL[str(spec["budget_key"])]


def _combination_id(job: dict[str, Any]) -> str:
    spec = job["spec"]
    letter = (
        "D" if bool(spec.get("gap"))
        else {"0.10": "C", "0.50": "B", "1.00": "A"}[
            str(spec["budget_key"])
        ]
    )
    return f"{letter}{MODE_NUMBER[str(spec['mode'])]}"


def _direct_rows(jobs: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for job in jobs:
        if split == "test" and bool(job["spec"].get("gap")):
            continue
        report_name = "gap" if split == "gap" else split
        report = job[report_name]
        if report is None:
            continue
        region = "inside_gap" if split == "gap" else None
        metrics = _extract(report, region)
        rows.append({
            "combination_id": _combination_id(job),
            "condition": ("D: validation outside gap"
                          if split == "validation" and job["spec"]["gap"]
                          else _condition_label(job)),
            "mode": str(job["spec"]["mode"]),
            "mode_label": MODE_LABEL[str(job["spec"]["mode"])],
            "checkpoint_loop": report.get("checkpoint_loop"),
            "training_wall_time_s": job["training_wall_time_s"],
            "device": job["device"],
            "cuda_device_name": job["cuda_device_name"],
            **metrics,
        })
    return sorted(
        rows,
        key=lambda row: (
            row["condition"],
            MODE_ORDER.index(row["mode"]),
        ),
    )


def _gap_region_rows(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for job in jobs:
        if job["gap"] is None:
            continue
        contact_metrics = {
            name: value
            for name, value in _extract(job["test"]).items()
            if name.startswith("contact_")
        }
        for region in (
            "inside_gap", "outside_gap", "full_test_evaluation_set",
        ):
            metrics = _extract(job["gap"], region)
            rows.append({
                "combination_id": _combination_id(job),
                "condition": REGION_LABEL[region],
                "region": region,
                "mode": str(job["spec"]["mode"]),
                "mode_label": MODE_LABEL[str(job["spec"]["mode"])],
                "training_wall_time_s": job["training_wall_time_s"],
                "device": job["device"],
                "cuda_device_name": job["cuda_device_name"],
                **metrics,
                **contact_metrics,
                "contact_scope": (
                    "D test contact frames; independent of gap-air error"
                ),
            })
    region_order = {
        "inside_gap": 0,
        "outside_gap": 1,
        "full_test_evaluation_set": 2,
    }
    return sorted(
        rows,
        key=lambda row: (
            region_order[row["region"]],
            MODE_ORDER.index(row["mode"]),
        ),
    )


def _paired(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {
        (row["condition"], row["mode"]): row
        for row in rows
    }
    comparisons = (
        ("full", "no_pde"),
        ("full", "ann"),
        ("no_pde", "ann"),
    )
    output: list[dict[str, Any]] = []
    for condition in sorted({row["condition"] for row in rows}):
        for left, right in comparisons:
            a = by_key.get((condition, left))
            b = by_key.get((condition, right))
            if a is None or b is None:
                continue
            for metric in RL2_FIELDS:
                coverage = metric.split("_", 1)[0] + "_coverage"
                if a.get(coverage) != 1.0 or b.get(coverage) != 1.0:
                    continue
                av = a.get(metric)
                bv = b.get(metric)
                if av is None or bv is None:
                    continue
                output.append({
                    "condition": condition,
                    "comparison": (
                        f"{MODE_LABEL[left]} - {MODE_LABEL[right]}"
                    ),
                    "metric": metric,
                    "difference_percentage_points": (
                        float(av) - float(bv)
                    ),
                })
    return output


def _number(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{number:.{digits}f}" if math.isfinite(number) else "NA"


def _rl2_table(
    lines: list[str], title: str, rows: list[dict[str, Any]],
) -> None:
    lines.extend([
        "",
        f"## {title}",
        "",
        "| 编号 | 条件 | 模型 | 平均三场 RL2 (%) | 密度 RL2 (%) | 速度 RL2 (%) "
        "| 压力 RL2 (%) | 空气覆盖率 | 接触区间命中率 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['combination_id']} | {row['condition']} | "
            f"{row['mode_label']} | "
            f"{_number(row['mean_air_rl2_percent'])} | "
            f"{_number(row['rho_rl2_percent'])} | "
            f"{_number(row['u_rl2_percent'])} | "
            f"{_number(row['p_rl2_percent'])} | "
            f"{_number(row['air_coverage'])} | "
            f"{_number(row['contact_interval_hit_rate'])} |"
        )


def _markdown(
    jobs: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    test: list[dict[str, Any]],
    gap_regions: list[dict[str, Any]],
    paired: list[dict[str, Any]],
) -> str:
    lines = [
        "# R50 流场重构实验结果",
        "",
        "任务：给定测得 `Rs(t)` 与 `dRs/dt` 的同工况流场和接触区间重构。"
        "`Rs`、`Ds` 是共同外部输入，不是模型输出。",
        "",
        "每个“观测条件 × 模型”组合只训练一次，共 12 个组合。正式评价使用"
        f"第 {FORMAL_LOOPS} 轮结束时的模型，验证集仅用于监控。",
        "",
        "主指标的每个时刻定义为 "
        "`RL2(t)=||prediction(t)-reference(t)||2/||reference(t)||2`。"
        "表中数值先对有效时刻取等权平均，再乘以 100。密度、速度、压力分别"
        "报告；三场平均只用于综合展示，接触误差和覆盖率不参与流场排名。",
    ]
    _rl2_table(lines, "验证集结果（不作为测试调参依据）", validation)
    _rl2_table(lines, "独立测试集结果：A/B/C", test)
    lines.extend([
        "",
        "## D：连续空间缺测",
        "",
        "D 组固定移除物理区间 `r=0.40–0.50 m` 内的训练观测。缺口内是主指标，"
        "缺口外和完整测试集单独报告。缺口内验证标签不参与训练，也不用于挑选"
        "检查点。",
        "",
        "| 编号 | 区域 | 模型 | 平均三场 RL2 (%) | 密度 RL2 (%) | 速度 RL2 (%) "
        "| 压力 RL2 (%) | 空气覆盖率 | 接触区间命中率 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in gap_regions:
        lines.append(
            f"| {row['combination_id']} | {row['condition']} | "
            f"{row['mode_label']} | "
            f"{_number(row['mean_air_rl2_percent'])} | "
            f"{_number(row['rho_rl2_percent'])} | "
            f"{_number(row['u_rl2_percent'])} | "
            f"{_number(row['p_rl2_percent'])} | "
            f"{_number(row['air_coverage'])} | "
            f"{_number(row['contact_interval_hit_rate'])} |"
        )
    lines.extend([
        "",
        "## 模型配对差值",
        "",
        "仅比较双方均完整覆盖的变量。单位为百分点，正值表示左侧模型误差更大。",
        "",
        "| 条件 | 比较 | 变量 | ΔRL2 |",
        "|---|---|---|---:|",
    ])
    for row in paired:
        metric = row["metric"].replace("_rl2_percent", "")
        lines.append(
            f"| {row['condition']} | {row['comparison']} | {metric} | "
            f"{_number(row['difference_percentage_points'])} |"
        )
    devices = sorted({
        (
            f"{job['device']} ({job['cuda_device_name']})"
            if job.get("device") else "unknown"
        )
        for job in jobs
    })
    lines.extend([
        "",
        "## 数据来源与限制",
        "",
        f"- 正式 run 数：{len(jobs)}（12 个组合，每个组合一次）。",
        f"- 执行设备：{', '.join(devices)}。",
        "- 实验顺序编号固定为 A=100%、B=50%、C=10% 固定物理测点，D=连续"
        "物理区间缺测；论文结果章节按 A、B、C、D 说明。",
        "- 域外、非有限和求值失败点不 clamp、不填零，空气覆盖率与失败计数"
        "必须和误差同时阅读。",
        "- 接触区间命中率、接触 MAE/RMSE 和训练耗时均为补充结果，不进入"
        "流场 RL2 排名。",
    ])
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = (
        "combination_id", "condition", "mode", "mean_air_rl2_percent",
        "rho_rl2_percent", "u_rl2_percent", "p_rl2_percent",
        "rho_rmse", "u_rmse", "p_rmse",
        "air_coverage", "contact_interval_hit_rate",
        "contact_evaluable_coverage", "contact_mae_mm", "contact_rmse_mm",
        "training_wall_time_s", "device",
    )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main-plan", required=True)
    parser.add_argument("--gap-plan", required=True)
    parser.add_argument("--main-evaluation-root", default=None)
    parser.add_argument("--gap-evaluation-root", default=None)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    main_plan_path = _resolve(args.main_plan)
    gap_plan_path = _resolve(args.gap_plan)
    jobs = _plan_jobs(
        main_plan_path,
        _resolve(args.main_evaluation_root)
        if args.main_evaluation_root else None, gap=False,
    ) + _plan_jobs(
        gap_plan_path,
        _resolve(args.gap_evaluation_root)
        if args.gap_evaluation_root else None, gap=True,
    )
    if len({job["spec"]["case_id"] for job in jobs}) != 1:
        raise SystemExit("plans must use the same case")
    if len(jobs) != 12:
        raise SystemExit(
            f"expected 12 single-run combinations, found {len(jobs)}"
        )
    keys = [
        (_condition_label(job), str(job["spec"]["mode"]))
        for job in jobs
    ]
    if len(keys) != len(set(keys)):
        raise SystemExit("duplicate observation/model combination in plans")
    validation = _direct_rows(jobs, "validation")
    test = _direct_rows(jobs, "test")
    gap_inside = _direct_rows(jobs, "gap")
    gap_regions = _gap_region_rows(jobs)
    paired = _paired(test) + _paired(gap_inside)
    output = _resolve(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_protocol": EVALUATION_PROTOCOL_FINAL,
        "aggregation": "one run per observation/model combination",
        "task_statement": (
            "same-condition reconstruction given measured Rs(t), dRs/dt; "
            "Rs and Ds are common external inputs, not model predictions"
        ),
        "metric_definition": (
            "per-frame ||prediction-reference||2/||reference||2, then "
            "unweighted mean over evaluable frames"
        ),
        "validation_scope": (
            "monitoring and generalisation check; never used to select a "
            "different checkpoint or tune on test data"
        ),
        "runs": [
            {
                "combination_id": _combination_id(job),
                "condition": _condition_label(job),
                "mode": job["spec"]["mode"],
                "mode_label": MODE_LABEL[str(job["spec"]["mode"])],
                "checkpoint_role": job["test"]["checkpoint_role"],
                "checkpoint_loop": job["test"]["checkpoint_loop"],
                "training_wall_time_s": job["training_wall_time_s"],
                "device": job["device"],
                "cuda_device_name": job["cuda_device_name"],
            }
            for job in jobs
        ],
        "validation_rows": validation,
        "test_rows": test,
        "gap_region_rows": gap_regions,
        "paired_differences": paired,
    }
    json_path = output / "experiment_results.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_csv(output / "test_results.csv", test)
    _write_csv(output / "validation_results.csv", validation)
    _write_csv(output / "gap_region_results.csv", gap_regions)
    markdown_path = output / "experiment_results.md"
    markdown_path.write_text(
        _markdown(jobs, validation, test, gap_regions, paired),
        encoding="utf-8",
    )
    print(f"written: {json_path}")
    print(f"written: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
