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

import numpy as np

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
    "0.10": "C: 10% per frame",
    "0.50": "B: 50% per frame",
    "1.00": "A: 100% per frame",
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
            "manifest": manifest,
            "spec": dict(spec),
            "gap": None,
            **reports,
            "evaluation_root": str(root),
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


def _aligned_region_rows(
    job: dict[str, Any], region: str | None,
) -> np.ndarray | None:
    if region is None:
        return None
    manifest = job["manifest"]
    case_id = str(job["spec"]["case_id"])
    if region == "inside_gap":
        return manifest.case_array(case_id, "gap_test_rows")
    if region == "outside_gap":
        return manifest.case_array(case_id, "gap_outside_test_rows")
    if region == "full_test_evaluation_set":
        return np.union1d(
            manifest.case_array(case_id, "gap_test_rows"),
            manifest.case_array(case_id, "gap_outside_test_rows"),
        )
    raise ValueError(f"unknown aligned region {region!r}")


def _aligned_per_row_indices(
    job: dict[str, Any], region: str | None,
) -> set[int]:
    path = _aligned_per_row_path(job, region)
    with np.load(path, allow_pickle=False) as archive:
        rows = np.asarray(archive["row_index"], dtype=np.int64)
    return set(int(value) for value in rows)


def _aligned_per_row_path(
    job: dict[str, Any], region: str | None,
) -> Path:
    split = "gap" if region == "inside_gap" else "test"
    return (
        Path(job["evaluation_root"]) / split
        / f"{job['spec']['experiment_id']}_per_row.npz"
    )


def _aligned_error_map(
    job: dict[str, Any], variable: str, region: str | None,
) -> dict[int, float]:
    path = _aligned_per_row_path(job, region)
    selected_rows = _aligned_region_rows(job, region)
    with np.load(path, allow_pickle=False) as archive:
        rows = np.asarray(archive["row_index"], dtype=np.int64)
        inside = np.asarray(archive["inside"], dtype=bool)
        valid = np.asarray(archive[f"{variable}_valid"], dtype=bool)
        error = np.asarray(archive[f"{variable}_error"], dtype=np.float64)
    mask = inside & valid & np.isfinite(error)
    if selected_rows is not None:
        mask &= np.isin(rows, np.asarray(selected_rows, dtype=np.int64))
    if np.unique(rows[mask]).size != int(mask.sum()):
        raise ValueError(f"{path}: duplicate evaluated row indices")
    return {
        int(row): float(value)
        for row, value in zip(rows[mask], error[mask])
    }


def _aligned_reference_valid(
    jobs: list[dict[str, Any]], region: str | None, variable: str,
) -> int:
    values: list[int] = []
    for job in jobs:
        report = job["gap"] if region is not None else job["test"]
        source = _region_report(report, region)
        entry = ((source.get("air") or {}).get("fields") or {}).get(variable) or {}
        value = entry.get("reference_valid")
        if value is None:
            raise ValueError(
                f"{job['spec']['experiment_id']}: no reference count for {variable}"
            )
        values.append(int(value))
    if len(set(values)) != 1:
        raise ValueError(
            f"condition/region has inconsistent reference counts: {values}"
        )
    return values[0]


def _common_support_rows(
    jobs: list[dict[str, Any]],
    *,
    condition: str,
    region: str | None,
) -> list[dict[str, Any]]:
    modes = [str(job["spec"]["mode"]) for job in jobs]
    if set(modes) != set(MODE_ORDER) or len(modes) != 3:
        raise ValueError(f"{condition}: common support requires exactly three modes")
    rows: list[dict[str, Any]] = []
    for variable in ("rho", "u", "p"):
        maps = {
            str(job["spec"]["mode"]): _aligned_error_map(
                job, variable, region
            )
            for job in jobs
        }
        common = set.intersection(*(set(values) for values in maps.values()))
        reference_valid = _aligned_reference_valid(jobs, region, variable)
        metrics: dict[str, dict[str, float | None]] = {}
        for mode in MODE_ORDER:
            values = np.asarray(
                [maps[mode][row] for row in sorted(common)],
                dtype=np.float64,
            )
            metrics[mode] = {
                "normalized_rmse_percent": (
                    100.0 * float(np.sqrt(np.mean(values * values)))
                    if values.size else None
                ),
                "normalized_mae_percent": (
                    100.0 * float(np.mean(np.abs(values)))
                    if values.size else None
                ),
            }
        rows.append({
            "condition": condition,
            "region": region,
            "variable": variable,
            "reference_valid": reference_valid,
            "common_rows": int(len(common)),
            "common_support_fraction": (
                float(len(common) / reference_valid)
                if reference_valid else None
            ),
            "modes": metrics,
        })
    return rows


def _common_support_pairs(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    comparisons = (
        ("full", "no_pde"),
        ("full", "ann"),
        ("no_pde", "ann"),
    )
    output: list[dict[str, Any]] = []
    for row in rows:
        for left, right in comparisons:
            left_value = row["modes"][left]["normalized_rmse_percent"]
            right_value = row["modes"][right]["normalized_rmse_percent"]
            if left_value is None or right_value is None:
                continue
            output.append({
                "condition": row["condition"],
                "region": row["region"],
                "variable": row["variable"],
                "common_rows": row["common_rows"],
                "common_support_fraction": row["common_support_fraction"],
                "left_mode": left,
                "right_mode": right,
                "comparison": f"{MODE_LABEL[left]} - {MODE_LABEL[right]}",
                "difference_percentage_points": (
                    float(left_value) - float(right_value)
                ),
                "sign_convention": "left_minus_right",
                "metric": "common_support_normalized_rmse",
            })
    return output


def _aligned_condition_groups(
    jobs: list[dict[str, Any]],
) -> list[tuple[str, str | None, list[dict[str, Any]]]]:
    groups: list[tuple[str, str | None, list[dict[str, Any]]]] = []
    for condition in ("A", "B", "C"):
        label = BUDGET_LABEL[{"A": "1.00", "B": "0.50", "C": "0.10"}[condition]]
        members = [
            job for job in jobs
            if not bool(job["spec"].get("gap"))
            and _condition_label(job) == label
        ]
        groups.append((label, None, members))
    gap_jobs = [job for job in jobs if bool(job["spec"].get("gap"))]
    for region in (
        "inside_gap", "outside_gap", "full_test_evaluation_set",
    ):
        groups.append((REGION_LABEL[region], region, gap_jobs))
    return groups


def _cross_condition_alignment(
    jobs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compare A=100% and D=full-test only on their common row indices.

    The current manifests share one canonical stratified test set.  The
    intersection check remains as a hard audit: if a future rebuild selects
    different rows, the report exposes that and does not treat the two full
    sets as directly comparable.
    """
    main = {
        str(job["spec"]["mode"]): job
        for job in jobs
        if not bool(job["spec"].get("gap"))
        and str(job["spec"]["budget_key"]) == "1.00"
    }
    gap = {
        str(job["spec"]["mode"]): job
        for job in jobs if bool(job["spec"].get("gap"))
    }
    output: list[dict[str, Any]] = []
    for mode in MODE_ORDER:
        a_job, d_job = main[mode], gap[mode]
        raw_common = (
            _aligned_per_row_indices(a_job, None)
            & _aligned_per_row_indices(d_job, "full_test_evaluation_set")
        )
        for variable in ("rho", "u", "p"):
            a_map = _aligned_error_map(a_job, variable, None)
            d_map = _aligned_error_map(
                d_job, variable, "full_test_evaluation_set"
            )
            common = raw_common & set(a_map) & set(d_map)
            a_values = np.asarray([a_map[row] for row in sorted(common)])
            d_values = np.asarray([d_map[row] for row in sorted(common)])
            output.append({
                "comparison": "A100 vs D full-test common rows",
                "mode": mode,
                "variable": variable,
                "a_rows": len(_aligned_per_row_indices(a_job, None)),
                "d_rows": len(_aligned_per_row_indices(
                    d_job, "full_test_evaluation_set"
                )),
                "raw_row_intersection": len(raw_common),
                "common_evaluable_rows": len(common),
                "a_normalized_rmse_percent": (
                    100.0 * float(np.sqrt(np.mean(a_values * a_values)))
                    if a_values.size else None
                ),
                "d_normalized_rmse_percent": (
                    100.0 * float(np.sqrt(np.mean(d_values * d_values)))
                    if d_values.size else None
                ),
                "difference_a_minus_d_percentage_points": (
                    100.0 * float(
                        np.sqrt(np.mean(a_values * a_values))
                        - np.sqrt(np.mean(d_values * d_values))
                    )
                    if a_values.size else None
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


def _sampling_summary(jobs):
    """Use the manifests that produced these runs, never a nominal row count."""
    main = next(j for j in jobs if not j["spec"]["gap"])
    gap = next(j for j in jobs if j["spec"]["gap"])
    case = main["spec"]["case_id"]
    base, masked = main["manifest"], gap["manifest"]
    entry = base.case_entry(case)
    other = masked.case_entry(case)
    if entry["cache_sha256"] != other["cache_sha256"]:
        raise ValueError("A and D used different source caches")
    for name in ("frame_split", "air_candidate_rows", "air_test_eval_rows",
                 "air_test_eval_zeta", "contact_train", "contact_test"):
        if not np.array_equal(base.case_array(case, name), masked.case_array(case, name)):
            raise ValueError(f"A and D disagree on {name}")
    counts = {
        label: base.case_array(case, f"air_budget_counts::{key}")
        for label, key in (("A", "1.00"), ("B", "0.50"), ("C", "0.10"))
    }
    counts["D"] = masked.case_array(case, "gap_train_counts")
    removed = masked.case_array(case, "gap_removed_counts")
    if not np.array_equal(counts["D"] + removed, counts["A"]):
        raise ValueError("D counts do not partition A")
    frames = np.flatnonzero(counts["A"])
    times = base.case_array(case, "frame_times_model_s")
    table = [
        {"frame_index": int(i), "time_s": float(times[i]),
         **{k: int(v[i]) for k, v in counts.items()}, "D_removed": int(removed[i])}
        for i in frames
    ]
    summary = {
        key: {
            "rows": int(values.sum()),
            "fraction_of_A": int(values.sum()) / int(counts["A"].sum()),
            "frames": int(np.count_nonzero(values)),
            "frame_coverage": int(np.count_nonzero(values)) / len(frames),
        }
        for key, values in counts.items()
    }
    return summary, other["labels"]["gap"], table


def _markdown(
    jobs: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    test: list[dict[str, Any]],
    gap_regions: list[dict[str, Any]],
    cross_alignment: list[dict[str, Any]],
    common_support: list[dict[str, Any]],
    paired: list[dict[str, Any]],
) -> str:
    sampling, gap, _ = _sampling_summary(jobs)
    lo, hi = gap["zeta_range"]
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
        "",
        "ANN 只计算三场标准化数据 MSE 和接触区间越界距离的 R0 归一化平方损失，不计算 PDE、初值、"
        "界面或边界损失；w/o PDE 保留初值、界面和 RH，只删除 PDE；Full PINN "
        "在此基础上加入 PDE。",
    ]
    lines.extend([
        "", "## 逐帧空间观测", "",
        "| 条件 | 训练观测总数 | 实际保留比例 | 有效训练帧 | 训练帧覆盖率 |",
        "|---|---:|---:|---:|---:|",
    ])
    for label, item in sampling.items():
        lines.append(
            f"| {label} | {item['rows']} | {item['fraction_of_A']:.4%} | "
            f"{item['frames']} | {item['frame_coverage']:.2%} |"
        )
    _rl2_table(lines, "验证集结果（不作为测试调参依据）", validation)
    _rl2_table(lines, "独立测试集结果：A/B/C", test)
    lines.extend([
        "",
        "## D：连续空间缺测",
        "",
        f"D 组在每帧移除相对区间 `ζ ∈ [{lo:g}, {hi:g}]` 内的流场观测。"
        f"共移除 {gap['removed_training_rows']} 条训练观测（{gap['removed_training_fraction']:.4%}）。"
        f"缺口内有 {gap['removed_rows']} 个测试点，覆盖 {gap['inside_test_frames']} 帧。"
        f"缺口外有 {gap['outside_test_rows']} 个测试点，覆盖 {gap['outside_test_frames']} 帧。"
        "缺口内是主指标，"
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
        "## 共同有效支持评价",
        "",
        "为避免不同模型因域外、非有限或求值失败使用不同支持集，下表先把三个模型"
        "都有效、且都位于各自预测域内的共同行取交集，再在该交集上重算标准化 "
        "RMSE。该表不是替代主 RL2 表，而是防止支持集差异掩盖公平比较。",
        "",
        "| 条件/区域 | 变量 | 共同行/参考行 | 共同覆盖率 | Full RMSE (%) | w/o PDE RMSE (%) | ANN RMSE (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in common_support:
        modes = row["modes"]
        lines.append(
            f"| {row['condition']} | {row['variable']} | "
            f"{row['common_rows']}/{row['reference_valid']} | "
            f"{_number(100.0 * row['common_support_fraction'], 2)}% | "
            f"{_number(modes['full']['normalized_rmse_percent'])} | "
            f"{_number(modes['no_pde']['normalized_rmse_percent'])} | "
            f"{_number(modes['ann']['normalized_rmse_percent'])} |"
        )
    lines.extend([
        "",
        "## 模型配对差值",
        "",
        "配对差值使用共同有效支持上的标准化 RMSE，方向固定为左侧减右侧；"
        "正值表示左侧模型误差更大，负值表示左侧模型误差更小。",
        "",
        "| 条件/区域 | 比较 | 变量 | 共同行 | ΔRMSE (百分点) |",
        "|---|---|---|---:|---:|",
    ])
    for row in paired:
        metric = row["variable"]
        lines.append(
            f"| {row['condition']} | {row['comparison']} | {metric} | "
            f"{row['common_rows']} | "
            f"{_number(row['difference_percentage_points'])} |"
        )
    lines.extend([
        "",
        "## A 与 D 完整测试集的共同行核验",
        "",
        "A 与 D 应共享同一规范测试清单。下表显式核对原始行交集；当前若"
        "`原始共同行` 等于两个完整集合的行数，才可把 A/D 的全测试集视为"
        "同点评价。共同有效行少于原始行时，差额来自模型域外或求值失败。",
        "",
        "| 模型 | 变量 | A行数 | D行数 | 原始共同行 | 共同有效行 | A RMSE (%) | D RMSE (%) | A-D (百分点) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in cross_alignment:
        lines.append(
            f"| {MODE_LABEL[row['mode']]} | {row['variable']} | "
            f"{row['a_rows']} | {row['d_rows']} | "
            f"{row['raw_row_intersection']} | {row['common_evaluable_rows']} | "
            f"{_number(row['a_normalized_rmse_percent'])} | "
            f"{_number(row['d_normalized_rmse_percent'])} | "
            f"{_number(row['difference_a_minus_d_percentage_points'])} |"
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
        "- 实验顺序编号固定为 A=100%、B=50%、C=10% 逐帧保留，D=连续"
        "相对区间缺测；论文结果章节按 A、B、C、D 说明。",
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


def _write_common_support_csv(
    path: Path, rows: list[dict[str, Any]],
) -> None:
    columns = (
        "condition", "region", "variable", "reference_valid", "common_rows",
        "common_support_fraction",
        "full_normalized_rmse_percent",
        "no_pde_normalized_rmse_percent",
        "ann_normalized_rmse_percent",
        "full_normalized_mae_percent",
        "no_pde_normalized_mae_percent",
        "ann_normalized_mae_percent",
    )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            flat = {
                "condition": row["condition"],
                "region": row["region"],
                "variable": row["variable"],
                "reference_valid": row["reference_valid"],
                "common_rows": row["common_rows"],
                "common_support_fraction": row["common_support_fraction"],
            }
            for mode in MODE_ORDER:
                prefix = mode
                flat[f"{prefix}_normalized_rmse_percent"] = (
                    row["modes"][mode]["normalized_rmse_percent"]
                )
                flat[f"{prefix}_normalized_mae_percent"] = (
                    row["modes"][mode]["normalized_mae_percent"]
                )
            writer.writerow(flat)


def _write_paired_csv(
    path: Path, rows: list[dict[str, Any]],
) -> None:
    columns = (
        "condition", "region", "variable", "common_rows",
        "common_support_fraction", "left_mode", "right_mode", "comparison",
        "difference_percentage_points", "sign_convention", "metric",
    )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _write_cross_condition_csv(
    path: Path, rows: list[dict[str, Any]],
) -> None:
    columns = (
        "comparison", "mode", "variable", "a_rows", "d_rows",
        "raw_row_intersection", "common_evaluable_rows",
        "a_normalized_rmse_percent", "d_normalized_rmse_percent",
        "difference_a_minus_d_percentage_points",
    )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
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
    sampling, gap_meta, counts = _sampling_summary(jobs)
    validation = _direct_rows(jobs, "validation")
    test = _direct_rows(jobs, "test")
    gap_inside = _direct_rows(jobs, "gap")
    gap_regions = _gap_region_rows(jobs)
    cross_alignment = _cross_condition_alignment(jobs)
    common_support: list[dict[str, Any]] = []
    for condition, region, members in _aligned_condition_groups(jobs):
        common_support.extend(_common_support_rows(
            members, condition=condition, region=region,
        ))
    paired = _common_support_pairs(common_support)
    output = _resolve(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 3,
        "sampling": sampling,
        "relative_gap": gap_meta,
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
        "cross_condition_alignment": cross_alignment,
        "common_support_rows": common_support,
        "paired_differences": paired,
        "paired_difference_definition": (
            "left-minus-right common-support normalized RMSE; positive means "
            "the left model is worse"
        ),
    }
    json_path = output / "experiment_results.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (output / "sampling_per_frame.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    _write_csv(output / "test_results.csv", test)
    _write_csv(output / "validation_results.csv", validation)
    _write_csv(output / "gap_region_results.csv", gap_regions)
    _write_common_support_csv(
        output / "common_support_results.csv", common_support
    )
    _write_paired_csv(output / "paired_differences.csv", paired)
    _write_cross_condition_csv(
        output / "cross_condition_alignment.csv", cross_alignment
    )
    markdown_path = output / "experiment_results.md"
    markdown_path.write_text(
        _markdown(
            jobs, validation, test, gap_regions, cross_alignment,
            common_support, paired,
        ),
        encoding="utf-8",
    )
    print(f"written: {json_path}")
    print(f"written: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
