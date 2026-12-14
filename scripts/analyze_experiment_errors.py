#!/usr/bin/env python3
"""Diagnose contact and per-frame flow errors without retraining."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from spherical_blast_pinn.config import load_config
from spherical_blast_pinn.contact_air import cli
from spherical_blast_pinn.contact_air.data import load_case
from spherical_blast_pinn.contact_air.experiment_eval import _closure_for
from spherical_blast_pinn.contact_air.experiments import (
    fixed_batch_for_split,
    load_manifest,
)

MODE_LABEL = {
    "full": "Full PINN",
    "no_pde": "PINN w/o PDE",
    "ann": "ANN",
}
MODE_NUMBER = {"full": 1, "no_pde": 2, "ann": 3}
MODE_ORDER = ("full", "no_pde", "ann")
MODE_COLOR = {
    "full": "#0072B2",
    "no_pde": "#009E73",
    "ann": "#D55E00",
}
CONDITION_ORDER = ("A", "B", "C", "D")
VARIABLE_ORDER = ("rho", "u", "p")
VARIABLE_LABEL = {"rho": "Density", "u": "Velocity", "p": "Pressure"}


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _condition(spec: dict[str, Any]) -> str:
    if bool(spec.get("gap")):
        return "D"
    return {"0.10": "C", "0.50": "B", "1.00": "A"}[
        str(spec["budget_key"])
    ]


def _combination_id(spec: dict[str, Any]) -> str:
    return f"{_condition(spec)}{MODE_NUMBER[str(spec['mode'])]}"


def _load_specs(plan_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    plan = _read_json(plan_path)
    specs = [dict(spec) for spec in plan["official"]]
    return plan, specs


def _contact_predictions(
    *,
    spec: dict[str, Any],
    section: Any,
    case: Any,
    batch: Any,
) -> dict[str, np.ndarray]:
    contact, air = cli._networks(section)
    cli._load_checkpoint(
        _resolve(spec["output_dir"]) / "last.pt", contact, air
    )
    contact.eval()
    device = next(contact.parameters()).device
    t = batch.t_contact.detach().reshape(-1).clone().to(device)
    r0 = torch.full_like(t, float(case.charge_radius_m))
    rs, ds = case.shock_tensors(t)
    with torch.enable_grad():
        fields = contact(
            t.reshape(-1, 1),
            r0.reshape(-1, 1),
            rs.reshape(-1, 1),
            ds.reshape(-1, 1),
            _closure_for(case, device),
            time_input=case.time_input,
            create_graph=False,
        )
    radius = fields.radius.detach().reshape(-1).cpu().numpy()
    low = batch.low_contact.detach().cpu().numpy()
    up = batch.up_contact.detach().cpu().numpy()
    time_s = batch.t_contact.detach().cpu().numpy()
    distance = np.maximum(low - radius, 0.0) + np.maximum(
        radius - up, 0.0
    )
    result = {
        "row_index": np.asarray(batch.contact_row_index, dtype=np.int64),
        "time_s": time_s,
        "low_m": low,
        "up_m": up,
        "predicted_radius_m": radius,
        "violation_m": distance,
        "inside": distance == 0.0,
        "below": radius < low,
        "above": radius > up,
    }
    del contact, air, fields
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _contact_summary(
    data: dict[str, np.ndarray],
    *,
    case: Any,
    spec: dict[str, Any],
    report_root: Path,
) -> dict[str, Any]:
    violation_mm = data["violation_m"] * 1000.0
    width_mm = (data["up_m"] - data["low_m"]) * 1000.0
    positive_width = width_mm[width_mm > 0.0]
    reference_cell_mm = (
        float(np.median(positive_width)) if positive_width.size else None
    )
    inside = data["inside"]
    below = data["below"]
    above = data["above"]
    time_ms = data["time_s"] * 1000.0
    sorted_rows = np.argsort(time_ms)
    order = np.argsort(time_ms)
    third = max(1, int(round(order.size / 3.0)))
    early = violation_mm[order[:third]]
    middle = violation_mm[order[third:2 * third]]
    late = violation_mm[order[2 * third:]]
    absolute = np.sort(violation_mm)
    top_count = max(1, int(math.ceil(0.10 * absolute.size)))
    total = float(np.sum(absolute))
    report_path = (
        report_root / "test" / f"{spec['experiment_id']}.json"
    )
    report_contact = (_read_json(report_path).get("contact") or {})
    values = {
        "condition": _condition(spec),
        "combination_id": _combination_id(spec),
        "mode": str(spec["mode"]),
        "mode_label": MODE_LABEL[str(spec["mode"])],
        "n_frames": int(violation_mm.size),
        "time_start_ms": float(np.min(time_ms)),
        "time_end_ms": float(np.max(time_ms)),
        "reference_width_min_mm": (
            float(np.min(positive_width)) if positive_width.size else None
        ),
        "reference_width_median_mm": reference_cell_mm,
        "reference_width_max_mm": (
            float(np.max(positive_width)) if positive_width.size else None
        ),
        "mae_mm": float(np.mean(violation_mm)),
        "rmse_mm": float(np.sqrt(np.mean(violation_mm ** 2))),
        "p95_mm": float(np.percentile(violation_mm, 95.0)),
        "max_mm": float(np.max(violation_mm)),
        "inside_count": int(np.count_nonzero(inside)),
        "below_count": int(np.count_nonzero(below)),
        "above_count": int(np.count_nonzero(above)),
        "inside_rate": float(np.mean(inside)),
        "below_rate": float(np.mean(below)),
        "above_rate": float(np.mean(above)),
        "mae_in_reference_widths": (
            None if not reference_cell_mm
            else float(np.mean(violation_mm) / reference_cell_mm)
        ),
        "rmse_in_reference_widths": (
            None if not reference_cell_mm
            else float(np.sqrt(np.mean(violation_mm ** 2)) / reference_cell_mm)
        ),
        "mean_reference_lower_bound_mm": float(np.mean(data["low_m"] * 1000.0)),
        "mae_relative_to_mean_lower_bound_percent": float(
            100.0 * np.mean(violation_mm)
            / np.mean(data["low_m"] * 1000.0)
        ),
        "early_third_mae_mm": float(np.mean(early)),
        "middle_third_mae_mm": float(np.mean(middle)),
        "late_third_mae_mm": float(np.mean(late)),
        "top_10pct_violation_share": (
            float(np.sum(absolute[-top_count:]) / total) if total > 0 else 0.0
        ),
        "count_over_1mm": int(np.count_nonzero(violation_mm > 1.0)),
        "count_over_2mm": int(np.count_nonzero(violation_mm > 2.0)),
        "count_over_3mm": int(np.count_nonzero(violation_mm > 3.0)),
        "corr_time": (
            float(np.corrcoef(time_ms, violation_mm)[0, 1])
            if np.std(time_ms) > 0.0 and np.std(violation_mm) > 0.0
            else None
        ),
        "corr_reference_width": (
            float(np.corrcoef(width_mm, violation_mm)[0, 1])
            if np.std(width_mm) > 0.0 and np.std(violation_mm) > 0.0
            else None
        ),
        "report_mae_mm": report_contact.get("violation_mae_mm"),
        "report_rmse_mm": report_contact.get("violation_rmse_mm"),
        "report_inside_count": report_contact.get("inside_interval"),
        "report_below_count": report_contact.get("below_interval"),
        "report_above_count": report_contact.get("above_interval"),
        "worst_rows_by_time": [
            {
                "time_ms": float(time_ms[index]),
                "violation_mm": float(violation_mm[index]),
                "direction": (
                    "below" if below[index]
                    else "above" if above[index] else "inside"
                ),
            }
            for index in sorted_rows[-10:][::-1]
        ],
    }
    values["max_report_abs_error"] = float(max(
        abs(values["mae_mm"] - float(report_contact["violation_mae_mm"])),
        abs(values["rmse_mm"] - float(report_contact["violation_rmse_mm"])),
        abs(values["inside_count"] - int(report_contact["inside_interval"])),
        abs(values["below_count"] - int(report_contact["below_interval"])),
        abs(values["above_count"] - int(report_contact["above_interval"])),
    ))
    values["_arrays"] = {
        "time_ms": time_ms,
        "low_mm": data["low_m"] * 1000.0,
        "up_mm": data["up_m"] * 1000.0,
        "predicted_radius_mm": data["predicted_radius_m"] * 1000.0,
        "violation_mm": violation_mm,
        "inside": inside,
        "below": below,
        "above": above,
    }
    return values


def _write_contact_csv(
    path: Path, summaries: list[dict[str, Any]],
) -> None:
    columns = (
        "condition", "combination_id", "mode", "time_ms",
        "reference_low_mm", "reference_up_mm", "reference_width_mm",
        "predicted_radius_mm", "violation_mm", "direction",
    )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for summary in summaries:
            arrays = summary["_arrays"]
            for index in range(arrays["time_ms"].size):
                writer.writerow({
                    "condition": summary["condition"],
                    "combination_id": summary["combination_id"],
                    "mode": summary["mode"],
                    "time_ms": float(arrays["time_ms"][index]),
                    "reference_low_mm": float(arrays["low_mm"][index]),
                    "reference_up_mm": float(arrays["up_mm"][index]),
                    "reference_width_mm": float(
                        arrays["up_mm"][index] - arrays["low_mm"][index]
                    ),
                    "predicted_radius_mm": float(
                        arrays["predicted_radius_mm"][index]
                    ),
                    "violation_mm": float(arrays["violation_mm"][index]),
                    "direction": (
                        "below" if arrays["below"][index]
                        else "above" if arrays["above"][index] else "inside"
                    ),
                })


def _plot_contact_radius(
    path_stem: Path, summaries: list[dict[str, Any]],
) -> None:
    selected = {
        summary["mode"]: summary
        for summary in summaries
        if summary["condition"] == "A"
    }
    fig, axes = plt.subplots(
        len(MODE_ORDER), 1, figsize=(10.5, 9.5), sharex=True, sharey=True,
        constrained_layout=True,
    )
    for axis, mode in zip(axes, MODE_ORDER):
        arrays = selected[mode]["_arrays"]
        order = np.argsort(arrays["time_ms"])
        axis.fill_between(
            arrays["time_ms"][order],
            arrays["low_mm"][order],
            arrays["up_mm"][order],
            color="#9E9E9E",
            alpha=0.55,
            linewidth=0.0,
            label="Reference interval",
        )
        axis.plot(
            arrays["time_ms"][order],
            arrays["predicted_radius_mm"][order],
            color=MODE_COLOR[mode],
            linewidth=1.8,
            label="Predicted Rc",
        )
        axis.set_ylabel("Radius (mm)")
        axis.set_title(
            f"{_combination_id({'gap': False, 'budget_key': '1.00', 'mode': mode})}"
            f" - {MODE_LABEL[mode]}"
        )
        axis.grid(True, alpha=0.25)
        axis.legend(loc="upper left", fontsize=8)
    axes[-1].set_xlabel("Test-frame model time (ms)")
    fig.suptitle("A-group contact trajectory and reference interval")
    for suffix in ("png", "pdf"):
        fig.savefig(
            path_stem.with_suffix(f".{suffix}"),
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)

    residual_stem = path_stem.with_name("fig1b_contact_boundary_residual_A")
    fig, axes = plt.subplots(
        len(MODE_ORDER), 1, figsize=(10.5, 9.5), sharex=True, sharey=True,
        constrained_layout=True,
    )
    for axis, mode in zip(axes, MODE_ORDER):
        arrays = selected[mode]["_arrays"]
        order = np.argsort(arrays["time_ms"])
        residual = arrays["predicted_radius_mm"] - arrays["low_mm"]
        axis.fill_between(
            arrays["time_ms"][order],
            np.zeros_like(arrays["time_ms"][order]),
            (
                arrays["up_mm"][order] - arrays["low_mm"][order]
            ),
            color="#9E9E9E",
            alpha=0.65,
            linewidth=0.0,
            label="Reference interval relative to lower boundary",
        )
        axis.axhline(0.0, color="#555555", linewidth=0.8)
        axis.plot(
            arrays["time_ms"][order],
            residual[order],
            color=MODE_COLOR[mode],
            linewidth=1.8,
            label="Prediction relative to lower boundary",
        )
        axis.set_ylabel("Offset (mm)")
        axis.set_title(
            f"{_combination_id({'gap': False, 'budget_key': '1.00', 'mode': mode})}"
            f" - {MODE_LABEL[mode]}"
        )
        axis.grid(True, alpha=0.25)
        axis.legend(loc="upper left", fontsize=8)
    axes[-1].set_xlabel("Test-frame model time (ms)")
    fig.suptitle("A-group contact boundary residual")
    for suffix in ("png", "pdf"):
        fig.savefig(
            residual_stem.with_suffix(f".{suffix}"),
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _plot_contact_violation(
    path_stem: Path, summaries: list[dict[str, Any]],
) -> None:
    selected = [
        summary for summary in summaries if summary["condition"] == "A"
    ]
    fig, axis = plt.subplots(figsize=(11, 5.6), constrained_layout=True)
    for summary in sorted(selected, key=lambda row: MODE_ORDER.index(row["mode"])):
        arrays = summary["_arrays"]
        order = np.argsort(arrays["time_ms"])
        axis.plot(
            arrays["time_ms"][order],
            arrays["violation_mm"][order],
            color=MODE_COLOR[summary["mode"]],
            linewidth=1.7,
            label=(
                f"{summary['combination_id']} {summary['mode_label']} "
                f"(MAE {summary['mae_mm']:.3f} mm)"
            ),
        )
    axis.set_xlabel("Test-frame model time (ms)")
    axis.set_ylabel("Distance outside reference interval (mm)")
    axis.set_title("A-group contact violation over time")
    axis.grid(True, alpha=0.25)
    axis.legend()
    for suffix in ("png", "pdf"):
        fig.savefig(
            path_stem.with_suffix(f".{suffix}"),
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _plot_contact_metrics(
    path_stem: Path, summaries: list[dict[str, Any]],
) -> None:
    summaries = sorted(
        summaries,
        key=lambda row: (
            CONDITION_ORDER.index(row["condition"]),
            MODE_ORDER.index(row["mode"]),
        ),
    )
    x = np.arange(len(summaries))
    width = 0.38
    colors = [MODE_COLOR[row["mode"]] for row in summaries]
    fig, axes = plt.subplots(
        2, 1, figsize=(15, 8.5), sharex=True, constrained_layout=True
    )
    axes[0].bar(
        x - width / 2, [row["mae_mm"] for row in summaries],
        width, color=colors, label="MAE",
    )
    axes[0].bar(
        x + width / 2, [row["rmse_mm"] for row in summaries],
        width, color=colors, alpha=0.45, hatch="//", label="RMSE",
    )
    axes[0].set_ylabel("Contact error (mm)")
    axes[0].set_title("Contact error metrics for all 12 combinations")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()
    axes[1].bar(
        x, [100.0 * row["inside_rate"] for row in summaries], color=colors
    )
    for index, row in enumerate(summaries):
        axes[1].text(
            index, 100.0 * row["inside_rate"] + 0.25,
            f"{100.0 * row['inside_rate']:.2f}%",
            ha="center", va="bottom", fontsize=8,
        )
    axes[1].set_ylabel("Inside interval (%)")
    axes[1].set_xlabel("Combination")
    axes[1].set_xticks(x, [row["combination_id"] for row in summaries])
    axes[1].grid(axis="y", alpha=0.25)
    for suffix in ("png", "pdf"):
        fig.savefig(
            path_stem.with_suffix(f".{suffix}"),
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _air_per_frame(
    *,
    case: Any,
    main_manifest: Any,
    gap_manifest: Any,
    specs: list[dict[str, Any]],
    split_kind: str,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    if split_kind not in ("validation", "test"):
        raise ValueError(f"unsupported split kind {split_kind!r}")
    rows_out: list[dict[str, Any]] = []
    verification: dict[str, float] = {}
    for spec in specs:
        condition = _condition(spec)
        split = (
            "validation" if split_kind == "validation"
            else "gap" if condition == "D" else "test"
        )
        manifest = gap_manifest if condition == "D" else main_manifest
        root = (
            _resolve(spec["output_dir"]).parents[1]
            / "evaluations" / "final_epoch" / split
        )
        sidecar = root / f"{spec['experiment_id']}_per_row.npz"
        report_path = root / f"{spec['experiment_id']}.json"
        with np.load(sidecar, allow_pickle=False) as archive:
            data_rows = np.asarray(archive["row_index"], dtype=np.int64)
            frame_ids = np.asarray(
                case.observations.frame_index[data_rows], dtype=np.int64
            )
            frame_times = np.asarray(
                manifest.case_array(case.case_id, "frame_times_model_s")[
                    frame_ids
                ],
                dtype=np.float64,
            )
            targets = {
                "rho": np.asarray(case.observations.density[data_rows]),
                "u": np.asarray(case.observations.velocity[data_rows]),
                "p": np.asarray(case.observations.pressure[data_rows]),
            }
            scales = {
                "rho": float(case.rho_scale),
                "u": float(case.u_scale),
                "p": float(case.p_scale),
            }
            errors = {
                variable: np.asarray(
                    archive[f"{variable}_error"], dtype=np.float64
                )
                for variable in VARIABLE_ORDER
            }
        report = _read_json(report_path)
        report_metrics = report.get("metrics") or {}
        for variable in VARIABLE_ORDER:
            values: list[float] = []
            for frame in np.unique(frame_ids):
                mask = (frame_ids == frame) & np.isfinite(errors[variable])
                if not np.any(mask):
                    continue
                difference = errors[variable][mask] * scales[variable]
                reference = targets[variable][mask]
                reference_norm = float(np.sqrt(np.sum(reference ** 2)))
                if not math.isfinite(reference_norm) or reference_norm <= 0.0:
                    continue
                relative = float(
                    np.sqrt(np.sum(difference ** 2)) / reference_norm
                )
                difference_norm = float(np.sqrt(np.sum(difference ** 2)))
                normalised_rmse = float(
                    np.sqrt(np.mean(errors[variable][mask] ** 2))
                )
                evaluable_rows = int(np.count_nonzero(mask))
                reference_rms = reference_norm / math.sqrt(evaluable_rows)
                error_rms = normalised_rmse * scales[variable]
                values.append(100.0 * relative)
                rows_out.append({
                    "condition": condition,
                    "combination_id": _combination_id(spec),
                    "mode": spec["mode"],
                    "variable": variable,
                    "split": split_kind,
                    "time_ms": float(frame_times[mask][0] * 1000.0),
                    "relative_l2_percent": 100.0 * relative,
                    "difference_norm": difference_norm,
                    "reference_norm": reference_norm,
                    "normalised_rmse": normalised_rmse,
                    "reference_rms": reference_rms,
                    "error_rms": error_rms,
                    "evaluable_rows": evaluable_rows,
                    "sampled_rows": int(
                        np.count_nonzero(frame_ids == frame)
                    ),
                })
            report_value = report_metrics.get(
                f"{variable}_relative_l2_percent"
            )
            if report_value is not None and values:
                key = f"{split_kind}|{condition}|{spec['mode']}|{variable}"
                verification[key] = abs(
                    float(np.mean(values)) - float(report_value)
                )
    return rows_out, verification


def _write_air_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = (
        "condition", "combination_id", "mode", "variable", "time_ms",
        "split", "relative_l2_percent", "difference_norm", "reference_norm",
        "normalised_rmse", "reference_rms", "error_rms",
        "evaluable_rows", "sampled_rows",
    )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _plot_air_per_frame(
    path_stem: Path, rows: list[dict[str, Any]],
) -> None:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["condition"], row["mode"], row["variable"])].append(row)
    fig, axes = plt.subplots(
        4, 3, figsize=(17, 14), sharex="col", constrained_layout=True
    )
    for row_index, condition in enumerate(CONDITION_ORDER):
        for column_index, variable in enumerate(VARIABLE_ORDER):
            axis = axes[row_index, column_index]
            for mode in MODE_ORDER:
                members = grouped[(condition, mode, variable)]
                if not members:
                    continue
                members = sorted(members, key=lambda item: item["time_ms"])
                axis.plot(
                    [item["time_ms"] for item in members],
                    [item["relative_l2_percent"] for item in members],
                    color=MODE_COLOR[mode],
                    linewidth=1.3,
                    label=MODE_LABEL[mode],
                )
            axis.set_yscale("log")
            axis.grid(True, which="both", alpha=0.22)
            if row_index == 0:
                axis.set_title(VARIABLE_LABEL[variable])
            if column_index == 0:
                axis.set_ylabel(f"{condition}\nRL2 (%)")
            if row_index == 3:
                axis.set_xlabel("Model time (ms)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncol=3,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(
            path_stem.with_suffix(f".{suffix}"),
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _read_validation_history(path: Path) -> list[dict[str, float]]:
    values = []
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        cases = record.get("cases") or []
        if not cases:
            continue
        fields = (cases[0].get("air") or {}).get("fields") or {}
        numbers = [
            (fields.get(name) or {}).get("relative_l2_percent")
            for name in VARIABLE_ORDER
        ]
        if any(value is None for value in numbers):
            continue
        values.append({
            "loop": int(record["loop"]),
            "mean_rl2_percent": float(np.mean(numbers)),
            "rho_rl2_percent": float(numbers[0]),
            "u_rl2_percent": float(numbers[1]),
            "p_rl2_percent": float(numbers[2]),
            "rho_rmse": float(fields["rho"]["rmse"]),
            "u_rmse": float(fields["u"]["rmse"]),
            "p_rmse": float(fields["p"]["rmse"]),
        })
    return values


def _read_driver_validation_history(
    path: Path, experiment_id: str,
) -> list[dict[str, float | str]]:
    """Read mean validation scores retained in the matrix driver log.

    Older run directories did not persist a per-100-loop validation JSONL.
    The formal matrix driver still captured the printed mean score, so this
    fallback recovers the convergence trajectory without consulting any
    legacy output tree.  Per-variable values are unavailable in this fallback;
    they are deliberately left absent instead of being copied from another run.
    """
    if not path.is_file():
        return []
    active = False
    current_loop: int | None = None
    by_loop: dict[int, dict[str, float | str]] = {}
    marker = f"=== {experiment_id} rc="
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("=== "):
            if marker in line:
                active = True
                current_loop = None
                continue
            if active:
                break
        if not active:
            continue
        loop_match = re.search(r"\bloop\s+(\d+)\b", line)
        if loop_match:
            current_loop = int(loop_match.group(1))
            continue
        score_match = re.search(
            r"\bvalidation score\s*=\s*([-+0-9.eE]+)\b", line
        )
        if score_match and current_loop is not None:
            by_loop[current_loop] = {
                "loop": current_loop,
                "mean_rl2_percent": 100.0 * float(score_match.group(1)),
                "history_source": "matrix_driver_log_mean_only",
            }
    return [by_loop[loop] for loop in sorted(by_loop)]


def _contribution_text(value: float | None) -> str:
    return "NA" if value is None else f"{float(value):.2f}%"


def _contribution_parts(
    before: Mapping[str, float], after: Mapping[str, float],
) -> dict[str, float | None]:
    delta_mean = (
        float(after["mean_rl2_percent"])
        - float(before["mean_rl2_percent"])
    )
    result: dict[str, float | None] = {}
    for variable in VARIABLE_ORDER:
        delta = (
            float(after[f"{variable}_rl2_percent"])
            - float(before[f"{variable}_rl2_percent"])
        )
        result[f"{variable}_delta_points"] = delta
        result[f"{variable}_contribution_percent"] = (
            None if abs(delta_mean) <= 1e-15
            else 100.0 * (delta / 3.0) / delta_mean
        )
    return result


def _read_training_data_loss(path: Path) -> list[dict[str, float]]:
    values = []
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        parts = record.get("air_parts") or {}
        data_values = [
            parts.get(name) for name in ("data_rho", "data_u", "data_p")
        ]
        if any(value is None for value in data_values):
            continue
        values.append({
            "loop": int(record["loop"]),
            "training_data_mse": float(np.mean(data_values)),
        })
    return values


def _plot_training_history(
    path_stem: Path,
    *,
    specs: list[dict[str, Any]],
    history_root: Path,
) -> list[dict[str, Any]]:
    selected = {
        _condition(spec): spec
        for spec in specs if str(spec["mode"]) == "full"
    }
    fig, axes = plt.subplots(
        2, 2, figsize=(13, 8.5), constrained_layout=True
    )
    output: list[dict[str, Any]] = []
    for axis, condition in zip(axes.flat, CONDITION_ORDER):
        spec = selected[condition]
        run_dir = _resolve(spec["output_dir"])
        output_root_name = (
            "contact_air_experiments_gap"
            if condition == "D"
            else "contact_air_experiments"
        )
        validation_path = (
            history_root / output_root_name / "runs"
            / spec["experiment_id"] / "validation_history.jsonl"
        )
        train_path = run_dir / "train_log.jsonl"
        validation = _read_validation_history(validation_path)
        history_source = str(validation_path)
        if not validation:
            driver_path = run_dir.parents[1] / "matrix_driver.log"
            validation = _read_driver_validation_history(
                driver_path, str(spec["experiment_id"])
            )
            history_source = str(driver_path)
        training = _read_training_data_loss(train_path)
        contribution_analysis: list[dict[str, Any]] = []
        if validation:
            minimum = min(
                validation, key=lambda row: row["mean_rl2_percent"]
            )
            final = validation[-1]

            has_variable_history = all(
                f"{variable}_rl2_percent" in minimum
                and f"{variable}_rl2_percent" in final
                for variable in VARIABLE_ORDER
            )
            if has_variable_history:
                delta_final = (
                    final["mean_rl2_percent"]
                    - minimum["mean_rl2_percent"]
                )
                if abs(delta_final) > 1e-15:
                    contribution_analysis.append({
                        "label": "minimum_to_final",
                        "before_loop": minimum["loop"],
                        "after_loop": final["loop"],
                        "before_mean_rl2_percent": minimum["mean_rl2_percent"],
                        "after_mean_rl2_percent": final["mean_rl2_percent"],
                        **_contribution_parts(minimum, final),
                    })
                jumps = [
                    (
                        row["mean_rl2_percent"]
                        - validation[index - 1]["mean_rl2_percent"],
                        row,
                        validation[index - 1],
                    )
                    for index, row in enumerate(validation)
                    if index > 0 and row["loop"] > 1000
                ]
                high_jumps = sorted(
                    jumps,
                    key=lambda item: item[0],
                    reverse=True,
                )[:2]
                high_jumps = sorted(
                    high_jumps, key=lambda item: item[1]["loop"]
                )
                for _jump, spike, before in high_jumps:
                    if abs(_jump) <= 1e-15:
                        continue
                    contribution_analysis.append({
                        "label": "short_spike",
                        "before_loop": before["loop"],
                        "after_loop": spike["loop"],
                        "before_mean_rl2_percent": before["mean_rl2_percent"],
                        "after_mean_rl2_percent": spike["mean_rl2_percent"],
                        **_contribution_parts(before, spike),
                    })
        if training:
            axis.plot(
                [row["loop"] for row in training],
                [row["training_data_mse"] for row in training],
                color="#666666",
                linewidth=1.0,
                alpha=0.8,
                label="Training data MSE",
            )
            axis.set_yscale("log")
            axis.set_ylabel("Training data MSE")
        if validation:
            secondary = axis.twinx()
            secondary.plot(
                [row["loop"] for row in validation],
                [row["mean_rl2_percent"] for row in validation],
                color=MODE_COLOR["full"],
                linewidth=1.5,
                label="Validation mean RL2",
            )
            secondary.set_ylabel("Validation mean RL2 (%)")
            final_validation = validation[-1]["mean_rl2_percent"]
            minimum_validation = min(
                validation, key=lambda row: row["mean_rl2_percent"]
            )
            primary_handles, primary_labels = (
                axis.get_legend_handles_labels()
            )
            secondary_handles, secondary_labels = (
                secondary.get_legend_handles_labels()
            )
            axis.legend(
                primary_handles + secondary_handles,
                primary_labels + secondary_labels,
                loc="upper right",
                fontsize=8,
            )
        else:
            final_validation = None
            minimum_validation = None
        axis.set_title(f"{condition}{MODE_NUMBER['full']} Full PINN")
        axis.set_xlabel("Training loop")
        axis.grid(True, alpha=0.22)
        output.append({
            "condition": condition,
            "combination_id": f"{condition}1",
            "validation_points": len(validation),
            "training_points": len(training),
            "final_validation_mean_rl2_percent": final_validation,
            "final_validation_pressure_rl2_percent": (
                None if not validation
                else validation[-1].get("p_rl2_percent")
            ),
            "minimum_validation_mean_rl2_percent": (
                None if minimum_validation is None
                else minimum_validation["mean_rl2_percent"]
            ),
            "minimum_validation_loop": (
                None if minimum_validation is None
                else minimum_validation["loop"]
            ),
            "minimum_pressure_rl2_percent": (
                None if minimum_validation is None
                else minimum_validation.get("p_rl2_percent")
            ),
            "minimum_validation_pressure_rmse": (
                None if minimum_validation is None
                else minimum_validation.get("p_rmse")
            ),
            "final_validation_pressure_rmse": (
                None if not validation else validation[-1].get("p_rmse")
            ),
            "contribution_analysis": contribution_analysis,
            "validation_history_path": history_source,
        })
    for suffix in ("png", "pdf"):
        fig.savefig(
            path_stem.with_suffix(f".{suffix}"),
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    return output


def _plot_validation_modes(
    path_stem: Path,
    *,
    specs: list[dict[str, Any]],
    history_root: Path,
) -> None:
    selected = {
        (_condition(spec), str(spec["mode"])): spec
        for spec in specs
    }
    fig, axes = plt.subplots(
        2, 2, figsize=(13.5, 9), constrained_layout=True
    )
    for axis, condition in zip(axes.flat, CONDITION_ORDER):
        for mode in MODE_ORDER:
            spec = selected[(condition, mode)]
            root_name = (
                "contact_air_experiments_gap"
                if condition == "D" else "contact_air_experiments"
            )
            history_path = (
                history_root / root_name / "runs"
                / spec["experiment_id"] / "validation_history.jsonl"
            )
            history = _read_validation_history(history_path)
            if not history:
                history = _read_driver_validation_history(
                    _resolve(spec["output_dir"]).parents[1]
                    / "matrix_driver.log",
                    str(spec["experiment_id"]),
                )
            if not history:
                continue
            loops = np.asarray([row["loop"] for row in history])
            values = np.asarray([
                row["mean_rl2_percent"] for row in history
            ])
            axis.plot(
                loops, values, color=MODE_COLOR[mode], linewidth=1.5,
                label=MODE_LABEL[mode],
            )
            best = int(np.argmin(values))
            axis.scatter(
                loops[best], values[best], color=MODE_COLOR[mode],
                edgecolor="white", linewidth=0.7, s=32, zorder=4,
            )
        axis.axvline(
            3300, color="#777777", linestyle=":", linewidth=1.0,
            label="Weight schedule end",
        )
        axis.set_yscale("log")
        axis.set_title(f"{condition} validation history")
        axis.set_xlabel("Training loop")
        axis.set_ylabel("Validation mean RL2 (%)")
        axis.grid(True, which="both", alpha=0.22)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncol=4,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(
            path_stem.with_suffix(f".{suffix}"),
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _rank_correlation(x: Iterable[float], y: Iterable[float]) -> float | None:
    x_array = np.asarray(list(x), dtype=np.float64)
    y_array = np.asarray(list(y), dtype=np.float64)
    if x_array.size != y_array.size or x_array.size < 3:
        return None
    if np.std(x_array) == 0.0 or np.std(y_array) == 0.0:
        return None
    x_rank = np.argsort(np.argsort(x_array)).astype(np.float64)
    y_rank = np.argsort(np.argsort(y_array)).astype(np.float64)
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def _time_window_statistics(
    rows: list[dict[str, Any]], *, condition: str, mode: str, variable: str,
) -> list[dict[str, Any]]:
    output = []
    for split in ("validation", "test"):
        members = sorted(
            (
                row for row in rows
                if row["condition"] == condition
                and row["mode"] == mode
                and row["variable"] == variable
                and row["split"] == split
            ),
            key=lambda row: row["time_ms"],
        )
        if not members:
            continue
        window = max(1, int(math.ceil(0.20 * len(members))))
        relative = np.asarray([
            float(row["relative_l2_percent"]) for row in members
        ])
        normalised_rmse = np.asarray([
            float(row["normalised_rmse"]) for row in members
        ])
        reference_rms = np.asarray([
            float(row["reference_rms"]) for row in members
        ])
        error_rms = np.asarray([
            float(row["error_rms"]) for row in members
        ])
        reference_norm = np.asarray([
            float(row["reference_norm"]) for row in members
        ])
        output.append({
            "condition": condition,
            "mode": mode,
            "variable": variable,
            "split": split,
            "n_frames": len(members),
            "early_relative_l2_percent": float(np.mean(relative[:window])),
            "middle_relative_l2_percent": float(np.mean(
                relative[window:-window]
            )) if len(members) > 2 * window else None,
            "late_relative_l2_percent": float(np.mean(relative[-window:])),
            "mean_relative_l2_percent": float(np.mean(relative)),
            "early_normalised_rmse": float(np.mean(normalised_rmse[:window])),
            "late_normalised_rmse": float(np.mean(normalised_rmse[-window:])),
            "early_reference_rms": float(np.mean(reference_rms[:window])),
            "late_reference_rms": float(np.mean(reference_rms[-window:])),
            "early_error_rms": float(np.mean(error_rms[:window])),
            "late_error_rms": float(np.mean(error_rms[-window:])),
            "relative_l2_time_rank_correlation": _rank_correlation(
                [row["time_ms"] for row in members], relative
            ),
            "relative_l2_vs_reference_rms_rank_correlation": _rank_correlation(
                reference_rms, relative
            ),
        })
    return output


def _write_report(
    path: Path,
    *,
    contact_summaries: list[dict[str, Any]],
    air_rows: list[dict[str, Any]],
    validation_air_rows: list[dict[str, Any]],
    validation_summary: list[dict[str, Any]],
    contact_verification: float,
    air_verification: float,
) -> None:
    all_air_rows = air_rows + validation_air_rows
    air_grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = (
        defaultdict(list)
    )
    for row in air_rows:
        air_grouped[
            (row["condition"], row["mode"], row["variable"])
        ].append(row)
    worst_air = []
    for (condition, mode, variable), members in air_grouped.items():
        members = sorted(members, key=lambda row: row["time_ms"])
        values_array = np.asarray([
            float(row["relative_l2_percent"]) for row in members
        ])
        threshold = np.percentile(values_array, 90.0)
        window = max(1, int(math.ceil(0.20 * values_array.size)))
        worst_air.append({
            "condition": condition,
            "mode": mode,
            "variable": variable,
            "max": float(np.max(values_array)),
            "p90": float(threshold),
            "early_20pct_mean": float(np.mean(values_array[:window])),
            "late_20pct_mean": float(np.mean(values_array[-window:])),
            "frames_above_20pct": int(np.count_nonzero(values_array > 20.0)),
            "n_frames": int(values_array.size),
        })
    worst_air.sort(key=lambda row: row["max"], reverse=True)
    lines = [
        "# R50 实验误差诊断",
        "",
        "## 一致性核验",
        "",
        f"- 接触面逐帧重建与报告统计的最大绝对差：`{contact_verification:.6g}`。",
        f"- 流场逐帧 RL2 重算与报告平均值的最大绝对差：`{air_verification:.6g}` 个百分点。",
        "",
        "## 接触面",
        "",
        "| 编号 | 模型 | 命中率 | MAE/mm | RMSE/mm | P95/mm | Max/mm | 低于/命中/高于 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in contact_summaries:
        lines.append(
            f"| {row['combination_id']} | {row['mode_label']} | "
            f"{100.0 * row['inside_rate']:.2f}% | {row['mae_mm']:.3f} | "
            f"{row['rmse_mm']:.3f} | {row['p95_mm']:.3f} | "
            f"{row['max_mm']:.3f} | {row['below_count']}/"
            f"{row['inside_count']}/{row['above_count']} |"
        )
    best_value = min(row["mae_mm"] for row in contact_summaries)
    best_ids = [
        row["combination_id"]
        for row in contact_summaries
        if math.isclose(row["mae_mm"], best_value, rel_tol=0.0, abs_tol=1e-12)
    ]
    distinct_values = sorted({
        round(row["mae_mm"], 12) for row in contact_summaries
    })
    second_value = distinct_values[1] if len(distinct_values) > 1 else None
    second_ids = [
        row["combination_id"]
        for row in contact_summaries
        if second_value is not None
        and math.isclose(
            row["mae_mm"], second_value, rel_tol=0.0, abs_tol=1e-12
        )
    ]
    width_parts = [
        (
            row["_arrays"]["up_mm"] - row["_arrays"]["low_mm"]
        )[row["_arrays"]["up_mm"] > row["_arrays"]["low_mm"]]
        for row in contact_summaries
        if np.any(row["_arrays"]["up_mm"] > row["_arrays"]["low_mm"])
    ]
    positive_widths = (
        np.concatenate(width_parts)
        if width_parts else np.zeros(0, dtype=np.float64)
    )
    reference_cell_mm = (
        float(np.median(positive_widths)) if positive_widths.size else None
    )
    reference_cell_text = (
        "NA" if reference_cell_mm is None
        else f"{reference_cell_mm:.3f} mm"
    )
    best_in_widths_text = (
        "NA" if reference_cell_mm is None
        else f"{best_value / reference_cell_mm:.2f}"
    )
    lines.extend([
        "",
        f"- 接触 MAE 最低：`{'、'.join(best_ids)}`，均为 "
        f"`{best_value:.3f} mm`；下一档为 "
        f"`{'、'.join(second_ids)}`，`{second_value:.3f} mm`。",
        "- 接触误差以越界距离计算，区间内为 0；命中率低与绝对越界距离需同时解释。",
        "- 当前测试帧的正宽度参考区间中位数为 "
        f"`{reference_cell_text}`；"
        f"最低接触 MAE 模型（{'、'.join(best_ids)}）的平均越界距离约为 "
        f"`{best_in_widths_text}` "
        "个参考区间宽度。",
        "- 若仅用平均参考下界作为半径尺度，A 组接触 MAE 的相对量级为："
        + "；".join(
            f"{row['combination_id']} "
            f"{row['mae_relative_to_mean_lower_bound_percent']:.3f}%"
            for row in contact_summaries if row["condition"] == "A"
        )
        + "。该值只用于尺度换算，不把区间中点当作真值。",
        "",
        "## A 组接触面稳定性",
        "",
        "| 编号 | 早段 MAE | 中段 MAE | 晚段 MAE | 最大 10% 帧占误差比例 | >1 mm | >2 mm | >3 mm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in contact_summaries:
        if row["condition"] != "A":
            continue
        lines.append(
            f"| {row['combination_id']} | {row['early_third_mae_mm']:.3f} | "
            f"{row['middle_third_mae_mm']:.3f} | "
            f"{row['late_third_mae_mm']:.3f} | "
            f"{100.0 * row['top_10pct_violation_share']:.1f}% | "
            f"{row['count_over_1mm']} | {row['count_over_2mm']} | "
            f"{row['count_over_3mm']} |"
        )
    lines.extend([
        "",
        "### A 组方向随时间变化",
        "",
        "| 编号 | 时段 | 低于下界 | 区间内 | 高于上界 |",
        "|---|---|---:|---:|---:|",
    ])
    for row in contact_summaries:
        if row["condition"] != "A":
            continue
        arrays = row["_arrays"]
        order = np.argsort(arrays["time_ms"])
        n = int(order.size)
        cuts = (0, n // 3, 2 * n // 3, n)
        for phase, start, stop in zip(
            ("早段", "中段", "晚段"), cuts[:-1], cuts[1:]
        ):
            indices = order[start:stop]
            lines.append(
                f"| {row['combination_id']} | {phase} | "
                f"{int(np.count_nonzero(arrays['below'][indices]))} | "
                f"{int(np.count_nonzero(arrays['inside'][indices]))} | "
                f"{int(np.count_nonzero(arrays['above'][indices]))} |"
            )
    lines.extend([
        "",
        "## 逐帧流场误差",
        "",
        "逐帧 RL2 已写入 `air_per_frame_rl2.csv`。以下列出单变量逐帧最大值最高的组合：",
        "",
        "| 条件 | 模型 | 变量 | 帧均值最大 | P90 | 前20%帧均值 | 后20%帧均值 | 超过 20% 的帧数 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in worst_air[:15]:
        lines.append(
            f"| {row['condition']} | {MODE_LABEL[row['mode']]} | "
            f"{VARIABLE_LABEL[row['variable']]} | {row['max']:.3f}% | "
            f"{row['p90']:.3f}% | {row['early_20pct_mean']:.3f}% | "
            f"{row['late_20pct_mean']:.3f}% | {row['frames_above_20pct']}/"
            f"{row['n_frames']} |"
        )
    temporal_rows = []
    for condition, variable in (
        ("A", "p"), ("B", "u"), ("C", "p"), ("D", "p"),
    ):
        temporal_rows.extend(_time_window_statistics(
            all_air_rows,
            condition=condition,
            mode="full",
            variable=variable,
        ))
    lines.extend([
        "",
        "### 验证/测试时间窗与绝对误差分解",
        "",
        "| 编号/变量 | 数据集 | 前20%相对RL2 | 中间60%相对RL2 | 后20%相对RL2 | 前/后参考RMS | 前/后误差RMS | 前/后标准化RMSE | RL2与参考RMS秩相关 |",
        "|---|---|---:|---:|---:|---|---|---|---:|",
    ])
    for row in temporal_rows:
        middle = row["middle_relative_l2_percent"]
        correlation = row["relative_l2_vs_reference_rms_rank_correlation"]
        lines.append(
            f"| {row['condition']}1 {VARIABLE_LABEL[row['variable']]} | "
            f"{row['split']} | {row['early_relative_l2_percent']:.3f}% | "
            f"{'NA' if middle is None else f'{middle:.3f}%'} | "
            f"{row['late_relative_l2_percent']:.3f}% | "
            f"{row['early_reference_rms']:.3g} / "
            f"{row['late_reference_rms']:.3g} | "
            f"{row['early_error_rms']:.3g} / "
            f"{row['late_error_rms']:.3g} | "
            f"{row['early_normalised_rmse']:.5f} / "
            f"{row['late_normalised_rmse']:.5f} | "
            f"{'NA' if correlation is None else f'{correlation:.3f}'} |"
        )
    lines.extend([
        "",
        "参考 RMS 与误差 RMS 使用 SI 单位（密度 kg/m³、速度 m/s、压力 Pa）。"
        "秩相关为负表示参考量幅值越小、相对误差通常越大。标准化 RMSE 用于辅助"
        "判断绝对误差是否同步恶化，不能替代相对 L2 主指标。",
    ])
    lines.extend([
        "",
        "## 训练与验证历史",
        "",
        "| 编号 | 验证记录数 | 训练记录数 | 验证最低平均 RL2（轮次） | 最终验证平均 RL2 | 最低/最终压力 RL2 | 最低/最终压力标准化 RMSE |",
        "|---|---:|---:|---:|---:|---|---|",
    ])
    for row in validation_summary:
        value = row["final_validation_mean_rl2_percent"]
        minimum = row["minimum_validation_mean_rl2_percent"]
        minimum_loop = row["minimum_validation_loop"]
        pressure = row["final_validation_pressure_rl2_percent"]
        minimum_pressure = row.get("minimum_pressure_rl2_percent")
        minimum_pressure_rmse = row.get(
            "minimum_validation_pressure_rmse"
        )
        final_pressure_rmse = row.get("final_validation_pressure_rmse")
        lines.append(
            f"| {row['combination_id']} | {row['validation_points']} | "
            f"{row['training_points']} | "
            f"{'NA' if minimum is None else f'{minimum:.3f}%（{minimum_loop}）'} | "
            f"{'NA' if value is None else f'{value:.3f}%'} | "
            f"{'NA' if minimum_pressure is None else f'{minimum_pressure:.3f}%'} / "
            f"{'NA' if pressure is None else f'{pressure:.3f}%'} | "
            f"{'NA' if minimum_pressure_rmse is None else f'{minimum_pressure_rmse:.5f}'} / "
            f"{'NA' if final_pressure_rmse is None else f'{final_pressure_rmse:.5f}'} |"
        )
    c1 = next(
        row for row in validation_summary if row["combination_id"] == "C1"
    )
    contribution_rows = c1.get("contribution_analysis") or []
    if contribution_rows:
        lines.extend([
            "",
            "### C1 三场平均误差变化的贡献分解",
            "",
            "| 区间 | 平均RL2变化 | 密度贡献 | 速度贡献 | 压力贡献 |",
            "|---|---:|---:|---:|---:|",
        ])
        labels = {
            "minimum_to_final": "最低验证点→最终轮",
            "short_spike": "相邻验证点→局部尖峰",
        }
        for row in contribution_rows:
            delta = (
                row["after_mean_rl2_percent"]
                - row["before_mean_rl2_percent"]
            )
            lines.append(
                f"| {labels[row['label']]} "
                f"{row['before_loop']}→{row['after_loop']} | "
                f"{delta:+.3f} 个百分点 | "
                f"{_contribution_text(row['rho_contribution_percent'])} | "
                f"{_contribution_text(row['u_contribution_percent'])} | "
                f"{_contribution_text(row['p_contribution_percent'])} |"
            )
        lines.extend([
            "",
            "这里的贡献率只是等权平均指标变化的算术分解，不是物理解释或因果归因。"
            "每个区间的主导变量由该区间的实际贡献率决定；没有非零变化时显示 NA，"
            "不把旧实验的 C1 压力结论套用到新结果。",
            "",
            "验证集使用固定帧和固定参考标签，因此某一时刻的 RL2 分母不会随训练"
            "轮次变化。最低验证点到最终轮的 RL2 上升只能表示：在固定评价点上，"
            "误差更集中到了参考幅值较低的帧，或这些帧的预测误差幅值增大了。",
        ])
    lines.extend([
        "",
        "说明：历史文件中的验证分数由训练过程中每 100 轮固定验证集计算；"
        "最终测试集没有参与训练或轮次选择。该图用于判断收敛和验证/测试一致性，"
        "不把验证集重新解释为模型选择依据。",
        "当前运行目录没有逐轮验证 JSONL 时，脚本只从同一运行矩阵的 "
        "`matrix_driver.log` 恢复平均 RL2 轨迹；分变量压力/RMSE 标为 NA，"
        "绝不从旧归档或另一组实验补值。",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--main-plan",
        default="outputs/contact_air_experiments/matrix_plan_final.json",
    )
    parser.add_argument(
        "--gap-plan",
        default="outputs/contact_air_experiments_gap/matrix_plan_gap_final.json",
    )
    parser.add_argument(
        "--history-root",
        default="outputs",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/contact_air_experiments/diagnostics",
    )
    args = parser.parse_args(argv)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    main_plan_path = _resolve(args.main_plan)
    gap_plan_path = _resolve(args.gap_plan)
    main_plan, main_specs = _load_specs(main_plan_path)
    gap_plan, gap_specs = _load_specs(gap_plan_path)
    specs = main_specs + gap_specs
    if len(specs) != 12:
        raise ValueError(f"expected 12 final runs, found {len(specs)}")
    config = load_config(
        ROOT / "configs/contact_air/experiments/r50_controlled.yaml"
    )
    section = cli._section(config)
    case = load_case(ROOT / "outputs/fullframes/cache/r50_full.npz")
    main_manifest = load_manifest(_resolve(main_plan["manifest_path"]))
    gap_manifest = load_manifest(_resolve(gap_plan["manifest_path"]))
    contact_batch = fixed_batch_for_split(case, main_manifest, "test")
    contact_summaries = []
    for spec in specs:
        data = _contact_predictions(
            spec=spec, section=section, case=case, batch=contact_batch
        )
        contact_summaries.append(_contact_summary(
            data,
            case=case,
            spec=spec,
            report_root=(
                _resolve(spec["output_dir"]).parents[1]
                / "evaluations" / "final_epoch"
            ),
        ))
    contact_verification = max(
        row["max_report_abs_error"] for row in contact_summaries
    )
    _write_contact_csv(output_dir / "contact_per_frame.csv", contact_summaries)
    _plot_contact_radius(
        output_dir / "fig1_contact_radius_A", contact_summaries
    )
    _plot_contact_violation(
        output_dir / "fig2_contact_violation_A", contact_summaries
    )
    _plot_contact_metrics(
        output_dir / "fig3_contact_metrics_all", contact_summaries
    )

    test_air_rows, test_verification_values = _air_per_frame(
        case=case,
        main_manifest=main_manifest,
        gap_manifest=gap_manifest,
        specs=specs,
        split_kind="test",
    )
    validation_air_rows, validation_verification_values = _air_per_frame(
        case=case,
        main_manifest=main_manifest,
        gap_manifest=gap_manifest,
        specs=specs,
        split_kind="validation",
    )
    air_verification = max(
        (*test_verification_values.values(), *validation_verification_values.values())
    )
    _write_air_csv(
        output_dir / "air_per_frame_rl2.csv", test_air_rows
    )
    _write_air_csv(
        output_dir / "validation_air_per_frame_rl2.csv", validation_air_rows
    )
    _plot_air_per_frame(
        output_dir / "fig4_air_per_frame_rl2", test_air_rows
    )
    validation_summary = _plot_training_history(
        output_dir / "fig5_training_validation_history",
        specs=specs,
        history_root=Path(args.history_root),
    )
    _plot_validation_modes(
        output_dir / "fig6_validation_history_modes",
        specs=specs,
        history_root=Path(args.history_root),
    )

    clean_contact = []
    for row in contact_summaries:
        clean_contact.append({
            key: value for key, value in row.items() if key != "_arrays"
        })
    payload = {
        "schema_version": 1,
        "contact_metrics": clean_contact,
        "air_per_frame_verification_max_abs_error_percentage": air_verification,
        "test_air_per_frame_verification_max_abs_error_percentage": max(
            test_verification_values.values()
        ),
        "validation_air_per_frame_verification_max_abs_error_percentage": max(
            validation_verification_values.values()
        ),
        "contact_report_verification_max_abs_error": contact_verification,
        "training_validation_history": validation_summary,
        "input_sha256": {
            "main_plan": _sha256(main_plan_path),
            "gap_plan": _sha256(gap_plan_path),
            "main_manifest": _sha256(_resolve(main_plan["manifest_path"])),
            "gap_manifest": _sha256(_resolve(gap_plan["manifest_path"])),
            "cache": _sha256(ROOT / "outputs/fullframes/cache/r50_full.npz"),
        },
    }
    (output_dir / "diagnostics_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_report(
        output_dir / "diagnostics_report.md",
        contact_summaries=contact_summaries,
        air_rows=test_air_rows,
        validation_air_rows=validation_air_rows,
        validation_summary=validation_summary,
        contact_verification=contact_verification,
        air_verification=air_verification,
    )
    print(f"written: {output_dir}")
    print(f"contact verification max abs error: {contact_verification:.6g}")
    print(f"air verification max abs error: {air_verification:.6g} pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
