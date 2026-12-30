#!/usr/bin/env python3
"""Build auditable per-frame RL2 tables and protocol figures.

No three-field average, time average, RMSE, coverage score, composite score,
automatic ranking, or repeated-seed aggregation is produced.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from spherical_blast_pinn.config import load_config  # noqa: E402
from spherical_blast_pinn.contact_air import experiment_cli as ec  # noqa: E402
from spherical_blast_pinn.contact_air.experiment_eval import (  # noqa: E402
    common_frame_rl2,
)
from spherical_blast_pinn.contact_air.experiment_protocol import (  # noqa: E402
    PROTOCOL_NAME,
)


MODE_ORDER = ("full", "no_pde", "ann")
MODE_NUMBER = {"full": 1, "no_pde": 2, "ann": 3}
MODE_LABEL = {"full": "Full PINN", "no_pde": "PINN w/o PDE", "ann": "ANN"}
CONDITIONS = ("A", "B", "C", "D")
VARIABLES = ("rho", "u", "p")
REGIONS = ("inside_gap", "outside_gap", "full_test")


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected JSON object")
    return payload


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _load_plan(plan_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    plan = _read(plan_path)
    specs = list(plan.get("official", []))
    expected = {
        f"{condition}{MODE_NUMBER[mode]}"
        for condition in CONDITIONS for mode in MODE_ORDER
    }
    actual = {str(spec.get("experiment_id")) for spec in specs}
    if (
        plan.get("protocol") != PROTOCOL_NAME
        or len(specs) != 12
        or actual != expected
    ):
        raise ValueError("plan is not the exact 12-entry fixed-physical protocol")
    return plan, specs


def _load_payload(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]) for name in archive.files}


def _region_npz(
    evaluation_root: Path,
    spec: Mapping[str, Any],
    condition: str,
    region: str,
) -> Path:
    identifier = str(spec["experiment_id"])
    run_dir = _resolve(spec["output_dir"])
    if condition != "D":
        centralized = evaluation_root / "test" / f"{identifier}_per_row.npz"
        return centralized if centralized.exists() else run_dir / "test_final_epoch_per_row.npz"
    if region == "inside_gap":
        centralized = evaluation_root / "gap" / f"{identifier}_per_row.npz"
        return centralized if centralized.exists() else run_dir / "gap_final_epoch_per_row.npz"
    suffix = "gap_outside" if region == "outside_gap" else "full_test"
    centralized = evaluation_root / "gap" / f"{identifier}__{suffix}_per_row.npz"
    return (
        centralized if centralized.exists()
        else run_dir / f"gap_final_epoch__{suffix}_per_row.npz"
    )


def _report_path(
    evaluation_root: Path,
    spec: Mapping[str, Any],
    split: str,
) -> Path:
    identifier = str(spec["experiment_id"])
    centralized = evaluation_root / split / f"{identifier}.json"
    if centralized.exists():
        return centralized
    return _resolve(spec["output_dir"]) / f"{split}_final_epoch.json"


def _individual_rows(
    evaluation_root: Path, specs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        identifier = str(spec["experiment_id"])
        split_paths = [
            ("validation", _report_path(evaluation_root, spec, "validation")),
            ("complete_test", _report_path(evaluation_root, spec, "test")),
        ]
        if spec["condition"] == "D":
            split_paths.append(
                ("gap_inside", _report_path(evaluation_root, spec, "gap"))
            )
        for region, path in split_paths:
            report = _read(path)
            if (
                report.get("experiment_id") != identifier
                or report.get("evaluation_protocol") != "final_epoch"
                or report.get("checkpoint_role") != "final"
            ):
                raise ValueError(f"{path}: report identity/protocol mismatch")
            for variable in VARIABLES:
                for record in report["variables"][variable]["frames"]:
                    rows.append({
                        "experiment_id": identifier,
                        "condition": spec["condition"],
                        "mode": spec["mode"],
                        "region_id": region,
                        "variable": variable,
                        "frame_index": record["frame_index"],
                        "time_s": record["time_s"],
                        "rl2_percent": record["rl2_percent"],
                        "status": record["status"],
                        "reason": record["reason"],
                        "n_common_points": record["n_common_points"],
                        "row_ids_sha256": record["row_ids_sha256"],
                    })
            if region == "gap_inside":
                for region_key, region_id in (
                    ("outside_gap", "gap_outside"),
                    ("full_test_evaluation_set", "full_test"),
                ):
                    block = report["regions"][region_key]
                    for variable in VARIABLES:
                        for record in block["variables"][variable]["frames"]:
                            rows.append({
                                "experiment_id": identifier,
                                "condition": spec["condition"],
                                "mode": spec["mode"],
                                "region_id": region_id,
                                "variable": variable,
                                "frame_index": record["frame_index"],
                                "time_s": record["time_s"],
                                "rl2_percent": record["rl2_percent"],
                                "status": record["status"],
                                "reason": record["reason"],
                                "n_common_points": record["n_common_points"],
                                "row_ids_sha256": record["row_ids_sha256"],
                            })
    return rows


def _common_rows(
    evaluation_root: Path, specs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_condition_mode = {
        (spec["condition"], spec["mode"]): spec for spec in specs
    }
    output: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        regions = REGIONS if condition == "D" else ("complete_test",)
        for region in regions:
            columns = {
                mode: _load_payload(
                    _region_npz(
                        evaluation_root,
                        by_condition_mode[(condition, mode)],
                        condition,
                        region,
                    )
                )
                for mode in MODE_ORDER
            }
            for variable in VARIABLES:
                for record in common_frame_rl2(columns, variable=variable):
                    for mode in MODE_ORDER:
                        output.append({
                            "condition": condition,
                            "region_id": region,
                            "variable": variable,
                            "frame_index": record["frame_index"],
                            "time_s": record["time_s"],
                            "mode": mode,
                            "model_id": (
                                f"{condition}{MODE_NUMBER[mode]}"
                            ),
                            "rl2_percent": record["models"][mode]["rl2_percent"],
                            "status": record["status"],
                            "reason": record["reason"],
                            "n_common_points": record["n_common_points"],
                            "row_ids_sha256": record["row_ids_sha256"],
                        })
    return output


def _paired_ad_rows(
    evaluation_root: Path, specs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {str(spec["experiment_id"]): spec for spec in specs}
    output: list[dict[str, Any]] = []
    for mode in MODE_ORDER:
        number = MODE_NUMBER[mode]
        a_spec = by_id[f"A{number}"]
        d_spec = by_id[f"D{number}"]
        a_full = _load_payload(
            _region_npz(evaluation_root, a_spec, "A", "complete_test")
        )
        for region in REGIONS:
            d_column = _load_payload(
                _region_npz(evaluation_root, d_spec, "D", region)
            )
            for variable in VARIABLES:
                records = common_frame_rl2(
                    {"A": a_full, "D": d_column}, variable=variable
                )
                for record in records:
                    output.append({
                        "pair_id": f"A{number}-D{number}",
                        "mode": mode,
                        "region_id": region,
                        "variable": variable,
                        "frame_index": record["frame_index"],
                        "time_s": record["time_s"],
                        "a_rl2_percent": record["models"]["A"]["rl2_percent"],
                        "d_rl2_percent": record["models"]["D"]["rl2_percent"],
                        "d_minus_a_percentage_points": (
                            None
                            if record["models"]["A"]["rl2_percent"] is None
                            or record["models"]["D"]["rl2_percent"] is None
                            else record["models"]["D"]["rl2_percent"]
                            - record["models"]["A"]["rl2_percent"]
                        ),
                        "status": record["status"],
                        "reason": record["reason"],
                        "n_common_points": record["n_common_points"],
                        "row_ids_sha256": record["row_ids_sha256"],
                    })
    return output


def _write_combined_per_row(
    evaluation_root: Path, specs: list[dict[str, Any]], output: Path,
) -> None:
    destination = output / "per_row_evaluation.csv"
    first = True
    for spec in specs:
        paths = [
            _region_npz(
                evaluation_root, spec, str(spec["condition"]), "complete_test"
            ).with_suffix(".csv")
        ]
        if spec["condition"] == "D":
            paths.extend([
                _region_npz(
                    evaluation_root, spec, "D", "inside_gap"
                ).with_suffix(".csv"),
                _region_npz(
                    evaluation_root, spec, "D", "outside_gap"
                ).with_suffix(".csv"),
                _region_npz(
                    evaluation_root, spec, "D", "full_test"
                ).with_suffix(".csv"),
            ])
        for path in paths:
            if not path.is_file():
                raise ValueError(f"per-row evaluation is missing: {path}")
            with path.open(encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                with destination.open(
                    "w" if first else "a", encoding="utf-8-sig", newline=""
                ) as target:
                    writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
                    if first:
                        writer.writeheader()
                        first = False
                    writer.writerows(reader)


def _plot_comparisons(
    output: Path,
    common_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - optional visualization dependency
        return []
    written: list[str] = []
    colors = {"full": "#1f77b4", "no_pde": "#ff7f0e", "ann": "#2ca02c"}

    figure, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    for row_index, condition in enumerate(("A", "B", "C")):
        for column, variable in enumerate(VARIABLES):
            axis = axes[row_index, column]
            for mode in MODE_ORDER:
                selected = [
                    row for row in common_rows
                    if row["condition"] == condition
                    and row["region_id"] == "complete_test"
                    and row["variable"] == variable
                    and row["mode"] == mode
                    and row["rl2_percent"] is not None
                ]
                selected.sort(key=lambda row: row["frame_index"])
                axis.plot(
                    [row["time_s"] for row in selected],
                    [row["rl2_percent"] for row in selected],
                    label=MODE_LABEL[mode], color=colors[mode],
                )
            axis.set_title(f"{condition} / {variable}")
            axis.set_ylabel("RL2 (%)")
            axis.grid(alpha=0.25)
    axes[-1, 0].set_xlabel("time (s)")
    axes[0, -1].legend(fontsize=8)
    figure.tight_layout()
    path = output / "abc_3x3_per_frame_rl2.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    written.append(str(path))

    figure, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
    for column, variable in enumerate(VARIABLES):
        axis = axes[column]
        for mode in MODE_ORDER:
            selected = [
                row for row in common_rows
                if row["condition"] == "D"
                and row["region_id"] == "inside_gap"
                and row["variable"] == variable
                and row["mode"] == mode
                and row["rl2_percent"] is not None
            ]
            selected.sort(key=lambda row: row["frame_index"])
            axis.plot(
                [row["time_s"] for row in selected],
                [row["rl2_percent"] for row in selected],
                label=MODE_LABEL[mode], color=colors[mode],
            )
        axis.set_title(f"D inside / {variable}")
        axis.set_xlabel("time (s)")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("RL2 (%)")
    axes[-1].legend(fontsize=8)
    figure.tight_layout()
    path = output / "d_inside_gap_per_frame_rl2.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    written.append(str(path))

    figure, axes = plt.subplots(3, 3, figsize=(13, 12))
    for row_index, variable in enumerate(VARIABLES):
        for column, region in enumerate(REGIONS):
            axis = axes[row_index, column]
            for mode in MODE_ORDER:
                selected = [
                    row for row in paired_rows
                    if row["mode"] == mode
                    and row["variable"] == variable
                    and row["region_id"] == region
                    and row["a_rl2_percent"] is not None
                    and row["d_rl2_percent"] is not None
                ]
                axis.scatter(
                    [row["a_rl2_percent"] for row in selected],
                    [row["d_rl2_percent"] for row in selected],
                    s=12, alpha=0.65, label=MODE_LABEL[mode],
                    color=colors[mode],
                )
            values = [
                value for row in paired_rows
                if row["variable"] == variable and row["region_id"] == region
                for value in (row["a_rl2_percent"], row["d_rl2_percent"])
                if value is not None
            ]
            if values:
                low, high = min(values), max(values)
                axis.plot([low, high], [low, high], "k--", lw=0.7)
            axis.set_title(f"{variable} / {region}")
            axis.set_xlabel("A RL2 (%)")
            axis.set_ylabel("D RL2 (%)")
            axis.grid(alpha=0.2)
    axes[0, -1].legend(fontsize=7)
    figure.tight_layout()
    path = output / "ad_same_region_paired_rl2.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    written.append(str(path))
    return written


def _plot_observation_design(
    output: Path,
    plan: Mapping[str, Any],
    manifest: Any,
) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return None
    config = load_config(plan["config_path"])
    section = ec._cli()._section(config)
    specs = ec._train_specs(section)
    case = ec._load_cases(
        config, section, specs, allow_synthetic=False
    )[0]
    case_id = case.case_id
    candidate = manifest.case_array(case_id, "air_candidate_rows")
    times = case.observations.time[candidate]
    radius = case.observations.radius[candidate]
    rng = np.random.default_rng(20261230)
    if candidate.size > 20000:
        chosen = np.sort(rng.choice(candidate.size, 20000, replace=False))
    else:
        chosen = np.arange(candidate.size)
    contact_up = case.contact.up[case.observations.frame_index[candidate]]
    right = np.asarray([
        case.shock.position(float(value))
        for value in times
    ])
    zeta = (radius - contact_up) / (right - contact_up)
    stations = manifest.case_array(case_id, "station_indices::0.10")
    positions = manifest.case_array(case_id, "station_positions_m")
    interval = manifest.case_entry(case_id)["labels"].get("gap", {}) or {}
    bounds = interval.get("physical_interval_m")
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].scatter(
        times[chosen], radius[chosen], s=2, alpha=0.25
    )
    axes[0, 0].set(title="Original observations", xlabel="time (s)", ylabel="r (m)")
    axes[0, 1].scatter(
        times[chosen], zeta[chosen], s=2, alpha=0.25
    )
    axes[0, 1].set(title="Mapped model coordinate", xlabel="time (s)", ylabel="zeta")
    axes[1, 0].scatter(
        times[chosen], radius[chosen], s=2, alpha=0.15, color="0.7"
    )
    axes[1, 0].scatter(
        np.zeros(stations.size), positions[stations], s=18, color="black"
    )
    axes[1, 0].set(title="Fixed sparse stations (C subset)", xlabel="time (s)", ylabel="r (m)")
    axes[1, 1].scatter(
        times[chosen], radius[chosen], s=2, alpha=0.2, color="0.6"
    )
    if bounds is not None:
        axes[1, 1].axhspan(bounds[0], bounds[1], color="red", alpha=0.2)
    removed = manifest.case_array(case_id, "gap_removed_train_rows")
    axes[1, 1].scatter(
        case.observations.time[removed],
        case.observations.radius[removed],
        s=3, color="red", alpha=0.35,
    )
    axes[1, 1].set(title="Fixed physical gap removal", xlabel="time (s)", ylabel="r (m)")
    figure.tight_layout()
    path = output / "observation_design_four_panel.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", required=True)
    parser.add_argument("--evaluation-root", default=None)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    plan_path = _resolve(args.plan)
    plan, specs = _load_plan(plan_path)
    output_root = _resolve(plan["output_root"])
    evaluation_root = (
        _resolve(args.evaluation_root) if args.evaluation_root
        else output_root / "evaluations" / "final_epoch"
    )
    output = _resolve(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = ec.load_manifest(_resolve(plan["manifest_path"]))
    individual = _individual_rows(evaluation_root, specs)
    common = _common_rows(evaluation_root, specs)
    paired = _paired_ad_rows(evaluation_root, specs)
    _write_csv(output / "per_frame_RL2.csv", individual)
    _write_csv(output / "common_support_model_RL2.csv", common)
    _write_csv(output / "paired_AD_region_RL2.csv", paired)
    _write_combined_per_row(evaluation_root, specs, output)
    figures = _plot_comparisons(output, common, paired)
    design = _plot_observation_design(output, plan, manifest)
    if design is not None:
        figures.insert(0, design)
    summary = {
        "schema_version": 4,
        "protocol": PROTOCOL_NAME,
        "plan": str(plan_path),
        "manifest_digest": manifest.metadata["manifest_digest"],
        "formal_loop_budget": int(plan["official"][0]["target_loops"]),
        "experiment_ids": [spec["experiment_id"] for spec in specs],
        "metric": (
            "100*sqrt(sum((prediction-reference)^2))/sqrt(sum(reference^2)) "
            "per variable and frame on common original rows"
        ),
        "aggregation": "none",
        "training_pairing_scope": "independent_formal_processes",
        "evaluation_pairing_scope": (
            "common original row IDs per comparison, variable and frame"
        ),
        "files": [
            "per_row_evaluation.csv",
            "per_frame_RL2.csv",
            "common_support_model_RL2.csv",
            "paired_AD_region_RL2.csv",
        ],
        "figures": figures,
    }
    (output / "experiment_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
