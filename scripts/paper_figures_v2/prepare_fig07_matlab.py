#!/usr/bin/env python
"""Prepare the real Figure 7 source data for the MATLAB style sample."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat


ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "outputs/paper_figures_20261210/data"
FLOW_PATH = SOURCE_DIR / "flow_data.npz"
METRICS_PATH = SOURCE_DIR / "flow_metrics.json"
OUT_DIR = ROOT / "outputs/paper_figures_style_samples/fig07_100pct"
DATA_DIR = OUT_DIR / "data"

RUNS = {
    "data_only": ROOT
    / "outputs/contact_air_fair_data_only/runs/"
    "r50_full__data_only__air100__seed20261211",
    "no_pde": ROOT
    / "outputs/contact_air_old_design_matrix/runs/"
    "r50_full__no_pde__air100__seed20261211",
    "full": ROOT
    / "outputs/contact_air_old_design_matrix/runs/"
    "r50_full__full__air100__seed20261211",
}
FIELDS = ("rho", "u", "p")
BUDGETS = ("1.00", "0.50", "0.10")
MODES = ("data_only", "no_pde", "full")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scale(flow: np.lib.npyio.NpzFile, field: str) -> tuple[float, float, float]:
    arrays = [np.asarray(flow[f"ref_{field}"], dtype=np.float64)]
    for budget in BUDGETS:
        for mode in MODES:
            arrays.append(
                np.asarray(flow[f"{budget}_{mode}_{field}"], dtype=np.float64)
            )
    for mode in MODES:
        arrays.append(np.asarray(flow[f"gap_{mode}_{field}"], dtype=np.float64))
    values = np.concatenate([array[np.isfinite(array)] for array in arrays])
    if field == "p":
        values = values / 1.0e6
    low, high = np.percentile(values, [1.0, 99.0])
    return float(low), float(high), float(np.max(values))


def _coverage(run: Path, field: str) -> tuple[float, int, int]:
    with np.load(run / "test_fixed_budget_per_row.npz") as payload:
        valid = np.asarray(payload[f"{field}_valid"], dtype=bool)
        evaluable = (
            valid
            & np.asarray(payload["inside"], dtype=bool)
            & np.isfinite(np.asarray(payload[f"{field}_error"], dtype=float))
        )
        return (
            float(evaluable.sum() / valid.sum()) if valid.sum() else float("nan"),
            int(evaluable.sum()),
            int(valid.sum()),
        )


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    with np.load(FLOW_PATH) as flow:
        payload: dict[str, np.ndarray] = {
            "times_s": np.asarray(flow["times"], dtype=np.float64),
            "r_m": np.asarray(flow["r_grid"], dtype=np.float64),
            "ale_rc_m": np.asarray(flow["ale_rc"], dtype=np.float64),
            "ale_rs_m": np.asarray(flow["ale_rs"], dtype=np.float64),
        }
        scales = {}
        maxima = {}
        for field in FIELDS:
            payload[f"ref_{field}"] = np.asarray(
                flow[f"ref_{field}"], dtype=np.float64
            )
            for mode in MODES:
                payload[f"{mode}_{field}"] = np.asarray(
                    flow[f"1.00_{mode}_{field}"], dtype=np.float64
                )
            low, high, maximum = _scale(flow, field)
            scales[field] = np.asarray([low, high], dtype=np.float64)
            maxima[field] = maximum

    run_provenance = {}
    for mode, run in RUNS.items():
        metadata = json.loads(
            (run / "run_metadata.json").read_text(encoding="utf-8")
        )
        run_provenance[mode] = {
            "run": str(run.relative_to(ROOT)).replace("\\", "/"),
            "loops": int(metadata["loops_completed"]),
            "code_source_tree_sha256": metadata["identity"]["code"][
                "source_tree_sha256"
            ],
            "config_sha256": metadata["identity"]["config_sha256"],
            "checkpoint_sha256": _sha256(run / "last.pt"),
            "test_per_row_sha256": _sha256(
                run / "test_fixed_budget_per_row.npz"
            ),
        }

    sample_metrics = {}
    for mode in MODES:
        sample_metrics[mode] = {}
        for field in FIELDS:
            coverage, evaluable, reference = _coverage(RUNS[mode], field)
            sample_metrics[mode][field] = {
                "relative_l2_pct": float(
                    metrics["field_l2_pct"][f"1.00_{mode}"][field]
                ),
                "coverage_fraction": coverage,
                "evaluable_count": evaluable,
                "reference_valid_count": reference,
            }

    payload["field_scales"] = np.asarray(
        [scales[field] for field in FIELDS], dtype=np.float64
    )
    payload["field_maxima"] = np.asarray(
        [maxima[field] for field in FIELDS], dtype=np.float64
    )
    payload["metrics_json"] = np.asarray(
        json.dumps(sample_metrics, ensure_ascii=False)
    )
    payload["source_manifest_json"] = np.asarray(
        json.dumps(run_provenance, ensure_ascii=False)
    )
    mat_path = DATA_DIR / "fig07_100pct_data.mat"
    savemat(mat_path, payload, do_compression=True, format="5")

    manifest = {
        "figure": 7,
        "experiment": "100% air observations",
        "task": (
            "conditional reconstruction given ALE Rs(t); the models do not "
            "contain ShockNet"
        ),
        "flow_source": str(FLOW_PATH),
        "flow_source_sha256": _sha256(FLOW_PATH),
        "metrics_source": str(METRICS_PATH),
        "metrics_source_sha256": _sha256(METRICS_PATH),
        "matlab_data": str(mat_path),
        "matlab_data_sha256": _sha256(mat_path),
        "scale_rule": (
            "P1-P99 over ALE plus all 9 budget models and the gap experiment; "
            "pressure in MPa; maxima reported separately"
        ),
        "field_scales": {
            field: {
                "vmin": scales[field][0],
                "vmax": scales[field][1],
                "data_max": maxima[field],
                "unit": {
                    "rho": "kg m^-3",
                    "u": "m s^-1",
                    "p": "MPa",
                }[field],
            }
            for field in FIELDS
        },
        "metrics": sample_metrics,
        "runs": run_provenance,
        "notes": [
            "The ALE field is unchanged and is not a budget-specific prediction.",
            "Predicted panels use each model's own predicted Rc for zeta mapping.",
            "Out-of-domain and non-finite points remain excluded and coverage is reported.",
        ],
    }
    manifest_path = OUT_DIR / "fig07_100pct_source.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {mat_path}")
    print(f"wrote {manifest_path}")
    print(json.dumps(sample_metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
