"""Per-variable, per-frame relative-L2 evaluation for controlled runs.

Formal reports contain neither cross-variable averages nor time averages.
Every comparison is evaluated on the same original observation rows within
each variable and frame.  Counts and failure reasons remain available as
engineering audit data; they are not performance scores.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

try:  # pragma: no cover
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .data import CaseData
from .losses import LossError, data_coordinates, pde_loss
from .mapping import build_geometry
from .models import (
    AirNet,
    ContactNet,
    ContactPressureClosure,
    ModelError,
    Scales,
    air_fields_with_derivatives,
)
from .sampling import CaseBatch


EVALUATION_PROTOCOL_FINAL = "final_epoch"
EVALUATION_RULE_VERSION = "5"
EVALUATION_SCHEMA_VERSION = 4
EVALUATION_FAILURE_CODES = {
    "not_originally_valid": 0,
    "evaluable": 1,
    "outside_predicted_domain": 2,
    "nonfinite_prediction": 3,
    "evaluation_failure": 4,
}


@dataclass(frozen=True)
class EvaluationSettings:
    chunk_size: int = 8192

    def __post_init__(self) -> None:
        if int(self.chunk_size) < 1:
            raise LossError("chunk_size must be at least 1")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "EvaluationSettings":
        payload = dict(payload or {})
        if "score" in payload:
            raise LossError(
                "evaluation.score is retired; formal evaluation writes only "
                "per-variable, per-frame RL2"
            )
        return cls(chunk_size=int(payload.get("chunk_size", 8192)))

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_size": int(self.chunk_size),
            "protocol": EVALUATION_PROTOCOL_FINAL,
            "rule_version": EVALUATION_RULE_VERSION,
            "output": (
                "RL2(t)=100*sqrt(sum((prediction-reference)^2))/"
                "sqrt(sum(reference^2)) separately for rho, u and p at each "
                "frame on common evaluable original rows"
            ),
            "aggregation": "none",
            "model_selection": "none; completed final model only",
        }


def _array_digest(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.int64))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def frame_rl2_records(
    *,
    prediction: np.ndarray,
    reference: np.ndarray,
    row_index: np.ndarray,
    frame_index: np.ndarray,
    time_s: np.ndarray,
    evaluable: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute RL2 percent separately at each frame.

    ``row_index`` is the stable original cache row.  Duplicate rows are
    rejected because they would silently give one spatial point multiple
    weights in the two norms.
    """
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    row_index = np.asarray(row_index, dtype=np.int64).reshape(-1)
    frame_index = np.asarray(frame_index, dtype=np.int64).reshape(-1)
    time_s = np.asarray(time_s, dtype=np.float64).reshape(-1)
    evaluable = np.asarray(evaluable, dtype=bool).reshape(-1)
    sizes = {
        prediction.size, reference.size, row_index.size,
        frame_index.size, time_s.size, evaluable.size,
    }
    if len(sizes) != 1:
        raise LossError("RL2 arrays do not have one common length")
    if np.unique(row_index).size != row_index.size:
        raise LossError("RL2 input contains duplicate original row indices")
    records: list[dict[str, Any]] = []
    for frame in np.unique(frame_index):
        in_frame = frame_index == frame
        selected = in_frame & evaluable
        frame_times = time_s[in_frame]
        time_value = (
            float(frame_times[0]) if frame_times.size
            and np.all(frame_times == frame_times[0]) else None
        )
        base = {
            "frame_index": int(frame),
            "time_s": time_value,
            "rl2_percent": None,
            "status": "undefined",
            "reason": None,
            "n_common_points": int(np.count_nonzero(selected)),
            "row_ids_sha256": _array_digest(row_index[selected]),
        }
        if not np.any(selected):
            base["reason"] = "no_common_evaluable_points"
            records.append(base)
            continue
        y_true = reference[selected]
        y_pred = prediction[selected]
        if not np.all(np.isfinite(y_true)):
            base["reason"] = "nonfinite_reference"
            records.append(base)
            continue
        denominator = float(np.sqrt(np.sum(y_true ** 2)))
        if not math.isfinite(denominator) or denominator <= 0.0:
            base["reason"] = "zero_reference_norm"
            records.append(base)
            continue
        difference = y_pred - y_true
        if not np.all(np.isfinite(difference)):
            base["reason"] = "nonfinite_prediction"
            records.append(base)
            continue
        numerator = float(np.sqrt(np.sum(difference ** 2)))
        if not math.isfinite(numerator):
            base["reason"] = "nonfinite_relative_l2"
            records.append(base)
            continue
        base.update({
            "rl2_percent": 100.0 * numerator / denominator,
            "status": "defined",
        })
        records.append(base)
    return records


def common_frame_rl2(
    columns_by_model: Mapping[str, Mapping[str, Any]],
    *,
    variable: str,
) -> list[dict[str, Any]]:
    """Evaluate two or more models on identical rows for every variable/frame.

    Each column is the wide per-row payload produced by :func:`evaluate_batch`.
    Stable cache row numbers, not local positions, define the intersection.
    """
    if len(columns_by_model) < 2:
        raise LossError("common evaluation requires at least two models")
    if variable not in ("rho", "u", "p"):
        raise LossError(f"unknown variable {variable!r}")
    prepared: dict[str, dict[str, Any]] = {}
    frames: set[int] = set()
    for label, raw in columns_by_model.items():
        rows = np.asarray(raw["row_index"], dtype=np.int64).reshape(-1)
        if np.unique(rows).size != rows.size:
            raise LossError(f"{label}: duplicate original rows in evaluation column")
        frame = np.asarray(raw["frame_index"], dtype=np.int64).reshape(-1)
        time_s = np.asarray(raw["time_s"], dtype=np.float64).reshape(-1)
        prediction = np.asarray(raw[f"prediction_{variable}"], dtype=np.float64).reshape(-1)
        reference = np.asarray(raw[f"reference_{variable}"], dtype=np.float64).reshape(-1)
        valid = np.asarray(
            raw[f"{variable}_reference_valid"], dtype=bool
        ).reshape(-1)
        evaluable = np.asarray(
            raw[f"{variable}_evaluable"], dtype=bool
        ).reshape(-1)
        lengths = {
            rows.size, frame.size, time_s.size, prediction.size,
            reference.size, valid.size, evaluable.size,
        }
        if len(lengths) != 1:
            raise LossError(f"{label}: inconsistent per-row column lengths")
        keep = valid & evaluable & np.isfinite(prediction)
        index = {
            int(row): position for position, row in enumerate(rows)
            if keep[position]
        }
        prepared[str(label)] = {
            "rows": rows,
            "frame": frame,
            "time": time_s,
            "prediction": prediction,
            "reference": reference,
            "index": index,
        }
        frames.update(int(value) for value in frame)
    labels = list(prepared)
    common = set(prepared[labels[0]]["index"])
    for label in labels[1:]:
        common &= set(prepared[label]["index"])
    # A common row must denote the same frame/time and reference in every run.
    coherent: list[int] = []
    for row in sorted(common):
        values = [prepared[label] for label in labels]
        positions = [value["index"][row] for value in values]
        frame_set = {int(value["frame"][position]) for value, position in zip(values, positions)}
        time_values = [float(value["time"][position]) for value, position in zip(values, positions)]
        reference_values = [
            float(value["reference"][position])
            for value, position in zip(values, positions)
        ]
        if (
            len(frame_set) == 1
            and all(math.isfinite(value) for value in time_values)
            and np.allclose(time_values, time_values[0], rtol=1e-14, atol=0.0)
            and np.allclose(
                reference_values, reference_values[0],
                rtol=1e-14, atol=1e-15,
            )
        ):
            coherent.append(row)
    output: list[dict[str, Any]] = []
    for frame in sorted(frames):
        selected_rows = [
            row for row in coherent
            if int(
                prepared[labels[0]]["frame"][
                    prepared[labels[0]]["index"][row]
                ]
            ) == frame
        ]
        row_dict = {
            "frame_index": int(frame),
            "time_s": (
                None if not selected_rows else float(
                    prepared[labels[0]]["time"][
                        prepared[labels[0]]["index"][selected_rows[0]]
                    ]
                )
            ),
            "variable": variable,
            "common_row_ids": [int(row) for row in selected_rows],
            "n_common_points": len(selected_rows),
            "row_ids_sha256": _array_digest(
                np.asarray(selected_rows, dtype=np.int64)
            ),
            "status": "defined" if selected_rows else "undefined",
            "reason": None if selected_rows else "no_common_evaluable_points",
            "models": {},
        }
        reference_values = None
        if selected_rows:
            first = prepared[labels[0]]
            reference_values = np.asarray([
                first["reference"][first["index"][row]] for row in selected_rows
            ], dtype=np.float64)
            denominator = float(np.sqrt(np.sum(reference_values ** 2)))
            if not np.all(np.isfinite(reference_values)):
                row_dict.update(status="undefined", reason="nonfinite_reference")
            elif not math.isfinite(denominator) or denominator <= 0.0:
                row_dict.update(status="undefined", reason="zero_reference_norm")
        for label in labels:
            value = None
            if (
                row_dict["status"] == "defined"
                and reference_values is not None
            ):
                column = prepared[label]
                prediction_values = np.asarray([
                    column["prediction"][column["index"][row]]
                    for row in selected_rows
                ], dtype=np.float64)
                difference = prediction_values - reference_values
                if np.all(np.isfinite(difference)):
                    denominator = float(np.sqrt(np.sum(reference_values ** 2)))
                    value = 100.0 * float(
                        np.sqrt(np.sum(difference ** 2))
                    ) / denominator
                else:
                    row_dict.update(status="undefined", reason="nonfinite_prediction")
            row_dict["models"][label] = {
                "rl2_percent": value,
                "n_common_points": len(selected_rows),
                "row_ids_sha256": row_dict["row_ids_sha256"],
            }
        output.append(row_dict)
    return output


def _detach_contact(fields):
    return type(fields)(
        radius=fields.radius.detach(),
        speed=fields.speed.detach(),
        sigmoid=fields.sigmoid.detach(),
        raw=fields.raw.detach(),
        pressure=fields.pressure.detach(),
        relative_volume=(
            None
            if fields.relative_volume is None
            else fields.relative_volume.detach()
        ),
    )


def _closure_for(case: CaseData, device=None) -> ContactPressureClosure:
    from .models import closure_from_precursor
    return closure_from_precursor(
        case.precursor,
        like=torch.zeros(
            1, dtype=torch.float64,
            device=torch.device("cpu") if device is None else device,
        ),
    )


def _scales_for(case: CaseData, device=None) -> Scales:
    from .models import scales_from_precursor
    return scales_from_precursor(
        case.precursor,
        like=torch.zeros(
            1, dtype=torch.float64,
            device=torch.device("cpu") if device is None else device,
        ),
    )


def _air_fields_at(
    contact_net: ContactNet,
    air_net: AirNet,
    case: CaseData,
    batch: CaseBatch,
    *,
    chunk_size: int,
) -> dict[str, Any]:
    if torch is None:  # pragma: no cover
        raise LossError("PyTorch is required")
    empty = np.zeros(0, dtype=np.float64)
    empty_bool = np.zeros(0, dtype=bool)
    if batch.t_data.numel() == 0:
        return {
            "inside": empty_bool,
            "failure": empty_bool,
            "prediction": {"rho": empty, "u": empty, "p": empty},
            "target": {"rho": empty, "u": empty, "p": empty},
            "valid": {"rho": empty_bool, "u": empty_bool, "p": empty_bool},
            "rows": np.zeros(0, dtype=np.int64),
            "frame": np.zeros(0, dtype=np.int64),
            "time": empty,
        }
    device = next(contact_net.parameters()).device
    t_all = batch.t_data.detach().reshape(-1).to(device)
    radius_all = batch.radius_data.detach().reshape(-1).to(device)
    count = int(t_all.numel())
    inside_all = np.zeros(count, dtype=bool)
    failure_all = np.zeros(count, dtype=bool)
    prediction = {
        name: np.full(count, np.nan, dtype=np.float64)
        for name in ("rho", "u", "p")
    }
    with torch.enable_grad():
        for start in range(0, count, int(chunk_size)):
            stop = min(start + int(chunk_size), count)
            t = t_all[start:stop].clone()
            radius = radius_all[start:stop].clone()
            r0 = torch.full_like(t, float(case.charge_radius_m))
            rs, ds = case.shock_tensors(t)
            try:
                contact = contact_net(
                    t.reshape(-1, 1), r0.reshape(-1, 1),
                    rs.reshape(-1, 1), ds.reshape(-1, 1),
                    _closure_for(case, device), time_input=case.time_input,
                    create_graph=False,
                )
            except ModelError:
                failure_all[start:stop] = True
                continue
            zeta, inside, _outside = data_coordinates(
                radius=radius, t=t, contact=_detach_contact(contact), case=case
            )
            inside_all[start:stop] = (
                inside.reshape(-1).detach().cpu().numpy().astype(bool)
            )
            with torch.no_grad():
                try:
                    fields = air_net(
                        zeta.detach().reshape(-1, 1), t.reshape(-1, 1),
                        _scales_for(case, device), time_input=case.time_input,
                    )
                except ModelError:
                    failure_all[start:stop] = True
                    continue
                prediction["rho"][start:stop] = fields.density.reshape(-1).cpu().numpy()
                prediction["u"][start:stop] = fields.velocity.reshape(-1).cpu().numpy()
                prediction["p"][start:stop] = fields.pressure.reshape(-1).cpu().numpy()
    rows = (
        np.asarray(batch.data_row_index, dtype=np.int64)
        if getattr(batch, "data_row_index", None) is not None
        else np.arange(count, dtype=np.int64)
    )
    target = {
        "rho": batch.rho_data.detach().cpu().numpy().reshape(-1),
        "u": batch.u_data.detach().cpu().numpy().reshape(-1),
        "p": batch.p_data.detach().cpu().numpy().reshape(-1),
    }
    valid = {
        "rho": batch.valid_rho.detach().cpu().numpy().reshape(-1).astype(bool),
        "u": batch.valid_u.detach().cpu().numpy().reshape(-1).astype(bool),
        "p": batch.valid_p.detach().cpu().numpy().reshape(-1).astype(bool),
    }
    frame = np.asarray(case.observations.frame_index, dtype=np.int64)[rows]
    time_s = np.asarray(case.observations.time, dtype=np.float64)[rows]
    return {
        "inside": inside_all,
        "failure": failure_all,
        "prediction": prediction,
        "target": target,
        "valid": valid,
        "rows": rows,
        "frame": frame,
        "time": time_s,
    }


def evaluate_batch(
    case: CaseData,
    batch: CaseBatch,
    contact_net: ContactNet,
    air_net: AirNet,
    *,
    settings: EvaluationSettings | None = None,
    include_pde: bool = False,
    pde_points: int = 2048,
    diagnostic_seed: int = 0,
) -> dict[str, Any]:
    settings = settings or EvaluationSettings()
    started = time.perf_counter()
    air = _air_fields_at(
        contact_net, air_net, case, batch, chunk_size=settings.chunk_size
    )
    n = int(air["rows"].size)
    per_row: dict[str, np.ndarray] = {
        "row_index": np.asarray(air["rows"], dtype=np.int64),
        "frame_index": np.asarray(air["frame"], dtype=np.int64),
        "time_s": np.asarray(air["time"], dtype=np.float64),
        "radius_m": (
            np.asarray(batch.radius_data.detach().cpu(), dtype=np.float64)
            if n else np.zeros(0, dtype=np.float64)
        ),
    }
    variables: dict[str, Any] = {}
    status_counts: dict[str, dict[str, int]] = {}
    for name in ("rho", "u", "p"):
        prediction = np.asarray(air["prediction"][name], dtype=np.float64)
        reference = np.asarray(air["target"][name], dtype=np.float64)
        original_valid = np.asarray(air["valid"][name], dtype=bool)
        finite = np.isfinite(prediction)
        evaluable = original_valid & air["inside"] & finite & ~air["failure"]
        status = np.full(n, EVALUATION_FAILURE_CODES["not_originally_valid"], dtype=np.int8)
        status[original_valid & ~air["inside"] & ~air["failure"]] = (
            EVALUATION_FAILURE_CODES["outside_predicted_domain"]
        )
        status[original_valid & air["inside"] & ~finite & ~air["failure"]] = (
            EVALUATION_FAILURE_CODES["nonfinite_prediction"]
        )
        status[original_valid & air["failure"]] = (
            EVALUATION_FAILURE_CODES["evaluation_failure"]
        )
        status[evaluable] = EVALUATION_FAILURE_CODES["evaluable"]
        per_row[f"prediction_{name}"] = prediction
        per_row[f"reference_{name}"] = reference
        per_row[f"{name}_reference_valid"] = original_valid
        per_row[f"{name}_evaluable"] = evaluable
        per_row[f"{name}_evaluation_status"] = status
        status_counts[name] = {
            key: int(np.count_nonzero(status == code))
            for key, code in EVALUATION_FAILURE_CODES.items()
        }
        records = frame_rl2_records(
            prediction=prediction,
            reference=reference,
            row_index=air["rows"],
            frame_index=air["frame"],
            time_s=air["time"],
            evaluable=evaluable,
        )
        variables[name] = {
            "unit": "percent",
            "definition": "100*||pred-ref||_2/||ref||_2 on common evaluable rows",
            "frames": records,
        }
    report = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "case_id": case.case_id,
        "evaluation_rule_version": EVALUATION_RULE_VERSION,
        "variables": variables,
        "row_accounting": {
            "requested_rows": n,
            "per_variable_status_counts": status_counts,
            "purpose": "engineering_audit",
        },
        "timing": {
            "wall_time_s": time.perf_counter() - started,
            "air_points": n,
            "chunk_size": int(settings.chunk_size),
        },
        "output_scope": "per_variable_per_frame_rl2",
    }
    if include_pde:
        report["pde_diagnostic"] = pde_diagnostic(
            case, contact_net, air_net, points=pde_points, seed=diagnostic_seed
        )
    report["_per_row"] = per_row
    return report


def aggregate_reports(
    reports: Sequence[Mapping[str, Any]],
    settings: EvaluationSettings,
) -> dict[str, Any]:
    """Combine case reports without producing a scalar score."""
    defined = any(
        record.get("rl2_percent") is not None
        for report in reports
        for variable in ("rho", "u", "p")
        for record in report.get("variables", {}).get(variable, {}).get("frames", [])
    )
    return {
        "evaluable": bool(defined),
        "reason": None if defined else "no defined per-frame RL2 value",
        "settings": settings.as_dict(),
        "cases": list(reports),
        "aggregation": "none",
    }


def pde_diagnostic(
    case: CaseData,
    contact_net: ContactNet,
    air_net: AirNet,
    *,
    points: int = 2048,
    seed: int = 0,
    zeta_floor: float = 1.0e-4,
) -> dict[str, Any]:
    """Optional engineering residual diagnostic."""
    if torch is None:  # pragma: no cover
        raise LossError("PyTorch is required")
    device = next(contact_net.parameters()).device
    generator = torch.Generator().manual_seed(int(seed))
    count = int(points)
    t = float(case.t0) + (float(case.t_end) - float(case.t0)) * torch.rand(
        count, dtype=torch.float64, generator=generator
    ).to(device)
    zeta = float(zeta_floor) + (1.0 - 2.0 * float(zeta_floor)) * torch.rand(
        count, dtype=torch.float64, generator=generator
    ).to(device)
    r0 = torch.full_like(t, float(case.charge_radius_m))
    try:
        with torch.enable_grad():
            rs, ds = case.shock_tensors(t)
            contact = contact_net(
                t.reshape(-1, 1), r0.reshape(-1, 1),
                rs.reshape(-1, 1), ds.reshape(-1, 1),
                _closure_for(case, device), time_input=case.time_input,
                create_graph=False,
            )
            geometry = build_geometry(
                _detach_contact(contact).radius,
                _detach_contact(contact).speed,
                rs, ds, zeta.reshape(-1, 1),
            )
            fields, derivatives = air_fields_with_derivatives(
                air_net, zeta, t, _scales_for(case, device),
                create_graph=False, time_input=case.time_input,
            )
            result = pde_loss(
                fields=fields, derivatives=derivatives,
                geometry=geometry, case=case,
            )
    except (RuntimeError, ValueError) as error:
        return {
            "supplementary": True,
            "available": False,
            "reason": f"{type(error).__name__}: {error}",
        }
    return {
        "supplementary": True,
        "available": True,
        "points": count,
        "normalised": {
            "mass": result.parts.get("pde_mass_normalised"),
            "momentum": result.parts.get("pde_momentum_normalised"),
            "energy": result.parts.get("pde_energy_normalised"),
        },
        "purpose": "engineering_diagnostic",
    }


def per_row_payload(report: Mapping[str, Any]) -> dict[str, np.ndarray]:
    payload = report.get("_per_row")
    if not isinstance(payload, Mapping):
        return {}
    return {key: np.asarray(value) for key, value in payload.items()}


__all__ = [
    "EVALUATION_FAILURE_CODES",
    "EVALUATION_PROTOCOL_FINAL",
    "EVALUATION_RULE_VERSION",
    "EVALUATION_SCHEMA_VERSION",
    "EvaluationSettings",
    "aggregate_reports",
    "common_frame_rl2",
    "evaluate_batch",
    "frame_rl2_records",
    "pde_diagnostic",
    "per_row_payload",
]
