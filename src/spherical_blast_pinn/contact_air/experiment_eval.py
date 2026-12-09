"""Fixed-point validation/test evaluation and coverage reporting.

The evaluation rows are pre-declared in the split manifest and never resampled
per model or per seed.  Each model uses **its own predicted contact radius**
for the coordinate mapping; the reference contact interval is only a label
interval and its midpoint is never substituted for a prediction.

Out-of-domain and non-finite predictions are counted and removed from the error
only with an explicit coverage report.  A model is never credited with a lower
error because it silently dropped hard points.
"""
from __future__ import annotations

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
    JWLClosure,
    ModelError,
    Scales,
    air_fields_with_derivatives,
)
from .sampling import CaseBatch


# Evaluation protocol names are deliberately separate from the training
# identity.  Adding a protocol never changes how a checkpoint was trained.
EVALUATION_PROTOCOL_SELECTED = "validation_selected"
EVALUATION_PROTOCOL_FIXED_BUDGET = "fixed_budget"
EVALUATION_PROTOCOLS = (
    EVALUATION_PROTOCOL_SELECTED,
    EVALUATION_PROTOCOL_FIXED_BUDGET,
)
EVALUATION_RULE_VERSION = "2"


@dataclass(frozen=True)
class EvaluationSettings:
    min_air_field_coverage: float = 1.0
    min_contact_evaluable_coverage: float = 1.0
    require_full_coverage: bool = True
    chunk_size: int = 8192
    score: str = "mean_air_plus_contact_violation"

    def __post_init__(self) -> None:
        for name in ("min_air_field_coverage", "min_contact_evaluable_coverage"):
            value = float(getattr(self, name))
            if not (0.0 <= value <= 1.0):
                raise LossError(f"{name} must lie in [0, 1]")
        if not isinstance(self.require_full_coverage, bool):
            raise LossError("require_full_coverage must be a boolean")
        if int(self.chunk_size) < 1:
            raise LossError("chunk_size must be at least 1")
        if self.score not in ("mean_air_plus_contact_violation",):
            raise LossError(f"unknown selection score {self.score!r}")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "EvaluationSettings":
        payload = dict(payload or {})
        return cls(
            min_air_field_coverage=float(
                payload.get("min_air_field_coverage", 1.0)
            ),
            min_contact_evaluable_coverage=float(
                payload.get("min_contact_evaluable_coverage", 1.0)
            ),
            require_full_coverage=bool(
                payload.get("require_full_coverage", True)
            ),
            chunk_size=int(payload.get("chunk_size", 8192)),
            score=str(
                payload.get(
                    "score", "mean_air_plus_contact_violation"
                )
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "min_air_field_coverage": self.min_air_field_coverage,
            "min_contact_evaluable_coverage": self.min_contact_evaluable_coverage,
            "require_full_coverage": self.require_full_coverage,
            "chunk_size": self.chunk_size,
            "rule": (
                "best.pt is saved only when every field has FULL coverage "
                "(evaluable == reference-valid) and the contact evaluable "
                "coverage is full; partial-coverage results are diagnostics and "
                "never enter the primary comparison.  Score = mean of the three "
                "normalized air RMSEs + the R_sep-normalized contact-interval "
                "violation RMSE.  No test data enters selection."
            ),
        }


def _detach_contact(fields):
    return type(fields)(
        radius=fields.radius.detach(),
        speed=fields.speed.detach(),
        sigmoid=fields.sigmoid.detach(),
        raw=fields.raw.detach(),
        pressure=fields.pressure.detach(),
        relative_volume=fields.relative_volume.detach(),
    )


def _air_fields_at(
    contact_net: ContactNet,
    air_net: AirNet,
    case: CaseData,
    batch: CaseBatch,
    *,
    chunk_size: int,
    shock_fn: Any | None = None,
    time_input: Any | None = None,
) -> dict[str, Any]:
    if torch is None:  # pragma: no cover
        raise LossError("PyTorch is required")
    clock = case.time_input if time_input is None else time_input
    if batch.t_data.numel() == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "inside": np.zeros(0, dtype=bool),
            "failure": np.zeros(0, dtype=bool),
            "prediction": {"rho": empty, "u": empty, "p": empty},
            "target": {"rho": empty, "u": empty, "p": empty},
            "valid": {
                "rho": np.zeros(0, bool), "u": np.zeros(0, bool),
                "p": np.zeros(0, bool),
            },
            "rows": np.zeros(0, dtype=np.int64),
        }
    t_all = batch.t_data.detach().reshape(-1)
    radius_all = batch.radius_data.detach().reshape(-1)
    n = int(t_all.numel())
    inside_all = np.zeros(n, dtype=bool)
    failure_all = np.zeros(n, dtype=bool)
    prediction = {
        name: np.full(n, np.nan, dtype=np.float64)
        for name in ("rho", "u", "p")
    }
    with torch.enable_grad():
        for start in range(0, n, int(chunk_size)):
            stop = min(start + int(chunk_size), n)
            t = t_all[start:stop].clone()
            radius = radius_all[start:stop].clone()
            r0 = torch.full_like(t, float(case.charge_radius_m))
            if shock_fn is None:
                rs, ds = case.shock_tensors(t)
                shock_radius = None
            else:
                predicted_shock = shock_fn(t)
                rs = predicted_shock.radius.detach().reshape(-1)
                ds = predicted_shock.speed.detach().reshape(-1)
                shock_radius = rs.reshape(-1, 1)
            try:
                contact = contact_net(
                    t.reshape(-1, 1), r0.reshape(-1, 1),
                    rs.reshape(-1, 1), ds.reshape(-1, 1),
                    _closure_for(case), time_input=clock,
                    create_graph=False,
                )
            except ModelError:
                # No valid (R_c, R_s) domain for this chunk.  The rows are
                # counted as evaluation failures, separately from genuinely
                # out-of-domain reference points; they are never clamped or
                # silently treated as zero error.
                failure_all[start:stop] = True
                continue
            contact = _detach_contact(contact)
            zeta, inside, _outside = data_coordinates(
                radius=radius, t=t, contact=contact, case=case,
                shock_radius=shock_radius,
            )
            inside_all[start:stop] = (
                inside.reshape(-1).detach().cpu().numpy().astype(bool)
            )
            with torch.no_grad():
                try:
                    fields = air_net(
                        zeta.detach().reshape(-1, 1), t.reshape(-1, 1),
                        r0.reshape(-1, 1), _scales_for(case),
                        time_input=clock,
                    )
                except ModelError:
                    failure_all[start:stop] = True
                    continue
                prediction["rho"][start:stop] = (
                    fields.density.reshape(-1).cpu().numpy()
                )
                prediction["u"][start:stop] = (
                    fields.velocity.reshape(-1).cpu().numpy()
                )
                prediction["p"][start:stop] = (
                    fields.pressure.reshape(-1).cpu().numpy()
                )
    rows = (
        np.asarray(batch.data_row_index, dtype=np.int64)
        if getattr(batch, "data_row_index", None) is not None
        else np.arange(n, dtype=np.int64)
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
    return {
        "inside": inside_all,
        "failure": failure_all,
        "prediction": prediction,
        "target": target,
        "valid": valid,
        "rows": rows,
    }


def _closure_for(case: CaseData) -> JWLClosure:
    from .models import closure_from_precursor

    return closure_from_precursor(
        case.precursor, like=torch.zeros(1, dtype=torch.float64)
    )


def _scales_for(case: CaseData) -> Scales:
    from .models import scales_from_precursor

    return scales_from_precursor(
        case.precursor, like=torch.zeros(1, dtype=torch.float64)
    )


def _empty_contact_report() -> dict[str, Any]:
    return {
        "reference_frames": 0,
        "requested": 0,
        "evaluable": 0,
        "evaluable_frames": 0,
        "inside_interval": 0,
        "below_interval": 0,
        "above_interval": 0,
        "non_finite_prediction": 0,
        "evaluation_failure": 0,
        "coverage": None,
        "inside_coverage": None,
        "evaluable_coverage": None,
        "violation_mean": None,
        "violation_mae": None,
        "violation_rmse": None,
        "violation_p95": None,
        "violation_max": None,
        "violation_mean_mm": None,
        "violation_mae_mm": None,
        "violation_rmse_mm": None,
        "violation_p95_mm": None,
        "violation_max_mm": None,
        "cells_rmse": None,
        "data": None,
    }


def _contact_errors(
    contact_net: ContactNet,
    case: CaseData,
    batch: CaseBatch,
    *,
    shock_fn: Any | None = None,
    time_input: Any | None = None,
) -> dict[str, Any]:
    n = int(batch.t_contact.numel())
    if n == 0:
        return _empty_contact_report()
    clock = case.time_input if time_input is None else time_input
    try:
        with torch.enable_grad():
            t = batch.t_contact.detach().reshape(-1).clone()
            r0 = torch.full_like(t, float(case.charge_radius_m))
            if shock_fn is None:
                rs, ds = case.shock_tensors(t)
            else:
                predicted_shock = shock_fn(t)
                rs = predicted_shock.radius.detach().reshape(-1)
                ds = predicted_shock.speed.detach().reshape(-1)
            fields = contact_net(
                t.reshape(-1, 1), r0.reshape(-1, 1),
                rs.reshape(-1, 1), ds.reshape(-1, 1),
                _closure_for(case), time_input=clock,
                create_graph=False,
            )
    except ModelError as error:
        return {
            **_empty_contact_report(),
            "reference_frames": n,
            "requested": n,
            "evaluation_failure": n,
            "evaluable_coverage": 0.0,
            "inside_coverage": 0.0,
            "coverage": 0.0,
            "error": f"{type(error).__name__}: {error}",
        }
    radius = fields.radius.detach().reshape(-1)
    finite = torch.isfinite(radius)
    low = batch.low_contact.detach().reshape(-1)
    up = batch.up_contact.detach().reshape(-1)
    distance = (
        torch.clamp(low - radius, min=0.0)
        + torch.clamp(radius - up, min=0.0)
    )
    scale = float(case.length_scale)
    violation = (distance / scale).detach().cpu().numpy()
    finite_np = finite.cpu().numpy().astype(bool)
    values = violation[finite_np]
    inside = finite_np & (distance.detach().cpu().numpy() == 0.0)
    below = finite_np & (radius.detach().cpu().numpy() < low.detach().cpu().numpy())
    above = finite_np & (radius.detach().cpu().numpy() > up.detach().cpu().numpy())
    distance_np = distance.detach().cpu().numpy()
    inside_mm = np.asarray(distance_np[finite_np] * 1000.0, dtype=np.float64)
    width = (up - low).detach().cpu().numpy()
    positive = width[width > 0.0]
    cell = float(np.median(positive)) if positive.size else float(
        case.charge_radius_m
    ) / 500.0
    cells = distance_np / max(cell, 1.0e-30)
    return {
        "reference_frames": n,
        "requested": n,
        "evaluable": int(finite_np.sum()),
        "evaluable_frames": int(finite_np.sum()),
        "inside_interval": int(inside.sum()),
        "below_interval": int(below.sum()),
        "above_interval": int(above.sum()),
        "non_finite_prediction": int(n - finite_np.sum()),
        "evaluation_failure": 0,
        # Legacy name: fraction of all requested frames that lie inside the
        # measured interval.  It is not the evaluable coverage.
        "coverage": float(inside.sum() / n) if n else None,
        "inside_coverage": float(inside.sum() / n) if n else None,
        "evaluable_coverage": float(finite_np.sum() / n) if n else None,
        "violation_mean": (
            float(np.mean(values)) if values.size else None
        ),
        "violation_mae": (
            float(np.mean(values)) if values.size else None
        ),
        "violation_rmse": (
            float(np.sqrt(np.mean(values * values))) if values.size else None
        ),
        "violation_p95": (
            float(np.percentile(values, 95.0)) if values.size else None
        ),
        "violation_max": float(np.max(values)) if values.size else None,
        "violation_mean_mm": (
            float(np.mean(inside_mm)) if inside_mm.size else None
        ),
        "violation_mae_mm": (
            float(np.mean(inside_mm)) if inside_mm.size else None
        ),
        "violation_rmse_mm": (
            float(np.sqrt(np.mean(inside_mm * inside_mm)))
            if inside_mm.size else None
        ),
        "violation_p95_mm": (
            float(np.percentile(inside_mm, 95.0)) if inside_mm.size else None
        ),
        "violation_max_mm": (
            float(np.max(inside_mm)) if inside_mm.size else None
        ),
        "cells_rmse": (
            float(np.sqrt(np.mean(cells[finite_np] ** 2)))
            if finite_np.any() else None
        ),
        "data": {
            "row_index": (
                np.asarray(batch.contact_row_index, dtype=np.int64)
                if getattr(batch, "contact_row_index", None) is not None
                else np.arange(n, dtype=np.int64)
            ),
            "violation": violation,
            "evaluable": finite_np,
            "inside": inside,
            "below": below,
            "above": above,
        },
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
    shock_fn: Any | None = None,
    time_input: Any | None = None,
) -> dict[str, Any]:
    settings = settings or EvaluationSettings()
    started = time.perf_counter()
    air = _air_fields_at(
        contact_net, air_net, case, batch, chunk_size=settings.chunk_size,
        shock_fn=shock_fn, time_input=time_input,
    )
    contact = _contact_errors(
        contact_net, case, batch, shock_fn=shock_fn, time_input=time_input
    )
    shock_report = None
    if shock_fn is not None and batch.t_contact.numel():
        times = batch.t_contact.detach().reshape(-1)
        with torch.enable_grad():
            predicted_shock = shock_fn(times)
            reference, _speed = case.shock.position_and_derivative_torch(times)
        usable = torch.as_tensor(
            [case.shock.has_slope(float(t)) for t in times.cpu().numpy()],
            dtype=torch.bool, device=times.device,
        )
        usable = usable & torch.isfinite(reference.reshape(-1))
        if bool(usable.any()):
            error = (
                predicted_shock.radius.detach().reshape(-1)[usable]
                - reference.reshape(-1)[usable]
            ) / float(case.length_scale)
            shock_report = {
                "shock_rmse_Rsep": float(torch.sqrt(torch.mean(error ** 2))),
                "shock_max_abs_Rsep": float(torch.max(torch.abs(error))),
                "shock_n": int(usable.sum()),
            }
        else:
            shock_report = {
                "shock_rmse_Rsep": None,
                "shock_max_abs_Rsep": None,
                "shock_n": 0,
            }
    n = int(air["inside"].size)
    fields: dict[str, Any] = {}
    errors: dict[str, np.ndarray] = {}
    total_reference = 0
    total_evaluable = 0
    for name, scale in (
        ("rho", float(case.rho_scale)),
        ("u", float(case.u_scale)),
        ("p", float(case.p_scale)),
    ):
        pred = air["prediction"][name]
        target = air["target"][name]
        valid = air["valid"][name]
        failure = air["failure"]
        finite = np.isfinite(pred)
        evaluable = valid & air["inside"] & finite & ~failure
        out_of_domain = valid & ~air["inside"] & ~failure
        non_finite = valid & air["inside"] & ~finite & ~failure
        evaluation_failure = valid & failure
        difference = pred - target
        normalised = difference / scale
        error = np.full(n, np.nan, dtype=np.float64)
        error[evaluable] = normalised[evaluable]
        count = int(np.count_nonzero(evaluable))
        reference = int(np.count_nonzero(valid))
        total_reference += reference
        total_evaluable += count
        if count:
            squared = normalised[evaluable] ** 2
            absolute = np.abs(normalised[evaluable])
            rmse = float(np.sqrt(np.mean(squared)))
            mae = float(np.mean(absolute))
            maximum = float(np.max(absolute))
        else:
            rmse = mae = maximum = None
        fields[name] = {
            "requested": n,
            "reference_valid": reference,
            "in_domain": int(np.count_nonzero(valid & air["inside"] & ~failure)),
            "evaluable": count,
            "out_of_domain": int(np.count_nonzero(out_of_domain)),
            "non_finite_prediction": int(np.count_nonzero(non_finite)),
            "evaluation_failure": int(np.count_nonzero(evaluation_failure)),
            "other_failure": int(
                reference - count - int(np.count_nonzero(out_of_domain))
                - int(np.count_nonzero(non_finite))
                - int(np.count_nonzero(evaluation_failure))
            ),
            "coverage": (count / reference) if reference else None,
            "rmse": rmse,
            "mae": mae,
            "max_abs": maximum,
        }
        errors[name] = error
    coverage = (total_evaluable / total_reference) if total_reference else None
    air_report = {
        "requested": n,
        "reference_valid": total_reference,
        "evaluable": total_evaluable,
        "coverage": coverage,
        "out_of_domain_total": int(sum(
            values["out_of_domain"] for values in fields.values()
        )),
        "non_finite_total": int(sum(
            values["non_finite_prediction"] for values in fields.values()
        )),
        "evaluation_failure_total": int(sum(
            values["evaluation_failure"] for values in fields.values()
        )),
        "other_failure_total": int(sum(
            values["other_failure"] for values in fields.values()
        )),
        "fields": fields,
    }
    metrics = {
        "rho_rmse": fields["rho"]["rmse"],
        "u_rmse": fields["u"]["rmse"],
        "p_rmse": fields["p"]["rmse"],
        "rho_mae": fields["rho"]["mae"],
        "u_mae": fields["u"]["mae"],
        "p_mae": fields["p"]["mae"],
    }
    if contact["evaluable"]:
        metrics.update({
            "contact_violation_mean": contact["violation_mean"],
            "contact_violation_mae": contact["violation_mae"],
            "contact_violation_rmse": contact["violation_rmse"],
            "contact_violation_p95": contact["violation_p95"],
            "contact_violation_max": contact["violation_max"],
            "contact_violation_coverage": contact["coverage"],
            "contact_evaluable_coverage": contact["evaluable_coverage"],
        })
    if shock_report is not None and shock_report.get("shock_rmse_Rsep") is not None:
        metrics["shock_rmse_Rsep"] = float(shock_report["shock_rmse_Rsep"])
        metrics["shock_max_abs_Rsep"] = float(
            shock_report["shock_max_abs_Rsep"]
        )
    elapsed = time.perf_counter() - started
    report = {
        "schema_version": 1,
        "case_id": case.case_id,
        "air": air_report,
        "contact": {key: value for key, value in contact.items() if key != "data"},
        "shock": shock_report,
        "metrics": metrics,
        "timing": {
            "wall_time_s": elapsed,
            "air_points": n,
            "contact_points": int(batch.t_contact.numel()),
            "chunk_size": int(settings.chunk_size),
            "scope": "fixed manifest evaluation rows only; no training/test leakage",
        },
        "coverage_note": (
            "coverage = evaluable / reference-valid rows.  Out-of-domain and "
            "non-finite predictions are counted, never clamped or silently dropped."
        ),
        "contact_note": (
            "the contact reference is the measured interval [low, up]; no "
            "midpoint truth is constructed.  Predicted R_c uses the model's own "
            "contact network at the label time.  violation_mean/mae are mm-free "
            "normalized values; *_mm fields are millimetres.  coverage is the "
            "legacy fraction inside the interval; evaluable_coverage is the "
            "fraction with a finite prediction.  below/inside/above partition "
            "the evaluable frames."
        ),
    }
    report["selection"] = selection_from_report(report, settings)
    if include_pde:
        report["pde_diagnostic"] = pde_diagnostic(
            case, contact_net, air_net, points=pde_points,
            seed=diagnostic_seed,
        )
    report["_per_row"] = {
        "row_index": air["rows"],
        "inside": air["inside"],
        "rho_valid": air["valid"]["rho"],
        "u_valid": air["valid"]["u"],
        "p_valid": air["valid"]["p"],
        "rho_error": errors["rho"],
        "u_error": errors["u"],
        "p_error": errors["p"],
        **(
            {}
            if contact["data"] is None
            else {
                "contact_row_index": contact["data"]["row_index"],
                "contact_violation": contact["data"]["violation"],
                "contact_evaluable": contact["data"]["evaluable"],
                "contact_inside": contact["data"]["inside"],
            }
        ),
    }
    return report


def report_coverage_status(report: Mapping[str, Any]) -> dict[str, Any]:
    """Whether every fixed reference-valid row is evaluable.

    A model that silently drops hard points gets a smaller error on the
    remaining rows.  This status is intentionally strict: any missing air-field
    row or non-evaluable contact row makes the result partial.  Partial results
    are reported but are excluded from the primary comparison and from
    best-model selection.
    """
    reasons: list[str] = []
    fields = report.get("air", {}).get("fields", {}) or {}
    any_reference = False
    for name in ("rho", "u", "p"):
        entry = fields.get(name, {}) or {}
        reference = int(entry.get("reference_valid", 0))
        if reference <= 0:
            continue
        any_reference = True
        coverage = entry.get("coverage")
        if coverage is None or float(coverage) < 1.0 - 1.0e-12:
            reasons.append(
                f"{name} coverage {coverage!r} is not full "
                f"({entry.get('evaluable')}/{reference})"
            )
    contact = report.get("contact", {}) or {}
    requested = int(contact.get("requested", 0))
    if requested > 0:
        coverage = contact.get("evaluable_coverage")
        if coverage is None or float(coverage) < 1.0 - 1.0e-12:
            reasons.append(
                f"contact evaluable coverage {coverage!r} is not full "
                f"({contact.get('evaluable')}/{requested})"
            )
    if not any_reference:
        reasons.append("no air field has any reference-valid row")
    return {"complete": not reasons, "reasons": reasons}


def selection_from_report(
    report: Mapping[str, Any], settings: EvaluationSettings,
) -> dict[str, Any]:
    gate_reasons: list[str] = []
    coverage_status = report_coverage_status(report)
    if settings.require_full_coverage and not coverage_status["complete"]:
        gate_reasons.extend(coverage_status["reasons"])
    fields = report.get("air", {}).get("fields", {})
    available_rmse: list[float] = []
    for name in ("rho", "u", "p"):
        entry = fields.get(name, {})
        reference = int(entry.get("reference_valid", 0))
        coverage = entry.get("coverage")
        if reference > 0:
            if coverage is None or float(coverage) < settings.min_air_field_coverage:
                gate_reasons.append(
                    f"{name} coverage {coverage!r} < "
                    f"{settings.min_air_field_coverage}"
                )
            if entry.get("rmse") is not None:
                available_rmse.append(float(entry["rmse"]))
    contact = report.get("contact", {})
    requested = int(contact.get("requested", 0))
    if requested > 0:
        coverage = contact.get("evaluable_coverage")
        if coverage is None or float(coverage) < settings.min_contact_evaluable_coverage:
            gate_reasons.append(
                f"contact evaluable coverage {coverage!r} < "
                f"{settings.min_contact_evaluable_coverage}"
            )
    if not available_rmse:
        gate_reasons.append("no air field has any evaluable point")
    raw_score = None
    if available_rmse:
        raw_score = float(np.mean(available_rmse))
        if contact.get("violation_rmse") is not None:
            raw_score += float(contact["violation_rmse"])
        shock = report.get("shock")
        if shock is not None:
            shock_rmse = shock.get("shock_rmse_Rsep")
            if shock_rmse is None:
                gate_reasons.append("no evaluable shock label")
            else:
                raw_score += float(shock_rmse)
    # De-duplicate gate reasons while preserving order.
    deduped = list(dict.fromkeys(gate_reasons))
    qualified = not deduped and raw_score is not None
    return {
        "qualified": bool(qualified),
        "score": float(raw_score) if qualified else None,
        "raw_score": raw_score,
        "gate_reasons": deduped,
        "coverage_complete": bool(coverage_status["complete"]),
        "coverage_reasons": list(coverage_status["reasons"]),
        "partial_coverage": not bool(coverage_status["complete"]),
        "gate": {
            "min_air_field_coverage": settings.min_air_field_coverage,
            "min_contact_evaluable_coverage": (
                settings.min_contact_evaluable_coverage
            ),
            "require_full_coverage": settings.require_full_coverage,
        },
        "note": (
            "a run with partial coverage, or below the coverage gate, is not "
            "eligible for best.pt; last.pt is never relabelled as a "
            "validation-best model"
        ),
    }


def aggregate_reports(
    reports: Sequence[Mapping[str, Any]], settings: EvaluationSettings,
) -> dict[str, Any]:
    if not reports:
        return {
            "evaluable": False,
            "qualified": False,
            "score": None,
            "reason": "no validation case produced a report",
            "cases": [],
        }
    scores = [
        report.get("selection", {}).get("score") for report in reports
    ]
    qualified = all(
        bool(report.get("selection", {}).get("qualified")) for report in reports
    )
    reasons = [
        f"{report.get('case_id')}: {reason}"
        for report in reports
        for reason in report.get("selection", {}).get("gate_reasons", [])
    ]
    available = [float(value) for value in scores if value is not None]
    coverage_complete = all(
        bool(
            report.get("selection", {}).get("coverage_complete")
        )
        for report in reports
    )
    coverage_reasons = [
        f"{report.get('case_id')}: {reason}"
        for report in reports
        for reason in report.get("selection", {}).get("coverage_reasons", [])
    ]
    aggregate_score = (
        float(np.mean(available)) if qualified and available else None
    )
    aggregate = {
        "evaluable": bool(available),
        "qualified": bool(qualified and available),
        "score": aggregate_score,
        "raw_score": float(np.mean(available)) if available else None,
        "coverage_complete": bool(coverage_complete),
        "coverage_reasons": coverage_reasons,
        "partial_coverage": not bool(coverage_complete),
        "reason": None if qualified and available else (
            "; ".join(reasons) if reasons else "no evaluable validation point"
        ),
        "gate": settings.as_dict(),
        "cases": list(reports),
    }
    aggregate["selection"] = {
        "qualified": aggregate["qualified"],
        "score": aggregate["score"],
        "raw_score": aggregate["raw_score"],
        "gate_reasons": list(reasons),
        "coverage_complete": aggregate["coverage_complete"],
        "coverage_reasons": coverage_reasons,
        "partial_coverage": aggregate["partial_coverage"],
        "note": (
            "aggregate validation selection used by the training loop; it is "
            "the best.pt selection source"
        ),
    }
    return aggregate


def pde_diagnostic(
    case: CaseData,
    contact_net: ContactNet,
    air_net: AirNet,
    *,
    points: int = 2048,
    seed: int = 0,
    zeta_floor: float = 1.0e-4,
) -> dict[str, Any]:
    """Supplementary residual diagnostic on an independent fixed collocation."""
    if torch is None:  # pragma: no cover
        raise LossError("PyTorch is required")
    generator = torch.Generator().manual_seed(int(seed))
    count = int(points)
    t = float(case.t0) + (float(case.t_end) - float(case.t0)) * torch.rand(
        count, dtype=torch.float64, generator=generator
    )
    zeta = float(zeta_floor) + (1.0 - 2.0 * float(zeta_floor)) * torch.rand(
        count, dtype=torch.float64, generator=generator
    )
    r0 = torch.full_like(t, float(case.charge_radius_m))
    base = {
        "supplementary": True,
        "not_a_substitute_for_held_out_error": True,
        "points": count,
        "seed": int(seed),
        "time_range_s": [float(case.t0), float(case.t_end)],
        "zeta_range": [float(zeta_floor), 1.0 - float(zeta_floor)],
    }
    try:
        with torch.enable_grad():
            rs, ds = case.shock_tensors(t)
            contact = contact_net(
                t.reshape(-1, 1), r0.reshape(-1, 1),
                rs.reshape(-1, 1), ds.reshape(-1, 1),
                _closure_for(case), time_input=case.time_input,
                create_graph=False,
            )
            contact = _detach_contact(contact)
            geometry = build_geometry(
                contact.radius, contact.speed, rs, ds, zeta.reshape(-1, 1)
            )
            fields, derivatives = air_fields_with_derivatives(
                air_net, zeta, t, r0, _scales_for(case),
                create_graph=False, time_input=case.time_input,
            )
            result = pde_loss(
                fields=fields, derivatives=derivatives, geometry=geometry,
                case=case,
            )
    except (RuntimeError, ValueError) as error:
        return {
            **base,
            "available": False,
            "normalised": None,
            "reason": f"{type(error).__name__}: {error}",
            "note": (
                "the supplementary residual is unavailable at this checkpoint; "
                "the held-out error report above is unaffected"
            ),
        }
    return {
        **base,
        "available": True,
        "normalised": {
            "mass": result.parts.get("pde_mass_normalised"),
            "momentum": result.parts.get("pde_momentum_normalised"),
            "energy": result.parts.get("pde_energy_normalised"),
        },
        "note": (
            "independent fixed collocation using the existing mapped residual; "
            "reported only as supplementary diagnostics"
        ),
    }


def per_row_payload(report: Mapping[str, Any]) -> dict[str, np.ndarray]:
    payload = report.get("_per_row")
    if not isinstance(payload, Mapping):
        return {}
    return {
        key: np.asarray(value)
        for key, value in payload.items()
    }


__all__ = [
    "EVALUATION_PROTOCOLS",
    "EVALUATION_PROTOCOL_FIXED_BUDGET",
    "EVALUATION_PROTOCOL_SELECTED",
    "EVALUATION_RULE_VERSION",
    "EvaluationSettings",
    "aggregate_reports",
    "evaluate_batch",
    "pde_diagnostic",
    "per_row_payload",
    "report_coverage_status",
    "selection_from_report",
]
