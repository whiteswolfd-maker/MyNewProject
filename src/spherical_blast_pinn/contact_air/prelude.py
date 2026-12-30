"""Data-side prelude for event-aligned spherical blast reconstruction.

The theoretical :mod:`precursor` supplies model initial values.  This module
does not use those values to discard earlier raw candidates.  It fits the
numerically smeared pressure profile on a pure-air radial run, locates the
sub-cell inflection, validates the jump, and identifies a strict
previous-unseparated -> current-separated event.  Model time is then aligned
to the event frame with one fixed offset.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class ShockDetectionConfig:
    relative_prominence: float = 8.0
    absolute_prominence_pa_per_m: float = 0.0
    transition_cells: int = 1
    min_cells_from_contact: int = 1
    min_pressure_jump_fraction: float = 1.0e-3
    require_ambient_outside: bool = False
    ambient_pressure_tolerance_fraction: float = 0.05
    geometry_tolerance_m: float = 1.0e-9
    position_tolerance_m: float = 1.0e-9
    smoothing: Any = None
    sample_subdivisions: int = 32
    local_half_window_cells: int = 3

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "ShockDetectionConfig":
        values = dict(payload or {})
        allowed = cls.__dataclass_fields__
        return cls(**{key: value for key, value in values.items() if key in allowed})


@dataclass
class ShockDetection:
    radius: float
    valid: bool
    status: str
    reasons: tuple[str, ...]
    candidate_radius: float
    peak_gradient: float
    prominence: float
    states: dict[str, Any] = field(default_factory=dict)
    rh: dict[str, Any] = field(default_factory=dict)
    run_bounds: tuple[int, int] | None = None
    tracked: bool = False
    outward_speed: float | None = None
    speed_status: str = "unresolved"

    def as_dict(self) -> dict[str, Any]:
        return {
            "radius_m": self.radius if math.isfinite(self.radius) else None,
            "valid": self.valid,
            "status": self.status,
            "reasons": list(self.reasons),
            "candidate_radius_m": self.candidate_radius
            if math.isfinite(self.candidate_radius)
            else None,
            "peak_gradient_pa_per_m": self.peak_gradient,
            "prominence_pa_per_m": self.prominence,
            "states": self.states,
            "rh_diagnostic": self.rh,
            "run_bounds": None if self.run_bounds is None else list(self.run_bounds),
            "tracked": self.tracked,
            "outward_speed_m_s": self.outward_speed,
            "speed_status": self.speed_status,
            "position_method": "subcell_max_numerical_negative_pressure_gradient",
        }


@dataclass(frozen=True)
class EventAlignment:
    event_frame: int
    event_time_raw_s: float
    offset_s: float
    t0_model_s: float
    t_separation_theoretical_s: float
    preceding_frame_confirmed: bool
    reasons: tuple[str, ...]
    event_rule: str = (
        "strict first transition from no resolved pure-air shocked layer to a "
        "resolved pure-air shocked layer"
    )

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_frame": self.event_frame,
            "event_time_raw_s": self.event_time_raw_s,
            "offset_s": self.offset_s,
            "t0_model_s": self.t0_model_s,
            "t_separation_theoretical_s": self.t_separation_theoretical_s,
            "preceding_frame_confirmed": self.preceding_frame_confirmed,
            "reasons": list(self.reasons),
            "time_convention": "t_model = t0 + (t_raw - t_event_raw)",
            "event_rule": self.event_rule,
        }


def _rh_diagnostic(
    rho_in: float,
    u_in: float,
    p_in: float,
    rho_out: float,
    u_out: float,
    p_out: float,
) -> dict[str, Any]:
    delta = rho_in - rho_out
    if abs(delta) <= 1.0e-6 * max(abs(rho_in), abs(rho_out), 1.0e-12):
        return {"status": "insufficient", "reason": "density jump unresolved"}
    ds = (rho_in * u_in - rho_out * u_out) / delta
    if not math.isfinite(ds) or ds <= 0.0:
        return {"status": "inconsistent", "reason": "non-positive mass shock speed"}
    p_ref = max(abs(p_in), abs(p_out), 1.0)
    momentum = (
        p_in + rho_in * (u_in - ds) ** 2 - p_out - rho_out * (u_out - ds) ** 2
    ) / p_ref
    gamma = 1.4
    h_in = gamma * p_in / ((gamma - 1.0) * rho_in)
    h_out = gamma * p_out / ((gamma - 1.0) * rho_out)
    total_in = h_in + 0.5 * (u_in - ds) ** 2
    total_out = h_out + 0.5 * (u_out - ds) ** 2
    energy = (total_in - total_out) / max(abs(total_in), abs(total_out), 1.0)
    return {
        "status": "computed_by_mass_from_measured_states",
        "Ds_from_mass_m_s": float(ds),
        "momentum_residual_normalised": float(momentum),
        "energy_residual_normalised": float(energy),
        "note": "diagnostic only; used for validation, not as a hidden label or fit input",
    }


def _invalid(reason: str) -> ShockDetection:
    return ShockDetection(
        radius=float("nan"),
        valid=False,
        status="not_detected",
        reasons=(reason,),
        candidate_radius=float("nan"),
        peak_gradient=float("nan"),
        prominence=float("nan"),
    )


def detect_frame_shock(
    frame: Any,
    *,
    contact_up: float,
    ambient_pressure: float,
    pure_air_threshold: float,
    config: ShockDetectionConfig,
) -> ShockDetection:
    """Fit pressure on the pure-air run and return its sub-cell inflection."""
    air = np.asarray(frame.alpha_air, dtype=float) >= float(pure_air_threshold)
    available = (
        air
        & np.asarray(frame.valid_pressure, dtype=bool)
        & np.isfinite(frame.pressure)
        & (np.asarray(frame.radius, dtype=float) > float(contact_up))
    )
    indexes = np.flatnonzero(available)
    if indexes.size < max(3, int(config.transition_cells) + 2):
        return _invalid("fewer than three valid pure-air pressure cells outside contact")
    # Use the contiguous pure-air run nearest the contact.  A spatial overlap or
    # gap terminates the run; no shock is fitted across a material/geometry gap.
    run = [int(indexes[0])]
    for index in indexes[1:]:
        left, right = run[-1], int(index)
        if right != left + 1:
            break
        gap = float(frame.r_left[right] - frame.r_right[left])
        if abs(gap) > max(float(config.geometry_tolerance_m), 1.0e-9):
            break
        run.append(right)
    run_array = np.asarray(run, dtype=np.int64)
    if run_array.size < 3:
        return _invalid("pure-air run has fewer than three geometrically adjacent cells")
    r = np.asarray(frame.radius[run_array], dtype=float)
    p = np.asarray(frame.pressure[run_array], dtype=float)
    if np.any(np.diff(r) <= 0.0) or np.any(p <= 0.0):
        return _invalid("pressure fit requires increasing radius and positive absolute pressure")
    if float(np.max(p)) <= ambient_pressure * (1.0 + config.min_pressure_jump_fraction):
        return _invalid("pure-air pressure does not exceed ambient above configured jump")

    # Locate a coarse gradient centre, then fit a monotone sigmoid across that
    # local smeared region.  Its inflection is the sub-cell shock estimate.
    discrete_g = -np.gradient(p, r)
    local_peak = int(np.argmax(discrete_g))
    half = max(1, int(config.local_half_window_cells))
    lo = max(0, local_peak - half)
    hi = min(r.size, local_peak + half + 2)
    rw, pw = r[lo:hi], p[lo:hi]
    if rw.size < 4:
        return _invalid("fewer than four cells in the local pressure-transition window")
    p_out0 = float(np.median(pw[-min(2, pw.size):]))
    p_in0 = float(np.max(pw))
    half_pressure = 0.5 * (p_in0 + p_out0)
    crossings = np.flatnonzero((pw[:-1] - half_pressure) * (pw[1:] - half_pressure) <= 0.0)
    if crossings.size:
        j = int(crossings[0])
        frac = (half_pressure - pw[j]) / (pw[j + 1] - pw[j]) if pw[j + 1] != pw[j] else 0.5
        r0 = float(rw[j] + frac * (rw[j + 1] - rw[j]))
    else:
        r0 = float(rw[local_peak - lo])
    dr = float(np.median(np.diff(rw)))
    w0 = max(dr * 0.5, 1.0e-8)
    scale = max(abs(p_in0 - p_out0), ambient_pressure, 1.0)

    def residual(theta: np.ndarray) -> np.ndarray:
        pin, pout, centre, width = theta
        model = pout + (pin - pout) / (1.0 + np.exp((rw - centre) / width))
        return (model - pw) / scale

    lower = np.array(
        [ambient_pressure * 1.01, ambient_pressure * 0.8, r[0] - dr, dr * 0.05]
    )
    upper = np.array(
        [
            max(p_in0 * 5.0, ambient_pressure * 10.0),
            ambient_pressure * 1.2,
            r[-1] + dr,
            dr * 5.0,
        ]
    )
    initial = np.array([max(p_in0, ambient_pressure * 1.01), p_out0, r0, w0])
    initial = np.minimum(np.maximum(initial, lower + np.finfo(float).eps), upper - np.finfo(float).eps)
    fit = least_squares(
        residual,
        x0=initial,
        bounds=(lower, upper),
        max_nfev=1000,
    )
    if not fit.success or not np.isfinite(fit.x).all():
        return _invalid("sub-cell sigmoid pressure fit did not converge")
    p_in_fit, p_out_fit, radius, width = (float(v) for v in fit.x)
    peak_gradient = (p_in_fit - p_out_fit) / (4.0 * width)
    radius = float(radius)
    if radius <= float(contact_up):
        return _invalid("fitted shock centre is not outside the contact interval")
    if peak_gradient <= float(config.absolute_prominence_pa_per_m):
        return _invalid("fitted pressure-gradient peak has insufficient absolute prominence")

    inner_index = int(np.searchsorted(r, radius, side="left") - 1)
    outer_index = int(np.searchsorted(r, radius, side="right"))
    inner_index = max(0, min(inner_index, run_array.size - 1))
    outer_index = max(0, min(outer_index, run_array.size - 1))
    if inner_index == outer_index:
        inner_index = max(0, inner_index - 1)
    inner_cell = int(run_array[inner_index])
    outer_cell = int(run_array[outer_index])
    p_in = float(frame.pressure[inner_cell])
    p_out = float(frame.pressure[outer_cell])
    if not p_in > p_out * (1.0 + config.min_pressure_jump_fraction):
        return _invalid("fitted centre does not separate high-inside and low-outside pressure")

    states: dict[str, Any] = {
        "inner_radius_m": float(frame.radius[inner_cell]),
        "outer_radius_m": float(frame.radius[outer_cell]),
        "p_inner_pa": p_in,
        "p_outer_pa": p_out,
        "density_inner_available": bool(frame.valid_density[inner_cell]),
        "velocity_available": bool(frame.valid_velocity[outer_cell]),
    }
    rh: dict[str, Any] = {"status": "insufficient"}
    if bool(frame.valid_density[inner_cell] and frame.valid_density[outer_cell]
            and frame.valid_velocity[inner_cell] and frame.valid_velocity[outer_cell]):
        states.update(
            {
                "rho_inner_kg_m3": float(frame.density[inner_cell]),
                "u_inner_m_s": float(frame.velocity[inner_cell]),
                "rho_outer_kg_m3": float(frame.density[outer_cell]),
                "u_outer_m_s": float(frame.velocity[outer_cell]),
            }
        )
        rh = _rh_diagnostic(
            float(frame.density[inner_cell]),
            float(frame.velocity[inner_cell]),
            p_in,
            float(frame.density[outer_cell]),
            float(frame.velocity[outer_cell]),
            p_out,
        )
    return ShockDetection(
        radius=radius,
        valid=True,
        status="detected",
        reasons=(),
        candidate_radius=radius,
        peak_gradient=peak_gradient,
        prominence=peak_gradient,
        states=states,
        rh=rh,
        run_bounds=(int(run_array[0]), int(run_array[-1])),
    )


def detect_shock_trajectory(
    frames: Sequence[Any],
    *,
    contact_low: np.ndarray,
    contact_up: np.ndarray,
    contact_valid: np.ndarray,
    ambient_pressure: float,
    pure_air_threshold: float,
    config: ShockDetectionConfig,
) -> tuple[np.ndarray, np.ndarray, list[ShockDetection]]:
    radii = np.full(len(frames), np.nan, dtype=float)
    valid = np.zeros(len(frames), dtype=bool)
    detections: list[ShockDetection] = []
    for index, frame in enumerate(frames):
        if not bool(contact_valid[index]):
            detections.append(_invalid("contact interval is not locatable"))
            continue
        detection = detect_frame_shock(
            frame,
            contact_up=float(contact_up[index]),
            ambient_pressure=ambient_pressure,
            pure_air_threshold=pure_air_threshold,
            config=config,
        )
        detections.append(detection)
        if detection.valid and detection.radius > float(contact_up[index]):
            radii[index] = detection.radius
            valid[index] = True
    # Positions are already sub-cell fitted.  Time smoothing is handled by the
    # model's PCHIP trajectory; here only an explicitly outward displacement is
    # assigned a speed.  No position is reconstructed by filling a gap.
    for index in range(1, len(frames)):
        if not (valid[index] and valid[index - 1]):
            continue
        dt = float(frames[index].time_raw_s - frames[index - 1].time_raw_s)
        delta = float(radii[index] - radii[index - 1])
        tolerance = float(config.position_tolerance_m)
        if abs(delta) <= tolerance:
            detections[index].tracked = True
            detections[index].speed_status = "plateau"
            continue
        if delta < 0.0:
            radii[index] = np.nan
            valid[index] = False
            detections[index].valid = False
            detections[index].speed_status = "inward"
            detections[index].reasons = ("fitted shock centre moved inward in raw time",)
            continue
        detections[index].tracked = True
        detections[index].outward_speed = delta / dt
        detections[index].speed_status = "outward"
    return radii, valid, detections


def align_event(
    *,
    times_s: Sequence[float],
    contact_up: Sequence[float],
    contact_valid: Sequence[bool],
    shock_radius: Sequence[float],
    shock_valid: Sequence[bool],
    t_separation: float,
    t0: float,
    min_pure_air_cells: int,
    pure_air_counts: Sequence[int],
    allow_first_frame: bool = False,
) -> EventAlignment:
    times = np.asarray(times_s, dtype=float)
    up = np.asarray(contact_up, dtype=float)
    cv = np.asarray(contact_valid, dtype=bool)
    shock = np.asarray(shock_radius, dtype=float)
    sv = np.asarray(shock_valid, dtype=bool)
    counts = np.asarray(pure_air_counts, dtype=int)
    if not (times.ndim == up.ndim == cv.ndim == shock.ndim == sv.ndim == counts.ndim == 1):
        raise ValueError("event arrays must be one-dimensional")
    if not (times.size == up.size == cv.size == shock.size == sv.size == counts.size):
        raise ValueError("event arrays must have equal lengths")
    has_air = cv & sv & np.isfinite(shock) & (shock > up)
    has_air &= counts >= int(min_pure_air_cells)
    if times.size and has_air[0] and allow_first_frame:
        return EventAlignment(
            event_frame=0,
            event_time_raw_s=float(times[0]),
            offset_s=float(t0) - float(times[0]),
            t0_model_s=float(t0),
            t_separation_theoretical_s=float(t_separation),
            preceding_frame_confirmed=False,
            reasons=(
                "source declares that separation already exists at its first frame",
                "no earlier frame is available to bracket onset",
                "first frame is aligned to model t0 with a fixed offset",
            ),
        )
    for index in range(1, times.size):
        if has_air[index] and not has_air[index - 1]:
            if not cv[index - 1]:
                # The previous frame must at least be comparable through the
                # contact label.  A missing shock result is allowed: it means
                # that no complete contact-shock air layer could be read.
                raise ValueError(
                    "the frame before the first candidate must be a valid "
                    "unseparated contact frame; the previous contact could not be read"
                )
            event = index
            return EventAlignment(
                event_frame=event,
                event_time_raw_s=float(times[event]),
                offset_s=float(t0) - float(times[event]),
                t0_model_s=float(t0),
                t_separation_theoretical_s=float(t_separation),
                preceding_frame_confirmed=True,
                reasons=(
                    "previous valid frame had no resolved pure-air shocked layer",
                    "current frame is the first with a resolved pure-air shocked layer",
                    "raw event time is aligned to model t0 without filtering by t_sep",
                ),
            event_rule=(
                "strict first transition from no resolved pure-air shocked layer "
                "to a resolved pure-air shocked layer; raw clock is not filtered "
                "by the theoretical absolute t_sep"
            ),
            )
    raise ValueError(
        "no confirmed previous-unseparated -> current-separated event was found"
    )

