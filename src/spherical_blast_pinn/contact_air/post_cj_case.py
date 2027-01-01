"""Build CaseData from the post-CJ local-Riemann precursor and ALE1D fields."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .air_shock_emergence import (
    AirShockEmergenceConfig,
    solve_air_shock_emergence,
)
from .data import (
    CaseData,
    CaseDataError,
    ContactLabelConfig,
    ShockDetectionConfig,
    _contact_tables,
    _separation_report,
    build_air_observations,
)
from .geometry import ContactIntervalTable, ShockTrajectory, build_initial_geometry
from .prelude import detect_shock_trajectory


def _contact_pressure(
    frames: list[Any],
    contact_low: np.ndarray,
    contact_up: np.ndarray,
) -> np.ndarray:
    pressure = np.full(len(frames), np.nan, dtype=np.float64)
    for index, frame in enumerate(frames):
        low = float(contact_low[index])
        up = float(contact_up[index])
        if not (np.isfinite(low) and np.isfinite(up) and up > low):
            continue
        middle = 0.5 * (low + up)
        cells = np.flatnonzero(
            (frame.r_left <= middle) & (middle <= frame.r_right)
        )
        if cells.size != 1:
            continue
        cell = int(cells[0])
        if bool(frame.valid_pressure[cell]):
            value = float(frame.pressure[cell])
            if np.isfinite(value) and value > 0.0:
                pressure[index] = value
    return pressure


def build_post_cj_case(
    source: Any,
    *,
    section: Mapping[str, Any],
    role: str,
    tolerances: Mapping[str, Any],
    contact_config: ContactLabelConfig | None = None,
    shock_config: ShockDetectionConfig | None = None,
    epsilon_s: float,
    source_meta: Mapping[str, Any] | None = None,
) -> CaseData:
    contact_config = contact_config or ContactLabelConfig()
    shock_config = shock_config or ShockDetectionConfig()
    config = AirShockEmergenceConfig.from_precursor_section(
        section["precursor"],
        charge_radius_m=float(source.charge_radius_m),
        epsilon_s=float(epsilon_s),
    )
    precursor = solve_air_shock_emergence(config)
    frames = list(source.frames)
    raw_times = np.asarray([frame.time_raw_s for frame in frames], dtype=np.float64)
    if raw_times.size < 2 or np.any(np.diff(raw_times) <= 0.0):
        raise CaseDataError("raw frame times must be finite and strictly increasing")

    low, up, contact_valid, reasons = _contact_tables(frames, contact_config)
    shock_radii, shock_valid, detections = detect_shock_trajectory(
        frames,
        contact_low=low,
        contact_up=up,
        contact_valid=contact_valid,
        ambient_pressure=float(precursor.config.air.pressure),
        pure_air_threshold=contact_config.pure_air_threshold,
        config=shock_config,
    )
    eligible = np.flatnonzero(
        contact_valid
        & shock_valid
        & (raw_times >= float(precursor.t0_s) - 1.0e-12)
    )
    if eligible.size == 0:
        raise CaseDataError(
            "no contact+shock frame exists after the CJ post-detonation time"
        )
    event = int(eligible[0])
    times_model = raw_times - raw_times[event] + float(precursor.t0_s)
    contact = ContactIntervalTable(
        case_id=source.case_id,
        times=times_model,
        low=low,
        up=up,
        valid=contact_valid,
        reasons=reasons,
    )
    shock = ShockTrajectory.from_arrays(
        case_id=source.case_id,
        times=times_model,
        radii=shock_radii,
        valid=shock_valid,
    )
    R0 = float(source.charge_radius_m)
    initial = build_initial_geometry(
        t0=float(precursor.t0_s),
        Rc0=float(precursor.contact_radius_m),
        Rs0=float(precursor.shock_radius_m),
        R_sep=R0,
        u_c_sep=float(precursor.surface_release_velocity_m_s),
        D_s_sep=float(precursor.shock_speed_m_s),
        shock=shock,
    )
    observations = build_air_observations(
        frames,
        times_model=times_model,
        contact=contact,
        shock=shock,
        contact_config=contact_config,
    )
    separation = _separation_report(
        frames,
        times_model=times_model,
        contact=contact,
        shock=shock,
        contact_config=contact_config,
        detections=detections,
    )
    contact_pressure = _contact_pressure(frames, low, up)
    closure_mask = (
        (np.arange(len(frames)) >= event)
        & np.isfinite(times_model)
        & np.isfinite(contact_pressure)
    )
    if np.count_nonzero(closure_mask) < 2:
        raise CaseDataError("fewer than two measured contact-pressure states")

    air = precursor.config.air
    jwl = precursor.config.jwl
    payload: dict[str, Any] = {
        "schema": "post-cj-local-riemann-case-v1",
        "model": "post_cj_local_jwl_rarefaction_exact_air_hugoniot",
        "epsilon_s": float(epsilon_s),
        "t0": float(precursor.t0_s),
        "Rc0": float(precursor.contact_radius_m),
        "Rs0": float(precursor.shock_radius_m),
        "rho_a_sep": float(precursor.density_kg_m3),
        "u_a_sep": float(precursor.velocity_m_s),
        "p_a_sep": float(precursor.pressure_pa),
        "e_a_sep": float(precursor.specific_energy_j_kg),
        "reference_radius_m": R0,
        "contact_velocity_m_s": float(precursor.surface_release_velocity_m_s),
        "shock_speed_m_s": float(precursor.shock_speed_m_s),
        "surface_pressure_pa": float(precursor.surface_pressure_pa),
        "gamma_air": float(air.gamma),
        "air_density": float(air.density),
        "air_pressure": float(air.pressure),
        "jwl": {
            "rho_tnt": float(jwl.rho_tnt),
            "A": float(jwl.A),
            "B": float(jwl.B),
            "C": float(jwl.C),
            "R1": float(jwl.R1),
            "R2": float(jwl.R2),
            "omega": float(jwl.omega),
        },
        "contact_pressure_time_s": times_model[closure_mask].tolist(),
        "contact_pressure_pa": contact_pressure[closure_mask].tolist(),
    }
    source_payload = {
        "data_entry": source.source,
        "synthetic": bool(source.source.get("synthetic", False)),
        "pressure_convention": "absolute pressure (Pa)",
        "event_frame": event,
        "event_raw_time_s": float(raw_times[event]),
        "model_time_offset_s": float(times_model[event] - raw_times[event]),
        "pre_event_frames": event,
        "used_frame_count": int(len(frames) - event),
        "contact_pressure_source": "midpoint of measured contact cell interval",
        **(dict(source_meta) if source_meta else {}),
    }
    return CaseData(
        case_id=str(source.case_id),
        role=str(role),
        charge_radius_m=R0,
        precursor=payload,
        contact=contact,
        shock=shock,
        initial=initial,
        observations=observations,
        t_end=float(times_model[-1]),
        tolerances=dict(tolerances),
        event_alignment={
            "mode": "first_resolved_post_cj_frame",
            "offset_s": source_payload["model_time_offset_s"],
            "event_frame": event,
            "event_raw_time_s": float(raw_times[event]),
        },
        contact_config=contact_config.as_dict(),
        shock_config=shock_config.as_dict(),
        source=source_payload,
        notes=[
            "frames before the first resolved post-CJ contact/shock frame are excluded",
            "contact pressure comes from the measured radial contact cell, not uniform-sphere JWL",
        ],
        separation=separation,
        raw_times_s=raw_times,
    )


__all__ = ["build_post_cj_case"]
