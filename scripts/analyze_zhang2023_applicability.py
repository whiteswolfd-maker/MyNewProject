"""Audit whether Zhang et al. (2023) can be evaluated for the current R5 case.

The paper publishes the functional form of an empirical free-field blast model
but not the fitted coefficients for its 22 scaled-distance correlations.  This
script therefore does not invent a surrogate model.  It records the hard
domain and physics checks that can be established from the publication and
the current Yue-TNT R5 simulation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DOI = "10.11883/bzycj-2023-0004"
Z_FIT_MIN = 0.1
Z_FIT_MAX = 10.0
Z_NEARFIELD_LIMIT = 0.7
Z_FULL_SEPARATION = 0.84
REFERENCE_Z = (0.1, 0.17, 0.57, 0.7, 0.84, 1.0, 1.3)

PUBLISHED_MODEL = {
    "citation": (
        "张云峰, 陈博, 魏欣, 等. 空气自由场爆炸冲击波数值建模及应用. "
        "爆炸与冲击, 2023, 43(11): 114202."
    ),
    "doi": DOI,
    "target": "free-field spherical TNT blast pressure, density and particle velocity",
    "fit_variables": 22,
    "scaled_distance_definition": "Z = R / W^(1/3), m/kg^(1/3)",
    "fit_domain": [Z_FIT_MIN, Z_FIT_MAX],
    "reported_nearfield_until_z": Z_NEARFIELD_LIMIT,
    "reported_full_separation_about_z": Z_FULL_SEPARATION,
    "reference_material": {
        "rho_tnt_kg_m3": 1630.0,
        "E0_GPa": 7.0,
        "A_GPa": 373.8,
        "B_GPa": 3.75,
        "R1": 4.15,
        "R2": 0.9,
        "omega": 0.35,
        "rho_air_kg_m3": 1.225,
        "p_air_Pa": 101332.0,
        "gamma_air": 1.4,
        "cells_per_charge_radius": 527,
    },
}


def _positive_finite(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return number


def charge_mass_from_sphere(radius_m: float, rho_tnt_kg_m3: float) -> float:
    radius = _positive_finite("radius_m", radius_m)
    density = _positive_finite("rho_tnt_kg_m3", rho_tnt_kg_m3)
    return (4.0 / 3.0) * math.pi * radius**3 * density


def scaled_distance(radius_m: float, charge_mass_kg: float) -> float:
    radius = _positive_finite("radius_m", radius_m)
    mass = _positive_finite("charge_mass_kg", charge_mass_kg)
    return radius / mass ** (1.0 / 3.0)


def classify_scaled_distance(z: float) -> str:
    value = _positive_finite("scaled_distance", z)
    if value < Z_FIT_MIN:
        return "outside_fit_domain_below_z_min"
    if value > Z_FIT_MAX:
        return "outside_fit_domain_above_z_max"
    if value < Z_NEARFIELD_LIMIT:
        return "nearfield_products_not_fully_separated"
    if value < Z_FULL_SEPARATION:
        return "transition_to_full_separation"
    return "at_or_beyond_reported_full_separation"


def first_crossing(
    times_s: Sequence[float], radii_m: Sequence[float], target_radius_m: float
) -> dict[str, float | int] | None:
    times = np.asarray(times_s, dtype=np.float64)
    radii = np.asarray(radii_m, dtype=np.float64)
    if times.ndim != 1 or radii.ndim != 1 or times.size != radii.size:
        raise ValueError("times_s and radii_m must be equal-length 1-D arrays")
    target = _positive_finite("target_radius_m", target_radius_m)
    hits = np.flatnonzero(np.isfinite(radii) & (radii >= target))
    if hits.size == 0:
        return None
    index = int(hits[0])
    time = float(times[index])
    if not math.isfinite(time):
        raise ValueError(f"first crossing frame {index} has non-finite time")
    return {"frame": index, "time_s": time}


def _radius_plane(
    z: float, times_s: Sequence[float], radii_m: Sequence[float], mass_cube_root: float
) -> dict[str, Any]:
    radius = float(z) * mass_cube_root
    return {
        "z_m_kg_minus_1_3": float(z),
        "radius_m": radius,
        "model_status": classify_scaled_distance(z),
        "current_shock_first_crossing": first_crossing(times_s, radii_m, radius),
    }


def build_trial_report(
    *,
    charge_radius_m: float,
    rho_tnt_kg_m3: float,
    event_time_s: float,
    contact_low_m: float,
    contact_up_m: float,
    shock_radius_m: float,
    theory_rc0_m: float,
    theory_rs0_m: float,
    frame_times_s: Sequence[float],
    shock_radii_m: Sequence[float],
) -> dict[str, Any]:
    r0 = _positive_finite("charge_radius_m", charge_radius_m)
    rho = _positive_finite("rho_tnt_kg_m3", rho_tnt_kg_m3)
    mass = charge_mass_from_sphere(r0, rho)
    mass_cube_root = mass ** (1.0 / 3.0)
    fitted_lower_radius = Z_FIT_MIN * mass_cube_root
    event_z = scaled_distance(shock_radius_m, mass)
    event_status = classify_scaled_distance(event_z)
    lower_contact_z = scaled_distance(contact_low_m, mass)
    upper_contact_z = scaled_distance(contact_up_m, mass)
    theory_rc_z = scaled_distance(theory_rc0_m, mass)
    theory_rs_z = scaled_distance(theory_rs0_m, mass)
    shock_shortfall = fitted_lower_radius - float(shock_radius_m)

    reasons = ["twenty_two_fitted_coefficient_sets_not_published"]
    if event_status == "outside_fit_domain_below_z_min":
        reasons.append("strict_event_below_fitted_scaled_distance_domain")
    reasons.extend(
        [
            "model_has_no_explicit_contact_trajectory_or_jwl_closure",
            "nearfield_waveform_explicitly_disclaimed_by_authors",
            "zhang_and_yue_material_cards_differ",
        ]
    )

    return {
        "model": PUBLISHED_MODEL,
        "coefficients": {
            "publicly_available": False,
            "can_generate_published_time_histories": False,
        },
        "case": {
            "charge_radius_m": r0,
            "rho_tnt_kg_m3": rho,
            "charge_mass_kg": mass,
            "mass_cube_root_kg_1_3": mass_cube_root,
            "charge_surface_scaled_distance": scaled_distance(r0, mass),
            "current_radial_cell_m": 0.001,
            "current_cells_per_charge_radius": 5.0,
            "published_cells_per_charge_radius": 527.0,
            "resolution_ratio_published_over_current": 527.0 / 5.0,
            "fitted_domain_lower_radius_m": fitted_lower_radius,
            "fitted_domain_upper_radius_m": Z_FIT_MAX * mass_cube_root,
            "reported_full_separation_radius_m": Z_FULL_SEPARATION * mass_cube_root,
        },
        "strict_event": {
            "raw_time_s": float(event_time_s),
            "contact_interval_m": [float(contact_low_m), float(contact_up_m)],
            "contact_scaled_distance_interval": [lower_contact_z, upper_contact_z],
            "contact_statuses": [
                classify_scaled_distance(lower_contact_z),
                classify_scaled_distance(upper_contact_z),
            ],
            "shock_radius_m": float(shock_radius_m),
            "shock_scaled_distance": event_z,
            "status": event_status,
            "fitted_domain_lower_radius_m": fitted_lower_radius,
            "shock_below_fitted_domain_lower_radius_m": shock_shortfall,
        },
        "theory_event": {
            "contact": {
                "radius_m": float(theory_rc0_m),
                "scaled_distance": theory_rc_z,
                "status": classify_scaled_distance(theory_rc_z),
            },
            "shock": {
                "radius_m": float(theory_rs0_m),
                "scaled_distance": theory_rs_z,
                "status": classify_scaled_distance(theory_rs_z),
            },
        },
        "reference_planes": [
            _radius_plane(z, frame_times_s, shock_radii_m, mass_cube_root)
            for z in REFERENCE_Z
        ],
        "material_card_comparison": {
            "same_E0": False,
            "same_B": False,
            "same_air_density": False,
            "same_ambient_pressure": False,
            "zhang_E0_GPa": 7.0,
            "yue_derived_LS_DYNA_E0_GPa": 5.209765,
            "zhang_B_GPa": 3.75,
            "yue_B_GPa": 3.747,
            "zhang_rho_air_kg_m3": 1.225,
            "yue_rho_air_kg_m3": 1.10502,
            "zhang_p_air_Pa": 101332.0,
            "yue_p_air_Pa": 101320.0,
        },
        "verdict": {
            "can_evaluate_from_public_paper": False,
            "can_replace_yue_precursor": False,
        },
        "reasons": reasons,
    }


def _trajectory_from_standard(source: Path, config_path: Path) -> tuple[np.ndarray, np.ndarray]:
    import yaml

    from spherical_blast_pinn.contact_air.one_d import (
        contact_interval_from_fractions,
        read_standard_1d,
    )
    from spherical_blast_pinn.contact_air.prelude import (
        ShockDetectionConfig,
        detect_shock_trajectory,
    )

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["contact_air"]
    case = read_standard_1d(source)
    frames = case.frames
    low = np.full(len(frames), np.nan, dtype=np.float64)
    up = np.full(len(frames), np.nan, dtype=np.float64)
    valid = np.zeros(len(frames), dtype=bool)
    contact_cfg = config["contact_interval"]
    for index, frame in enumerate(frames):
        low[index], up[index], valid[index], _ = contact_interval_from_fractions(
            frame,
            pure_product_threshold=float(contact_cfg["pure_product_threshold"]),
            pure_air_threshold=float(contact_cfg["pure_air_threshold"]),
        )
    shock_cfg = config["shock_detection"]
    shock_config = ShockDetectionConfig(
        **{
            key: value
            for key, value in shock_cfg.items()
            if key
            in {
                "absolute_prominence_pa_per_m",
                "ambient_pressure_tolerance_fraction",
                "geometry_tolerance_m",
                "min_cells_from_contact",
                "min_pressure_jump_fraction",
                "position_tolerance_m",
                "relative_prominence",
                "require_ambient_outside",
                "smoothing",
                "transition_cells",
            }
        }
    )
    radii, _, _ = detect_shock_trajectory(
        frames,
        contact_low=low,
        contact_up=up,
        contact_valid=valid,
        ambient_pressure=float(config["precursor"]["air"]["pressure"]),
        pure_air_threshold=float(contact_cfg["pure_air_threshold"]),
        config=shock_config,
    )
    times = np.asarray([frame.time_raw_s for frame in frames], dtype=np.float64)
    return times, np.asarray(radii, dtype=np.float64)


def main(argv: Sequence[str] | None = None) -> int:
    repo = REPO_ROOT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source",
        type=Path,
        default=repo / "outputs/yue_tnt_r5/standard/yue_tnt_r5_standard_1d.npz",
    )
    parser.add_argument(
        "--prelude-diagnostic",
        type=Path,
        default=repo / "outputs/yue_tnt_r5/prelude_diagnostic.json",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=repo / "configs/contact_air/air2d_r5_joint.yaml",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=repo / "outputs/yue_tnt_r5/zhang2023_applicability.json",
    )
    args = parser.parse_args(argv)

    import yaml

    diagnostic = json.loads(args.prelude_diagnostic.read_text(encoding="utf-8"))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))["contact_air"]
    case = config["cases"][0]
    event = diagnostic["event_frame"]
    theory = diagnostic["theory"]
    frame_times_s, shock_radii_m = _trajectory_from_standard(args.source, args.config)
    report = build_trial_report(
        charge_radius_m=float(case["charge_radius_m"]),
        rho_tnt_kg_m3=float(config["precursor"]["jwl"]["rho_tnt"]),
        event_time_s=float(event["raw_time_us"]) * 1.0e-6,
        contact_low_m=float(event["contact_low_m"]),
        contact_up_m=float(event["contact_up_m"]),
        shock_radius_m=float(event["fitted_shock_radius_m"]),
        theory_rc0_m=float(theory["Rc0_m"]),
        theory_rs0_m=float(theory["Rs0_m"]),
        frame_times_s=frame_times_s,
        shock_radii_m=shock_radii_m,
    )
    report["inputs"] = {
        "source": str(args.source.resolve()),
        "prelude_diagnostic": str(args.prelude_diagnostic.resolve()),
        "config": str(args.config.resolve()),
        "frame_count": int(frame_times_s.size),
        "finite_shock_frame_count": int(np.sum(np.isfinite(shock_radii_m))),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
