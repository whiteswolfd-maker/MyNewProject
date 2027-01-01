"""Small deterministic fixtures shared by tests and the smoke command.

These values are engineering defaults for the ContactNet/AirNet *fixture*.
They are not a claim that the TNT material card or the Yue-thesis parameters
have been validated.  Real runs must supply their own material/deck values.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .air_shock_emergence import (
    AirShockEmergenceConfig, AirShockEmergenceResult, solve_air_shock_emergence,
)
from .data import CaseData, ContactLabelConfig, synthetic_case
from .prelude import ShockDetectionConfig


def fixture_section() -> dict[str, Any]:
    config = Path(__file__).resolve().parents[3] / "configs/contact_air/base.yaml"
    return yaml.safe_load(config.read_text(encoding="utf-8"))["contact_air"]



DEFAULT_TOLERANCES: dict[str, Any] = {
    "ambient_pressure_pa": 101320.0,
    "ambient_density_kg_m3": 1.225,
}

DEFAULT_CONTACT = ContactLabelConfig()
DEFAULT_SHOCK = ShockDetectionConfig(
    relative_prominence=4.0, min_cells_from_contact=1,
    min_pressure_jump_fraction=1.0e-2,
)


def default_precursor(charge_radius_m: float = 0.05) -> AirShockEmergenceResult:
    section = fixture_section()
    return solve_air_shock_emergence(AirShockEmergenceConfig.from_precursor_section(
        section["precursor"], charge_radius_m=charge_radius_m,
        epsilon_s=section["post_cj_precursor"]["epsilon_s"],
    ))


def fixture_fields() -> dict[str, Any]:
    """Inputs for isolated network tests with an artificial constant time series."""
    result = default_precursor()
    return {
        "rho_a_sep": result.density_kg_m3,
        "p_a_sep": result.pressure_pa,
        "u_a_sep": result.velocity_m_s,
        "e_a_sep": result.specific_energy_j_kg,
        "gamma_air": result.config.air.gamma,
        "contact_pressure_time_s": [-1.0, 3.0],
        "contact_pressure_pa": [result.pressure_pa, result.pressure_pa],
    }


def synthetic_case_for(
    charge_radius_m: float = 0.05, *, case_id: str | None = None,
    role: str = "train", n_frames: int = 21, n_radial: int = 2400,
) -> CaseData:
    precursor = default_precursor(charge_radius_m)
    return synthetic_case(
        case_id=case_id or f"synthetic_{charge_radius_m:.3f}",
        charge_radius_m=charge_radius_m, precursor=precursor, role=role,
        n_frames=n_frames, n_radial=n_radial, tolerances=DEFAULT_TOLERANCES,
        contact_config=DEFAULT_CONTACT, shock_config=DEFAULT_SHOCK,
    )


__all__ = [
    "DEFAULT_CONTACT",
    "fixture_fields",
    "fixture_section",
    "DEFAULT_SHOCK",
    "DEFAULT_TOLERANCES",
    "default_precursor",
    "synthetic_case_for",
]
