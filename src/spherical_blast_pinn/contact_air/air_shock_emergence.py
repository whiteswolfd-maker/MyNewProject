"""Post-CJ transmitted-shock state at the charge surface.

The detonation is already complete at the CJ state.  No reaction model is
solved here.  At the charge/air interface, the local JWL isentropic
rarefaction is matched in pressure and normal velocity to the exact
Rankine-Hugoniot state of air.  The resulting surface state is a local
characteristic state; it is not a single relative volume assigned to the
whole product sphere.

A small positive time separates the material contact from the transmitted
shock before the state is used as a numerical initial condition.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from .precursor import AirState, DetonationState, JWLParameters


class AirShockEmergenceError(ValueError):
    """The post-CJ surface state is invalid or cannot be closed."""


@dataclass(frozen=True)
class AirShockEmergenceConfig:
    charge_radius_m: float
    epsilon_s: float
    jwl: JWLParameters
    detonation: DetonationState
    air: AirState
    integration_limit: int = 200
    v_max: float = 100.0
    root_tolerance: float = 1.0e-12

    def __post_init__(self) -> None:
        if (
            not math.isfinite(float(self.charge_radius_m))
            or self.charge_radius_m <= 0.0
        ):
            raise ValueError("charge_radius_m must be finite and positive")
        if not math.isfinite(float(self.epsilon_s)) or self.epsilon_s <= 0.0:
            raise ValueError("epsilon_s must be finite and positive")
        if int(self.integration_limit) <= 0:
            raise ValueError("integration_limit must be positive")
        if not math.isfinite(float(self.v_max)) or self.v_max <= 1.0:
            raise ValueError("v_max must be finite and greater than one")
        if (
            not math.isfinite(float(self.root_tolerance))
            or self.root_tolerance <= 0.0
        ):
            raise ValueError("root_tolerance must be finite and positive")
        if (
            self.jwl.C is None
            or not math.isfinite(float(self.jwl.C))
            or self.jwl.C <= 0.0
        ):
            raise ValueError(
                "post-CJ shock emergence requires an explicit positive JWL C"
            )

    @classmethod
    def from_precursor_section(
        cls,
        precursor: Mapping[str, Any],
        *,
        charge_radius_m: float,
        epsilon_s: float,
    ) -> "AirShockEmergenceConfig":
        air = dict(precursor["air"])
        detonation = dict(precursor["detonation"])
        return cls(
            charge_radius_m=float(charge_radius_m),
            epsilon_s=float(epsilon_s),
            jwl=JWLParameters.from_mapping(precursor["jwl"]),
            detonation=DetonationState(
                velocity=float(detonation["velocity"]),
                cj_density=float(detonation["cj_density"]),
                cj_pressure=float(detonation["cj_pressure"]),
            ),
            air=AirState(
                density=float(air["density"]),
                pressure=float(air["pressure"]),
                gamma=float(air["gamma"]),
            ),
            integration_limit=int(precursor.get("integration_limit", 200)),
            v_max=float(precursor.get("v_max", 100.0)),
            root_tolerance=float(precursor.get("root_tolerance", 1.0e-12)),
        )


@dataclass(frozen=True)
class AirShockState:
    mach: float
    shock_speed_m_s: float
    velocity_m_s: float
    pressure_pa: float
    density_kg_m3: float

    def as_dict(self) -> dict[str, float]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class AirShockEmergenceResult:
    config: AirShockEmergenceConfig
    t_surface_s: float
    t0_s: float
    V_cj: float
    C: float
    surface_relative_volume: float
    surface_pressure_pa: float
    surface_product_density_kg_m3: float
    surface_release_velocity_m_s: float
    mach: float
    shock_speed_m_s: float
    velocity_m_s: float
    pressure_pa: float
    density_kg_m3: float
    specific_energy_j_kg: float
    contact_radius_m: float
    shock_radius_m: float
    air_layer_thickness_m: float
    jwl_pressure_at_contact_pa: float
    jwl_pressure_mismatch_pa: float
    velocity_mismatch_m_s: float

    def initial_fields(self) -> dict[str, float]:
        """Return the uniform shocked-air layer at the local initial state."""
        return {
            "time_s": self.t0_s,
            "rho_kg_m3": self.density_kg_m3,
            "u_m_s": self.velocity_m_s,
            "p_pa": self.pressure_pa,
            "contact_radius_m": self.contact_radius_m,
            "shock_radius_m": self.shock_radius_m,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": "post_cj_local_jwl_rarefaction_exact_air_hugoniot",
            "uses_global_uniform_product_volume": False,
            "t_surface_s": self.t_surface_s,
            "t_surface_rule": "R0 / D_CJ; constant-CJ-velocity clock approximation",
            "epsilon_s": self.config.epsilon_s,
            "t0_s": self.t0_s,
            "V_cj": self.V_cj,
            "C": self.C,
            "surface_relative_volume": self.surface_relative_volume,
            "surface_pressure_pa": self.surface_pressure_pa,
            "surface_product_density_kg_m3": (
                self.surface_product_density_kg_m3
            ),
            "surface_release_velocity_m_s": (
                self.surface_release_velocity_m_s
            ),
            "mach": self.mach,
            "shock_speed_m_s": self.shock_speed_m_s,
            "velocity_m_s": self.velocity_m_s,
            "pressure_pa": self.pressure_pa,
            "density_kg_m3": self.density_kg_m3,
            "specific_energy_j_kg": self.specific_energy_j_kg,
            "contact_radius_m": self.contact_radius_m,
            "shock_radius_m": self.shock_radius_m,
            "air_layer_thickness_m": self.air_layer_thickness_m,
            "jwl_pressure_at_contact_pa": self.jwl_pressure_at_contact_pa,
            "jwl_pressure_mismatch_pa": self.jwl_pressure_mismatch_pa,
            "velocity_mismatch_m_s": self.velocity_mismatch_m_s,
            "provenance": {
                "product_release": (
                    "JWL isentropic centered rarefaction starting at the CJ "
                    "state; V* belongs only to the surface characteristic"
                ),
                "air_shock": (
                    "exact normal Rankine-Hugoniot jump for a calorically "
                    "perfect gas with constant gamma"
                ),
                "interface_closure": (
                    "local pressure and normal-velocity continuity at the "
                    "product/air material interface"
                ),
                "surface_clock": (
                    "constant D_CJ propagation from the centre to the outer "
                    "charge radius; reaction kinetics and curvature are not "
                    "solved"
                ),
                "epsilon": (
                    "small positive separation time supplied by configuration; "
                    "the thermodynamic surface state does not depend on it"
                ),
            },
        }


def _validate_detonation_state(
    jwl: JWLParameters, detonation: DetonationState
) -> None:
    for name in ("velocity", "cj_density", "cj_pressure"):
        value = float(getattr(detonation, name))
        if not math.isfinite(value) or value <= 0.0:
            raise AirShockEmergenceError(
                f"detonation {name} must be finite and positive"
            )


def _jwl_pressure(V: float, jwl: JWLParameters) -> float:
    if jwl.C is None:
        raise AirShockEmergenceError("JWL C is required")
    return (
        jwl.A * math.exp(-jwl.R1 * V)
        + jwl.B * math.exp(-jwl.R2 * V)
        + jwl.C / V ** (1.0 + jwl.omega)
    )


def _jwl_dp_dV(V: float, jwl: JWLParameters) -> float:
    if jwl.C is None:
        raise AirShockEmergenceError("JWL C is required")
    return (
        -jwl.A * jwl.R1 * math.exp(-jwl.R1 * V)
        - jwl.B * jwl.R2 * math.exp(-jwl.R2 * V)
        - (1.0 + jwl.omega) * jwl.C / V ** (2.0 + jwl.omega)
    )


def _jwl_sound_speed(V: float, jwl: JWLParameters) -> float:
    squared = -V * V * _jwl_dp_dV(V, jwl) / jwl.rho_tnt
    if not math.isfinite(squared) or squared <= 0.0:
        raise AirShockEmergenceError(
            f"JWL sound-speed squared is not positive at V={V!r}"
        )
    return math.sqrt(squared)


def exact_air_shock_state(mach: float, air: AirState) -> AirShockState:
    """Return the exact normal-shock state for a specified Mach number."""
    M = float(mach)
    if not math.isfinite(M) or M <= 1.0:
        raise AirShockEmergenceError("air-shock Mach number must be finite and > 1")
    gamma = float(air.gamma)
    c_inf = math.sqrt(gamma * float(air.pressure) / float(air.density))
    pressure = float(air.pressure) * (
        1.0 + 2.0 * gamma / (gamma + 1.0) * (M * M - 1.0)
    )
    density = float(air.density) * (gamma + 1.0) * M * M / (
        (gamma - 1.0) * M * M + 2.0
    )
    velocity = 2.0 * c_inf / (gamma + 1.0) * (M * M - 1.0) / M
    speed = M * c_inf
    values = (speed, velocity, pressure, density)
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise AirShockEmergenceError("Rankine-Hugoniot state is non-physical")
    return AirShockState(
        mach=M,
        shock_speed_m_s=speed,
        velocity_m_s=velocity,
        pressure_pa=pressure,
        density_kg_m3=density,
    )


def air_shock_state_from_pressure(
    pressure_pa: float, air: AirState
) -> AirShockState:
    """Invert the exact ideal-gas Hugoniot for the shock Mach number."""
    pressure = float(pressure_pa)
    if not math.isfinite(pressure) or pressure <= float(air.pressure):
        raise AirShockEmergenceError(
            f"shock pressure {pressure_pa!r} is not above ambient {air.pressure!r}"
        )
    gamma = float(air.gamma)
    mach_squared = 1.0 + (
        pressure / float(air.pressure) - 1.0
    ) * (gamma + 1.0) / (2.0 * gamma)
    if not math.isfinite(mach_squared) or mach_squared <= 1.0:
        raise AirShockEmergenceError("pressure ratio does not define a shock")
    return exact_air_shock_state(math.sqrt(mach_squared), air)


def _solve_cj_state(
    config: AirShockEmergenceConfig,
) -> tuple[float, float, float, float]:
    jwl = config.jwl
    detonation = config.detonation
    _validate_detonation_state(jwl, detonation)
    V_cj = jwl.rho_tnt / detonation.cj_density
    if not 0.0 < V_cj < 1.0:
        raise AirShockEmergenceError(
            "V_cj = rho_TNT / rho_CJ must lie in (0, 1)"
        )
    C = float(jwl.C)
    pressure = _jwl_pressure(V_cj, jwl)
    tolerance = 1.0e-6 * detonation.cj_pressure
    if abs(pressure - detonation.cj_pressure) > tolerance:
        raise AirShockEmergenceError(
            f"JWL pressure at V_cj is {pressure!r} Pa, configured CJ pressure "
            f"is {detonation.cj_pressure!r} Pa"
        )
    velocity = detonation.velocity * (1.0 - jwl.rho_tnt / detonation.cj_density)
    sound_speed = _jwl_sound_speed(V_cj, jwl)
    if not (velocity > 0.0 and sound_speed > 0.0):
        raise AirShockEmergenceError("CJ particle or sound speed is non-positive")
    return V_cj, C, velocity, sound_speed


def solve_air_shock_emergence(
    config: AirShockEmergenceConfig,
) -> AirShockEmergenceResult:
    """Solve the post-CJ local JWL/air Riemann state and advance by epsilon."""
    jwl = config.jwl
    detonation = config.detonation
    air = config.air
    V_cj, C, u_cj, _ = _solve_cj_state(config)

    def release_velocity(V: float) -> float:
        integral, _ = quad(
            lambda eta: _jwl_sound_speed(eta, jwl) / eta,
            V_cj,
            V,
            epsabs=1.0e-10,
            epsrel=1.0e-10,
            limit=config.integration_limit,
        )
        return u_cj + float(integral)

    def mismatch(V: float) -> float:
        pressure = _jwl_pressure(V, jwl)
        shock = air_shock_state_from_pressure(pressure, air)
        return release_velocity(V) - shock.velocity_m_s

    lower = V_cj * (1.0 + 1.0e-9)
    samples = np.geomspace(lower, float(config.v_max), 800)
    valid = [
        float(V)
        for V in samples
        if _jwl_pressure(float(V), jwl) > float(air.pressure)
    ]
    if len(valid) < 2:
        raise AirShockEmergenceError(
            "no admissible JWL release interval above ambient air pressure"
        )
    values = [mismatch(V) for V in valid]
    bracket: tuple[float, float] | None = None
    for left, right, f_left, f_right in zip(
        valid[:-1], valid[1:], values[:-1], values[1:]
    ):
        if f_left == 0.0:
            bracket = (left, left)
            break
        if f_left * f_right < 0.0:
            bracket = (left, right)
            break
    if bracket is None:
        raise AirShockEmergenceError(
            "JWL release velocity does not match the exact air Hugoniot "
            f"on V in ({V_cj!r}, {valid[-1]!r}]"
        )
    if bracket[0] == bracket[1]:
        V_surface = bracket[0]
    else:
        V_surface = float(
            brentq(
                mismatch,
                bracket[0],
                bracket[1],
                xtol=config.root_tolerance,
                rtol=4.0 * np.finfo(float).eps,
                maxiter=200,
            )
        )

    pressure = _jwl_pressure(V_surface, jwl)
    shock = air_shock_state_from_pressure(pressure, air)
    product_velocity = release_velocity(V_surface)
    pressure_mismatch = pressure - shock.pressure_pa
    velocity_mismatch = product_velocity - shock.velocity_m_s
    velocity_scale = max(abs(product_velocity), abs(shock.velocity_m_s), 1.0)
    if abs(velocity_mismatch) > 1.0e-8 * velocity_scale:
        raise AirShockEmergenceError(
            "surface pressure/velocity matching did not converge"
        )

    specific_energy = pressure / ((float(air.gamma) - 1.0) * shock.density_kg_m3)
    R0 = float(config.charge_radius_m)
    epsilon = float(config.epsilon_s)
    t_surface = R0 / float(detonation.velocity)
    t0 = t_surface + epsilon
    contact_radius = R0 + shock.velocity_m_s * epsilon
    shock_radius = R0 + shock.shock_speed_m_s * epsilon
    thickness = shock_radius - contact_radius
    if not (
        shock.shock_speed_m_s > shock.velocity_m_s
        and contact_radius > R0
        and shock_radius > contact_radius
        and thickness > 0.0
    ):
        raise AirShockEmergenceError(
            "epsilon does not produce a positive contact-to-shock layer"
        )

    return AirShockEmergenceResult(
        config=config,
        t_surface_s=t_surface,
        t0_s=t0,
        V_cj=V_cj,
        C=C,
        surface_relative_volume=V_surface,
        surface_pressure_pa=pressure,
        surface_product_density_kg_m3=jwl.rho_tnt / V_surface,
        surface_release_velocity_m_s=product_velocity,
        mach=shock.mach,
        shock_speed_m_s=shock.shock_speed_m_s,
        velocity_m_s=shock.velocity_m_s,
        pressure_pa=shock.pressure_pa,
        density_kg_m3=shock.density_kg_m3,
        specific_energy_j_kg=specific_energy,
        contact_radius_m=contact_radius,
        shock_radius_m=shock_radius,
        air_layer_thickness_m=thickness,
        jwl_pressure_at_contact_pa=pressure,
        jwl_pressure_mismatch_pa=pressure_mismatch,
        velocity_mismatch_m_s=velocity_mismatch,
    )


__all__ = [
    "AirShockEmergenceConfig",
    "AirShockEmergenceError",
    "AirShockEmergenceResult",
    "AirShockState",
    "air_shock_state_from_pressure",
    "exact_air_shock_state",
    "solve_air_shock_emergence",
]
