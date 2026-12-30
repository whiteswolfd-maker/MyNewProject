"""Acceptance against Yue Junzheng (2017), Tables 4.1 and 4.3."""

from __future__ import annotations

import math

import pytest

from spherical_blast_pinn.contact_air.precursor import (
    PrecursorConfig,
    compute_precursor,
)


def yue_tnt_result(charge_radius_m: float):
    # Table 4.1 parameters.  The explicit CJ point follows the same isentrope:
    # Vcj=rho0/rhoCJ=1630/2200=.740909..., uH=D(1-Vcj), pH=p_JWL(Vcj).
    cfg = PrecursorConfig.from_mapping(
        {
            "charge_radius_m": charge_radius_m,
            "epsilon_denominator_factor": 200.0,
            "integration_limit": 200,
            "root_tolerance": 1.0e-12,
            "shock_model": "strong",
            "v_max": 100.0,
            "detonation": {
                "velocity": 6930.0,
                "cj_pressure": 20293395867.548077,
                "cj_density": 2200.0,
            },
            "jwl": {
                "A": 373.8e9,
                "B": 3.747e9,
                "C": 0.734e9,
                "R1": 4.15,
                "R2": 0.9,
                "omega": 0.35,
                "rho_tnt": 1630.0,
            },
            # Table 4.3's u/P pair in Eq. (4.6) implies this effective ambient
            # density to the shown precision.
            "air": {
                "density": 1.10502,
                "pressure": 101320.0,
                "gamma": 1.4,
            },
        }
    )
    return compute_precursor(cfg)


def test_yue_time_origin_starts_from_release_duration():
    payload = {
        "charge_radius_m": 0.1,
        "time_origin": "post_cj_release",
        "epsilon_denominator_factor": 200.0,
        "shock_model": "strong",
        "detonation": {
            "velocity": 6930.0,
            "cj_pressure": 20293395867.548077,
            "cj_density": 2200.0,
        },
        "jwl": {
            "A": 373.8e9,
            "B": 3.747e9,
            "C": 0.734e9,
            "R1": 4.15,
            "R2": 0.9,
            "omega": 0.35,
            "rho_tnt": 1630.0,
        },
        "air": {"density": 1.10502, "pressure": 101320.0, "gamma": 1.4},
    }
    result = compute_precursor(PrecursorConfig.from_mapping(payload))
    assert result.t0 == pytest.approx(
        (result.t_sep - result.t_cj) + result.epsilon, rel=1.0e-12
    )


@pytest.mark.parametrize(
    "radius_m,tc_us",
    [(0.1, 21.75), (0.2, 43.35)],
)
def test_yue_table_4_3(radius_m: float, tc_us: float) -> None:
    result = yue_tnt_result(radius_m)
    # Table rounding controls the tight checks on static state.
    assert result.p_sep / 1.0e6 == pytest.approx(56.6, rel=0.002)
    assert result.u_c_sep == pytest.approx(6533.3, rel=0.002)
    assert result.V_sep == pytest.approx(7.2173 if radius_m == 0.1 else 7.2141, rel=0.001)
    v = result.V_sep
    energy_density = (
        373.8e9 / 4.15 * math.exp(-4.15 * v)
        + 3.747e9 / 0.9 * math.exp(-0.9 * v)
        + 0.734e9 / 0.35 * v ** (-0.35)
    )
    assert energy_density / 1.0e9 == pytest.approx(1.0564, rel=0.001)
    # Table 4.3 reports tc from the CJ/release reference.  The published text
    # does not specify its numerical quadrature; the independent uniform-sphere
    # integral differs by 1.3--1.6%, recorded explicitly.
    release_us = (result.t_sep - result.t_cj) * 1.0e6
    assert release_us == pytest.approx(tc_us, rel=0.02)
