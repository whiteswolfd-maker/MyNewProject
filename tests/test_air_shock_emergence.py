from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from spherical_blast_pinn.contact_air.air_shock_emergence import (
    AirShockEmergenceConfig,
    air_shock_state_from_pressure,
    exact_air_shock_state,
    solve_air_shock_emergence,
)
from spherical_blast_pinn.contact_air.models import (
    ContactPressureClosure,
    closure_from_precursor,
)


ROOT = Path(__file__).resolve().parent.parent


def _r5_config() -> AirShockEmergenceConfig:
    section = yaml.safe_load(
        (ROOT / "configs/contact_air/radial_air_r50.yaml").read_text(
            encoding="utf-8"
        )
    )
    base = section["contact_air"]
    emergence = base["post_cj_precursor"]
    return AirShockEmergenceConfig.from_precursor_section(
        base["precursor"],
        charge_radius_m=float(base["cases"][0]["charge_radius_m"]),
        epsilon_s=float(emergence["epsilon_s"]),
    )


def test_exact_rankine_hugoniot_state_from_mach_number():
    config = _r5_config()
    state = exact_air_shock_state(9.25, config.air)
    assert state.shock_speed_m_s == pytest.approx(
        9.25 * math.sqrt(1.4 * 101320.0 / 1.105)
    )
    assert state.pressure_pa / 1.0e6 == pytest.approx(10.09717125)
    assert state.density_kg_m3 == pytest.approx(6.263954451345756)
    assert state.velocity_m_s == pytest.approx(2729.5138639148486)


def test_pressure_inversion_recovers_exact_air_shock_state():
    config = _r5_config()
    expected = exact_air_shock_state(12.0, config.air)
    actual = air_shock_state_from_pressure(expected.pressure_pa, config.air)
    assert actual.mach == pytest.approx(12.0, rel=1.0e-13)
    assert actual.pressure_pa == pytest.approx(expected.pressure_pa, rel=1.0e-13)
    assert actual.density_kg_m3 == pytest.approx(
        expected.density_kg_m3, rel=1.0e-13
    )
    assert actual.velocity_m_s == pytest.approx(
        expected.velocity_m_s, rel=1.0e-13
    )


def test_r5_local_jwl_rarefaction_matches_exact_air_hugoniot():
    config = _r5_config()
    result = solve_air_shock_emergence(config)

    assert result.V_cj == pytest.approx(1630.0 / 2200.0, rel=1.0e-13)
    assert result.surface_relative_volume == pytest.approx(
        7.203123781993342, rel=1.0e-11
    )
    assert result.surface_pressure_pa == pytest.approx(
        56.78659375983101e6, rel=1.0e-11
    )
    assert result.surface_product_density_kg_m3 == pytest.approx(
        226.2907107156397, rel=1.0e-11
    )
    assert result.surface_release_velocity_m_s == pytest.approx(
        6531.471154626703, rel=1.0e-11
    )
    assert result.mach == pytest.approx(21.92130919822848, rel=1.0e-11)
    assert result.shock_speed_m_s == pytest.approx(
        7854.109597353306, rel=1.0e-11
    )
    assert result.velocity_m_s == pytest.approx(6531.471154626729, rel=1.0e-11)
    assert result.pressure_pa == pytest.approx(
        result.surface_pressure_pa, rel=1.0e-13
    )
    assert result.density_kg_m3 == pytest.approx(
        6.561726035411724, rel=1.0e-11
    )
    assert result.specific_energy_j_kg == pytest.approx(
        21635539.73960903, rel=1.0e-10
    )
    assert abs(result.jwl_pressure_mismatch_pa) < 1.0e-5
    assert abs(result.velocity_mismatch_m_s) < 1.0e-9


def test_small_time_step_advances_contact_and_shock_from_charge_radius():
    config = _r5_config()
    result = solve_air_shock_emergence(config)
    epsilon = config.epsilon_s

    assert result.t_surface_s == pytest.approx(0.05 / 6930.0, rel=1.0e-13)
    assert result.t0_s == pytest.approx(
        result.t_surface_s + epsilon, rel=1.0e-13
    )
    assert result.contact_radius_m == pytest.approx(
        0.05 + result.velocity_m_s * epsilon, rel=1.0e-13
    )
    assert result.shock_radius_m == pytest.approx(
        0.05 + result.shock_speed_m_s * epsilon, rel=1.0e-13
    )
    assert result.contact_radius_m == pytest.approx(
        0.05017308417616863, rel=1.0e-12
    )
    assert result.shock_radius_m == pytest.approx(
        0.05020813413349197, rel=1.0e-12
    )
    assert result.air_layer_thickness_m == pytest.approx(
        3.504995732334093e-5, rel=1.0e-11
    )
    assert result.t0_s == pytest.approx(7.241507244184565e-6, rel=1.0e-13)
    assert 0.05 < result.contact_radius_m < result.shock_radius_m


def test_epsilon_only_changes_separation_geometry_not_surface_physics():
    config = _r5_config()
    reference = solve_air_shock_emergence(config)
    changed = solve_air_shock_emergence(replace(config, epsilon_s=2.0 * config.epsilon_s))
    for name in (
        "surface_relative_volume",
        "surface_pressure_pa",
        "mach",
        "shock_speed_m_s",
        "velocity_m_s",
        "density_kg_m3",
    ):
        assert getattr(changed, name) == pytest.approx(
            getattr(reference, name), rel=1.0e-13
        )
    assert changed.contact_radius_m > reference.contact_radius_m
    assert changed.shock_radius_m > reference.shock_radius_m


def test_result_does_not_claim_a_global_uniform_expansion_radius():
    result = solve_air_shock_emergence(_r5_config())
    payload = result.as_dict()
    assert payload["uses_global_uniform_product_volume"] is False
    assert payload["model"] == (
        "post_cj_local_jwl_rarefaction_exact_air_hugoniot"
    )
    assert not hasattr(result, "R_sep")
    assert not hasattr(result, "V_sep")
    assert not hasattr(result, "t_sep")


@pytest.mark.parametrize("epsilon_s", [0.0, -1.0, float("nan"), float("inf")])
def test_epsilon_must_be_finite_and_positive(epsilon_s):
    config = _r5_config()
    with pytest.raises(ValueError, match="epsilon_s"):
        AirShockEmergenceConfig(
            charge_radius_m=config.charge_radius_m,
            epsilon_s=epsilon_s,
            jwl=config.jwl,
            detonation=config.detonation,
            air=config.air,
        )


def test_contact_pressure_closure_uses_measured_piecewise_trajectory():
    import torch

    closure = closure_from_precursor(
        {
            "contact_pressure_time_s": [1.0, 2.0, 3.0],
            "contact_pressure_pa": [10.0, 20.0, 14.0],
        },
        like=torch.zeros(1, dtype=torch.float64),
    )
    assert isinstance(closure, ContactPressureClosure)
    query = torch.tensor([[1.0], [1.5], [2.5], [3.0]], dtype=torch.float64)
    actual = closure.pressure(query).reshape(-1)
    expected = torch.tensor([10.0, 15.0, 17.0, 14.0], dtype=torch.float64)
    assert torch.allclose(actual, expected)
