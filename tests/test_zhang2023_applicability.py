from __future__ import annotations

import math

import pytest


def test_charge_mass_and_scaled_distance_match_current_yue_charge():
    from scripts.analyze_zhang2023_applicability import (
        charge_mass_from_sphere,
        scaled_distance,
    )

    mass = charge_mass_from_sphere(0.005, 1630.0)
    assert mass == pytest.approx(0.0008534660042252273, rel=0.0, abs=1e-16)
    assert mass ** (1.0 / 3.0) == pytest.approx(0.09485540345049932, rel=0.0, abs=1e-14)
    assert scaled_distance(0.005, mass) == pytest.approx(
        0.05271180995618526, rel=0.0, abs=1e-12
    )


@pytest.mark.parametrize(
    ("z", "expected"),
    [
        (0.0730574293, "outside_fit_domain_below_z_min"),
        (0.1, "nearfield_products_not_fully_separated"),
        (0.17, "nearfield_products_not_fully_separated"),
        (0.7, "transition_to_full_separation"),
        (0.84, "at_or_beyond_reported_full_separation"),
        (10.0, "at_or_beyond_reported_full_separation"),
    ],
)
def test_classify_scaled_distance_uses_published_domain_and_physics_regimes(z, expected):
    from scripts.analyze_zhang2023_applicability import classify_scaled_distance

    assert classify_scaled_distance(z) == expected


def test_first_crossing_returns_first_finite_frame_reaching_target_radius():
    from scripts.analyze_zhang2023_applicability import first_crossing

    times = [0.0, 1.0e-6, 2.0e-6, 3.0e-6, 4.0e-6]
    radii = [math.nan, 0.004, 0.009, 0.010, 0.011]
    crossing = first_crossing(times, radii, 0.0095)
    assert crossing == {"frame": 3, "time_s": pytest.approx(3.0e-6)}
    assert first_crossing(times, radii, 0.02) is None


def test_trial_report_marks_current_like_event_unusable_without_fabricating_coefficients():
    from scripts.analyze_zhang2023_applicability import build_trial_report

    report = build_trial_report(
        charge_radius_m=0.005,
        rho_tnt_kg_m3=1630.0,
        event_time_s=0.9786815216427799e-6,
        contact_low_m=0.005,
        contact_up_m=0.006,
        shock_radius_m=0.006929891933202325,
        theory_rc0_m=0.009903819360138738,
        theory_rs0_m=0.00995213067409063,
        frame_times_s=[0.0, 1.0e-6, 2.0e-6],
        shock_radii_m=[math.nan, 0.008, 0.010],
    )

    assert report["coefficients"] == {
        "publicly_available": False,
        "can_generate_published_time_histories": False,
    }
    assert report["case"]["charge_mass_kg"] == pytest.approx(
        0.0008534660042252273, abs=1e-16
    )
    assert report["case"]["mass_cube_root_kg_1_3"] == pytest.approx(
        0.09485540345049932, abs=1e-14
    )
    event = report["strict_event"]
    assert event["shock_scaled_distance"] == pytest.approx(
        0.07305742931997244, abs=1e-12
    )
    assert event["status"] == "outside_fit_domain_below_z_min"
    assert event["fitted_domain_lower_radius_m"] == pytest.approx(
        0.009485540345049934, abs=1e-14
    )
    assert event["shock_below_fitted_domain_lower_radius_m"] == pytest.approx(
        0.002555648411847609, abs=1e-14
    )
    assert report["theory_event"]["contact"]["status"] == (
        "nearfield_products_not_fully_separated"
    )
    assert report["verdict"] == {
        "can_evaluate_from_public_paper": False,
        "can_replace_yue_precursor": False,
    }
    assert report["reasons"] == [
        "twenty_two_fitted_coefficient_sets_not_published",
        "strict_event_below_fitted_scaled_distance_domain",
        "model_has_no_explicit_contact_trajectory_or_jwl_closure",
        "nearfield_waveform_explicitly_disclaimed_by_authors",
        "zhang_and_yue_material_cards_differ",
    ]
