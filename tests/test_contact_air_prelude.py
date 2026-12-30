from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from spherical_blast_pinn.contact_air.one_d import (
    RadialFrame,
    contact_interval_from_fractions,
)
from spherical_blast_pinn.contact_air.prelude import (
    ShockDetectionConfig,
    detect_frame_shock,
    detect_shock_trajectory,
    select_outflow_position_event,
)


def smooth_shock_frame(center_m: float, time_s: float, width_m: float = 5.0e-4) -> RadialFrame:
    radius = np.arange(0.0015, 0.0201, 0.001)
    left = radius - 0.0005
    right = radius + 0.0005
    wave = np.array(
        [0.5 * (1.0 + math.erf((center_m - float(r)) / width_m)) for r in radius]
    )
    pressure = 101320.0 + wave * (2.0e6 - 101320.0)
    density = 1.225 + wave * (2.5 - 1.225)
    velocity = 2900.0 * wave
    ok = np.ones(radius.size, dtype=bool)
    return RadialFrame(
        case_id="subcell",
        charge_radius_m=0.005,
        frame_index=0,
        time_raw_s=tree_time if (tree_time := time_s) >= 0 else time_s,
        cell_id=np.arange(radius.size, dtype=np.int64),
        r_left=left,
        r_right=right,
        radius=radius,
        alpha_product=np.zeros(radius.size),
        alpha_air=np.ones(radius.size),
        material=np.ones(radius.size, dtype=np.int64),
        density=density,
        velocity=velocity,
        pressure=pressure,
        valid_density=ok,
        valid_velocity=ok,
        valid_pressure=ok,
        position_type="cell_center",
        units={
            "length": "m",
            "time": "s",
            "density": "kg/m^3",
            "velocity": "m/s",
            "pressure": "Pa",
        },
        source={},
    )


def test_frame_shock_is_subcell_pressure_inflection():
    frame = smooth_shock_frame(center_m=0.00623, time_s=1.0e-6)
    result = detect_frame_shock(
        frame,
        contact_up=0.005,
        ambient_pressure=101320.0,
        pure_air_threshold=0.95,
        config=ShockDetectionConfig(),
    )
    assert result.valid
    assert result.radius == pytest.approx(0.00623, abs=2.0e-4)
    assert all(abs(result.radius - r) > 1.0e-7 for r in frame.radius)


def test_trajectory_uses_fitted_positions_not_cell_center_plateaus():
    frames = [
        smooth_shock_frame(center_m=0.00620 + 0.00017 * index, time_s=1.0e-6 * index)
        for index in range(6)
    ]
    radius, valid, detections = detect_shock_trajectory(
        frames,
        contact_low=np.full(6, 0.0045),
        contact_up=np.full(6, 0.0050),
        contact_valid=np.ones(6, dtype=bool),
        ambient_pressure=101320.0,
        pure_air_threshold=0.95,
        config=ShockDetectionConfig(),
    )
    assert valid.all()
    assert np.unique(np.round(radius, 7)).size == 6
    assert all(item.speed_status == "outward" for item in detections[1:])


def test_outflow_event_selects_first_frame_containing_the_theoretical_shell():
    times = np.array([0.5, 1.0, 1.5, 2.0]) * 1.0e-6
    precursor = SimpleNamespace(
        Rc0=0.0095, Rs0=0.0097, t0=1.1e-6, t_sep=1.7e-6
    )
    alignment = select_outflow_position_event(
        times_s=times,
        contact_low=np.array([0.004, 0.005, 0.0090, 0.0092]),
        contact_up=np.array([0.005, 0.006, 0.0100, 0.0102]),
        contact_valid=np.ones(4, dtype=bool),
        shock_radius=np.array([0.0055, 0.0065, 0.0102, 0.0105]),
        shock_valid=np.ones(4, dtype=bool),
        precursor=precursor,
    )
    # Frames 0 and 1 are visible as shock/contact separation, but neither
    # contains the theoretical initial shell.  Frame 2 is the first eligible
    # outflow-position match.
    assert alignment.event_frame == 2
    assert alignment.event_time_raw_s == pytest.approx(1.5e-6)
    assert alignment.offset_s == pytest.approx(-0.4e-6)
    assert alignment.preceding_frame_confirmed
    assert alignment.event_rule.startswith("outflow position match:")


def test_outflow_event_requires_contact_interval_and_shock_to_contain_theory():
    precursor = SimpleNamespace(
        Rc0=0.0095, Rs0=0.0097, t0=1.1e-6, t_sep=1.7e-6
    )
    with pytest.raises(ValueError, match="no frame contains"):
        select_outflow_position_event(
            times_s=np.array([1.0, 2.0]) * 1.0e-6,
            contact_low=np.array([0.004, 0.005]),
            contact_up=np.array([0.006, 0.010]),
            contact_valid=np.array([True, True]),
            shock_radius=np.array([0.0100, 0.0090]),
            shock_valid=np.array([True, True]),
            precursor=precursor,
        )


def test_contact_uses_outer_tail_of_central_product_component():
    base = smooth_shock_frame(center_m=0.00623, time_s=1.0e-6)
    fractions = np.array([1.0, 1.0, 0.94, 1.0, 1.0, 0.40, 0.0, 0.0, 0.0])
    n = fractions.size
    frame = replace(
        base,
        radius=np.arange(n) * 0.001 + 0.0005,
        r_left=np.arange(n) * 0.001,
        r_right=(np.arange(n) + 1) * 0.001,
        cell_id=np.arange(n, dtype=np.int64),
        alpha_product=fractions,
        alpha_air=1.0 - fractions,
        density=np.asarray(base.density[:n]),
        velocity=np.asarray(base.velocity[:n]),
        pressure=np.asarray(base.pressure[:n]),
        valid_density=np.ones(n, dtype=bool),
        valid_velocity=np.ones(n, dtype=bool),
        valid_pressure=np.ones(n, dtype=bool),
        material=np.where(fractions > 0.5, 0, 1).astype(np.int64),
    )
    low, high, valid, _ = contact_interval_from_fractions(
        frame, pure_product_threshold=0.95, pure_air_threshold=0.95
    )
    assert valid
    assert (low, high) == pytest.approx((0.005, 0.006))


def test_contact_ignores_outer_product_fragments_after_main_air_gap():
    base = smooth_shock_frame(center_m=0.00623, time_s=1.0e-6)
    fractions = np.array([1.0, 1.0, 0.40, 0.0, 0.0, 1.0, 0.30, 0.0])
    n = fractions.size
    frame = replace(
        base,
        radius=np.arange(n) * 0.001 + 0.0005,
        r_left=np.arange(n) * 0.001,
        r_right=(np.arange(n) + 1) * 0.001,
        cell_id=np.arange(n, dtype=np.int64),
        alpha_product=fractions,
        alpha_air=1.0 - fractions,
        density=np.asarray(base.density[:n]),
        velocity=np.asarray(base.velocity[:n]),
        pressure=np.asarray(base.pressure[:n]),
        valid_density=np.ones(n, dtype=bool),
        valid_velocity=np.ones(n, dtype=bool),
        valid_pressure=np.ones(n, dtype=bool),
        material=np.where(fractions > 0.5, 0, 1).astype(np.int64),
    )
    low, high, valid, _ = contact_interval_from_fractions(
        frame, pure_product_threshold=0.95, pure_air_threshold=0.95
    )
    assert valid
    assert (low, high) == pytest.approx((0.002, 0.003))
