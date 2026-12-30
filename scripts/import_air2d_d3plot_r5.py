"""Import one material ray from the 2-D axisymmetric R5 d3plot into standard 1-D.

The selected ray is the positive-x direction on the y=0 reflection plane.
It contains 800 original cells: 40 core cells and 760 annular cells, each
1 mm wide.  No angular averaging or interpolation is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from spherical_blast_pinn.contact_air.one_d import write_standard_1d


EXPECTED_STATES = 602
EXPECTED_ELEMENTS = 62400
EXPECTED_NODES = 63241
CORE_COUNT = 1600
CORE_INTERVALS = 40
ANGULAR_SECTORS = 80
RAY_CELLS = 800
RADIAL_STEP_M = 1.0e-3
CHARGE_RADIUS_M = 5.0e-3


def load_d3plot(path: Path, states: set[int]):
    try:
        from lasso.dyna import D3plot
    except ImportError as exc:  # pragma: no cover - environment error
        raise RuntimeError("lasso-python is required to read the ALE2D d3plot") from exc
    return D3plot(
        str(path),
        state_filter=states,
        state_array_filter=[
            "timesteps",
            "node_velocity",
            "element_shell_stress",
            "element_shell_history_vars",
        ],
        buffered_reading=True,
    )


def ray_geometry(arrays) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = np.asarray(arrays["node_coordinates"], dtype=float)
    nodes = np.asarray(arrays["element_shell_node_indexes"], dtype=np.int64)
    if nodes.shape != (EXPECTED_ELEMENTS, 4) or coords.shape[0] != EXPECTED_NODES:
        raise ValueError("the d3plot mesh is not the expected R5 production mesh")

    # Core elements are generated with i as the outer loop and j as the inner
    # loop.  j=0 is the row immediately above the y=0 reflection plane.
    core_ray = np.array(
        [i * CORE_INTERVALS for i in range(CORE_INTERVALS)], dtype=np.int64
    )
    # Annular element j=0 is the sector adjacent to the positive x-axis.
    outer_ray = CORE_COUNT + np.arange(760, dtype=np.int64) * ANGULAR_SECTORS
    ray = np.concatenate((core_ray, outer_ray))
    if ray.size != RAY_CELLS or np.unique(ray).size != RAY_CELLS:
        raise ValueError("ray element selection is not one-to-one")

    selected = coords[nodes[ray]]
    centroid = selected.mean(axis=1)
    distance = np.linalg.norm(centroid[:, :2], axis=1)
    unit = centroid[:, :2] / distance[:, None]
    return ray, centroid, unit


def input_fingerprint(path: Path) -> str:
    first = path
    family = sorted(
        p for p in path.parent.glob("d3plot*") if p.is_file()
    )
    digest = hashlib.sha256()
    digest.update(first.name.encode("utf-8"))
    for item in family:
        stat = item.stat()
        digest.update(
            f"{item.name}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")
        )
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("d3plot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--case-id", default="air2d_r5")
    args = parser.parse_args()

    # First inspect the state count and fixed mesh with a geometry-only read.
    probe = load_d3plot(args.d3plot, set())
    total = int(probe._state_info.n_timesteps)
    if total != EXPECTED_STATES:
        raise ValueError(f"expected {EXPECTED_STATES} states, found {total}")
    del probe

    frames: list[dict[str, np.ndarray]] = []
    times: list[float] = []
    ray = centroid = unit = None
    alpha_deviation = 0.0
    alpha_min = float("inf")
    alpha_max = float("-inf")
    p_min = float("inf")

    # A bounded state chunk limits lasso's transient memory while preserving
    # every raw state and its original state-header time.
    for start in range(0, total, 8):
        requested = set(range(start, min(start + 8, total)))
        d3 = load_d3plot(args.d3plot, requested)
        arrays = d3.arrays
        state_times = np.asarray(arrays["timesteps"], dtype=float)
        if state_times.size != len(requested):
            raise ValueError(f"state chunk {start} did not return every requested state")
        if ray is None:
            ray, centroid, unit = ray_geometry(arrays)
        velocity = np.asarray(arrays["node_velocity"], dtype=float)
        stress = np.asarray(arrays["element_shell_stress"], dtype=float)
        history = np.asarray(arrays["element_shell_history_vars"], dtype=float)
        connectivity = np.asarray(arrays["element_shell_node_indexes"], dtype=np.int64)

        for local, raw_time in enumerate(state_times):
            h = history[local, ray, 0, :]
            rho = h[:, 0] * 1.0e12                 # t/mm^3 -> kg/m^3
            alpha_product = h[:, 1].copy()
            alpha_air = h[:, 2].copy()
            pressure = -stress[local, ray, 0, 0] * 1.0e6  # MPa -> Pa

            element_nodes = connectivity[ray]
            vx = velocity[local, element_nodes, 0].mean(axis=1)
            vy = velocity[local, element_nodes, 1].mean(axis=1)
            radial_velocity = (vx * unit[:, 0] + vy * unit[:, 1]) / 1000.0

            deviation = float(np.max(np.abs(alpha_product + alpha_air - 1.0)))
            alpha_deviation = max(alpha_deviation, deviation)
            alpha_min = min(alpha_min, float(np.min(alpha_product)), float(np.min(alpha_air)))
            alpha_max = max(alpha_max, float(np.max(alpha_product)), float(np.max(alpha_air)))
            p_min = min(p_min, float(np.min(pressure)))
            valid = (
                np.isfinite(rho)
                & np.isfinite(radial_velocity)
                & np.isfinite(pressure)
                & (rho > 0.0)
                & (pressure > 0.0)
            )

            left = np.arange(RAY_CELLS, dtype=float) * RADIAL_STEP_M
            right = left + RADIAL_STEP_M
            frames.append(
                {
                    "cell_id": np.arange(1, RAY_CELLS + 1, dtype=np.int64),
                    "r_left": left,
                    "r_right": right,
                    "radius": 0.5 * (left + right),
                    "alpha_product": alpha_product,
                    "alpha_air": alpha_air,
                    "density": rho,
                    "velocity": radial_velocity,
                    "pressure": pressure,
                    "valid_density": valid.copy(),
                    "valid_velocity": valid.copy(),
                    "valid_pressure": valid.copy(),
                }
            )
            times.append(float(raw_time))
        del d3

    if len(frames) != total or np.any(np.diff(times) <= 0.0):
        raise ValueError("import did not preserve every state with increasing time")

    source = {
        "kind": "lsdyna_d3plot_ale2d_axisymmetric_material_ray",
        "d3plot": str(args.d3plot.resolve()),
        "raw_input_fingerprint": input_fingerprint(args.d3plot),
        "frame_selection_policy": "all_states",
        "raw_frame_count": total,
        "imported_frame_count": len(frames),
        "dropped_frame_count": 0,
        "raw_frame_keys": [f"state_{index:06d}" for index in range(total)],
        "first_raw_time_s": times[0],
        "last_raw_time_s": times[-1],
        "ray": "positive x-axis on y=0 reflection plane",
        "ray_element_indexes_zero_based": ray.tolist(),
        "cell_count": RAY_CELLS,
        "cell_width_m": RADIAL_STEP_M,
        "density_source": "ALE element_shell_history_vars[0], t/mm^3 -> kg/m^3",
        "alpha_source": (
            "ALE element_shell_history_vars[1:3]: product and air volume fractions; "
            "raw values retained"
        ),
        "pressure_source": "negative element_shell_stress[0,0], MPa -> absolute Pa",
        "velocity_source": (
            "four-node average of nodal velocity projected on the element radial direction"
        ),
        "alpha_sum_max_abs_deviation": alpha_deviation,
        "alpha_min_seen": alpha_min,
        "alpha_max_seen": alpha_max,
        "minimum_pressure_pa": p_min,
        "no_spatial_averaging": True,
    }
    out = write_standard_1d(
        args.out,
        case_id=args.case_id,
        charge_radius_m=CHARGE_RADIUS_M,
        frames=frames,
        frame_times=times,
        position_type="cell_center",
        source=source,
    )
    summary = {
        "out": str(out.resolve()),
        "states": total,
        "cells": RAY_CELLS,
        "first_time_s": times[0],
        "last_time_s": times[-1],
        "alpha_sum_max_abs_deviation": alpha_deviation,
        "alpha_min_seen": alpha_min,
        "alpha_max_seen": alpha_max,
        "minimum_pressure_pa": p_min,
    }
    summary_path = Path(args.out).with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
