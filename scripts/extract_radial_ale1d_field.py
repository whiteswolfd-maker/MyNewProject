"""Extract a compact, exactly sampled radial field from an ALE1D d3plot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from lasso.dyna import D3plot


def _sample_states(
    raw_time: np.ndarray,
    target_time: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate only in time between adjacent saved raw states."""
    index = np.searchsorted(raw_time, target_time, side="right") - 1
    index = np.clip(index, 0, len(raw_time) - 2)
    denominator = raw_time[index + 1] - raw_time[index]
    weight = (target_time - raw_time[index]) / denominator
    shape = (len(target_time),) + (1,) * (values.ndim - 1)
    weight = weight.reshape(shape)
    return (1.0 - weight) * values[index] + weight * values[index + 1]


def extract(
    *,
    d3plot: Path,
    output_dir: Path,
    record_cells: int,
    target_interval_s: float,
    termination_s: float,
) -> dict:
    arrays = D3plot(
        str(d3plot),
        state_array_filter=[
            "timesteps",
            "node_displacement",
            "node_velocity",
            "element_beam_axial_stress",
            "element_beam_shear_stress",
            "element_beam_axial_strain",
            "element_beam_is_alive",
        ],
    ).arrays

    raw_time = np.asarray(arrays["timesteps"], dtype=np.float64)
    n_states = len(raw_time)
    target_count = int(round(termination_s / target_interval_s)) + 1
    target_time = np.arange(target_count, dtype=np.float64) * target_interval_s
    if target_time[-1] > raw_time[-1] + 1.0e-12:
        raise ValueError("requested target grid exceeds raw d3plot time")

    node_elements = np.asarray(arrays["element_beam_node_indexes"], dtype=np.int64)
    if node_elements.shape[0] < record_cells:
        raise ValueError("d3plot has fewer beam elements than record_cells")
    node0 = node_elements[:record_cells, 0]
    node1 = node_elements[:record_cells, 1]

    coords_raw = np.asarray(arrays["node_displacement"], dtype=np.float64)
    velocity_raw = np.asarray(arrays["node_velocity"], dtype=np.float64)[:, :, 0]
    cell_velocity_m_s = 0.5 * (
        velocity_raw[:, node0] + velocity_raw[:, node1]
    ) * 1.0e-3
    pressure_pa = (
        np.asarray(arrays["element_beam_axial_stress"], dtype=np.float64)[
            :, :record_cells, 0
        ]
        * 1.0e6
    )
    density_kg_m3 = (
        np.asarray(arrays["element_beam_shear_stress"], dtype=np.float64)[
            :, :record_cells, 0, 0
        ]
        * 1.0e12
    )
    group_id = np.asarray(
        arrays["element_beam_axial_strain"], dtype=np.float64
    )[:, :record_cells, 0]
    alpha_air = np.clip(group_id - 1.0, 0.0, 1.0)
    alpha_product = np.clip(2.0 - group_id, 0.0, 1.0)
    alive = np.asarray(arrays["element_beam_is_alive"], dtype=bool)[
        :, :record_cells
    ]

    pressure = _sample_states(raw_time, target_time, pressure_pa)
    density = _sample_states(raw_time, target_time, density_kg_m3)
    velocity = _sample_states(raw_time, target_time, cell_velocity_m_s)
    alpha_air_t = _sample_states(raw_time, target_time, alpha_air)
    alpha_product_t = _sample_states(raw_time, target_time, alpha_product)
    used_nodes = np.unique(np.concatenate([node0, node1]))
    radius_nodes_raw = coords_raw[:, used_nodes, 0] * 1.0e-3
    radius_nodes = _sample_states(raw_time, target_time, radius_nodes_raw)

    node_lookup = {int(node): index for index, node in enumerate(used_nodes)}
    local0 = np.asarray([node_lookup[int(node)] for node in node0])
    local1 = np.asarray([node_lookup[int(node)] for node in node1])
    r_left = radius_nodes[:, local0]
    r_right = radius_nodes[:, local1]
    radius = 0.5 * (r_left + r_right)

    finite = (
        np.isfinite(pressure)
        & np.isfinite(density)
        & np.isfinite(velocity)
        & np.isfinite(alpha_air_t)
        & np.isfinite(alpha_product_t)
        & np.isfinite(r_left)
        & np.isfinite(r_right)
    )
    alpha_sum_error = np.max(
        np.abs(alpha_air_t + alpha_product_t - 1.0), axis=1
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "radial_field.npz",
        time_s=target_time,
        raw_d3plot_time_s=raw_time,
        element_id=np.asarray(arrays["element_beam_ids"][:record_cells], dtype=np.int64),
        r_left_m=r_left.astype(np.float32),
        r_right_m=r_right.astype(np.float32),
        radius_m=radius.astype(np.float32),
        pressure_pa=pressure.astype(np.float32),
        density_kg_m3=density.astype(np.float32),
        velocity_m_s=velocity.astype(np.float32),
        alpha_air=alpha_air_t.astype(np.float32),
        alpha_product=alpha_product_t.astype(np.float32),
        finite=finite,
        alive_all_raw=alive.all(axis=0),
        target_mapping_source=np.asarray("linear interpolation between adjacent raw d3plot states"),
    )
    summary = {
        "schema": "radial-ale1d-field-v1",
        "raw_states": n_states,
        "raw_time_first_s": float(raw_time[0]),
        "raw_time_last_s": float(raw_time[-1]),
        "output_states": target_count,
        "output_time_first_s": float(target_time[0]),
        "output_time_last_s": float(target_time[-1]),
        "output_interval_s": target_interval_s,
        "record_cells": record_cells,
        "all_finite": bool(finite.all()),
        "all_elements_alive_in_raw_states": bool(alive.all()),
        "max_alpha_sum_error": float(alpha_sum_error.max()),
        "pressure_pa_range": [float(pressure.min()), float(pressure.max())],
        "density_kg_m3_range": [float(density.min()), float(density.max())],
        "velocity_m_s_range": [float(velocity.min()), float(velocity.max())],
        "outer_record_radius_m": float(r_right[-1, -1]),
    }
    (output_dir / "radial_field_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("d3plot", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--record-cells", type=int, default=3000)
    parser.add_argument("--target-interval-s", type=float, default=2.5e-6)
    parser.add_argument("--termination-s", type=float, default=0.0015)
    args = parser.parse_args()
    summary = extract(
        d3plot=args.d3plot,
        output_dir=args.output_dir,
        record_cells=args.record_cells,
        target_interval_s=args.target_interval_s,
        termination_s=args.termination_s,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
