"""Generate a spherical ALE1D deck for radial PINN training data.

The generator is intentionally independent of the Zhang-2023 1 kg benchmark.
It uses the current non-homogeneous-precursor TNT/air material set and writes
no observation gauges: the radial ALE field is the primary output.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_CHARGE_RADIUS_MM = 50.0
DEFAULT_OUTER_RADIUS_MM = 5000.0
DEFAULT_CELL_WIDTH_MM = 1.0
DEFAULT_NEARFIELD_CELL_WIDTH_MM = 0.25
DEFAULT_NEARFIELD_RADIUS_MM = 100.0
DEFAULT_TRANSITION_GROWTH = 1.1
DEFAULT_TRANSITION_CELLS = 15
DEFAULT_TRACER_INTERVAL_S = 2.0e-8
DEFAULT_GAUGES_MM = (51.0, 52.0, 53.0, 54.0)
DEFAULT_RECORD_RADIUS_MM = 3000.0
DEFAULT_TERMINATION_S = 0.0015
DEFAULT_D3PLOT_INTERVAL_S = 2.5e-6

# Current post-CJ local-Riemann precursor material set.
TNT_RHO_TONNE_PER_MM3 = 1.63e-9
TNT_D_CJ_MM_PER_S = 6.93e6
TNT_P_CJ_MPA = 20293.395867548
TNT_JWL_C_MPA = 734.0
TNT_JWL_A_MPA = 373800.0
TNT_JWL_B_MPA = 3747.0
TNT_JWL_R1 = 4.15
TNT_JWL_R2 = 0.9
TNT_JWL_OMEGA = 0.35

AIR_RHO_TONNE_PER_MM3 = 1.10502e-12
AIR_PRESSURE_MPA = 0.101320
AIR_GAMMA = 1.4


def equivalent_jwl_e0_mpa() -> float:
    """LS-DYNA EOS_JWL E0 equivalent to the configured JWL C branch."""
    return (
        TNT_JWL_C_MPA / TNT_JWL_OMEGA
        + TNT_JWL_A_MPA / TNT_JWL_R1 * math.exp(-TNT_JWL_R1)
        + TNT_JWL_B_MPA / TNT_JWL_R2 * math.exp(-TNT_JWL_R2)
    )


def radial_mesh_mm(
    *,
    outer_radius_mm: float,
    farfield_width_mm: float,
    nearfield_radius_mm: float,
    nearfield_width_mm: float,
    transition_growth: float,
    transition_cells: int,
) -> list[float]:
    """Uniform refined near field, geometric transition, uniform far field."""
    if not 0.0 < nearfield_width_mm <= farfield_width_mm:
        raise ValueError("nearfield width must lie in (0, farfield width]")
    if not 0.0 < nearfield_radius_mm < outer_radius_mm:
        raise ValueError("nearfield radius must lie inside the domain")
    count = int(round(nearfield_radius_mm / nearfield_width_mm))
    if abs(count * nearfield_width_mm - nearfield_radius_mm) > 1.0e-9:
        raise ValueError("nearfield radius must align with the fine grid")
    widths = [nearfield_width_mm] * count
    current = nearfield_radius_mm
    width = nearfield_width_mm
    for _ in range(int(transition_cells)):
        width = min(farfield_width_mm, width * transition_growth)
        widths.append(width)
        current += width
        if current >= outer_radius_mm:
            raise ValueError("transition overruns outer radius")
    while outer_radius_mm - current > farfield_width_mm:
        widths.append(farfield_width_mm)
        current += farfield_width_mm
    remaining = outer_radius_mm - current
    if remaining > 1.0e-9:
        widths.append(remaining)
    if abs(sum(widths) - outer_radius_mm) > 1.0e-8:
        raise ValueError("graded mesh does not close at outer radius")
    return widths


def build_deck(
    *,
    charge_radius_mm: float = DEFAULT_CHARGE_RADIUS_MM,
    outer_radius_mm: float = DEFAULT_OUTER_RADIUS_MM,
    cell_width_mm: float = DEFAULT_CELL_WIDTH_MM,
    record_radius_mm: float = DEFAULT_RECORD_RADIUS_MM,
    termination_s: float = DEFAULT_TERMINATION_S,
    d3plot_interval_s: float = DEFAULT_D3PLOT_INTERVAL_S,
    tssfac: float = 0.2,
    fixed_time_step_s: float = 2.5e-7,
    nearfield_width_mm: float = DEFAULT_NEARFIELD_CELL_WIDTH_MM,
    nearfield_radius_mm: float = DEFAULT_NEARFIELD_RADIUS_MM,
    transition_growth: float = DEFAULT_TRANSITION_GROWTH,
    transition_cells: int = DEFAULT_TRANSITION_CELLS,
    tracer_interval_s: float = DEFAULT_TRACER_INTERVAL_S,
    gauges_mm: tuple[float, ...] = DEFAULT_GAUGES_MM,
) -> tuple[str, dict[str, Any]]:
    if charge_radius_mm <= 0.0:
        raise ValueError("charge_radius_mm must be positive")
    if outer_radius_mm <= charge_radius_mm:
        raise ValueError("outer_radius_mm must exceed charge_radius_mm")
    if cell_width_mm <= 0.0:
        raise ValueError("cell_width_mm must be positive")
    widths = radial_mesh_mm(
        outer_radius_mm=outer_radius_mm,
        farfield_width_mm=cell_width_mm,
        nearfield_radius_mm=nearfield_radius_mm,
        nearfield_width_mm=nearfield_width_mm,
        transition_growth=transition_growth,
        transition_cells=transition_cells,
    )
    cells = len(widths)
    if not 0.0 < charge_radius_mm <= nearfield_radius_mm:
        raise ValueError("charge must lie in the refined nearfield")
    charge_cells = int(np.searchsorted(np.cumsum(widths), charge_radius_mm + 1e-10))
    nodes_mm = [0.0]
    for width in widths:
        nodes_mm.append(nodes_mm[-1] + width)
    record_cells = int(
        np.searchsorted(np.asarray(nodes_mm), record_radius_mm + 1.0e-10) - 1
    )
    if not 0 < record_cells <= cells:
        raise ValueError("record_radius_mm must lie inside the solver domain")
    if termination_s <= 0.0 or d3plot_interval_s <= 0.0:
        raise ValueError("termination and output intervals must be positive")
    if fixed_time_step_s <= 0.0:
        raise ValueError("fixed_time_step_s must be positive")

    e0_mpa = equivalent_jwl_e0_mpa()
    lines: list[str] = []
    add = lines.append

    add("*KEYWORD")
    add("$ Units: mm, tonne, s, N, MPa. Spherical ALE1D radial PINN source.")
    add("*TITLE")
    add("Radial TNT air blast ALE1D")
    add("*DATABASE_FORMAT")
    add("0")
    add("*CONTROL_ALE")
    add("-1,1,2")
    add(f",,,,,1,{AIR_PRESSURE_MPA:.6f}")
    add("*SECTION_ALE1D")
    add("1,11,0,-8")
    add(f"{cell_width_mm:.6f},{cell_width_mm:.6f}")
    add("*ALE_MULTI-MATERIAL_GROUP")
    add("1,1")
    add("2,1")
    add("*MAT_HIGH_EXPLOSIVE_BURN")
    add(
        f"1,{TNT_RHO_TONNE_PER_MM3:.3e},{TNT_D_CJ_MM_PER_S:.3e},"
        f"{TNT_P_CJ_MPA:.6g},0,0,0,0"
    )
    add("*EOS_JWL")
    add(
        f"1,{TNT_JWL_A_MPA:.12g},{TNT_JWL_B_MPA:.12g},"
        f"{TNT_JWL_R1:.12g},{TNT_JWL_R2:.12g},{TNT_JWL_OMEGA:.12g},"
        f"{e0_mpa:.8g},1"
    )
    add("*MAT_NULL")
    add(f"2,{AIR_RHO_TONNE_PER_MM3:.4e},0,0,0,0,0,0")
    add("*EOS_LINEAR_POLYNOMIAL")
    add("2,0,0,0,0,0.4,0.4,0")
    add(f"{AIR_PRESSURE_MPA / (AIR_GAMMA - 1.0):.12g},1")
    add("*PART")
    add("TNT products")
    add("1,1,1,1,0,0,0,0")
    add("*PART")
    add("Air ALE background")
    add("2,1,2,2,0,0,0,0")
    add("*INITIAL_DETONATION")
    add("2,0,0,0")
    add("*INITIAL_VOLUME_FRACTION_GEOMETRY")
    add("2,1,2,3")
    add("6,0,1")
    add(f"0,0,0,{charge_radius_mm:.6f}")
    add("*CONTROL_TERMINATION")
    add(f"{termination_s:.12g}")
    add("*CONTROL_TIMESTEP")
    add(f"0,{tssfac:.12g},0,0,0,1")
    add("*DEFINE_CURVE")
    add("1,0,1.0,1.0,0.0,0.0,0")
    add(f"0.0,{fixed_time_step_s:.12g}")
    add(f"{termination_s:.12g},{fixed_time_step_s:.12g}")
    add("*DATABASE_BINARY_D3PLOT")
    add(f"{d3plot_interval_s:.12g},0,0,0,0")
    if gauges_mm:
        for radius_mm in gauges_mm:
            add("*DATABASE_TRACER")
            add(f",1,{radius_mm:.4f},0,0,0")
        add("*DATABASE_TRHIST")
        add(f"{tracer_interval_s:.12g}")
        add("*DATABASE_BINARY_D3THDT")
        add(f"{tracer_interval_s:.12g}")
    add("*CONTROL_BULK_VISCOSITY")
    add("1.5,0.06,1,0,0")
    add("*CONTROL_ENERGY")
    add("2,2,2,2,2")
    add("*CONTROL_SOLUTION")
    add("0,0,1,100,0,1")
    add("*SET_MULTI-MATERIAL_GROUP_LIST")
    add("10")
    add("1,2")
    add("*DATABASE_EXTENT_BINARY")
    add("0,0,3,0,1,1,1,1")
    add("0,0,10,1,1,1,2,1")
    add("*DATABASE_GLSTAT")
    add(f"{min(d3plot_interval_s, 2.5e-6):.12g},1,0,0")
    add("*DATABASE_MATSUM")
    add(f"{min(d3plot_interval_s, 2.5e-6):.12g},1,0,0")
    add("*DATABASE_ALE_MAT")
    add(f"{min(d3plot_interval_s, 2.5e-6):.12g},0")
    add("*DATABASE_BINARY_RUNRSF")
    add("1000,2")
    add("*NODE")
    for index in range(cells + 1):
        node_id = index + 2
        radius_mm = nodes_mm[index]
        add(f"{node_id},{radius_mm:.9f},0,0,0,0")
    add("*ELEMENT_BEAM")
    for element_id in range(1, cells + 1):
        add(
            f"{element_id},2,{element_id + 1},{element_id + 2},"
            "0,0,0,0,0,0"
        )
    add("*END")

    mass_kg = (
        4.0
        / 3.0
        * math.pi
        * charge_radius_mm**3
        * TNT_RHO_TONNE_PER_MM3
        * 1000.0
    )
    manifest = {
        "schema": "radial-air-blast-ale1d-v1",
        "purpose": "PINN radial training source plus nearfield validation gauges",
        "solver": {
            "code": "ANSYS LS-DYNA R12.1 SMP double precision",
            "formulation": "1D spherical multi-material ALE",
            "section": "*SECTION_ALE1D ALEFORM=11 AET=0 ELFORM=-8",
            "ale": "DCT=-1 NADV=1 METH=2",
            "bulk_viscosity": [1.5, 0.06, 1],
            "time_step_factor": tssfac,
            "initial_or_cap_time_step_s": fixed_time_step_s,
            "outer_boundary": (
                "regular ALE boundary at 5 m; far enough that reflections "
                "do not reach the 3 m recorded band inside 1.5 ms"
            ),
            "beamp": 10,
            "threads": 1,
        },
        "geometry": {
            "charge_radius_mm": charge_radius_mm,
            "charge_mass_kg": mass_kg,
            "outer_radius_mm": outer_radius_mm,
            "cell_width_mm": cell_width_mm,
            "nearfield_cell_width_mm": nearfield_width_mm,
            "nearfield_radius_mm": nearfield_radius_mm,
            "transition_growth": transition_growth,
            "transition_cells": transition_cells,
            "radial_cells": cells,
            "nodes": cells + 1,
            "cells_across_charge_radius": charge_cells,
            "record_radius_mm": record_radius_mm,
            "record_radial_cells": record_cells,
            "mesh": "uniform fine nearfield + geometric transition + uniform 1 mm farfield",
        },
        "time": {
            "termination_s": termination_s,
            "d3plot_interval_s": d3plot_interval_s,
            "planned_d3plot_states": int(
                math.floor(termination_s / d3plot_interval_s) + 1
            ),
        },
        "materials": {
            "tnt": {
                "rho_kg_m3": TNT_RHO_TONNE_PER_MM3 * 1.0e12,
                "D_CJ_m_s": TNT_D_CJ_MM_PER_S * 1.0e-3,
                "P_CJ_GPa": TNT_P_CJ_MPA * 1.0e-3,
                "A_GPa": TNT_JWL_A_MPA * 1.0e-3,
                "B_GPa": TNT_JWL_B_MPA * 1.0e-3,
                "C_GPa": TNT_JWL_C_MPA * 1.0e-3,
                "R1": TNT_JWL_R1,
                "R2": TNT_JWL_R2,
                "omega": TNT_JWL_OMEGA,
                "EOS_JWL_E0_MPa": e0_mpa,
                "source": "current post-CJ non-homogeneous precursor",
            },
            "air": {
                "rho_kg_m3": AIR_RHO_TONNE_PER_MM3 * 1.0e12,
                "pressure_Pa": AIR_PRESSURE_MPA * 1.0e6,
                "gamma": AIR_GAMMA,
            },
        },
        "output_policy": {
            "gauges": list(gauges_mm),
            "tracer_interval_s": tracer_interval_s,
            "primary": "radial ALE field",
            "save_cells": "first record_radial_cells in post-processing",
            "source_ale_mesh": "keep actual per-state node coordinates",
        },
    }
    return "\n".join(lines) + "\n", manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--charge-radius-mm", type=float, default=DEFAULT_CHARGE_RADIUS_MM)
    parser.add_argument("--outer-radius-mm", type=float, default=DEFAULT_OUTER_RADIUS_MM)
    parser.add_argument("--cell-width-mm", type=float, default=DEFAULT_CELL_WIDTH_MM)
    parser.add_argument("--record-radius-mm", type=float, default=DEFAULT_RECORD_RADIUS_MM)
    parser.add_argument("--termination-s", type=float, default=DEFAULT_TERMINATION_S)
    parser.add_argument("--d3plot-interval-s", type=float, default=DEFAULT_D3PLOT_INTERVAL_S)
    parser.add_argument("--tssfac", type=float, default=0.2)
    parser.add_argument("--fixed-time-step-s", type=float, default=2.5e-7)
    parser.add_argument("--nearfield-width-mm", type=float, default=DEFAULT_NEARFIELD_CELL_WIDTH_MM)
    parser.add_argument("--nearfield-radius-mm", type=float, default=DEFAULT_NEARFIELD_RADIUS_MM)
    parser.add_argument("--transition-growth", type=float, default=DEFAULT_TRANSITION_GROWTH)
    parser.add_argument("--transition-cells", type=int, default=DEFAULT_TRANSITION_CELLS)
    parser.add_argument("--tracer-interval-s", type=float, default=DEFAULT_TRACER_INTERVAL_S)
    args = parser.parse_args()
    deck, manifest = build_deck(
        charge_radius_mm=args.charge_radius_mm,
        outer_radius_mm=args.outer_radius_mm,
        cell_width_mm=args.cell_width_mm,
        record_radius_mm=args.record_radius_mm,
        termination_s=args.termination_s,
        d3plot_interval_s=args.d3plot_interval_s,
        tssfac=args.tssfac,
        fixed_time_step_s=args.fixed_time_step_s,
        nearfield_width_mm=args.nearfield_width_mm,
        nearfield_radius_mm=args.nearfield_radius_mm,
        transition_growth=args.transition_growth,
        transition_cells=args.transition_cells,
        tracer_interval_s=args.tracer_interval_s,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "deck.k").write_text(deck, encoding="ascii")
    (args.output / "case_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "output": str(args.output),
        "radial_cells": manifest["geometry"]["radial_cells"],
        "record_radial_cells": manifest["geometry"]["record_radial_cells"],
        "planned_d3plot_states": manifest["time"]["planned_d3plot_states"],
        "gauges": manifest["output_policy"]["gauges"],
    }, indent=2))


if __name__ == "__main__":
    main()
