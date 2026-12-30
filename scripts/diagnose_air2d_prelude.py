"""Run the fitted-subcell prelude on the R5 ALE2D standard source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spherical_blast_pinn.contact_air.one_d import (
    contact_interval_from_fractions,
    pure_air_run_between,
    read_standard_1d,
)
from spherical_blast_pinn.contact_air.prelude import (
    ShockDetectionConfig,
    align_event,
    detect_shock_trajectory,
)


def runs(indices: np.ndarray) -> list[dict]:
    if not indices.size:
        return []
    groups = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    return [
        {"start_frame": int(g[0]), "end_frame": int(g[-1]), "frame_count": int(g.size)}
        for g in groups
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--t-separation", type=float, default=1.736271449908413e-6)
    parser.add_argument("--t0", type=float, default=1.7731323901458713e-6)
    parser.add_argument("--theory-contact-m", type=float, default=0.010150371352266199)
    parser.add_argument("--theory-shock-m", type=float, default=0.01019988535886262)
    args = parser.parse_args()

    case = read_standard_1d(args.source)
    frames = case.frames
    n = len(frames)
    low = np.full(n, np.nan)
    up = np.full(n, np.nan)
    contact_valid = np.zeros(n, dtype=bool)
    for index, frame in enumerate(frames):
        low[index], up[index], contact_valid[index], _ = contact_interval_from_fractions(
            frame, pure_product_threshold=0.95, pure_air_threshold=0.95
        )
    radii, shock_valid, detections = detect_shock_trajectory(
        frames,
        contact_low=low,
        contact_up=up,
        contact_valid=contact_valid,
        ambient_pressure=101320.0,
        pure_air_threshold=0.95,
        config=ShockDetectionConfig(),
    )
    counts = np.zeros(n, dtype=np.int64)
    for index, frame in enumerate(frames):
        if contact_valid[index] and shock_valid[index]:
            _, counts[index] = pure_air_run_between(
                frame,
                low=float(up[index]),
                high=float(radii[index]),
                pure_air_threshold=0.95,
                minimum=1,
            )
    alignment = align_event(
        times_s=[frame.time_raw_s for frame in frames],
        contact_up=up,
        contact_valid=contact_valid,
        shock_radius=radii,
        shock_valid=shock_valid,
        t_separation=args.t_separation,
        t0=args.t0,
        min_pure_air_cells=1,
        pure_air_counts=counts,
    )
    event = alignment.event_frame
    event_shock = float(radii[event])
    report = {
        "source": str(args.source.resolve()),
        "frames": n,
        "shock_valid_frames": int(np.sum(shock_valid)),
        "shock_valid_continuous_runs": runs(np.flatnonzero(shock_valid)),
        "speed_status_counts": {
            name: int(sum(item.speed_status == name for item in detections))
            for name in ("unresolved", "outward", "plateau", "inward")
        },
        "event_alignment": alignment.as_dict(),
        "event_frame": {
            "raw_time_us": float(frames[event].time_raw_s * 1e6),
            "contact_low_m": float(low[event]),
            "contact_up_m": float(up[event]),
            "fitted_shock_radius_m": event_shock,
            "pure_air_cells_between": int(counts[event]),
            "preceding_shock_valid": bool(shock_valid[event - 1]),
            "preceding_pure_air_cells": int(counts[event - 1]),
        },
        "theory": {
            "t_separation_s": args.t_separation,
            "t0_s": args.t0,
            "Rc0_m": args.theory_contact_m,
            "Rs0_m": args.theory_shock_m,
        },
        "geometry_compatibility": {
            "theory_Rc0_minus_event_fitted_Rs_m": args.theory_contact_m - event_shock,
            "rc_below_rs": bool(args.theory_contact_m < event_shock),
            "training_ready": bool(args.theory_contact_m < event_shock),
            "reason": (
                "the theoretical initial contact radius lies outside the measured "
                "shock radius at the strict first data event"
                if args.theory_contact_m >= event_shock
                else "geometry contains the theoretical initial contact"
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
