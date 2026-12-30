"""Derive JWL C and the CJ density from the R5 production LS-DYNA deck.

This reads the solver card rather than carrying over the old R50 assumption
``cj_density=2200``.  The old precursor module is still used unchanged; this
script only prepares its explicit material inputs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scipy.optimize import brentq


def card_after(lines: list[str], keyword: str) -> list[str]:
    index = lines.index(keyword)
    result = []
    for line in lines[index + 1 :]:
        stripped = line.strip()
        if not stripped or stripped.startswith("$"):
            continue
        if stripped.startswith("*"):
            break
        result.append(stripped)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("deck", type=Path)
    parser.add_argument("--charge-radius-m", type=float, default=0.005)
    args = parser.parse_args()
    lines = [line.strip() for line in args.deck.read_text(encoding="ascii").splitlines()]

    burn = [float(v) for v in card_after(lines, "*MAT_HIGH_EXPLOSIVE_BURN")[0].split(",")]
    eos = [float(v) for v in card_after(lines, "*EOS_JWL")[0].split(",")]
    rho, velocity, pressure_cj = burn[1] * 1.0e12, burn[2] / 1000.0, burn[3] * 1.0e6
    A, B = eos[1] * 1.0e6, eos[2] * 1.0e6
    R1, R2, omega, E0, V0 = eos[3], eos[4], eos[5], eos[6] * 1.0e6, eos[7]

    # LS-DYNA JWL: p=A(1-omega/(R1 V))exp(-R1 V)+...+(omega E/V).
    # On the reference isentrope at V0:
    # C=omega*(E0-A/R1 exp(-R1 V0)-B/R2 exp(-R2 V0))*V0**omega.
    C = omega * (
        E0
        - A / R1 * math.exp(-R1 * V0)
        - B / R2 * math.exp(-R2 * V0)
    ) * V0**omega

    def pressure_minus_cj(V: float) -> float:
        return (
            A * math.exp(-R1 * V)
            + B * math.exp(-R2 * V)
            + C / V ** (1.0 + omega)
            - pressure_cj
        )

    V_cj = brentq(pressure_minus_cj, 0.5, 0.99)
    rho_cj = rho / V_cj
    sound_sq = -V_cj * V_cj * (
        -A * R1 * math.exp(-R1 * V_cj)
        - B * R2 * math.exp(-R2 * V_cj)
        - (1.0 + omega) * C / V_cj ** (2.0 + omega)
    ) / rho
    sound = math.sqrt(sound_sq)
    particle = velocity * (1.0 - V_cj)
    print(
        json.dumps(
            {
                "deck": str(args.deck.resolve()),
                "charge_radius_m": args.charge_radius_m,
                "jwl": {
                    "A": A,
                    "B": B,
                    "C": C,
                    "R1": R1,
                    "R2": R2,
                    "omega": omega,
                    "rho_tnt": rho,
                    "E0": E0,
                    "V0": V0,
                },
                "detonation": {
                    "velocity": velocity,
                    "cj_pressure": pressure_cj,
                    "cj_density": rho_cj,
                },
                "cj_diagnostics": {
                    "V_cj": V_cj,
                    "particle_velocity_m_s": particle,
                    "product_sound_speed_m_s": sound,
                    "D_minus_u_over_c": (velocity - particle) / sound,
                    "jwl_pressure_residual_pa": pressure_minus_cj(V_cj) + pressure_cj,
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
