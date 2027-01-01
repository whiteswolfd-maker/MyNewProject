"""Shared input records for the local surface model."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


class PrecursorError(RuntimeError):
    """A precursor quantity is missing, inconsistent or non-physical."""


@dataclass(frozen=True)
class JWLParameters:
    A: float
    B: float
    C: float | None
    R1: float
    R2: float
    omega: float
    rho_tnt: float

    def __post_init__(self) -> None:
        for name in ("A", "B", "R1", "R2", "omega", "rho_tnt"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise PrecursorError(f"JWL {name} must be finite and positive, got {value!r}")
        if self.C is not None and (not math.isfinite(float(self.C)) or float(self.C) <= 0.0):
            raise PrecursorError(f"JWL C must be positive when supplied, got {self.C!r}")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "JWLParameters":
        return cls(
            A=float(payload["A"]),
            B=float(payload["B"]),
            C=None if payload.get("C") is None else float(payload["C"]),
            R1=float(payload["R1"]),
            R2=float(payload["R2"]),
            omega=float(payload["omega"]),
            rho_tnt=float(payload.get("rho_tnt", payload.get("rho0"))),
        )


@dataclass(frozen=True)
class AirState:
    density: float
    pressure: float
    gamma: float

    def __post_init__(self) -> None:
        for name in ("density", "pressure", "gamma"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise PrecursorError(f"air {name} must be finite and positive, got {value!r}")


@dataclass(frozen=True)
class DetonationState:
    velocity: float
    cj_pressure: float
    cj_density: float

    def __post_init__(self) -> None:
        for name in ("velocity", "cj_pressure", "cj_density"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise PrecursorError(f"detonation {name} must be finite and positive, got {value!r}")
