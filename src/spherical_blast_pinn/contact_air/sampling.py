"""Sampling for one alternating ContactNet/AirNet loop.

Air data points are drawn **frame first, then point inside the frame**.  The
right-boundary sample is restricted to times where the identified shock is
compressive in the ambient air (``D_s > c_inf``); no sample silently uses a
subsonic or extrapolated shock.

Every sampled draw and every sampled contact label enters the loss with the
same weight.  There is no theta-cell or output-cadence weighting: the frame is
the sampling unit, an unweighted mean over the drawn points is the frame-uniform
estimate, and a frame drawn twice contributes two independent points.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

try:  # pragma: no cover
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .data import CaseData


class SamplingError(RuntimeError):
    """The requested sample count or case interval is invalid."""


#: Fixed per-purpose offsets for the experiment RNG streams.  They are derived
#: from the configured training-sampling seed and never depend on the physical
#: mode, so all modes draw the same supervision batches for the same seed.
SAMPLING_STREAM_OFFSETS: dict[str, int] = {
    "pde": 101,
    "ic": 102,
    "right": 103,
    "data": 104,
    "contact": 105,
    "shock": 106,
}


@dataclass
class SamplingStreams:
    """Purpose-separated generators for the controlled experiment.

    The default training path uses one generator and its historical call order
    exactly.  Experiment runs use these streams so that skipping the PDE
    computation in one mode cannot shift the subsequent data/contact draws.
    """

    pde: Any
    ic: Any
    right: Any
    data: Any
    contact: Any
    shock: Any = None
    seed: int | None = None

    @classmethod
    def from_seed(cls, seed: int) -> "SamplingStreams":
        if torch is None:  # pragma: no cover
            raise RuntimeError("PyTorch is required")

        def make(offset: int):
            value = int(seed) + int(offset)
            return torch.Generator().manual_seed(value)

        return cls(
            pde=make(SAMPLING_STREAM_OFFSETS["pde"]),
            ic=make(SAMPLING_STREAM_OFFSETS["ic"]),
            right=make(SAMPLING_STREAM_OFFSETS["right"]),
            data=make(SAMPLING_STREAM_OFFSETS["data"]),
            contact=make(SAMPLING_STREAM_OFFSETS["contact"]),
            shock=make(SAMPLING_STREAM_OFFSETS["shock"]),
            seed=int(seed),
        )

    def _generators(self) -> dict[str, Any]:
        return {
            "pde": self.pde,
            "ic": self.ic,
            "right": self.right,
            "data": self.data,
            "contact": self.contact,
            "shock": self.shock,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "sampling_streams",
            "seed": self.seed,
            "offsets": dict(SAMPLING_STREAM_OFFSETS),
            "states": {
                name: generator.get_state()
                for name, generator in self._generators().items()
            },
        }

    def load_state_dict(self, payload: Any) -> None:
        if not isinstance(payload, dict) or payload.get("kind") != "sampling_streams":
            raise SamplingError("checkpoint sampling-stream state is malformed")
        saved_offsets = payload.get("offsets")
        legacy_offsets = {
            name: value for name, value in SAMPLING_STREAM_OFFSETS.items()
            if name != "shock"
        }
        if saved_offsets != SAMPLING_STREAM_OFFSETS:
            if saved_offsets != legacy_offsets:
                raise SamplingError(
                    "checkpoint sampling-stream offsets differ from the current "
                    "implementation; refusing to resume"
                )
            # A pre-autonomous checkpoint has no shock-label stream.  The
            # shock generator stays at its seeded initial state; this is an
            # explicit legacy interpretation, not a hidden default for a
            # version-6 autonomous checkpoint.
        states = payload.get("states", {})
        for name, generator in self._generators().items():
            if name not in states:
                if saved_offsets == legacy_offsets and name == "shock":
                    continue
                raise SamplingError(
                    f"checkpoint sampling-stream state has no {name!r} generator"
                )
            generator.set_state(states[name])


@dataclass
class CaseBatch:
    case_id: str
    t_pde: Any
    zeta_pde: Any
    t_ic: Any
    zeta_ic: Any
    t_right: Any
    t_data: Any
    radius_data: Any
    rho_data: Any
    u_data: Any
    p_data: Any
    valid_rho: Any
    valid_u: Any
    valid_p: Any
    t_contact: Any
    low_contact: Any
    up_contact: Any
    contact_reference: Any = None
    #: Cache-global observation rows and contact-table rows selected for this
    #: batch.  They are metadata for access accounting; no loss uses them.
    data_row_index: Any = None
    contact_row_index: Any = None
    #: Shock-position supervision times and their cache-global frame indices.
    #: Only training-subset frames are eligible; held-out frames never enter.
    t_shock_data: Any = None
    shock_row_index: Any = None

    @property
    def n_pde(self) -> int:
        return int(self.t_pde.numel())


def sample_case_batch(
    case: CaseData,
    *,
    n_pde: int,
    n_ic: int,
    n_right: int,
    n_data: int,
    n_contact: int,
    n_shock_data: int = 0,
    generator=None,
    streams: SamplingStreams | None = None,
    zeta_floor: float = 1.0e-4,
    pde_time_range: tuple[float, float] | None = None,
    contact_time_range: tuple[float, float] | None = None,
) -> CaseBatch:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required")
    if case.role == "test":
        raise SamplingError(
            f"case {case.case_id!r} is a test case and must not be sampled for training"
        )
    t0, t_end = float(case.t0), float(case.t_end)
    case.shock.require_interval(t0, t_end)
    if t_end <= t0:
        raise SamplingError(f"case {case.case_id!r}: t_end must be after t0")
    # Sampling filters that consult the reference trajectory use the
    # training-only interpolation when the case is a training frame subset.
    reference_shock = getattr(case, "shock_supervision", None) or case.shock

    if streams is None:
        gen_pde = gen_ic = gen_right = gen_data = gen_contact = generator
        gen_shock = generator
    else:
        gen_pde, gen_ic = streams.pde, streams.ic
        gen_right, gen_data, gen_contact = (
            streams.right, streams.data, streams.contact
        )
        gen_shock = streams.shock if streams.shock is not None else generator

    def _window(value, name: str) -> tuple[float, float]:
        if value is None:
            return t0, t_end
        lo, hi = (float(value[0]), float(value[1]))
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise SamplingError(f"{name} must be finite")
        if lo < t0 - 1.0e-15 or hi > t_end + 1.0e-15 or hi <= lo:
            raise SamplingError(
                f"{name} must satisfy {t0!r} <= lo < hi <= {t_end!r}; got {value!r}"
            )
        return max(lo, t0), min(hi, t_end)

    pde_lo, pde_hi = _window(pde_time_range, "pde_time_range")
    contact_lo, contact_hi = _window(contact_time_range, "contact_time_range")

    def uniform_t(count: int, lo: float = t0, hi: float = t_end, gen=None) -> Any:
        if count <= 0:
            return torch.zeros(0, dtype=torch.float64)
        return lo + (hi - lo) * torch.rand(
            count, dtype=torch.float64, generator=gen
        )

    def uniform_zeta(count: int, gen=None) -> Any:
        if count <= 0:
            return torch.zeros(0, dtype=torch.float64)
        if not (0.0 < zeta_floor < 0.5):
            raise SamplingError("zeta_floor must lie in (0, 0.5)")
        lo_eff = float(zeta_floor)
        hi_eff = 1.0 - float(zeta_floor)
        return lo_eff + (hi_eff - lo_eff) * torch.rand(
            count, dtype=torch.float64, generator=gen
        )

    t_pde = uniform_t(int(n_pde), pde_lo, pde_hi, gen_pde)
    zeta_pde = uniform_zeta(int(n_pde), gen_pde)
    t_ic = torch.full((int(n_ic),), t0, dtype=torch.float64)
    zeta_ic = uniform_zeta(int(n_ic), gen_ic)

    # Right boundary: only compression-shock times.  Redraw a bounded number of
    # times rather than extrapolating or accepting D_s <= c_inf.
    c_inf = math.sqrt(
        float(case.gamma_air) * float(case.ambient_pressure)
        / float(case.ambient_density)
    )
    right_parts: list[np.ndarray] = []
    collected = 0
    for _ in range(8):
        if collected >= int(n_right) or int(n_right) <= 0:
            break
        candidate = uniform_t(
            max(int(n_right) - collected, 1), gen=gen_right
        ).detach().numpy()
        speed = np.asarray(reference_shock.derivative(candidate), dtype=np.float64)
        keep = candidate[speed > c_inf]
        if keep.size:
            right_parts.append(keep)
            collected += int(keep.size)
    if int(n_right) > 0 and not right_parts:
        raise SamplingError(
            f"case {case.case_id!r}: no sampled time has D_s > c_inf inside the "
            "valid shock segment; a finite-Mach shock boundary cannot be enforced"
        )
    t_right = (
        torch.as_tensor(np.concatenate(right_parts)[: int(n_right)], dtype=torch.float64)
        if right_parts else torch.zeros(0, dtype=torch.float64)
    )

    data = case.observations.sample(
        int(n_data), gen_data, t_min=t0, t_max=t_end
    )
    data_rows = np.asarray(data["origin_index"], dtype=np.int64)
    # The initial air state is the measured first frame, not a fabricated
    # uniform ambient layer.  Reserve n_ic points at exactly t0 and append
    # them to the air-data batch so the initial profile enters through the
    # data term on every loop.
    if int(n_ic) > 0:
        t0_data = case.observations.sample(
            int(n_ic), gen_data, t_min=t0, t_max=t0
        )
        if int(t0_data["count"]) > 0:
            for key in (
                "t", "radius", "rho", "u", "p",
                "valid_rho", "valid_u", "valid_p",
            ):
                data[key] = torch.cat([data[key], t0_data[key]])
            data_rows = np.concatenate([
                data_rows,
                np.asarray(t0_data["origin_index"], dtype=np.int64),
            ])
    contact_indices = case.contact.indices()
    if contact_indices.size:
        contact_times = case.contact.times[contact_indices]
        in_window = (
            (contact_times >= contact_lo)
            & (contact_times <= contact_hi)
            & np.asarray([reference_shock.has_slope(float(t)) for t in contact_times])
        )
        contact_indices = contact_indices[in_window]
    contact_reference = None
    contact_rows = np.zeros(0, dtype=np.int64)
    if contact_indices.size and int(n_contact) > 0:
        if contact_indices.size <= int(n_contact):
            chosen = contact_indices
        else:
            order = torch.randperm(
                contact_indices.size, generator=gen_contact
            ).cpu().numpy()
            chosen = contact_indices[order[: int(n_contact)]]
        # Keep the first in-window contact frame in every batch: it is the
        # model's initial contact interval at t0.
        first = int(contact_indices[0])
        if first not in set(int(value) for value in chosen):
            chosen = np.unique(
                np.concatenate([chosen, np.asarray([first], dtype=chosen.dtype)])
            )
        t_contact = torch.as_tensor(case.contact.times[chosen], dtype=torch.float64)
        low_contact = torch.as_tensor(case.contact.low[chosen], dtype=torch.float64)
        up_contact = torch.as_tensor(case.contact.up[chosen], dtype=torch.float64)
        contact_rows = np.asarray(
            case.contact.origin_index[chosen], dtype=np.int64
        )
        if case.contact.reference is not None:
            contact_reference = torch.as_tensor(
                case.contact.reference[chosen], dtype=torch.float64
            )
    else:
        t_contact = torch.zeros(0, dtype=torch.float64)
        low_contact = torch.zeros(0, dtype=torch.float64)
        up_contact = torch.zeros(0, dtype=torch.float64)

    # Shock-position supervision: frame times of THIS case view, which for a
    # training subset are only training frames.  A held-out validation/test
    # subset contains different frame times, so the split remains enforced.
    shock_rows = np.zeros(0, dtype=np.int64)
    if int(n_shock_data) > 0:
        local = case.contact.indices()
        origin = (
            np.arange(case.contact.times.size, dtype=np.int64)
            if case.contact.origin_index is None
            else np.asarray(case.contact.origin_index, dtype=np.int64)
        )
        if origin.size != case.contact.times.size:
            raise SamplingError(
                "contact origin_index must have one entry per contact frame"
            )
        if origin.size and (
            origin.min() < 0 or origin.max() >= case.shock.valid.size
        ):
            raise SamplingError(
                "contact origin_index points outside the shock trajectory table"
            )
        # Training-time interpolation must not borrow a held-out neighbour.
        # subset_frames() supplies a supervision trajectory built only from
        # that view's frames; fall back to the full measured trajectory for
        # full cases and evaluation views.
        reference = getattr(case, "shock_supervision", None) or case.shock
        if local.size:
            times_local = np.asarray(case.contact.times[local], dtype=np.float64)
            slope_local = np.asarray([
                reference.has_slope(float(value)) for value in times_local
            ], dtype=bool)
            usable = local[
                (times_local >= t0 - 1.0e-15)
                & (times_local <= t_end + 1.0e-15)
                & slope_local
            ]
        else:
            usable = np.zeros(0, dtype=np.int64)
        if usable.size == 0:
            raise SamplingError(
                f"case {case.case_id!r}: no training frame carries a valid shock "
                "position label; autonomous shock training cannot run"
            )
        if usable.size <= int(n_shock_data):
            chosen = usable
        else:
            order = torch.randperm(
                usable.size, generator=gen_shock
            ).cpu().numpy()
            chosen = usable[order[: int(n_shock_data)]]
        first = int(usable[0])
        if first not in set(int(value) for value in chosen):
            chosen = np.unique(
                np.concatenate([chosen, np.asarray([first], dtype=chosen.dtype)])
            )
        t_shock_data = torch.as_tensor(
            case.contact.times[chosen], dtype=torch.float64
        )
        shock_rows = np.asarray(origin[chosen], dtype=np.int64)
    else:
        t_shock_data = torch.zeros(0, dtype=torch.float64)

    return CaseBatch(
        case_id=case.case_id,
        t_pde=t_pde, zeta_pde=zeta_pde,
        t_ic=t_ic, zeta_ic=zeta_ic,
        t_right=t_right,
        t_data=data["t"], radius_data=data["radius"],
        rho_data=data["rho"], u_data=data["u"], p_data=data["p"],
        valid_rho=data["valid_rho"], valid_u=data["valid_u"], valid_p=data["valid_p"],
        t_contact=t_contact, low_contact=low_contact, up_contact=up_contact,
        contact_reference=contact_reference,
        data_row_index=data_rows,
        contact_row_index=contact_rows,
        t_shock_data=t_shock_data,
        shock_row_index=shock_rows,
    )


def split_counts(total: int, n_cases: int) -> list[int]:
    """Equal split with the remainder assigned to the first cases."""
    if n_cases <= 0:
        raise SamplingError("at least one case is required")
    base, extra = divmod(int(total), int(n_cases))
    return [base + (1 if index < extra else 0) for index in range(n_cases)]


__all__ = [
    "CaseBatch",
    "SAMPLING_STREAM_OFFSETS",
    "SamplingError",
    "SamplingStreams",
    "sample_case_batch",
    "split_counts",
]
