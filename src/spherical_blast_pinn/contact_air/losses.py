"""The two losses and their real valid-sample counts.

``L_a`` updates AirNet; ``L_c`` updates ContactNet.  Both contain the same
shared mapped PDE residual and the same interface relation, but each stage
keeps only its target network's parameters trainable.  Freezing a network's
parameters never means detaching its inputs: the contact stage evaluates
AirNet functionally (frozen weights, live ``zeta``/``t``) so the PDE and the
data-position mapping can still carry gradients to ``ContactNet``.

The air data coordinate is recomputed here as

``zeta = (r - R_c(pred)) / (R_s - R_c(pred))``

using the predicted contact radius and the identified shock.  The contact
interval midpoint is never substituted for ``R_c`` and out-of-domain points
are counted, not clamped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .data import CaseData
from .mapping import MappedGeometry, Residuals, assemble_residuals
from .models import (
    AirFields,
    AirNet,
    ContactFields,
    Scales,
    ShockFields,
    TimeInput,
)
from .sampling import CaseBatch


class LossError(RuntimeError):
    """A loss term is non-finite or a sample set is malformed."""


@dataclass
class TermResult:
    total: torch.Tensor
    counts: dict[str, int] = field(default_factory=dict)
    parts: dict[str, float] = field(default_factory=dict)


def _zero(like: torch.Tensor) -> torch.Tensor:
    return torch.zeros((), dtype=like.dtype, device=like.device)


def _mse(value: torch.Tensor, scale: float) -> torch.Tensor:
    if value.numel() == 0:
        return _zero(value)
    return ((value / float(scale)) ** 2).mean()


def _flatten_checked(name: str, value: torch.Tensor, size: int) -> torch.Tensor:
    flat = value.reshape(-1)
    if flat.numel() != int(size):
        raise LossError(
            f"{name} has {flat.numel()} entries but {int(size)} were expected; "
            "shape mismatch would otherwise broadcast and compare unrelated points"
        )
    return flat


def _selected_difference(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten prediction/target/mask and select only the valid entries.

    Selection happens **after** flattening and **before** subtraction, so an
    ``[N,1]`` prediction and an ``[N]`` target cannot broadcast into ``[N,N]``.
    """
    size = pred.numel()
    if target.numel() != size or mask.numel() != size:
        raise LossError(
            f"prediction/target/mask sizes differ: {pred.numel()}, "
            f"{target.numel()}, {mask.numel()}"
        )
    pred_flat = pred.reshape(-1)
    target_flat = _flatten_checked("target", target, size)
    mask_flat = _flatten_checked("mask", mask, size).to(torch.bool)
    difference = pred_flat[mask_flat] - target_flat[mask_flat]
    if difference.numel() and not bool(torch.isfinite(difference).all()):
        bad = int(torch.count_nonzero(~torch.isfinite(difference)))
        raise LossError(
            f"{bad} valid data point(s) have a non-finite prediction/target; "
            "invalid labels must be marked by the mask, not by NaN under a true mask"
        )
    return difference, mask_flat


def _masked_mse(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, scale: float,
) -> tuple[torch.Tensor, int]:
    difference, selected = _selected_difference(pred, target, mask)
    count = int(selected.sum())
    if count == 0:
        return _zero(pred), 0
    squared = (difference / float(scale)) ** 2
    return squared.mean(), count


def masked_rmse(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, scale: float,
) -> tuple[float | None, int]:
    difference, selected = _selected_difference(pred, target, mask)
    count = int(selected.sum())
    if count == 0:
        return None, 0
    squared = (difference / float(scale)) ** 2
    return float(torch.sqrt(torch.mean(squared)).detach()), count


def _air_fields_at(
    net: AirNet,
    zeta: torch.Tensor,
    t: torch.Tensor,
    r0: torch.Tensor,
    scales: Scales,
    *,
    functional: bool = False,
    time_input: TimeInput | None = None,
) -> AirFields:
    zeta = zeta.reshape(-1, 1)
    t = t.reshape(-1, 1)
    r0 = r0.reshape(-1, 1)
    if functional:
        return net.forward_functional(
            zeta, t, r0, scales,
            detach_parameters=True, time_input=time_input,
        )
    return net(zeta, t, r0, scales, time_input=time_input)


def residual_scales(case: CaseData) -> dict[str, float]:
    """Named scales for the three PDE residuals, with their units."""
    s_rho = float(case.rho_scale)
    s_u = float(case.u_scale)
    s_p = float(case.p_scale)
    s_R = float(case.length_scale)
    gamma = float(case.gamma_air)
    T_star = s_R / s_u
    s_E = s_p / max(gamma - 1.0, 1.0e-12) + 0.5 * s_rho * s_u ** 2
    return {
        "rho": s_rho,
        "u": s_u,
        "p": s_p,
        "specific_energy": float(case.e_scale),
        "energy_density": s_E,
        "length": s_R,
        "time": T_star,
        "mass_residual": s_rho / T_star,
        "momentum_residual": s_rho * s_u / T_star,
        "energy_residual": s_E / T_star,
    }


def pde_loss(
    *,
    fields: AirFields,
    derivatives: dict[str, torch.Tensor],
    geometry: MappedGeometry,
    case: CaseData,
) -> TermResult:
    gamma = torch.full_like(fields.density, float(case.gamma_air))
    residuals = assemble_residuals(fields, derivatives, geometry, gamma=gamma)
    scales = residual_scales(case)
    mass_norm = _mse(residuals.mass, scales["mass_residual"])
    momentum_norm = _mse(residuals.momentum, scales["momentum_residual"])
    energy_norm = _mse(residuals.energy, scales["energy_residual"])
    total = mass_norm + momentum_norm + energy_norm
    return TermResult(
        total=total,
        counts={"pde_points": int(fields.density.numel())},
        parts={
            "pde_mass": float(residuals.mass.detach().pow(2).mean()) if residuals.mass.numel() else 0.0,
            "pde_momentum": float(residuals.momentum.detach().pow(2).mean()) if residuals.momentum.numel() else 0.0,
            "pde_energy": float(residuals.energy.detach().pow(2).mean()) if residuals.energy.numel() else 0.0,
            # Normalized components of the same total, for logging only.  They
            # do not change the total, the sampling, or any gradient.
            "pde_mass_normalised": float(mass_norm.detach()),
            "pde_momentum_normalised": float(momentum_norm.detach()),
            "pde_energy_normalised": float(energy_norm.detach()),
        },
    )


def air_ic_loss(
    net: AirNet,
    batch: CaseBatch,
    case: CaseData,
    scales: Scales,
    *,
    functional: bool = False,
    time_input: TimeInput | None = None,
) -> TermResult:
    """Uniform separated-air layer on ``0 < zeta < 1`` at ``t=t0``.

    There is no ambient sub-interval: the right edge is the shock surface.
    ``time_input`` defaults to ``case.time_input`` for the legacy callers; the
    trainer passes its fixed normalization so every AirNet term sees one clock.
    """
    zeta = batch.zeta_ic
    if zeta.numel() == 0:
        return TermResult(total=_zero(batch.t_ic), counts={"ic": 0})
    if time_input is None:
        time_input = case.time_input
    t = torch.full_like(zeta, float(case.t0))
    r0 = torch.full_like(zeta, float(case.charge_radius_m))
    fields = _air_fields_at(
        net, zeta, t, r0, scales,
        functional=functional, time_input=time_input,
    )
    term = (
        _mse(fields.density - case.rho_scale, case.rho_scale)
        + _mse(fields.velocity - case.u_scale, case.u_scale)
        + _mse(fields.pressure - case.p_scale, case.p_scale)
    )
    return TermResult(
        total=term, counts={"ic": int(zeta.numel())},
        parts={"ic": float(term.detach())},
    )


def interface_loss(
    *,
    air_at_contact: AirFields,
    contact: ContactFields,
    case: CaseData,
) -> TermResult:
    term = (
        _mse(air_at_contact.velocity - contact.speed, case.u_scale)
        + _mse(air_at_contact.pressure - contact.pressure, case.p_scale)
    )
    return TermResult(
        total=term,
        counts={"interface": int(contact.radius.numel())},
        parts={"interface": float(term.detach())},
    )


def finite_mach_rh_state(
    shock_speed: torch.Tensor,
    *,
    gamma: float,
    ambient_density: float,
    ambient_pressure: float,
) -> dict[str, torch.Tensor]:
    """Post-shock state of a finite-Mach shock into the ambient air.

    ``M_s = D_s/c_inf`` with ``c_inf = sqrt(gamma p_inf / rho_inf)``.  A sample
    with ``M_s <= 1`` is not a compression shock and is an error, not a state
    to be clamped.
    """
    c_inf = math.sqrt(float(gamma) * float(ambient_pressure) / float(ambient_density))
    mach = shock_speed / c_inf
    if not bool(torch.isfinite(mach).all()):
        raise LossError("shock Mach number is not finite")
    if not bool((mach > 1.0).all()):
        bad = mach.detach()[(mach <= 1.0)][:3]
        raise LossError(
            "the shock boundary sample has D_s <= c_inf at M_s="
            f"{bad.tolist()}; a compression shock requires M_s > 1"
        )
    g = float(gamma)
    rho_rh = float(ambient_density) * (g + 1.0) * mach ** 2 / (
        (g - 1.0) * mach ** 2 + 2.0
    )
    u_rh = 2.0 * c_inf / (g + 1.0) * (mach ** 2 - 1.0) / mach
    p_rh = float(ambient_pressure) * (
        2.0 * g * mach ** 2 - (g - 1.0)
    ) / (g + 1.0)
    return {"mach": mach, "density": rho_rh, "velocity": u_rh, "pressure": p_rh}


def right_loss(
    *,
    net: AirNet,
    batch: CaseBatch,
    case: CaseData,
    scales: Scales,
    functional: bool = False,
    shock_speed: torch.Tensor | None = None,
    time_input: TimeInput | None = None,
) -> TermResult:
    """Finite-Mach RH post-shock state at the inner side of ``zeta=1``.

    ``shock_speed`` is the predicted ``D_s`` in the autonomous-shock model.
    When it is ``None`` the measured trajectory is used (legacy conditional
    path).  The RH targets depend on whichever speed is supplied; they are not
    silently detached when the speed is predicted.  ``time_input`` defaults to
    ``case.time_input``; the trainer passes its fixed normalization.
    """
    t = batch.t_right
    if t.numel() == 0:
        return TermResult(total=_zero(batch.t_ic), counts={"right": 0})
    if time_input is None:
        time_input = case.time_input
    if shock_speed is None:
        _, measured_speed = case.shock_tensors(t.reshape(-1))
        speed = measured_speed.reshape(-1, 1)
    else:
        speed = shock_speed.reshape(-1, 1)
        if speed.numel() != t.numel():
            raise LossError(
                f"predicted shock speed has {speed.numel()} entries but the "
                f"right-boundary batch has {t.numel()} times"
            )
    state = finite_mach_rh_state(
        speed, gamma=case.gamma_air,
        ambient_density=case.ambient_density,
        ambient_pressure=case.ambient_pressure,
    )
    zeta = torch.ones_like(t)
    r0 = torch.full_like(t, float(case.charge_radius_m))
    fields = _air_fields_at(
        net, zeta, t, r0, scales,
        functional=functional, time_input=time_input,
    )
    term = (
        _mse(fields.density - state["density"], case.rho_scale)
        + _mse(fields.velocity - state["velocity"], case.u_scale)
        + _mse(fields.pressure - state["pressure"], case.p_scale)
    )
    return TermResult(
        total=term, counts={"right": int(t.numel())},
        parts={
            "right": float(term.detach()),
            "right_mach_min": float(state["mach"].detach().min()),
            "right_mach_max": float(state["mach"].detach().max()),
        },
    )


def shock_ic_loss(shock: ShockFields, case: CaseData) -> TermResult:
    """Soft initial shock position at ``t0``.

    The target is the precursor's ``Rs0 = R_sep + D_s_sep*epsilon``.  The
    branch is not hard-wired to it: the learned positive offset is what the
    loss moves, so the theoretical and measured initial positions can differ
    and both remain visible.
    """
    target = float(case.initial.Rs0)
    term = _mse(
        shock.radius.reshape(-1) - target, float(case.length_scale)
    )
    return TermResult(
        total=term, counts={"shock_ic": int(shock.radius.numel())},
        parts={"shock_ic": float(term.detach())},
    )


def shock_data_loss(
    shock: ShockFields, batch: CaseBatch, case: CaseData,
) -> TermResult:
    """Shock-position supervision from the extracted training trajectory.

    Only times sampled from the training-subset frames reach this term; the
    held-out validation/test shock labels are never read.  ``D_s`` labels are
    not added: the reference PCHIP derivative is a diagnostic, not a network
    speed target.
    """
    t = getattr(batch, "t_shock_data", None)
    if t is None or t.numel() == 0:
        return TermResult(total=_zero(shock.radius), counts={"shock_data": 0})
    # On a training frame subset, the interpolation must be built only from
    # that subset's frames; otherwise a PCHIP stencil could borrow a held-out
    # neighbouring frame.  ``shock_supervision`` is set by subset_frames().
    reference_trajectory = getattr(case, "shock_supervision", None)
    if reference_trajectory is None:
        reference_trajectory = case.shock
    reference, _ = reference_trajectory.position_and_derivative_torch(
        t.reshape(-1)
    )
    reference = reference.reshape(-1, 1)
    if reference.numel() != shock.radius.numel():
        raise LossError(
            f"shock data batch has {reference.numel()} labels but the prediction "
            f"has {shock.radius.numel()} values"
        )
    finite = torch.isfinite(reference)
    if not bool(finite.all()):
        raise LossError(
            "a valid training shock label is non-finite; the reference "
            "trajectory must not carry NaN under a sampled valid time"
        )
    term = _mse(shock.radius - reference, float(case.length_scale))
    return TermResult(
        total=term, counts={"shock_data": int(shock.radius.numel())},
        parts={"shock_data": float(term.detach())},
    )


def shock_speed_loss(
    shock: ShockFields, batch: CaseBatch, case: CaseData,
) -> TermResult:
    """Supervise predicted shock speed on the physical RH support."""
    t = getattr(batch, "t_right", None)
    if t is None or t.numel() == 0:
        return TermResult(total=_zero(shock.speed), counts={"shock_speed": 0})
    reference_trajectory = getattr(case, "shock_supervision", None)
    if reference_trajectory is None:
        reference_trajectory = case.shock
    _, reference_speed = reference_trajectory.position_and_derivative_torch(
        t.reshape(-1)
    )
    reference_speed = reference_speed.reshape(-1, 1)
    if reference_speed.numel() != shock.speed.numel():
        raise LossError(
            f"shock-speed batch has {reference_speed.numel()} labels but the "
            f"prediction has {shock.speed.numel()} values"
        )
    c_inf = math.sqrt(
        float(case.gamma_air) * float(case.ambient_pressure)
        / float(case.ambient_density)
    )
    valid = torch.isfinite(reference_speed) & (reference_speed > c_inf)
    if not bool(valid.any()):
        return TermResult(
            total=_zero(shock.speed), counts={"shock_speed": 0}
        )
    term = _mse(
        shock.speed[valid] - reference_speed[valid],
        float(case.u_scale),
    )
    return TermResult(
        total=term,
        counts={"shock_speed": int(valid.sum())},
        parts={"shock_speed": float(term.detach())},
    )


def shock_monotonicity_loss(
    shock: ShockFields, case: CaseData, *, margin_m_s: float = 50.0,
) -> TermResult:
    """Penalize super-critical shock speeds that violate outward monotonicity."""
    if not math.isfinite(float(margin_m_s)) or float(margin_m_s) < 0.0:
        raise LossError("shock monotonicity margin must be finite and non-negative")
    c_inf = math.sqrt(
        float(case.gamma_air) * float(case.ambient_pressure)
        / float(case.ambient_density)
    )
    floor = float(c_inf + margin_m_s)
    deficit = torch.clamp(floor - shock.speed.reshape(-1), min=0.0)
    term = _mse(deficit, float(case.u_scale))
    return TermResult(
        total=term,
        counts={"shock_monotonicity": int(deficit.numel())},
        parts={
            "shock_monotonicity": float(term.detach()),
            "shock_speed_min": float(shock.speed.detach().min()),
            "shock_speed_floor": floor,
        },
    )


def combine_shock(
    *, ic: TermResult, data: TermResult, rh: TermResult, pde: TermResult,
    ic_weight: float, data_weight: float, rh_weight: float, pde_weight: float,
    speed: TermResult | None = None, speed_weight: float = 0.0,
    monotonicity: TermResult | None = None,
    monotonicity_weight: float = 0.0,
) -> TermResult:
    """Weighted four-term shock-stage loss with traceable contributions."""
    terms = {
        "shock_ic": (ic, float(ic_weight)),
        "shock_data": (data, float(data_weight)),
        "shock_rh": (rh, float(rh_weight)),
        "shock_pde": (pde, float(pde_weight)),
    }
    if speed is not None:
        terms["shock_speed"] = (speed, float(speed_weight))
    if monotonicity is not None:
        terms["shock_monotonicity"] = (
            monotonicity, float(monotonicity_weight)
        )
    total = _zero(ic.total)
    counts: dict[str, int] = {}
    parts: dict[str, float] = {}
    for name, (term, weight) in terms.items():
        total = total + weight * term.total
        counts.update(term.counts)
        parts.update(term.parts)
        parts[f"{name}_weight"] = weight
        parts[f"{name}_weighted"] = weight * float(term.total.detach())
    return TermResult(total=total, counts=counts, parts=parts)


def data_coordinates(
    *, radius: torch.Tensor, t: torch.Tensor, contact: ContactFields,
    case: CaseData, shock_radius: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Recompute ``zeta`` from the predicted contact and the shock.

    ``contact.radius`` may be live (contact stage) or detached (air stage).
    ``shock_radius`` is the predicted ``R_s`` in the autonomous model; when it
    is ``None`` the measured trajectory is used (legacy path).  Points with
    ``L <= 0`` or ``zeta`` outside ``[0,1]`` are reported and excluded; they
    are never clamped into the domain.
    """
    radius = radius.reshape(-1, 1)
    t_flat = t.reshape(-1)
    rc = contact.radius.reshape(-1, 1)
    if rc.numel() != radius.numel():
        raise LossError(
            f"contact prediction has {rc.numel()} radii but the data batch has "
            f"{radius.numel()} points; the prediction must be evaluated at the "
            "observation times"
        )
    if shock_radius is None:
        measured_radius, _ = case.shock_tensors(t_flat)
        rs = measured_radius.reshape(-1, 1)
    else:
        rs = shock_radius.reshape(-1, 1)
        if rs.numel() != radius.numel():
            raise LossError(
                f"predicted shock radius has {rs.numel()} entries but the data "
                f"batch has {radius.numel()} points"
            )
    length = rs - rc
    positive = torch.isfinite(length) & (length > 0.0)
    safe_length = torch.where(positive, length, torch.ones_like(length))
    zeta = (radius - rc) / safe_length
    inside = positive & (zeta >= 0.0) & (zeta <= 1.0)
    zeta = torch.where(inside, zeta, torch.zeros_like(zeta))
    outside_count = int((~inside).detach().sum())
    return zeta, inside, outside_count


def domain_partition_counts(
    *, radius: torch.Tensor, contact_radius: torch.Tensor,
    shock_radius: torch.Tensor,
) -> dict[str, int]:
    """Count observations inside the contact, inside the shock, and outside.

    The split is reported separately because an autonomous shock that is too
    small excludes measurements on the shock side, while a contact surface
    that is too large excludes them on the contact side.  A single "outside"
    count cannot distinguish a shrinking predicted domain from a data problem.
    """
    radius = radius.reshape(-1)
    rc = contact_radius.reshape(-1)
    rs = shock_radius.reshape(-1)
    if not (radius.numel() == rc.numel() == rs.numel()):
        raise LossError("domain partition inputs must have the same length")
    below = radius < rc
    above = radius > rs
    length = rs - rc
    inside = (length > 0.0) & ~below & ~above
    return {
        "inside_contact": int(below.detach().sum()),
        "outside_shock": int(above.detach().sum()),
        "inside_domain": int(inside.detach().sum()),
    }


def air_data_loss(
    net: AirNet,
    batch: CaseBatch,
    case: CaseData,
    scales: Scales,
    contact: ContactFields,
    *,
    functional: bool = False,
    pressure_loss: str = "linear",
    shock_radius: torch.Tensor | None = None,
    time_input: TimeInput | None = None,
) -> TermResult:
    """Per-field masked data loss with the position mapping from ``R_c``/``R_s``.

    ``time_input`` defaults to ``case.time_input``; the trainer passes its
    fixed normalization so data, PDE, interface and RH terms share one clock.
    """
    if time_input is None:
        time_input = case.time_input
    if batch.t_data.numel() == 0:
        return TermResult(total=_zero(batch.t_ic), counts={
            "data_rho": 0, "data_u": 0, "data_p": 0,
            "data_domain_valid": 0, "data_outside_domain": 0,
            "data_inside_contact": 0, "data_outside_shock": 0,
        })
    zeta, inside, outside_count = data_coordinates(
        radius=batch.radius_data, t=batch.t_data, contact=contact, case=case,
        shock_radius=shock_radius,
    )
    if shock_radius is None:
        predicted_rs, _ = case.shock_tensors(batch.t_data.reshape(-1))
    else:
        predicted_rs = shock_radius
    partition = domain_partition_counts(
        radius=batch.radius_data, contact_radius=contact.radius,
        shock_radius=predicted_rs,
    )
    inside = inside.reshape(-1)
    in_domain = int(inside.detach().sum())
    if in_domain == 0:
        raise LossError(
            "all sampled air data points fall outside the current (R_c, R_s) "
            "domain; training must not report a normal data term after silently "
            "dropping the whole batch"
        )
    r0 = torch.full_like(batch.t_data, float(case.charge_radius_m))
    fields = _air_fields_at(
        net, zeta, batch.t_data, r0, scales,
        functional=functional, time_input=time_input,
    )
    if pressure_loss not in ("linear", "log"):
        raise LossError(f"unknown pressure_data_loss {pressure_loss!r}")
    total = _zero(fields.density)
    counts: dict[str, int] = {}
    parts: dict[str, float] = {}
    for name, pred, target, mask, scale in (
        ("rho", fields.density, batch.rho_data, batch.valid_rho, case.rho_scale),
        ("u", fields.velocity, batch.u_data, batch.valid_u, case.u_scale),
        ("p", fields.pressure, batch.p_data, batch.valid_p, case.p_scale),
    ):
        if name == "p" and pressure_loss == "log":
            # The target floor is the documented ambient-pressure convention.
            # The prediction must NOT use that floor: clamping the prediction
            # at p_amb makes d(loss)/d(pred)=0 for under-predicted points below
            # ambient, which is exactly the regime the log loss is meant to
            # correct.  A tiny positive floor keeps the gradient alive.
            target_floor = float(case.ambient_pressure)
            pred_floor = 1.0  # Pa; negligible against p_amb ~ 1e5 Pa
            pred_use = torch.log(torch.clamp(pred, min=pred_floor))
            target_use = torch.log(torch.clamp(target, min=target_floor))
            term, count = _masked_mse(
                pred_use, target_use, mask & inside, 1.0
            )
        else:
            term, count = _masked_mse(pred, target, mask & inside, scale)
        total = total + term
        counts[f"data_{name}"] = count
        parts[f"data_{name}"] = float(term.detach())
    radius_num = int(batch.radius_data.numel())
    counts["data_domain_valid"] = in_domain
    counts["data_outside_domain"] = outside_count
    counts["data_inside_contact"] = partition["inside_contact"]
    counts["data_outside_shock"] = partition["outside_shock"]
    parts["data_inside_contact_fraction"] = (
        partition["inside_contact"] / float(radius_num) if radius_num else 0.0
    )
    parts["data_outside_shock_fraction"] = (
        partition["outside_shock"] / float(radius_num) if radius_num else 0.0
    )
    return TermResult(total=total, counts=counts, parts=parts)


def contact_ic_loss(contact: ContactFields, case: CaseData) -> TermResult:
    """Initial condition constrains the contact position only."""
    target_radius = float(case.precursor["Rc0"])
    term = _mse(contact.radius - target_radius, case.length_scale)
    return TermResult(
        total=term, counts={"contact_ic": int(contact.radius.numel())},
        parts={"contact_ic": float(term.detach())},
    )


def _contact_outside_distance(
    contact: ContactFields, batch: CaseBatch, case: CaseData,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Return ``(distance, low, up, count)`` with distance in metres."""
    if batch.t_contact.numel() == 0:
        empty = torch.zeros(
            0, dtype=contact.radius.dtype, device=contact.radius.device
        )
        return empty, empty, empty, 0
    radius = contact.radius.reshape(-1)
    if radius.numel() != batch.t_contact.reshape(-1).numel():
        raise LossError(
            f"contact prediction has {radius.numel()} rows but the batch has "
            f"{batch.t_contact.numel()} contact labels; the prediction must be "
            "evaluated at batch.t_contact"
        )
    low = _flatten_checked("low_contact", batch.low_contact, radius.numel())
    up = _flatten_checked("up_contact", batch.up_contact, radius.numel())
    if not bool(torch.isfinite(radius).all()):
        raise LossError("contact prediction contains non-finite radii")
    if not bool((low <= up).all()):
        raise LossError("contact labels have R_c,low > R_c,up")
    below = torch.clamp(low - radius, min=0.0)
    above = torch.clamp(radius - up, min=0.0)
    return below + above, low, up, int(radius.numel())


def _contact_cell_width(case: CaseData) -> float:
    """One contact-cell width for this case, used as the local loss scale.

    The contact interval is zero or one ALE cell wide; the median positive
    interval is that cell.  If a case has no positive interval at all, fall
    back to the current 50,000-cell / 100 R0 mesh cell width R0/500.
    """
    widths = torch.as_tensor(
        case.contact.up - case.contact.low, dtype=torch.float64
    )
    positive = widths[widths > 0.0]
    if positive.numel():
        return float(torch.median(positive))
    return float(case.charge_radius_m) / 500.0


def _contact_violation_values(
    contact: ContactFields, batch: CaseBatch, case: CaseData,
) -> tuple[torch.Tensor, int]:
    distance, _low, _up, count = _contact_outside_distance(contact, batch, case)
    if count == 0:
        return distance, 0
    return (distance / float(case.length_scale)) ** 2, count


def contact_data_loss(
    contact: ContactFields,
    batch: CaseBatch,
    case: CaseData,
    *,
    normalization: str = "separation_radius",
    loss_shape: str = "quadratic",
    beta: float = 1.0,
    delta: float = 1.0,
) -> TermResult:
    """Contact-interval supervision with an explicit error scale.

    ``normalization='separation_radius'`` is the historical behaviour.
    ``normalization='interval_width'`` divides each label's outside distance by
    its own interval width (floored at one cell), so the residual is measured
    in contact cells.  ``loss_shape='smooth_l1'`` is a Huber loss in those
    normalized units; ``beta`` is the fixed loss-balancing coefficient.
    """
    if normalization not in ("separation_radius", "interval_width", "charge_radius"):
        raise LossError(f"unknown contact normalization {normalization!r}")
    if loss_shape not in ("quadratic", "smooth_l1"):
        raise LossError(f"unknown contact loss shape {loss_shape!r}")
    if not math.isfinite(float(beta)) or float(beta) <= 0.0:
        raise LossError("contact loss beta must be finite and positive")
    if not math.isfinite(float(delta)) or float(delta) <= 0.0:
        raise LossError("contact smooth-L1 delta must be finite and positive")

    distance, low, up, count = _contact_outside_distance(contact, batch, case)
    if count == 0:
        return TermResult(total=_zero(contact.radius), counts={"contact_data": 0})

    width = up - low
    cell_scale = torch.clamp(width, min=_contact_cell_width(case))
    if normalization == "separation_radius":
        scale = torch.full_like(distance, float(case.length_scale))
    elif normalization == "charge_radius":
        scale = torch.full_like(distance, float(case.charge_radius_m))
    else:
        scale = cell_scale
    residual = distance / scale
    if loss_shape == "quadratic":
        loss = residual * residual
    else:
        magnitude = torch.abs(residual)
        loss = torch.where(
            magnitude <= float(delta),
            0.5 * residual * residual,
            float(delta) * (magnitude - 0.5 * float(delta)),
        )
    raw = loss.mean()
    term = float(beta) * raw
    cells = distance / cell_scale
    return TermResult(
        total=term,
        counts={"contact_data": count},
        parts={
            "contact_data": float(term.detach()),
            "contact_data_raw": float(raw.detach()),
            "contact_data_cells_rmse": float(
                torch.sqrt(torch.mean(cells * cells)).detach()
            ),
        },
    )


def contact_violation_rmse(
    contact: ContactFields, batch: CaseBatch, case: CaseData
) -> tuple[float | None, int]:
    values, count = _contact_violation_values(contact, batch, case)
    if count == 0:
        return None, 0
    return float(torch.sqrt(torch.mean(values)).detach()), count


def contact_violation_cells_rmse(
    contact: ContactFields, batch: CaseBatch, case: CaseData
) -> tuple[float | None, int]:
    """Unweighted RMSE in contact-cell units, for diagnostics only."""
    distance, low, up, count = _contact_outside_distance(contact, batch, case)
    if count == 0:
        return None, 0
    scale = torch.clamp(up - low, min=_contact_cell_width(case))
    cells = distance / scale
    return float(torch.sqrt(torch.mean(cells * cells)).detach()), count


def contact_point_loss(
    contact: ContactFields,
    batch: CaseBatch,
    case: CaseData,
    *,
    scale: str = "separation_radius",
) -> TermResult:
    """Pointwise contact target from the spherical-shell alpha reconstruction.

    ``batch.contact_reference`` is the derived sub-cell interface position.
    The interval remains the data uncertainty and is not used in this term.
    """
    reference = getattr(batch, "contact_reference", None)
    if reference is None:
        raise LossError(
            "point contact target requires contact_reference in the batch/cache"
        )
    radius = contact.radius.reshape(-1)
    target = _flatten_checked("contact_reference", reference, radius.numel())
    count = int(radius.numel())
    if count == 0:
        return TermResult(total=_zero(contact.radius), counts={"contact_data": 0})
    if not bool(torch.isfinite(target).all()):
        raise LossError("contact reference contains non-finite values")
    if scale == "separation_radius":
        denominator = float(case.length_scale)
    elif scale == "cell_width":
        denominator = _contact_cell_width(case)
    else:
        raise LossError(f"unknown contact point scale {scale!r}")
    error = (radius - target) / float(denominator)
    raw = torch.mean(error * error)
    cells = (radius - target) / _contact_cell_width(case)
    return TermResult(
        total=raw,
        counts={"contact_data": count},
        parts={
            "contact_data": float(raw.detach()),
            "contact_data_raw": float(raw.detach()),
            "contact_data_cells_rmse": float(
                torch.sqrt(torch.mean(cells * cells)).detach()
            ),
        },
    )


def contact_point_rmse(
    contact: ContactFields,
    batch: CaseBatch,
    case: CaseData,
    *,
    scale: str = "separation_radius",
) -> tuple[float | None, int]:
    reference = getattr(batch, "contact_reference", None)
    if reference is None:
        return None, 0
    radius = contact.radius.reshape(-1)
    target = _flatten_checked("contact_reference", reference, radius.numel())
    if radius.numel() == 0:
        return None, 0
    denominator = (
        float(case.length_scale) if scale == "separation_radius"
        else _contact_cell_width(case)
    )
    error = (radius - target) / float(denominator)
    return float(torch.sqrt(torch.mean(error * error)).detach()), int(radius.numel())


def combine_air(
    *, pde: TermResult, ic: TermResult, interface: TermResult,
    right: TermResult, data: TermResult, lambda_pde: float, lambda_data: float,
) -> TermResult:
    total = (
        float(lambda_pde) * pde.total
        + float(lambda_data) * data.total
        + 1.0 * ic.total
        + 1.0 * interface.total
        + 1.0 * right.total
    )
    counts = {**pde.counts, **ic.counts, **interface.counts, **right.counts, **data.counts}
    parts = {**pde.parts, **ic.parts, **interface.parts, **right.parts, **data.parts}
    return TermResult(total=total, counts=counts, parts=parts)


def combine_contact(
    *, pde: TermResult, ic: TermResult, interface: TermResult, data: TermResult,
    lambda_pde: float, lambda_data: float, contact_data_weight: float = 1.0,
) -> TermResult:
    total = (
        float(lambda_pde) * pde.total
        + float(lambda_data) * float(contact_data_weight) * data.total
        + 1.0 * ic.total
        + 1.0 * interface.total
    )
    counts = {**pde.counts, **ic.counts, **interface.counts, **data.counts}
    parts = {**pde.parts, **ic.parts, **interface.parts, **data.parts}
    return TermResult(total=total, counts=counts, parts=parts)


def schedule_weights(loop: int, n_schedule: int) -> tuple[float, float]:
    """Return ``(lambda_pde, lambda_data)`` for the 0.9->0.3 data schedule."""
    if n_schedule <= 0:
        raise LossError("n_schedule must be positive")
    progress = min(max(float(loop) / float(n_schedule), 0.0), 1.0)
    lambda_data = 0.3 + 0.3 * (1.0 + math.cos(math.pi * progress))
    return 1.0 - lambda_data, lambda_data


__all__ = [
    "LossError",
    "TermResult",
    "air_data_loss",
    "air_ic_loss",
    "combine_air",
    "combine_contact",
    "combine_shock",
    "contact_data_loss",
    "contact_ic_loss",
    "contact_point_loss",
    "contact_point_rmse",
    "contact_violation_cells_rmse",
    "contact_violation_rmse",
    "data_coordinates",
    "domain_partition_counts",
    "finite_mach_rh_state",
    "interface_loss",
    "masked_rmse",
    "pde_loss",
    "residual_scales",
    "right_loss",
    "schedule_weights",
    "shock_data_loss",
    "shock_ic_loss",
    "shock_monotonicity_loss",
    "shock_speed_loss",
]
