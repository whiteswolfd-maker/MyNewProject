"""Shared ContactNet and AirNet.

``ContactNet`` maps physical time ``t`` to ``R_c``.  ``R_c`` is parameterised
as ``R_s(t) * sigmoid(raw)`` so it stays inside the identified external shock;
``dR_c/dt`` is formed from the full product rule, including the measured
``dR_s/dt = D_s`` and the autograd derivative of ``raw``.  ``R0`` is used only
as the physical lower bound in the ``bounded_rs`` geometry, never as an MLP
input.  ``AirNet`` maps ``(zeta, t)`` to ``(rho, u, p)``;
``e = p/((gamma_a-1) rho)`` is derived.

The two networks share parameters across all training radii.  They support three
explicit time-input conventions:

``zscore``
    ``x_t = (t - mean_s) / std_s`` using fixed training-frame statistics.
    These buffers are saved with the weights for all subsequent evaluations.

``legacy``
    ``x_t = t / time_reference_s``.  This is the historical convention; it does
    not remove the per-case origin and does not align similarity stages.

``similarity``
    ``T_star = case.time_scale = R_sep / u_a_sep`` and
    ``theta = (t - case.t0) / T_star``, then
    ``x_t = theta / similarity_input_divisor``.  The divisor is only a fixed
    numerical input scale (64.0 in this experiment); it is not a physical
    constant and is never selected from validation error. A supplied window
    overrides this scale with ``t_end - t0``.

The conversion is shared by the normal and functional AirNet paths.  ``t``
remains physical seconds in every derivative: the scaling is inside the
autograd graph, which supplies the appropriate chain rule.  ``zeta`` is never rescaled.

``AirNet.forward_functional(..., detach_parameters=True)`` evaluates the same
network with frozen parameter values.  The contact stage uses it so gradients
can flow through ``zeta``/``t`` into ``ContactNet`` without populating any
``AirNet`` parameter gradient; this is parameter isolation, not ``no_grad`` on
the physical residual.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F


class ModelError(RuntimeError):
    """A network input or physical closure is invalid."""


TIME_INPUT_MODES = ("legacy", "similarity", "zscore")
SIMILARITY_INPUT_DIVISOR_DEFAULT = 64.0


@dataclass(frozen=True)
class TimeInput:
    """Per-case origin and physical time scale for the similarity input.

    ``origin`` is the model time ``t0`` in seconds and ``scale`` is
    ``R_sep/u_a_sep`` in seconds.  Both are physical quantities; the network
    divisor is a separate numerical input scale stored on the network.

    ``window`` is the optional physical training window ``t_end - t0``.  When
    it is set, the similarity input is ``(t - origin)/window`` and lies in
    ``[0, 1]``; the divisor is not applied.  It is a numerical coordinate
    normalization, not a physical time.
    """

    origin: float
    scale: float
    window: float | None = None

    def __post_init__(self) -> None:
        origin = float(self.origin)
        scale = float(self.scale)
        if not math.isfinite(origin):
            raise ModelError("time-input origin must be finite")
        if not math.isfinite(scale) or scale <= 0.0:
            raise ModelError("time-input scale must be finite and positive")
        if self.window is not None:
            window = float(self.window)
            if not math.isfinite(window) or window <= 0.0:
                raise ModelError("time-input window must be finite and positive")
            object.__setattr__(self, "window", window)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "scale", scale)


def _validate_time_input_mode(mode: str) -> str:
    value = str(mode)
    if value not in TIME_INPUT_MODES:
        raise ModelError(
            f"time input mode must be one of {TIME_INPUT_MODES}, got {value!r}"
        )
    return value


def _validate_divisor(value: float) -> float:
    divisor = float(value)
    if not math.isfinite(divisor) or divisor <= 0.0:
        raise ModelError("similarity input divisor must be finite and positive")
    return divisor


@dataclass(frozen=True)
class JWLClosure:
    A: torch.Tensor
    B: torch.Tensor
    C: torch.Tensor
    R1: torch.Tensor
    R2: torch.Tensor
    omega: torch.Tensor
    V_sep: torch.Tensor
    R_sep: torch.Tensor

    def pressure(self, V: torch.Tensor) -> torch.Tensor:
        return (
            self.A * torch.exp(-self.R1 * V)
            + self.B * torch.exp(-self.R2 * V)
            + self.C / torch.clamp(V, min=1.0e-12) ** (1.0 + self.omega)
        )


@dataclass(frozen=True)
class Scales:
    rho: torch.Tensor
    u: torch.Tensor
    p: torch.Tensor
    e: torch.Tensor
    gamma: torch.Tensor


@dataclass(frozen=True)
class ContactFields:
    radius: torch.Tensor
    speed: torch.Tensor
    sigmoid: torch.Tensor
    raw: torch.Tensor
    pressure: torch.Tensor
    relative_volume: torch.Tensor


@dataclass(frozen=True)
class AirFields:
    density: torch.Tensor
    velocity: torch.Tensor
    pressure: torch.Tensor
    specific_energy: torch.Tensor


def _mlp(input_dim: int, width: int, depth: int, *, dtype, device) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = input_dim
    for _ in range(int(depth)):
        linear = nn.Linear(last, int(width), dtype=dtype, device=device)
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        layers.append(nn.Tanh())
        last = int(width)
    final = nn.Linear(last, 1, dtype=dtype, device=device)
    nn.init.xavier_uniform_(final.weight)
    nn.init.zeros_(final.bias)
    layers.append(final)
    return nn.Sequential(*layers)


class _TimeNetwork(nn.Module):
    """Apply the same differentiable time transform in both networks."""

    def __init__(self, mode: str, dtype: torch.dtype, device) -> None:
        super().__init__()
        self.time_input_mode = _validate_time_input_mode(mode)
        if self.time_input_mode == "zscore":
            self.register_buffer("time_stats", torch.zeros(2, dtype=dtype, device=device))

    def scaled_time(
        self, t: torch.Tensor, time_input: TimeInput | None = None
    ) -> torch.Tensor:
        """Return the network time argument without breaking autograd.

        In similarity mode the origin and scale are required per case.  The
        physical ``t`` is never detached, so any later ``grad(..., t)`` remains
        a derivative with respect to seconds.
        """
        if self.time_input_mode == "zscore":
            mean, std = self.time_stats.unbind()
            if not std > 0:
                raise ModelError("fit or load training time statistics before use")
            return (t - mean) / std
        if self.time_input_mode == "legacy":
            return t / self.time_reference_s
        if time_input is None:
            raise ModelError(
                "similarity time input requires TimeInput(case.t0, case.time_scale)"
            )
        if time_input.window is not None:
            return (t - time_input.origin) / time_input.window
        return (t - time_input.origin) / (
            time_input.scale * self.similarity_input_divisor
        )

    def _time_description(self) -> dict[str, Any]:
        if self.time_input_mode == "zscore":
            return {
                "time_input": "zscore",
                "time_origin_rule": "training_contact_frame_mean_s",
                "time_scale_rule": "training_contact_frame_std_s_ddof0",
            }
        if self.time_input_mode == "legacy":
            return {
                "time_input": "legacy",
                "time_origin_rule": "zero",
                "time_scale_rule": "time_reference_s",
                "similarity_input_divisor": self.similarity_input_divisor,
            }
        return {
            "time_input": "similarity",
            "time_origin_rule": "case.t0",
            "time_scale_rule": "case.t_end - case.t0 (window)",
            "similarity_input_divisor": self.similarity_input_divisor,
        }


class ContactNet(_TimeNetwork):
    """``t -> R_c``; ``R0`` is only the bounded_rs physical lower bound."""

    def __init__(self, *, width: int = 50, depth: int = 5, dtype=torch.float64,
                 device="cpu", time_reference_s: float = 1.0,
                 time_input_mode: str = "legacy",
                 similarity_input_divisor: float = SIMILARITY_INPUT_DIVISOR_DEFAULT,
                 contact_output: str = "sigmoid_rs",
                 time_features: str = "linear",
                 chebyshev_degree: int = 0) -> None:
        super().__init__(time_input_mode, dtype, device)
        if not math.isfinite(float(time_reference_s)) or float(time_reference_s) <= 0.0:
            raise ModelError("time_reference_s must be finite and positive")
        self.dtype = dtype
        self.device = device
        self.time_reference_s = float(time_reference_s)
        self.similarity_input_divisor = _validate_divisor(similarity_input_divisor)
        if contact_output not in (
            "sigmoid_rs", "softplus_shift", "bounded_rs"
        ):
            raise ModelError(
                "contact_output must be 'sigmoid_rs', 'softplus_shift' "
                "or 'bounded_rs'"
            )
        if time_features not in ("linear", "log1p", "sqrt", "chebyshev"):
            raise ModelError(
                "time_features must be 'linear', 'log1p', 'sqrt' or 'chebyshev'"
            )
        degree = int(chebyshev_degree)
        if time_features == "chebyshev" and degree < 1:
            raise ModelError(
                "chebyshev time features require chebyshev_degree >= 1"
            )
        if time_features != "chebyshev" and degree != 0:
            raise ModelError(
                "chebyshev_degree is only valid with time_features='chebyshev'"
            )
        self.contact_output = contact_output
        self.time_features = time_features
        self.chebyshev_degree = degree
        if time_features == "linear":
            input_dim = 1
        elif time_features == "chebyshev":
            input_dim = degree
        else:
            input_dim = 2
        self.net = _mlp(input_dim, width, depth, dtype=dtype, device=device)
        if time_features == "chebyshev":
            self.poly = nn.Linear(input_dim, 1, dtype=dtype, device=device)
            nn.init.zeros_(self.poly.weight)
            nn.init.zeros_(self.poly.bias)
        else:
            self.poly = None

    def _features(self, t_scaled: torch.Tensor) -> torch.Tensor:
        if self.time_features == "linear":
            return t_scaled
        if self.time_features == "chebyshev":
            x = 2.0 * torch.clamp(t_scaled, min=0.0, max=1.0) - 1.0
            terms = [x]
            previous, current = torch.ones_like(x), x
            for _ in range(2, self.chebyshev_degree + 1):
                previous, current = current, 2.0 * x * current - previous
                terms.append(current)
            return torch.cat(terms, dim=-1)
        if self.time_features == "log1p":
            extra = torch.log1p(torch.clamp(t_scaled, min=0.0)) / math.log(2.0)
        else:  # sqrt
            extra = torch.sqrt(torch.clamp(t_scaled, min=0.0) + 1.0e-6)
        return torch.cat([t_scaled, extra], dim=-1)

    def forward(
        self,
        t: torch.Tensor,
        r0: torch.Tensor,
        shock_radius: torch.Tensor,
        shock_speed: torch.Tensor,
        closure: JWLClosure,
        *,
        time_input: TimeInput | None = None,
        create_graph: bool = True,
    ) -> ContactFields:
        if not (
            t.shape == r0.shape == shock_radius.shape == shock_speed.shape
        ):
            raise ModelError(
                "t, R0, R_s and dR_s/dt must have the same shape"
            )
        t_leaf = (t if t.requires_grad else t.detach()).reshape(-1, 1).requires_grad_(True)
        r0_in = r0.reshape(-1, 1)
        rs_in = shock_radius.reshape(-1, 1)
        ds_in = shock_speed.reshape(-1, 1)
        # The MLP sees a dimensionless time; the conversion stays in the
        # autograd graph, so raw_t below is still d(raw)/dt in 1/s and speed
        # stays m/s.
        t_scaled = self.scaled_time(t_leaf, time_input)
        features = self._features(t_scaled)
        raw = self.net(features)
        if self.poly is not None:
            raw = raw + self.poly(features)
        raw_t = torch.autograd.grad(
            raw.sum(), t_leaf, create_graph=create_graph, retain_graph=create_graph
        )[0]
        s = torch.sigmoid(raw)
        if self.contact_output == "sigmoid_rs":
            radius = rs_in * s
            # Full product rule: R_s(t) sigmoid(raw(t)).
            speed = ds_in * s + rs_in * s * (1.0 - s) * raw_t
        elif self.contact_output == "softplus_shift":
            # Paper-style direct radius.  softplus(raw) is dimensionless, so
            # it is scaled by R0 before adding to the physical lower bound.
            radius = r0_in * (1.0 + F.softplus(raw))
            speed = r0_in * s * raw_t
        else:
            # Lower-bounded and upper-bounded moving-domain form:
            #   R0 < R_c < R_s, no hard cap and no zero-gradient branch.
            # The paper's charge-radius lower bound is retained; the upper
            # bound is the identified shock, required because the air layer
            # ends at R_s.
            radius = r0_in + (rs_in - r0_in) * s
            speed = ds_in * s + (rs_in - r0_in) * s * (1.0 - s) * raw_t
        V = closure.V_sep * (radius / closure.R_sep) ** 3
        pressure = closure.pressure(V)
        if not bool(torch.isfinite(radius).all() and torch.isfinite(speed).all()):
            raise ModelError("contact radius or speed is not finite")
        return ContactFields(
            radius=radius, speed=speed, sigmoid=s, raw=raw,
            pressure=pressure, relative_volume=V,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "name": "ContactNet",
            "inputs": ["t_s"],
            "r0_geometry_role": "physical lower bound in bounded_rs",
            "geometry": {
                "sigmoid_rs": "R_c = R_s(t) * sigmoid(raw)",
                "softplus_shift": "R_c = R0 * (1 + softplus(raw))",
                "bounded_rs": "R_c = R0 + (R_s(t)-R0)*sigmoid(raw)",
            }[self.contact_output],
            "contact_output": self.contact_output,
            "time_features": self.time_features,
            "chebyshev_degree": self.chebyshev_degree,
            "width": self.net[0].out_features,
            "depth": sum(isinstance(m, nn.Linear) for m in self.net) - 1,
            "parameters": sum(p.numel() for p in self.parameters()),
            "time_reference_s": self.time_reference_s,
            **self._time_description(),
        }


class AirNet(_TimeNetwork):
    """``(zeta, t) -> (rho, u, p)`` with positive density/pressure."""

    def __init__(self, *, width: int = 32, depth: int = 10, dtype=torch.float64,
                 device="cpu", time_reference_s: float = 1.0,
                 time_input_mode: str = "legacy", field_normalization: str = "physical",
                 similarity_input_divisor: float = SIMILARITY_INPUT_DIVISOR_DEFAULT) -> None:
        super().__init__(time_input_mode, dtype, device)
        if field_normalization not in ("physical", "zscore"):
            raise ModelError("field_normalization must be 'physical' or 'zscore'")
        self.field_normalization = field_normalization
        if field_normalization == "zscore":
            # Rows are rho, u, p. Columns are the training mean and population std.
            self.register_buffer("field_stats", torch.zeros((3, 2), dtype=dtype, device=device))
        if not math.isfinite(float(time_reference_s)) or float(time_reference_s) <= 0.0:
            raise ModelError("time_reference_s must be finite and positive")
        self.time_reference_s = float(time_reference_s)
        self.similarity_input_divisor = _validate_divisor(similarity_input_divisor)
        layers: list[nn.Module] = []
        last = 2
        for _ in range(int(depth)):
            linear = nn.Linear(last, int(width), dtype=dtype, device=device)
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.Tanh())
            last = int(width)
        self.trunk = nn.Sequential(*layers)
        self.head_rho = nn.Linear(width, 1, dtype=dtype, device=device)
        self.head_u = nn.Linear(width, 1, dtype=dtype, device=device)
        self.head_p = nn.Linear(width, 1, dtype=dtype, device=device)
        for head in (self.head_rho, self.head_u, self.head_p):
            nn.init.xavier_uniform_(head.weight)
            nn.init.zeros_(head.bias)
        self.dtype = dtype
        self.device = device

    def _network_inputs(
        self,
        zeta: torch.Tensor,
        t: torch.Tensor,
        time_input: TimeInput | None,
    ) -> torch.Tensor:
        """Build the AirNet feature vector ``[zeta, scaled_time]``."""
        return torch.cat([zeta, self.scaled_time(t, time_input)], dim=-1)

    def forward(
        self, zeta: torch.Tensor, t: torch.Tensor, scales: Scales,
        *, time_input: TimeInput | None = None,
    ) -> AirFields:
        if zeta.shape != t.shape:
            raise ModelError("zeta and t must have the same shape")
        # Dimensionless time; derivatives are still taken with respect to the
        # physical t passed in, because the conversion is part of the graph.
        hidden = self.trunk(self._network_inputs(zeta, t, time_input))
        return self._heads(hidden, scales)

    def _heads(self, hidden: torch.Tensor, scales: Scales) -> AirFields:
        rho_raw = self.head_rho(hidden)
        u_raw = self.head_u(hidden)
        p_raw = self.head_p(hidden)
        return self._decode(rho_raw, u_raw, p_raw, scales)

    @staticmethod
    def valid_field_stats(stats: torch.Tensor) -> bool:
        return bool(torch.isfinite(stats).all() and (stats[:, 1] > 0).all()
                    and stats[0, 0] > 0 and stats[2, 0] > 0)

    @staticmethod
    def _positive_field(raw: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        # A shifted Softplus in standardized coordinates with lower bound
        # -mean/std. The shift is inverse_softplus(mean/std), so raw=0
        # decodes to the mean. Cancel the two mean terms analytically.
        mean, std = stats.unbind()
        ratio = mean / std
        shift = ratio + torch.log(-torch.expm1(-ratio))
        return std * F.softplus(raw + shift)

    def _decode(self, rho_raw: torch.Tensor, u_raw: torch.Tensor,
                p_raw: torch.Tensor, scales: Scales) -> AirFields:
        """Restore physical fields inside autograd for both forward paths."""
        if self.field_normalization == "zscore":
            if not self.valid_field_stats(self.field_stats):
                raise ModelError("fit or load training field statistics before use")
            rho_stats, u_stats, p_stats = self.field_stats.unbind()
            density = self._positive_field(rho_raw, rho_stats)
            velocity = u_stats[0] + u_stats[1] * u_raw
            pressure = self._positive_field(p_raw, p_stats)
        else:
            density = scales.rho * F.softplus(rho_raw)
            pressure = scales.p * F.softplus(p_raw)
            velocity = scales.u * u_raw
        energy = pressure / (
            torch.clamp(scales.gamma - 1.0, min=1.0e-12)
            * torch.clamp(density, min=1.0e-30)
        )
        if not bool(
            torch.isfinite(density).all()
            and torch.isfinite(velocity).all()
            and torch.isfinite(pressure).all()
        ):
            raise ModelError("air fields are not finite")
        return AirFields(
            density=density, velocity=velocity, pressure=pressure,
            specific_energy=energy,
        )

    def forward_functional(
        self,
        zeta: torch.Tensor,
        t: torch.Tensor,
        scales: Scales,
        *,
        detach_parameters: bool = True,
        time_input: TimeInput | None = None,
    ) -> AirFields:
        """Evaluate with frozen parameters but live inputs.

        Every ``Linear`` uses detached weight/bias when
        ``detach_parameters=True``.  Gradients with respect to ``zeta``/``t``
        remain, so a ContactNet-dependent ``zeta`` still receives its gradient.
        The time conversion is the same as :meth:`forward`.
        """
        if zeta.shape != t.shape:
            raise ModelError("zeta and t must have the same shape")
        hidden = self._network_inputs(zeta, t, time_input)
        for module in self.trunk:
            if isinstance(module, nn.Linear):
                weight = module.weight.detach() if detach_parameters else module.weight
                bias = module.bias.detach() if detach_parameters else module.bias
                hidden = F.linear(hidden, weight, bias)
            elif isinstance(module, nn.Tanh):
                hidden = F.tanh(hidden)
            else:  # pragma: no cover - architecture is fixed
                raise ModelError(f"unsupported trunk module {type(module).__name__}")
        if detach_parameters:
            out_rho = F.linear(hidden, self.head_rho.weight.detach(), self.head_rho.bias.detach())
            out_u = F.linear(hidden, self.head_u.weight.detach(), self.head_u.bias.detach())
            out_p = F.linear(hidden, self.head_p.weight.detach(), self.head_p.bias.detach())
        else:
            out_rho = self.head_rho(hidden)
            out_u = self.head_u(hidden)
            out_p = self.head_p(hidden)
        return self._decode(out_rho, out_u, out_p, scales)

    def describe(self) -> dict[str, Any]:
        return {
            "name": "AirNet",
            **({"field_normalization": "zscore", "field_std_ddof": 0}
               if self.field_normalization == "zscore" else {}),
            "inputs": ["zeta", "t_s"],
            "outputs": ["rho", "u", "p"],
            "width": self.trunk[0].out_features,
            "depth": sum(isinstance(m, nn.Linear) for m in self.trunk),
            "parameters": sum(p.numel() for p in self.parameters()),
            "time_reference_s": self.time_reference_s,
            **self._time_description(),
        }


def closure_from_precursor(precursor: Mapping[str, Any], *, like: torch.Tensor) -> JWLClosure:
    jwl = precursor["jwl"]

    def scalar(value: float) -> torch.Tensor:
        return torch.as_tensor(float(value), dtype=like.dtype, device=like.device)

    return JWLClosure(
        A=scalar(jwl["A"]), B=scalar(jwl["B"]), C=scalar(jwl["C"]),
        R1=scalar(jwl["R1"]), R2=scalar(jwl["R2"]), omega=scalar(jwl["omega"]),
        V_sep=scalar(precursor["V_sep"]), R_sep=scalar(precursor["R_sep"]),
    )


def scales_from_precursor(precursor: Mapping[str, Any], *, like: torch.Tensor) -> Scales:
    def scalar(value: float) -> torch.Tensor:
        return torch.as_tensor(float(value), dtype=like.dtype, device=like.device)

    return Scales(
        rho=scalar(precursor["rho_a_sep"]), u=scalar(precursor["u_a_sep"]),
        p=scalar(precursor["p_a_sep"]), e=scalar(precursor["e_a_sep"]),
        gamma=scalar(precursor["gamma_air"]),
    )


def air_fields_with_derivatives(
    net: AirNet,
    zeta: torch.Tensor,
    t: torch.Tensor,
    scales: Scales,
    *,
    create_graph: bool,
    functional: bool = False,
    time_input: TimeInput | None = None,
) -> tuple[AirFields, dict[str, torch.Tensor]]:
    """Return fields and their first derivatives at fixed ``zeta``.

    ``functional=True`` freezes the parameter values while keeping input
    derivatives live (contact stage).
    """
    zeta_leaf = zeta.detach().reshape(-1, 1).requires_grad_(True)
    t_leaf = t.detach().reshape(-1, 1).requires_grad_(True)
    if functional:
        fields = net.forward_functional(
            zeta_leaf, t_leaf, scales,
            detach_parameters=True, time_input=time_input,
        )
    else:
        fields = net(
            zeta_leaf, t_leaf, scales,
            time_input=time_input,
        )
    derivatives: dict[str, torch.Tensor] = {}
    for name, value in (("rho", fields.density), ("u", fields.velocity), ("p", fields.pressure)):
        derivatives[f"{name}_t"] = torch.autograd.grad(
            value.sum(), t_leaf, create_graph=create_graph, retain_graph=True
        )[0]
        derivatives[f"{name}_z"] = torch.autograd.grad(
            value.sum(), zeta_leaf, create_graph=create_graph, retain_graph=True
        )[0]
    return fields, derivatives


__all__ = [
    "AirFields",
    "AirNet",
    "ContactFields",
    "ContactNet",
    "JWLClosure",
    "ModelError",
    "Scales",
    "SIMILARITY_INPUT_DIVISOR_DEFAULT",
    "TIME_INPUT_MODES",
    "TimeInput",
    "air_fields_with_derivatives",
    "closure_from_precursor",
    "scales_from_precursor",
]
