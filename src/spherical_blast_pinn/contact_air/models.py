"""Shared ContactNet and AirNet.

``ContactNet`` maps physical ``(t, R0)`` to ``R_c``.  ``R_c`` is parameterised
as ``R_s(t) * sigmoid(raw)`` so it stays inside the identified external shock;
``dR_c/dt`` is formed from the full product rule, including the measured
``dR_s/dt = D_s`` and the autograd derivative of ``raw``.  ``AirNet`` maps
``(zeta, t, R0)`` to ``(rho, u, p)``; ``e = p/((gamma_a-1) rho)`` is derived.

The two networks share parameters across all training radii.  They support two
explicit time-input conventions:

``legacy``
    ``x_t = t / time_reference_s``.  This is the historical convention; it does
    not remove the per-case origin and does not align similarity stages.

``similarity``
    ``T_star = case.time_scale = R_sep / u_a_sep`` and
    ``theta = (t - case.t0) / T_star``, then
    ``x_t = theta / similarity_input_divisor``.  The divisor is only a fixed
    numerical input scale (64.0 in this experiment); it is not a physical
    constant and is never selected from validation error.

The conversion is shared by the normal and functional AirNet paths.  ``t``
remains physical seconds in every derivative: the scaling is inside the
autograd graph, so ``d x_t / d t = 1 / (divisor * T_star)`` and the PDE/contact
speed chain rule is unchanged.  ``R0`` and ``zeta`` are never rescaled.

``AirNet`` also has an optional ``r0_input_gate``.  Its default ``none`` is the
historical behavior.  ``similarity_time`` replaces ``R0`` in the network input
by ``R0 * (1 - exp(-(t-t0)/T_star))``: at t0 the R0 input is zero for every
case, while the output value is still a soft IC target, not a hard value.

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

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ModelError(RuntimeError):
    """A network input or physical closure is invalid."""


TIME_INPUT_MODES = ("legacy", "similarity")
R0_INPUT_GATE_MODES = ("none", "similarity_time")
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


def _validate_r0_input_gate(mode: str) -> str:
    value = str(mode)
    if value not in R0_INPUT_GATE_MODES:
        raise ModelError(
            f"R0 input gate must be one of {R0_INPUT_GATE_MODES}, got {value!r}"
        )
    return value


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


@dataclass(frozen=True)
class ShockFields:
    """Predicted shock surface and its time derivative.

    ``radius`` is ``R_s(t)`` in metres and ``speed`` is ``D_s = dR_s/dt`` in
    m/s.  The two are not independent outputs: ``radius`` is assembled from a
    positive Mach integrand and ``speed`` is that integrand, so
    ``D_s = dR_s/dt`` holds by construction (checked by an autograd test).
    """

    radius: torch.Tensor
    speed: torch.Tensor
    mach: torch.Tensor


#: Fixed Gauss-Legendre nodes on [-1, 1].  These are a numerical quadrature
#: rule, not a physical constant.  32 nodes integrate a smooth MLP integrand
#: to round-off over the physical shock windows used here.
_QUAD_NODES, _QUAD_WEIGHTS = np.polynomial.legendre.leggauss(32)
SHOCK_QUADRATURE_NODES = int(_QUAD_NODES.size)
SHOCK_TIME_FEATURES = ("linear", "log1p", "sqrt", "chebyshev")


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


def _functional_mlp(
    module: nn.Sequential, features: torch.Tensor, *, detach_parameters: bool,
) -> torch.Tensor:
    """Evaluate a Linear/Tanh MLP with optionally frozen parameter values.

    Input derivatives stay live when the parameters are detached.  This is the
    same contract as :meth:`AirNet.forward_functional`: freezing a network's
    weights must not detach its inputs.
    """
    value = features
    for layer in module:
        if isinstance(layer, nn.Linear):
            weight = layer.weight.detach() if detach_parameters else layer.weight
            bias = layer.bias.detach() if detach_parameters else layer.bias
            value = F.linear(value, weight, bias)
        elif isinstance(layer, nn.Tanh):
            value = F.tanh(value)
        else:  # pragma: no cover - architecture is fixed
            raise ModelError(
                f"unsupported MLP module {type(layer).__name__}"
            )
    return value


class ContactNet(nn.Module):
    """``(t, R0) -> R_c`` with ``R_c = R_s sigmoid(raw)``."""

    def __init__(self, *, width: int = 50, depth: int = 5, dtype=torch.float64,
                 device="cpu", time_reference_s: float = 1.0,
                 time_input_mode: str = "legacy",
                 similarity_input_divisor: float = SIMILARITY_INPUT_DIVISOR_DEFAULT,
                 contact_output: str = "sigmoid_rs",
                 time_features: str = "linear",
                 chebyshev_degree: int = 0,
                 include_r0_feature: bool = True,
                 direct_radius_init: float = 2.25,
                 direct_time_slope: float = 6.0) -> None:
        super().__init__()
        if not math.isfinite(float(time_reference_s)) or float(time_reference_s) <= 0.0:
            raise ModelError("time_reference_s must be finite and positive")
        self.dtype = dtype
        self.device = device
        self.time_reference_s = float(time_reference_s)
        self.time_input_mode = _validate_time_input_mode(time_input_mode)
        self.similarity_input_divisor = _validate_divisor(similarity_input_divisor)
        if contact_output not in (
            "sigmoid_rs", "softplus_shift", "softplus_scaled", "bounded_rs",
            "direct_radius",
        ):
            raise ModelError(
                "contact_output must be 'sigmoid_rs', 'softplus_shift', "
                "'softplus_scaled', 'bounded_rs' or 'direct_radius'"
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
        if not isinstance(include_r0_feature, bool):
            raise ModelError("include_r0_feature must be a boolean")
        self.contact_output = contact_output
        self.time_features = time_features
        self.chebyshev_degree = degree
        self.include_r0_feature = include_r0_feature
        self.direct_radius_init = float(direct_radius_init)
        self.direct_time_slope = float(direct_time_slope)
        # R0 remains the physical lower bound in bounded_rs even when it is not
        # an MLP feature.  The flag only changes the MLP input width.
        r0_columns = 1 if include_r0_feature else 0
        if time_features == "linear":
            input_dim = 1 + r0_columns
        elif time_features == "chebyshev":
            input_dim = degree + r0_columns
        else:
            input_dim = 2 + r0_columns
        self.net = _mlp(input_dim, width, depth, dtype=dtype, device=device)
        if self.contact_output == "direct_radius":
            if (
                not math.isfinite(float(direct_radius_init))
                or not math.isfinite(float(direct_time_slope))
            ):
                raise ModelError(
                    "direct radius initialization must be finite"
                )
            with torch.no_grad():
                self.net[-1].weight.zero_()
                self.net[-1].bias.fill_(
                    float(direct_radius_init)
                    + (
                        float(direct_time_slope)
                        if time_features == "chebyshev" else 0.0
                    )
                )
        if time_features == "chebyshev":
            self.poly = nn.Linear(input_dim, 1, dtype=dtype, device=device)
            nn.init.zeros_(self.poly.weight)
            nn.init.zeros_(self.poly.bias)
            if self.contact_output == "direct_radius":
                with torch.no_grad():
                    self.poly.weight[0, 0] = float(direct_time_slope)
        else:
            self.poly = None

    def scaled_time(
        self, t: torch.Tensor, time_input: TimeInput | None = None
    ) -> torch.Tensor:
        """Return the network time argument without breaking autograd.

        In similarity mode the origin and scale are required per case.  The
        physical ``t`` is never detached, so any later ``grad(..., t)`` remains
        a derivative with respect to seconds.
        """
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

    def _features(self, t_scaled: torch.Tensor, r0_in: torch.Tensor) -> torch.Tensor:
        extra_r0 = [r0_in] if self.include_r0_feature else []
        if self.time_features == "linear":
            return torch.cat([t_scaled] + extra_r0, dim=-1)
        if self.time_features == "chebyshev":
            x = 2.0 * torch.clamp(t_scaled, min=0.0, max=1.0) - 1.0
            terms = [x]
            previous, current = torch.ones_like(x), x
            for _ in range(2, self.chebyshev_degree + 1):
                previous, current = current, 2.0 * x * current - previous
                terms.append(current)
            return torch.cat(terms + extra_r0, dim=-1)
        if self.time_features == "log1p":
            extra = torch.log1p(torch.clamp(t_scaled, min=0.0)) / math.log(2.0)
        else:  # sqrt
            extra = torch.sqrt(torch.clamp(t_scaled, min=0.0) + 1.0e-6)
        return torch.cat([t_scaled, extra] + extra_r0, dim=-1)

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
        features = self._features(t_scaled, r0_in)
        raw = self._raw(features, detach_parameters=False)
        raw_t = None
        if self.contact_output != "direct_radius":
            raw_t = torch.autograd.grad(
                raw.sum(), t_leaf,
                create_graph=create_graph, retain_graph=create_graph,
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
        elif self.contact_output == "bounded_rs":
            # Lower-bounded and upper-bounded moving-domain form:
            #   R0 < R_c < R_s, no hard cap and no zero-gradient branch.
            # The paper's charge-radius lower bound is retained; the upper
            # bound is the identified shock, required because the air layer
            # ends at R_s.
            radius = r0_in + (rs_in - r0_in) * s
            speed = ds_in * s + (rs_in - r0_in) * s * (1.0 - s) * raw_t
        elif self.contact_output == "direct_radius":
            # Direct normalized contact-radius prediction.  The physical
            # radius is scaled by the charge radius, but no upper bound or
            # sigmoid closure is imposed.
            radius = r0_in * raw
            speed = torch.autograd.grad(
                radius.sum(), t_leaf,
                create_graph=create_graph, retain_graph=create_graph,
            )[0]
        else:
            # Scale-aware variant for multi-radius extrapolation; the output
            # form is the same as softplus_shift.
            radius = r0_in * (1.0 + F.softplus(raw))
            speed = r0_in * s * raw_t
        V = closure.V_sep * (radius / closure.R_sep) ** 3
        pressure = closure.pressure(V)
        if not bool(torch.isfinite(radius).all() and torch.isfinite(speed).all()):
            raise ModelError("contact radius or speed is not finite")
        return ContactFields(
            radius=radius, speed=speed, sigmoid=s, raw=raw,
            pressure=pressure, relative_volume=V,
        )

    def _raw(
        self, features: torch.Tensor, *, detach_parameters: bool,
    ) -> torch.Tensor:
        raw = _functional_mlp(
            self.net, features, detach_parameters=detach_parameters
        )
        if self.poly is not None:
            weight = (
                self.poly.weight.detach()
                if detach_parameters else self.poly.weight
            )
            bias = (
                self.poly.bias.detach()
                if detach_parameters else self.poly.bias
            )
            raw = raw + F.linear(features, weight, bias)
        return raw

    def forward_functional(
        self,
        t: torch.Tensor,
        r0: torch.Tensor,
        shock_radius: torch.Tensor,
        shock_speed: torch.Tensor,
        closure: JWLClosure,
        *,
        time_input: TimeInput | None = None,
        create_graph: bool = True,
        detach_parameters: bool = True,
    ) -> ContactFields:
        """Evaluate with frozen weights but live inputs and geometry.

        The ContactNet stage uses this in reverse (live weights); the shock
        stage uses it to keep ``R_c = R0 + (R_s-R0) sigmoid(raw)`` dependent on
        the predicted ``R_s`` while ContactNet's parameters stay frozen.
        """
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
        t_scaled = self.scaled_time(t_leaf, time_input)
        features = self._features(t_scaled, r0_in)
        raw = self._raw(features, detach_parameters=detach_parameters)
        raw_t = None
        if self.contact_output != "direct_radius":
            raw_t = torch.autograd.grad(
                raw.sum(), t_leaf,
                create_graph=create_graph, retain_graph=create_graph,
            )[0]
        s = torch.sigmoid(raw)
        if self.contact_output == "sigmoid_rs":
            radius = rs_in * s
            speed = ds_in * s + rs_in * s * (1.0 - s) * raw_t
        elif self.contact_output in ("softplus_shift", "softplus_scaled"):
            radius = r0_in * (1.0 + F.softplus(raw))
            speed = r0_in * s * raw_t
        elif self.contact_output == "bounded_rs":
            radius = r0_in + (rs_in - r0_in) * s
            speed = ds_in * s + (rs_in - r0_in) * s * (1.0 - s) * raw_t
        elif self.contact_output == "direct_radius":
            radius = r0_in * raw
            speed = torch.autograd.grad(
                radius.sum(), t_leaf,
                create_graph=create_graph, retain_graph=create_graph,
            )[0]
        else:  # pragma: no cover - constructor validates
            raise ModelError(f"unknown contact_output {self.contact_output!r}")
        V = closure.V_sep * (radius / closure.R_sep) ** 3
        pressure = closure.pressure(V)
        if not bool(torch.isfinite(radius).all() and torch.isfinite(speed).all()):
            raise ModelError("contact radius or speed is not finite")
        return ContactFields(
            radius=radius, speed=speed, sigmoid=s, raw=raw,
            pressure=pressure, relative_volume=V,
        )

    def describe(self) -> dict[str, Any]:
        description = {
            "name": "ContactNet",
            "inputs": (
                ["t_s", "R0_m"] if self.include_r0_feature else ["t_s"]
            ),
            "include_r0_feature": self.include_r0_feature,
            "r0_geometry_role": (
                "physical output scale only"
                if self.contact_output == "direct_radius" else
                "physical lower bound in bounded_rs"
            ),
            "geometry": {
                "sigmoid_rs": "R_c = R_s(t) * sigmoid(raw)",
                "softplus_shift": "R_c = R0 * (1 + softplus(raw))",
                "softplus_scaled": "R_c = R0 * (1 + softplus(raw))",
                "bounded_rs": "R_c = R0 + (R_s(t)-R0)*sigmoid(raw)",
                "direct_radius": "R_c = R0 * MLP(t, R0)",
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
        if self.contact_output == "direct_radius":
            description["direct_radius_init"] = self.direct_radius_init
            description["direct_time_slope"] = self.direct_time_slope
        return description


class AirNet(nn.Module):
    """``(zeta, t, R0) -> (rho, u, p)`` with positive density/pressure."""

    def __init__(self, *, width: int = 32, depth: int = 10, dtype=torch.float64,
                 device="cpu", time_reference_s: float = 1.0,
                 time_input_mode: str = "legacy",
                 similarity_input_divisor: float = SIMILARITY_INPUT_DIVISOR_DEFAULT,
                 r0_input_gate: str = "none",
                 include_r0: bool = True) -> None:
        super().__init__()
        if not math.isfinite(float(time_reference_s)) or float(time_reference_s) <= 0.0:
            raise ModelError("time_reference_s must be finite and positive")
        self.time_reference_s = float(time_reference_s)
        self.time_input_mode = _validate_time_input_mode(time_input_mode)
        self.similarity_input_divisor = _validate_divisor(similarity_input_divisor)
        self.r0_input_gate = _validate_r0_input_gate(r0_input_gate)
        if not isinstance(include_r0, bool):
            raise ModelError("include_r0 must be a boolean")
        if not include_r0 and self.r0_input_gate != "none":
            raise ModelError(
                "r0_input_gate is only valid when include_r0=True"
            )
        if self.r0_input_gate != "none" and self.time_input_mode != "similarity":
            raise ModelError(
                "r0_input_gate='similarity_time' requires time_input='similarity'"
            )
        self.include_r0 = include_r0
        layers: list[nn.Module] = []
        last = 3 if include_r0 else 2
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

    def scaled_time(
        self, t: torch.Tensor, time_input: TimeInput | None = None
    ) -> torch.Tensor:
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
        gate_rule = (
            "none"
            if self.r0_input_gate == "none"
            else "R0*(1-exp(-(t-case.t0)/case.time_scale))"
        )
        if self.time_input_mode == "legacy":
            return {
                "time_input": "legacy",
                "time_origin_rule": "zero",
                "time_scale_rule": "time_reference_s",
                "similarity_input_divisor": self.similarity_input_divisor,
                "r0_input_gate": self.r0_input_gate,
                "r0_gate_rule": gate_rule,
            }
        return {
            "time_input": "similarity",
            "time_origin_rule": "case.t0",
            "time_scale_rule": "case.t_end - case.t0 (window)",
            "similarity_input_divisor": self.similarity_input_divisor,
            "r0_input_gate": self.r0_input_gate,
            "r0_gate_rule": gate_rule,
        }

    def _network_inputs(
        self,
        zeta: torch.Tensor,
        t: torch.Tensor,
        r0: torch.Tensor,
        time_input: TimeInput | None,
    ) -> torch.Tensor:
        """Build the shared AirNet feature vector, ordinary and functional.

        ``r0_input_gate='none'`` is the historical behavior.  The optional
        ``similarity_time`` gate is

            theta=(t-case.t0)/case.time_scale
            gate=1-exp(-theta)
            R0_input=R0*gate

        so at t0 all cases feed R0_input=0 while the output value remains
        soft-constrained only by ``air_ic_loss``.  For t>t0 the physical R0
        input returns smoothly.
        """
        parts = [zeta, self.scaled_time(t, time_input)]
        if self.include_r0:
            if self.r0_input_gate == "none":
                r0_input = r0
            else:
                if time_input is None:
                    raise ModelError(
                        "r0_input_gate='similarity_time' requires "
                        "TimeInput(case.t0, case.time_scale)"
                    )
                theta = (t - time_input.origin) / time_input.scale
                gate = -torch.expm1(-theta)
                r0_input = r0 * gate
            parts.append(r0_input)
        return torch.cat(parts, dim=-1)

    def forward(
        self, zeta: torch.Tensor, t: torch.Tensor, r0: torch.Tensor, scales: Scales,
        *, time_input: TimeInput | None = None,
    ) -> AirFields:
        if zeta.shape != t.shape or zeta.shape != r0.shape:
            raise ModelError("zeta, t and R0 must have the same shape")
        # Dimensionless time; derivatives are still taken with respect to the
        # physical t passed in, because the conversion is part of the graph.
        hidden = self.trunk(self._network_inputs(zeta, t, r0, time_input))
        return self._heads(hidden, scales)

    def _heads(self, hidden: torch.Tensor, scales: Scales) -> AirFields:
        rho_raw = self.head_rho(hidden)
        u_raw = self.head_u(hidden)
        p_raw = self.head_p(hidden)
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
        r0: torch.Tensor,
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
        if zeta.shape != t.shape or zeta.shape != r0.shape:
            raise ModelError("zeta, t and R0 must have the same shape")
        hidden = self._network_inputs(zeta, t, r0, time_input)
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
        rho_raw, u_raw, p_raw = out_rho, out_u, out_p
        density = scales.rho * F.softplus(rho_raw)
        pressure = scales.p * F.softplus(p_raw)
        velocity = scales.u * u_raw
        energy = pressure / (
            torch.clamp(scales.gamma - 1.0, min=1.0e-12)
            * torch.clamp(density, min=1.0e-30)
        )
        return AirFields(
            density=density, velocity=velocity, pressure=pressure,
            specific_energy=energy,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "name": "AirNet",
            "inputs": (
                ["zeta", "t_s", "R0_m"] if self.include_r0
                else ["zeta", "t_s"]
            ),
            "include_r0": self.include_r0,
            "outputs": ["rho", "u", "p"],
            "width": self.trunk[0].out_features,
            "depth": sum(isinstance(m, nn.Linear) for m in self.trunk),
            "parameters": sum(p.numel() for p in self.parameters()),
            "time_reference_s": self.time_reference_s,
            **self._time_description(),
        }


class ShockNet(nn.Module):
    """Autonomous shock surface ``(t, R0) -> (R_s, D_s)``.

    The branch depends only on time and explicit case information (``R0``); it
    never sees ``zeta`` or a query radius.  The parameterisation is built so the
    geometric and finite-Mach requirements hold by construction:

    ``R_s(t) = R0 + R0*softplus(b(R0)) + c_inf * integral_{t0}^{t} M(tau) dtau``

    ``D_s(t) = c_inf * M(t)``, ``M(t) = 1 + softplus(a(t, R0)) > 1``

    Therefore ``R_s(t0) = R0 + R0*softplus(b) > R0`` (the offset is a learned
    soft target, not a hard theoretical position), ``R_s`` is strictly
    increasing and ``D_s > c_inf`` everywhere.  The quadrature is a fixed
    Gauss-Legendre rule; ``dR_s/dt`` from autograd is checked against the
    analytic ``D_s`` in the tests.  No position or speed clamp is used.

    The offset and Mach heads are separate MLPs, so the branch can be frozen
    independently of the AirNet field branch.
    """

    def __init__(
        self, *, width: int = 32, depth: int = 5, dtype=torch.float64,
        device="cpu", time_reference_s: float = 1.0,
        time_input_mode: str = "legacy",
        similarity_input_divisor: float = SIMILARITY_INPUT_DIVISOR_DEFAULT,
        include_r0: bool = True,
        time_features: str = "linear",
        chebyshev_degree: int = 0,
        quadrature_nodes: int = SHOCK_QUADRATURE_NODES,
        architecture: str = "physics",
        direct_radius_init: float = 2.75,
        direct_time_slope: float = 8.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(time_reference_s)) or float(time_reference_s) <= 0.0:
            raise ModelError("time_reference_s must be finite and positive")
        self.time_reference_s = float(time_reference_s)
        self.time_input_mode = _validate_time_input_mode(time_input_mode)
        self.similarity_input_divisor = _validate_divisor(similarity_input_divisor)
        if not isinstance(include_r0, bool):
            raise ModelError("include_r0 must be a boolean")
        if architecture not in ("physics", "direct_mlp"):
            raise ModelError(
                "shock architecture must be 'physics' or 'direct_mlp'"
            )
        if time_features not in SHOCK_TIME_FEATURES:
            raise ModelError(
                f"shock time_features must be one of {SHOCK_TIME_FEATURES}"
            )
        degree = int(chebyshev_degree)
        if time_features == "chebyshev" and degree < 1:
            raise ModelError(
                "chebyshev shock time features require chebyshev_degree >= 1"
            )
        if time_features != "chebyshev" and degree != 0:
            raise ModelError(
                "chebyshev_degree is only valid with time_features='chebyshev'"
            )
        self.chebyshev_degree = degree
        nodes, weights = np.polynomial.legendre.leggauss(int(quadrature_nodes))
        if int(nodes.size) < 2:
            raise ModelError("shock quadrature needs at least two nodes")
        self.quadrature_nodes = int(nodes.size)
        self.register_buffer(
            "quad_nodes",
            torch.as_tensor(nodes, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "quad_weights",
            torch.as_tensor(weights, dtype=dtype, device=device),
            persistent=False,
        )
        self.include_r0 = include_r0
        self.time_features = time_features
        self.dtype = dtype
        self.device = device
        self.architecture = architecture
        self.direct_radius_init = float(direct_radius_init)
        self.direct_time_slope = float(direct_time_slope)
        if time_features == "linear":
            time_dim = 1
        elif time_features == "chebyshev":
            time_dim = degree
        else:
            time_dim = 2
        direct_input_dim = time_dim + (1 if include_r0 else 0)
        if architecture == "direct_mlp":
            if (
                not math.isfinite(float(direct_radius_init))
                or not math.isfinite(float(direct_time_slope))
            ):
                raise ModelError(
                    "direct shock initialization must be finite"
                )
            self.direct_net = _mlp(
                direct_input_dim, width, depth, dtype=dtype, device=device
            )
            self.direct_poly = nn.Linear(
                direct_input_dim, 1, dtype=dtype, device=device
            )
            nn.init.zeros_(self.direct_poly.weight)
            nn.init.zeros_(self.direct_poly.bias)
            with torch.no_grad():
                self.direct_net[-1].weight.zero_()
                self.direct_net[-1].bias.fill_(
                    float(direct_radius_init)
                    + (
                        float(direct_time_slope)
                        if time_features == "chebyshev" else 0.0
                    )
                )
                if time_features == "chebyshev":
                    self.direct_poly.weight[0, 0] = float(
                        direct_time_slope
                    )
            return
        self.direct_net = None
        self.direct_poly = None
        # Offset head: a learned positive fraction of R0.  The input is R0 when
        # R0 is a feature; otherwise a constant feature and the scale remains R0.
        self.offset_net = _mlp(
            1, width, depth, dtype=dtype, device=device
        )
        # The output layer starts with zero weights and a bias giving
        # offset/R0 = softplus(1.31) ~= 1.55, i.e. R_s(t0) ~= 0.1275 m at
        # R0=0.05.  That is above both the measured first-frame shock
        # (0.1145 m) and the theoretical Rs0 (0.1097 m), so the initial
        # predicted domain already contains the t0 air observations instead of
        # excluding the whole first batch.  The soft IC and data losses then
        # pull the offset to their (different) targets; this is an engineering
        # initial guess, not a hard physical value.
        with torch.no_grad():
            self.offset_net[-1].weight.zero_()
            self.offset_net[-1].bias.fill_(1.31)
        mach_input = time_dim + (1 if include_r0 else 0)
        self.mach_net = _mlp(
            mach_input, width, depth, dtype=dtype, device=device
        )
        # softplus(2.37) ~= 2.46, i.e. the slowly-varying part of M is ~3.46
        # (D_s ~= 1.18 km/s at the R50 ambient sound speed).  The decaying
        # initial-Mach baseline supplies the early blast speed; this bias is
        # the late-time level.  These are engineering initial guesses; the
        # shock position data and the PDE/RH terms move them.
        with torch.no_grad():
            self.mach_net[-1].weight.zero_()
            self.mach_net[-1].bias.fill_(2.37)

    def scaled_time(
        self, t: torch.Tensor, time_input: TimeInput | None = None
    ) -> torch.Tensor:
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

    def _time_features(self, t_scaled: torch.Tensor) -> torch.Tensor:
        if self.time_features == "linear":
            return t_scaled
        if self.time_features == "log1p":
            return torch.cat(
                [t_scaled, torch.log1p(torch.clamp(t_scaled, min=0.0)) / math.log(2.0)],
                dim=-1,
            )
        if self.time_features == "sqrt":
            return torch.cat(
                [t_scaled, torch.sqrt(torch.clamp(t_scaled, min=0.0) + 1.0e-6)],
                dim=-1,
            )
        x = 2.0 * torch.clamp(t_scaled, min=0.0, max=1.0) - 1.0
        terms = [x]
        previous, current = torch.ones_like(x), x
        for _ in range(2, self.chebyshev_degree + 1):
            previous, current = current, 2.0 * x * current - previous
            terms.append(current)
        return torch.cat(terms, dim=-1)

    def _mach_inputs(
        self, t: torch.Tensor, r0: torch.Tensor, time_input: TimeInput | None,
    ) -> torch.Tensor:
        parts = [self._time_features(self.scaled_time(t, time_input))]
        if self.include_r0:
            parts.append(r0)
        return torch.cat(parts, dim=-1)

    def _mach_raw(
        self, t: torch.Tensor, r0: torch.Tensor,
        time_input: TimeInput | None, *, detach_parameters: bool,
    ) -> torch.Tensor:
        return _functional_mlp(
            self.mach_net, self._mach_inputs(t, r0, time_input),
            detach_parameters=detach_parameters,
        )

    def _offset_raw(
        self, r0: torch.Tensor, *, detach_parameters: bool,
    ) -> torch.Tensor:
        feature = r0 if self.include_r0 else torch.ones_like(r0)
        return _functional_mlp(
            self.offset_net, feature, detach_parameters=detach_parameters
        )

    def _direct_raw(
        self,
        t: torch.Tensor,
        r0: torch.Tensor,
        time_input: TimeInput | None,
        *,
        detach_parameters: bool,
    ) -> torch.Tensor:
        if self.direct_net is None or self.direct_poly is None:
            raise ModelError("direct shock head is not configured")
        features = self._mach_inputs(t, r0, time_input)
        raw = _functional_mlp(
            self.direct_net, features,
            detach_parameters=detach_parameters,
        )
        weight = (
            self.direct_poly.weight.detach()
            if detach_parameters else self.direct_poly.weight
        )
        bias = (
            self.direct_poly.bias.detach()
            if detach_parameters else self.direct_poly.bias
        )
        return raw + F.linear(features, weight, bias)

    def _initial_baseline(
        self, t: torch.Tensor, t0: float, *,
        mach_initial: float | None, decay_time: float | None,
    ) -> torch.Tensor:
        """Decaying initial-Mach baseline, in softplus-inverse units.

        ``M(t) = 1 + softplus(a(t) + b0 exp(-(t-t0)/tau))`` with
        ``b0 = softplus^{-1}(M0-1)`` and ``M0 = D_s_sep/c_inf``.  This is an
        output-structure initial guess for the early blast phase, not a label
        loss and not a hard constraint: ``a(t)`` can cancel it at any time.
        Without both case values the baseline is exactly zero.
        """
        if mach_initial is None or decay_time is None:
            return torch.zeros_like(t)
        m0 = float(mach_initial)
        tau = float(decay_time)
        if not (math.isfinite(m0) and math.isfinite(tau)):
            raise ModelError("shock initial Mach and decay time must be finite")
        if m0 <= 1.0 or tau <= 0.0:
            return torch.zeros_like(t)
        if m0 - 1.0 > 700.0:
            raise ModelError(
                "shock initial Mach is too large for the softplus-inverse "
                "baseline; the precursor value is not physical"
            )
        b0 = math.log(math.expm1(m0 - 1.0))
        return b0 * torch.exp(-(t - float(t0)) / tau)

    def forward(
        self,
        t: torch.Tensor,
        r0: torch.Tensor,
        *,
        t0: float,
        c_inf: float,
        time_input: TimeInput | None = None,
        detach_parameters: bool = False,
        mach_initial: float | None = None,
        decay_time: float | None = None,
    ) -> ShockFields:
        """Return ``(R_s, D_s, M)``; ``D_s = dR_s/dt`` by construction.

        ``t0`` is the case's physical model origin and ``c_inf`` the ambient
        sound speed.  ``detach_parameters=True`` freezes the branch's weights
        while keeping the time dependence live (air and contact stages).  The
        optional ``mach_initial``/``decay_time`` pair adds the decaying initial
        Mach baseline described in :meth:`_initial_baseline`.
        """
        if not (math.isfinite(float(t0)) and math.isfinite(float(c_inf))):
            raise ModelError("shock t0 and c_inf must be finite")
        if float(c_inf) <= 0.0:
            raise ModelError("shock c_inf must be positive")
        t = t.reshape(-1, 1)
        r0 = r0.reshape(-1, 1)
        if t.shape != r0.shape:
            raise ModelError("shock t and R0 must have the same shape")
        tolerance = 1.0e-15 * max(1.0, abs(float(t0)))
        if not bool((t >= float(t0) - tolerance).all()):
            raise ModelError(
                "the shock branch is defined only for t >= case.t0; "
                "extrapolating before the model origin is not allowed"
            )
        if self.architecture == "direct_mlp":
            t_leaf = (
                t if t.requires_grad else t.detach().requires_grad_(True)
            )
            raw = self._direct_raw(
                t_leaf, r0, time_input,
                detach_parameters=detach_parameters,
            )
            radius = r0 * raw
            speed = torch.autograd.grad(
                radius.sum(), t_leaf,
                create_graph=True, retain_graph=True,
            )[0]
            mach = speed / float(c_inf)
            if not bool(torch.isfinite(radius).all() and torch.isfinite(speed).all()):
                raise ModelError(
                    "direct shock radius or speed is not finite"
                )
            return ShockFields(radius=radius, speed=speed, mach=mach)
        offset = r0 * F.softplus(
            self._offset_raw(r0, detach_parameters=detach_parameters)
        )
        baseline = self._initial_baseline(
            t, t0, mach_initial=mach_initial, decay_time=decay_time
        )
        mach = 1.0 + F.softplus(
            self._mach_raw(t, r0, time_input, detach_parameters=detach_parameters)
            + baseline
        )
        delta = t - float(t0)
        half = 0.5 * delta
        midpoint = 0.5 * (t + float(t0))
        nodes = self.quad_nodes.to(dtype=t.dtype, device=t.device)
        weights = self.quad_weights.to(dtype=t.dtype, device=t.device)
        tau = midpoint + half * nodes.reshape(1, -1)
        n_points, n_nodes = int(tau.shape[0]), int(tau.shape[1])
        r0_nodes = r0.expand(-1, n_nodes)
        baseline_nodes = self._initial_baseline(
            tau, t0, mach_initial=mach_initial, decay_time=decay_time
        )
        mach_nodes = 1.0 + F.softplus(
            self._mach_raw(
                tau.reshape(-1, 1), r0_nodes.reshape(-1, 1), time_input,
                detach_parameters=detach_parameters,
            ).reshape(n_points, n_nodes) + baseline_nodes
        )
        integral = half * (mach_nodes * weights.reshape(1, -1)).sum(
            dim=1, keepdim=True
        )
        radius = r0 + offset + float(c_inf) * integral
        speed = float(c_inf) * mach
        if not bool(torch.isfinite(radius).all() and torch.isfinite(speed).all()):
            raise ModelError("predicted shock radius or speed is not finite")
        if not bool((radius > r0).all()):
            raise ModelError("predicted shock radius must stay above R0")
        return ShockFields(radius=radius, speed=speed, mach=mach)

    def describe(self) -> dict[str, Any]:
        description = {
            "name": "ShockNet",
            "inputs": (
                ["t_s", "R0_m"] if self.include_r0 else ["t_s"]
            ),
            "outputs": ["R_s", "D_s"],
            "architecture": self.architecture,
            "time_features": self.time_features,
            "chebyshev_degree": self.chebyshev_degree,
            "include_r0": self.include_r0,
            "quadrature_nodes": self.quadrature_nodes,
            "width": (
                self.direct_net[0].out_features
                if self.architecture == "direct_mlp" else
                self.mach_net[0].out_features
            ),
            "depth": (
                sum(isinstance(m, nn.Linear) for m in self.direct_net) - 1
                if self.architecture == "direct_mlp" else
                sum(isinstance(m, nn.Linear) for m in self.mach_net)
            ),
            "parameters": sum(p.numel() for p in self.parameters()),
            "time_reference_s": self.time_reference_s,
            "time_input": self.time_input_mode,
            "time_origin_rule": (
                "zero" if self.time_input_mode == "legacy" else "case.t0"
            ),
            "time_scale_rule": (
                "time_reference_s" if self.time_input_mode == "legacy"
                else "case.time_scale"
            ),
            "similarity_input_divisor": self.similarity_input_divisor,
        }
        if self.architecture == "direct_mlp":
            description["parameterization"] = (
                "R_s = R0 * MLP(t,R0); D_s = dR_s/dt by autograd"
            )
            description["direct_radius_init"] = self.direct_radius_init
            description["direct_time_slope"] = self.direct_time_slope
        else:
            description["parameterization"] = (
                "R_s = R0 + R0*softplus(b(R0)) + c_inf*integral(t0,t) "
                "of (1+softplus(a(tau,R0))) dtau; "
                "D_s = c_inf*(1+softplus(a))"
            )
        return description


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
    r0: torch.Tensor,
    scales: Scales,
    *,
    create_graph: bool,
    functional: bool = False,
    time_input: TimeInput | None = None,
) -> tuple[AirFields, dict[str, torch.Tensor]]:
    """Return fields and their first derivatives at fixed ``zeta`` and ``R0``.

    ``functional=True`` freezes the parameter values while keeping input
    derivatives live (contact stage).
    """
    zeta_leaf = zeta.detach().reshape(-1, 1).requires_grad_(True)
    t_leaf = t.detach().reshape(-1, 1).requires_grad_(True)
    if functional:
        fields = net.forward_functional(
            zeta_leaf, t_leaf, r0.reshape(-1, 1), scales,
            detach_parameters=True, time_input=time_input,
        )
    else:
        fields = net(
            zeta_leaf, t_leaf, r0.reshape(-1, 1), scales,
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
    "R0_INPUT_GATE_MODES",
    "SHOCK_QUADRATURE_NODES",
    "SHOCK_TIME_FEATURES",
    "Scales",
    "ShockFields",
    "ShockNet",
    "SIMILARITY_INPUT_DIVISOR_DEFAULT",
    "TIME_INPUT_MODES",
    "TimeInput",
    "air_fields_with_derivatives",
    "closure_from_precursor",
    "scales_from_precursor",
]
