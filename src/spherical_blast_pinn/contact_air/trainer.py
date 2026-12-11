"""Alternating ContactNet/AirNet training.

One loop has two independent updates:

1. AirNet update with ``L_a``: ContactNet geometry is evaluated once and
   detached; AirNet fields and their ``t``/``zeta`` derivatives stay live.
2. ContactNet update with ``L_c``: AirNet fields and derivatives are evaluated
   **functionally** with frozen parameter values, while the ContactNet
   geometry and the predicted contact position stay differentiable.  The
   physical residual is not wrapped in ``no_grad``/``detach``.

Two Adam optimizers exist for the whole run.  After each backward pass the
trainer verifies that the non-target network has **no** gradient and that its
parameters did not move.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .data import CaseData
from .losses import (
    LossError,
    TermResult,
    air_data_loss,
    air_ic_loss,
    combine_air,
    combine_contact,
    combine_shock,
    contact_data_loss,
    contact_ic_loss,
    contact_point_loss,
    contact_point_rmse,
    contact_violation_cells_rmse,
    contact_violation_rmse,
    data_coordinates,
    interface_loss,
    masked_rmse,
    pde_loss,
    right_loss,
    schedule_weights,
    shock_data_loss,
    shock_ic_loss,
    shock_monotonicity_loss,
    shock_speed_loss,
)
from .mapping import build_geometry
from .models import (
    AirFields,
    AirNet,
    ContactFields,
    ContactNet,
    JWLClosure,
    Scales,
    ShockFields,
    ShockNet,
    TimeInput,
    air_fields_with_derivatives,
    closure_from_precursor,
    scales_from_precursor,
)
from .sampling import (
    CaseBatch,
    SamplingStreams,
    sample_case_batch,
    split_counts,
)


class TrainingError(RuntimeError):
    """Training cannot start or an isolation check failed."""


#: The three controlled experiment modes.  ``full`` is the existing physical
#: model and is also the default for every unchanged code path.
EXPERIMENT_MODES = ("supervised", "no_pde", "full", "data_only")


@dataclass(frozen=True)
class TermPlan:
    """Which loss terms are evaluated and back-propagated in each stage.

    A disabled term is **not computed**: no PDE derivative graph, no interface
    forward, no zero-multiplied expensive work.  ``full`` matches the existing
    trainer exactly.  ``no_pde`` removes only the two PDE targets; the initial,
    interface, right-boundary and data terms remain.  ``supervised`` is the
    same-architecture data-driven control and additionally removes the
    interface-consistency term.
    """

    name: str = "full"
    pde: bool = True
    interface: bool = True
    air_ic: bool = True
    right: bool = True
    data: bool = True
    contact_ic: bool = True
    contact_data: bool = True

    def __post_init__(self) -> None:
        if self.name not in ("full", "no_pde", "supervised", "data_only", "custom"):
            raise TrainingError(f"unknown term plan {self.name!r}")
        if self.name == "data_only":
            # The ordinary-network control keeps only the two data terms.
            # It is intentionally not allowed to compute PDE, interface, IC
            # or shock-RH losses; otherwise it would not be the old DataNN
            # ablation.
            if not self.data or not self.contact_data:
                raise TrainingError(
                    "data_only must keep air data and contact data"
                )
            if (
                self.pde or self.interface or self.air_ic or self.right
                or self.contact_ic
            ):
                raise TrainingError(
                    "data_only must disable PDE, interface, air IC, right "
                    "boundary and contact IC"
                )
            return
        if self.contact_ic is not True or self.contact_data is not True:
            raise TrainingError(
                "contact initial/data supervision is common to every experiment "
                "mode and cannot be disabled"
            )
        if self.air_ic is not True or self.right is not True or self.data is not True:
            raise TrainingError(
                "air initial/right-boundary/data supervision is common to every "
                "experiment mode and cannot be disabled"
            )

    @classmethod
    def for_mode(cls, mode: str) -> "TermPlan":
        value = str(mode)
        if value == "full":
            return cls(name="full")
        if value == "no_pde":
            return cls(name="no_pde", pde=False)
        if value == "supervised":
            return cls(name="supervised", pde=False, interface=False)
        if value == "data_only":
            return cls(
                name="data_only", pde=False, interface=False, air_ic=False,
                right=False, data=True, contact_ic=False, contact_data=True,
            )
        raise TrainingError(
            f"experiment mode must be one of {EXPERIMENT_MODES}, got {value!r}"
        )

    def status(self, stage: str) -> dict[str, str]:
        """Explicit participation table for one training stage."""
        if stage == "air":
            return {
                "pde": "backward" if self.pde else "not_computed",
                "air_ic": "backward" if self.air_ic else "not_computed",
                "interface": "backward" if self.interface else "not_computed",
                "right": "backward" if self.right else "not_computed",
                "air_data": "backward" if self.data else "not_computed",
            }
        if stage == "contact":
            return {
                "pde": "backward" if self.pde else "not_computed",
                "contact_ic": "backward" if self.contact_ic else "not_computed",
                "interface": "backward" if self.interface else "not_computed",
                "contact_data": "backward" if self.contact_data else "not_computed",
            }
        raise TrainingError(f"unknown stage {stage!r}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pde": self.pde,
            "interface": self.interface,
            "air_ic": self.air_ic,
            "right": self.right,
            "data": self.data,
            "contact_ic": self.contact_ic,
            "contact_data": self.contact_data,
            "air_stage": self.status("air"),
            "contact_stage": self.status("contact"),
        }


def _detach_fields(fields: AirFields) -> AirFields:
    return AirFields(
        density=fields.density.detach(), velocity=fields.velocity.detach(),
        pressure=fields.pressure.detach(),
        specific_energy=fields.specific_energy.detach(),
    )


def _detach_contact(fields: ContactFields) -> ContactFields:
    return ContactFields(
        radius=fields.radius.detach(), speed=fields.speed.detach(),
        sigmoid=fields.sigmoid.detach(), raw=fields.raw.detach(),
        pressure=fields.pressure.detach(),
        relative_volume=fields.relative_volume.detach(),
    )


def _detach_derivatives(derivatives: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value.detach() for name, value in derivatives.items()}


def _full(value: float, like: torch.Tensor) -> torch.Tensor:
    return torch.full_like(like, float(value))


def _theta_coverage(case: CaseData, times: torch.Tensor) -> dict[str, Any]:
    """Similarity-stage coverage of a sampled time set (reported only)."""
    values = times.detach().cpu().numpy().reshape(-1)
    if values.size == 0:
        return {"n": 0, "theta_min": None, "theta_max": None,
                "theta_median": None}
    theta = (values.astype(np.float64) - float(case.t0)) / float(case.time_scale)
    return {
        "n": int(theta.size),
        "theta_min": float(np.min(theta)),
        "theta_max": float(np.max(theta)),
        "theta_median": float(np.median(theta)),
    }


def _summarise(results: Sequence[TermResult], like: torch.Tensor) -> TermResult:
    if not results:
        return TermResult(total=torch.zeros((), dtype=like.dtype, device=like.device))
    total = sum(result.total for result in results) / float(len(results))
    counts: dict[str, int] = {}
    parts: dict[str, float] = {}
    for result in results:
        for name, value in result.counts.items():
            counts[name] = counts.get(name, 0) + int(value)
        for name, value in result.parts.items():
            parts[name] = parts.get(name, 0.0) + float(value)
    for name in parts:
        parts[name] /= float(len(results))
    return TermResult(total=total, counts=counts, parts=parts)


@dataclass
class TrainConfig:
    n_pde: int = 512
    n_ic: int = 128
    n_right: int = 128
    n_data: int = 128
    n_contact: int = 128
    n_shock_data: int = 0
    loops: int = 2000
    learning_rate: float = 1.0e-4
    air_learning_rate: float | None = None
    contact_learning_rate: float | None = None
    shock_learning_rate: float | None = None
    autonomous_shock: bool = False
    shock_ic_weight: float = 1.0
    shock_data_weight: float = 1.0
    shock_rh_weight: float = 1.0
    shock_pde_weight: float = 1.0
    shock_speed_weight: float = 0.0
    shock_monotonicity_weight: float = 0.0
    shock_speed_floor_margin: float = 50.0
    shock_initial_decay_factor: float = 1.0
    time_input_window_s: float | None = None
    n_schedule: int = 2000
    log_every: int = 50
    checkpoint_every: int = 100
    validate_every: int = 100
    seed: int = 0
    gradient_clip: float = 0.0
    # Fixed-batch loss logging.  When positive, the four weighted loss
    # components are evaluated every N loops on ONE deterministic batch drawn
    # before training from the training case and training budgets.  The batch
    # never changes the training RNG, gradients or optimizer state; it only
    # replaces the per-loop minibatch trace with a low-variance loss history.
    # 0 disables the feature (historical behaviour).
    fixed_loss_every: int = 0
    # Optional dense early schedule: while ``loop <= fixed_loss_dense_until``
    # evaluate every ``fixed_loss_dense_every`` loops instead of the base
    # interval.  The early loss transient is short; 50-loop sampling would
    # undersample it and turn a smooth decay into two straight segments.
    fixed_loss_dense_every: int = 0
    fixed_loss_dense_until: int = 0
    validation_holdout_fraction: float = 0.3
    validation_data_points: int = 256
    validation_contact_points: int = 256
    contact_data_weight: float = 1.0
    # Initial-condition weights.  Default 0 preserves the historical joint
    # recipe; the unified final config enables both boundary ICs.
    air_ic_weight: float = 0.0
    contact_ic_weight: float = 0.0
    # Optional contact-IC decay.  The initial condition is a t0 anchor, but a
    # constant IC gradient can distort the mid-time contact curve; these fields
    # let the anchor fade to ``contact_ic_floor`` times its initial weight.
    # ``None`` on both endpoints keeps the historical constant-weight behavior.
    contact_ic_decay_start: int | None = None
    contact_ic_decay_end: int | None = None
    contact_ic_floor: float = 0.0
    # Dense contact smoothness supervision.  The contact network is evaluated
    # on a fixed time grid against a PCHIP built from the TRAINING contact
    # interval only.  The sparse interval loss alone lets the network oscillate
    # between the 683 training frames (held-out late frames were 8-10 mm off
    # while a PCHIP through the same training labels was <0.1 mm off).
    contact_smooth_weight: float = 0.0
    contact_smooth_points: int = 1024
    contact_normalization: str = "separation_radius"
    contact_loss_shape: str = "quadratic"
    contact_loss_beta: float = 1.0
    contact_smooth_l1_delta: float = 1.0
    contact_target: str = "interval"
    contact_point_scale: str = "separation_radius"
    training_mode: str = "alternating"
    boundary_warmup_loops: int = 0
    boundary_warmup_learning_rate: float | None = None
    boundary_warmup_shock_learning_rate: float | None = None
    pressure_data_loss: str = "linear"
    physics_terms: str = "full"
    # Fair data-weight control for the ordinary-network ablation.  The old
    # data_only path forces lambda_data=1.0 for the whole run, while no_pde
    # and full follow the 0.9->0.3 schedule.  That confounds "physics helps"
    # with "the ordinary network sees 3.3x more data weight late".  When true,
    # data_only follows the same lambda_data schedule; PDE/interface/IC terms
    # remain disabled.
    data_only_uses_schedule: bool = False

    def __post_init__(self) -> None:
        for name in (
            "n_pde", "n_ic", "n_right", "n_data", "n_contact", "n_shock_data",
        ):
            if int(getattr(self, name)) < 0:
                raise TrainingError(f"{name} must be non-negative")
        if self.loops < 0:
            raise TrainingError("loops must be non-negative")
        if int(self.boundary_warmup_loops) < 0:
            raise TrainingError("boundary_warmup_loops must be non-negative")
        for name in (
            "boundary_warmup_learning_rate",
            "boundary_warmup_shock_learning_rate",
        ):
            value = getattr(self, name)
            if value is not None and (
                not math.isfinite(float(value)) or float(value) <= 0.0
            ):
                raise TrainingError(
                    f"{name} must be finite and positive"
                )
        if self.learning_rate <= 0.0:
            raise TrainingError("learning_rate must be positive")
        for name in (
            "air_learning_rate", "contact_learning_rate",
            "shock_learning_rate",
        ):
            value = getattr(self, name)
            if value is not None and (
                not math.isfinite(float(value)) or float(value) <= 0.0
            ):
                raise TrainingError(f"{name} must be finite and positive")
        for name in (
            "shock_ic_weight", "shock_data_weight",
            "shock_rh_weight", "shock_pde_weight",
            "shock_speed_weight", "shock_monotonicity_weight",
            "shock_speed_floor_margin", "shock_initial_decay_factor",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise TrainingError(f"{name} must be finite and non-negative")
        if self.autonomous_shock and int(self.n_pde) <= 0:
            raise TrainingError(
                "autonomous_shock needs n_pde > 0: the shock stage differentiates "
                "the mapped PDE through the predicted geometry"
            )
        if self.n_schedule <= 0:
            raise TrainingError("n_schedule must be positive")
        if int(self.fixed_loss_every) < 0:
            raise TrainingError("fixed_loss_every must be non-negative")
        if int(self.fixed_loss_dense_every) < 0:
            raise TrainingError("fixed_loss_dense_every must be non-negative")
        if int(self.fixed_loss_dense_until) < 0:
            raise TrainingError("fixed_loss_dense_until must be non-negative")
        if int(self.fixed_loss_dense_every) > 0 and int(
            self.fixed_loss_dense_until
        ) <= 0:
            raise TrainingError(
                "fixed_loss_dense_every needs a positive fixed_loss_dense_until"
            )
        if not math.isfinite(float(self.validation_holdout_fraction)) or not (
            0.0 <= float(self.validation_holdout_fraction) < 1.0
        ):
            raise TrainingError("validation_holdout_fraction must lie in [0, 1)")
        for name in ("validation_data_points", "validation_contact_points"):
            if int(getattr(self, name)) < 0:
                raise TrainingError(f"{name} must be non-negative")
        for name in ("contact_data_weight", "air_ic_weight", "contact_ic_weight"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise TrainingError(f"{name} must be finite and non-negative")
        if (self.contact_ic_decay_start is None) != (
            self.contact_ic_decay_end is None
        ):
            raise TrainingError(
                "contact_ic_decay_start and contact_ic_decay_end must be "
                "given together"
            )
        if self.contact_ic_decay_start is not None:
            start = int(self.contact_ic_decay_start)
            end = int(self.contact_ic_decay_end)
            if start < 0 or end <= start:
                raise TrainingError(
                    "contact IC decay needs 0 <= start < end"
                )
        if not math.isfinite(float(self.contact_ic_floor)) or not (
            0.0 <= float(self.contact_ic_floor) <= 1.0
        ):
            raise TrainingError(
                "contact_ic_floor must lie in [0, 1]"
            )
        if not math.isfinite(float(self.contact_smooth_weight)) or float(
            self.contact_smooth_weight
        ) < 0.0:
            raise TrainingError(
                "contact_smooth_weight must be finite and non-negative"
            )
        if int(self.contact_smooth_points) < 2:
            raise TrainingError("contact_smooth_points must be at least 2")
        if self.contact_normalization not in (
            "separation_radius", "interval_width", "charge_radius"
        ):
            raise TrainingError(
                "contact_normalization must be 'separation_radius', "
                "'interval_width' or 'charge_radius'"
            )
        if self.contact_loss_shape not in ("quadratic", "smooth_l1"):
            raise TrainingError(
                "contact_loss_shape must be 'quadratic' or 'smooth_l1'"
            )
        if not math.isfinite(float(self.contact_loss_beta)) or float(
            self.contact_loss_beta
        ) <= 0.0:
            raise TrainingError("contact_loss_beta must be finite and positive")
        if not math.isfinite(float(self.contact_smooth_l1_delta)) or float(
            self.contact_smooth_l1_delta
        ) <= 0.0:
            raise TrainingError(
                "contact_smooth_l1_delta must be finite and positive"
            )
        if self.contact_target not in ("interval", "point"):
            raise TrainingError(
                "contact_target must be 'interval' or 'point'"
            )
        if self.contact_point_scale not in ("separation_radius", "cell_width"):
            raise TrainingError(
                "contact_point_scale must be 'separation_radius' or 'cell_width'"
            )
        if self.training_mode not in (
            "alternating", "joint", "joint_detached",
        ):
            raise TrainingError(
                "training_mode must be 'alternating', 'joint' or "
                "'joint_detached'"
            )
        if self.pressure_data_loss not in ("linear", "log"):
            raise TrainingError(
                "pressure_data_loss must be 'linear' or 'log'"
            )
        if self.physics_terms not in ("full", "data_only"):
            raise TrainingError(
                "physics_terms must be 'full' or 'data_only'"
            )
        if (
            self.physics_terms == "data_only"
            and self.training_mode not in ("joint", "joint_detached")
        ):
            raise TrainingError(
                "physics_terms='data_only' is implemented only for joint "
                "training modes"
            )
        if self.autonomous_shock and self.training_mode not in (
            "alternating", "joint", "joint_detached",
        ):
            raise TrainingError(
                "autonomous_shock is implemented in the three-stage "
                "alternating trainer ('alternating') and as an additional "
                "ShockNet update after the old joint air/contact update "
                "('joint'), plus the cross-detached joint mode "
                "('joint_detached')"
            )
        if self.autonomous_shock and int(self.n_shock_data) <= 0:
            raise TrainingError(
                "autonomous_shock needs a positive n_shock_data budget: the "
                "shock position data term cannot be silently empty"
            )
        if self.time_input_window_s is not None:
            value = float(self.time_input_window_s)
            if not math.isfinite(value) or value <= 0.0:
                raise TrainingError(
                    "time_input_window_s must be finite and positive"
                )


def describe_matches(saved: Mapping[str, Any] | None, current: Mapping[str, Any]) -> bool:
    """Compare checkpoint model metadata against the current network.

    Checkpoints written before the optional time-input scaling have no
    ``time_reference_s`` key inside an otherwise present description; for them
    the reference was the physical second, so an absent key means 1.0.  A
    checkpoint that carries the key is compared exactly, so a 0.01 checkpoint
    cannot resume a 1.0 network (or vice versa).

    Checkpoints written before the similarity mode also lack its metadata.
    They are interpreted only as legacy: an absent mode means ``legacy``, an
    absent origin rule means ``zero``, and an absent scale rule means
    ``time_reference_s``.  The divisor default is 64.0, matching the current
    minimum experiment.  A mode or divisor mismatch is rejected, not silently
    reinterpreted.

    A completely missing description block is not treated as legacy metadata:
    it means the checkpoint cannot be verified at all, so it is rejected.
    """
    if saved is None:
        return False
    defaults = {
        "time_reference_s": 1.0,
        "time_input": "legacy",
        "time_origin_rule": "zero",
        "time_scale_rule": "time_reference_s",
        "similarity_input_divisor": 64.0,
        "r0_input_gate": "none",
        "r0_gate_rule": "none",
        "include_r0_feature": True,
        "include_r0": True,
        "time_features": "linear",
        "chebyshev_degree": 0,
        "architecture": "physics",
    }
    normalized = dict(saved)
    normalized_current = dict(current)
    for key, value in defaults.items():
        normalized.setdefault(key, value)
        normalized_current.setdefault(key, value)
    return normalized == normalized_current


def seed_everything(seed: int) -> None:
    """Seed every RNG used by network initialisation and sampling.

    This must run **before** ContactNet/AirNet are constructed.  Seeding only
    inside the trainer is too late: the initial weights are already drawn from
    torch's default generator, so two processes with the same configured seed
    can start from different parameters and make tuning comparisons noisy.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % 2**32)
    random.seed(int(seed))


@dataclass
class ValidationSample:
    case_id: str
    batch: CaseBatch


@dataclass
class TrainingHistory:
    loops: list[dict[str, Any]] = field(default_factory=list)
    best_score: float = float("inf")
    best_loop: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "loops": self.loops,
            "best_score": None if not math.isfinite(self.best_score) else self.best_score,
            "best_loop": self.best_loop,
        }


class AlternatingTrainer:
    #: The default trainer is not an experiment run.  ``ExperimentTrainer``
    #: overrides this so a default resume cannot silently adopt an experiment
    #: checkpoint (and vice versa).
    is_experiment = False

    def __init__(
        self,
        *,
        cases: Sequence[CaseData],
        contact_net: ContactNet,
        air_net: AirNet,
        config: TrainConfig,
        output_dir: Path | str,
        shock_net: ShockNet | None = None,
        external_validation_cases: Sequence[CaseData] = (),
        fixed_validation: Sequence[ValidationSample] | None = None,
        term_plan: TermPlan | None = None,
        sampling_streams: SamplingStreams | None = None,
        access_tracker: Any | None = None,
        allow_zero_gradient_stage: bool = False,
    ) -> None:
        if not cases:
            raise TrainingError("at least one training case is required")
        if bool(config.autonomous_shock) != (shock_net is not None):
            raise TrainingError(
                "autonomous_shock=True requires a ShockNet and autonomous_shock="
                "False forbids one; the checkpoint must not silently change task"
            )
        for case in cases:
            # Generic leakage guard driven by the explicit role.  There is no
            # fixed-radius rule: whichever case is configured as test is
            # excluded, and a training case cannot share frames with a
            # validation subset of the same case.
            if case.role == "test":
                raise TrainingError(
                    f"case {case.case_id!r} is role=test; it must never enter training"
                )
            if case.role == "validation":
                raise TrainingError(
                    f"case {case.case_id!r} is role=validation; only train cases "
                    "belong in the training list"
                )
        ids = [case.case_id for case in cases]
        if len(set(ids)) != len(ids):
            raise TrainingError(f"duplicate case_id in training cases: {ids}")
        external = list(external_validation_cases)
        for case in external:
            if case.role != "validation":
                raise TrainingError(
                    f"case {case.case_id!r} is role={case.role!r}; an external "
                    "validation case must be configured with role: validation"
                )
        external_ids = [case.case_id for case in external]
        if len(set(external_ids)) != len(external_ids):
            raise TrainingError(
                f"duplicate case_id in external validation cases: {external_ids}"
            )
        overlap = set(external_ids) & set(ids)
        if overlap and fixed_validation is None:
            raise TrainingError(
                "a case cannot be both training and external validation: "
                f"{sorted(overlap)}"
            )
        # A controlled experiment splits one case by fixed frame blocks.  The
        # validation case therefore shares the case_id but not a single
        # supervision row; this is only allowed when the caller supplies fixed
        # validation batches (and the experiment layer has already proved
        # frame/row disjointness).
        train_cases: list[CaseData] = []
        validation_cases: list[CaseData] = []
        fraction = float(config.validation_holdout_fraction)
        if fraction == 0.0:
            train_cases = list(cases)
        else:
            for case in cases:
                frames = np.asarray([
                    index for index in case.contact.indices()
                    if case.t0 <= float(case.contact.times[index]) <= case.t_end
                    and case.shock.has_slope(float(case.contact.times[index]))
                ], dtype=np.int64)
                if frames.size < 2:
                    raise TrainingError(
                        f"case {case.case_id!r} has {frames.size} usable contact "
                        "frame(s); an independent validation split needs at least "
                        "two. Set validation.holdout_fraction: 0 explicitly to "
                        "train without validation."
                    )
                n_validation = max(1, int(round(fraction * frames.size)))
                n_validation = min(n_validation, frames.size - 1)
                validation_frames = frames[-n_validation:]
                training_frames = frames[:-n_validation]
                if training_frames.size == 0:
                    raise TrainingError(
                        f"case {case.case_id!r}: the frame split left no training frames"
                    )
                train_cases.append(case.subset_frames(training_frames, role="train"))
                validation_cases.append(
                    case.subset_frames(validation_frames, role="validation")
                )
        if not train_cases:
            raise TrainingError("the frame split left no training frames")
        # External validation cases (for example a disjoint radius band) are
        # used only for scoring and best-model selection.  They are never
        # sampled for training and never share an id with a training case.
        validation_cases.extend(external)
        self.cases = train_cases
        self.validation_cases = validation_cases
        if bool(config.autonomous_shock) and int(config.n_shock_data) < len(
            train_cases
        ):
            raise TrainingError(
                "autonomous_shock needs at least one shock-position sample per "
                f"training case: n_shock_data={int(config.n_shock_data)} but "
                f"{len(train_cases)} training cases would leave a case with an "
                "empty shock_data term"
            )
        self.contact_net = contact_net
        self.air_net = air_net
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.opt_contact = torch.optim.Adam(
            self.contact_net.parameters(),
            lr=float(
                config.contact_learning_rate
                if config.contact_learning_rate is not None
                else config.learning_rate
            ),
        )
        self.opt_air = torch.optim.Adam(
            self.air_net.parameters(),
            lr=float(
                config.air_learning_rate
                if config.air_learning_rate is not None
                else config.learning_rate
            ),
        )
        self.shock_net = shock_net
        if shock_net is not None:
            shock_lr = (
                float(config.learning_rate)
                if config.shock_learning_rate is None
                else float(config.shock_learning_rate)
            )
            self.opt_shock = torch.optim.Adam(
                self.shock_net.parameters(), lr=shock_lr
            )
        else:
            self.opt_shock = None
        self.generator = torch.Generator().manual_seed(int(config.seed))
        seed_everything(config.seed)
        self.loop = 0
        self.stage_state = (
            "joint" if config.training_mode == "joint" else "alternating"
        )
        self.history = TrainingHistory()
        self.term_plan = TermPlan.for_mode("full") if term_plan is None else term_plan
        if not isinstance(self.term_plan, TermPlan):
            raise TrainingError("term_plan must be a TermPlan")
        # Joint training now honours the term plan in _joint_terms; the old
        # design is joint and needs the data_only/no_pde/full plans.
        self.sampling_streams = sampling_streams
        if sampling_streams is not None and not isinstance(
            sampling_streams, SamplingStreams
        ):
            raise TrainingError("sampling_streams must be SamplingStreams")
        self.access_tracker = access_tracker
        self.allow_zero_gradient_stage = bool(allow_zero_gradient_stage)
        self.on_loop = None
        self.on_validation = None
        self.on_fixed_loss = None
        self._fixed_loss_failed = False
        self.last_air_update_status = "applied"
        self.last_contact_update_status = "applied"
        self.last_shock_update_status = "applied"
        self.last_shock_terms: list[dict[str, Any]] = []
        self.last_shock_weights: dict[str, float] = {}
        self._warmup_rates_active = False
        if fixed_validation is not None:
            fixed_ids = [sample.case_id for sample in fixed_validation]
            expected_ids = [case.case_id for case in validation_cases]
            if fixed_ids != expected_ids:
                raise TrainingError(
                    "fixed validation batches do not match the configured "
                    f"validation cases: {fixed_ids!r} vs {expected_ids!r}"
                )
            self._validation = list(fixed_validation)
        else:
            self._validation = self._build_validation()
        like = torch.zeros(1, 1, dtype=torch.float64)
        scored_cases = list(self.cases) + list(self.validation_cases)
        self._closures = {
            case.case_id: closure_from_precursor(case.precursor, like=like)
            for case in scored_cases
        }
        self._scales = {
            case.case_id: scales_from_precursor(case.precursor, like=like)
            for case in scored_cases
        }
        self._fixed_loss_batches: list[tuple[CaseData, CaseBatch]] = []
        if int(self.config.fixed_loss_every) > 0:
            self._fixed_loss_batches = self._build_fixed_loss_batches()

    # -- batches ---------------------------------------------------------
    def _batches(
        self,
        generator=None,
        *,
        pde_time_range: tuple[float, float] | None = None,
        contact_time_range: tuple[float, float] | None = None,
    ) -> list[tuple[CaseData, CaseBatch]]:
        """Official per-case budget split and sampling order.

        The optional time ranges exist only for the read-only stratified
        diagnostic; training calls this method without them, so its sampling
        distribution and RNG sequence are unchanged.
        """
        cfg = self.config
        n = len(self.cases)
        counts = {
            "pde": split_counts(cfg.n_pde, n),
            "ic": split_counts(cfg.n_ic, n),
            "right": split_counts(cfg.n_right, n),
            "data": split_counts(cfg.n_data, n),
            "contact": split_counts(cfg.n_contact, n),
            "shock": split_counts(cfg.n_shock_data, n),
        }
        result = []
        for index, case in enumerate(self.cases):
            batch = sample_case_batch(
                case,
                n_pde=counts["pde"][index], n_ic=counts["ic"][index],
                n_right=counts["right"][index], n_data=counts["data"][index],
                n_contact=counts["contact"][index],
                n_shock_data=counts["shock"][index],
                generator=self.generator if generator is None else generator,
                streams=self.sampling_streams,
                pde_time_range=pde_time_range,
                contact_time_range=contact_time_range,
            )
            if self.access_tracker is not None:
                self.access_tracker.record_batch(case, batch)
            result.append((case, batch))
        return result

    def _build_validation(self) -> list[ValidationSample]:
        generator = torch.Generator().manual_seed(int(self.config.seed) + 20261110)
        samples: list[ValidationSample] = []
        for case in self.validation_cases:
            batch = sample_case_batch(
                case, n_pde=0, n_ic=0, n_right=0,
                n_data=int(self.config.validation_data_points),
                n_contact=int(self.config.validation_contact_points),
                n_shock_data=0,
                generator=generator,
            )
            samples.append(ValidationSample(case_id=case.case_id, batch=batch))
        return samples

    def _build_fixed_loss_batches(self) -> list[tuple[CaseData, CaseBatch]]:
        """One deterministic loss-evaluation batch per training case.

        This must not call :meth:`_batches`: that method advances the training
        generator and the label-access tracker.  The fixed batch uses its own
        generator, seeded from ``config.seed`` with an offset disjoint from
        ``SAMPLING_STREAM_OFFSETS``, so enabling fixed logging cannot change
        the training trajectory.  It uses the same point budgets and the same
        training cases, but uniform sampling rather than the training streams.
        """
        cfg = self.config
        n = len(self.cases)
        counts = {
            "pde": split_counts(cfg.n_pde, n),
            "ic": split_counts(cfg.n_ic, n),
            "right": split_counts(cfg.n_right, n),
            "data": split_counts(cfg.n_data, n),
            "contact": split_counts(cfg.n_contact, n),
            "shock": split_counts(cfg.n_shock_data, n),
        }
        generator = torch.Generator().manual_seed(int(cfg.seed) + 0x5F1ED)
        result: list[tuple[CaseData, CaseBatch]] = []
        for index, case in enumerate(self.cases):
            batch = sample_case_batch(
                case,
                n_pde=counts["pde"][index], n_ic=counts["ic"][index],
                n_right=counts["right"][index], n_data=counts["data"][index],
                n_contact=counts["contact"][index],
                n_shock_data=counts["shock"][index],
                generator=generator,
                streams=None,
            )
            result.append((case, batch))
        return result

    def _time_input(self, case: CaseData):
        """Per-case time normalization, optionally a fixed physical window.

        ``TrainConfig.time_input_window_s`` makes the similarity normalization
        independent of the training subset or prediction query range.  Legacy
        mode ignores the object entirely.
        """
        window = self.config.time_input_window_s
        if window is not None:
            return TimeInput(
                float(case.t0), float(case.time_scale), window=float(window)
            )
        return case.time_input

    def _contact_ic_weight(self) -> float:
        """Current contact-IC weight, optionally decayed after a warm-up.

        The t0 anchor is most useful early.  ``contact_ic_decay_start`` and
        ``contact_ic_decay_end`` make the weight fall linearly from
        ``contact_ic_weight`` to ``contact_ic_weight * contact_ic_floor``;
        leaving both endpoints ``None`` preserves the constant weight.
        """
        weight = float(self.config.contact_ic_weight)
        start = self.config.contact_ic_decay_start
        end = self.config.contact_ic_decay_end
        if start is None or end is None:
            return weight
        loop = int(self.loop)
        start = int(start)
        end = int(end)
        floor = float(self.config.contact_ic_floor)
        if loop <= start:
            return weight
        if loop >= end:
            return weight * floor
        fraction = (loop - start) / float(end - start)
        return weight * (1.0 - fraction * (1.0 - floor))

    def _contact_smooth_loss(self, case, closure) -> TermResult | None:
        """Dense interval supervision from a PCHIP of the training labels.

        The sparse contact data term only constrains the 683 training frames.
        The 100x6 contact net can fit those frames while oscillating between
        them; held-out validation/test frames then show 8-10 mm errors even
        though a PCHIP through the same training labels predicts them to
        <0.1 mm.  This term evaluates the net on a fixed full-window grid and
        penalises distance outside the interpolated TRAINING interval.  It
        uses no validation/test contact label.
        """
        weight = float(self.config.contact_smooth_weight)
        if weight <= 0.0:
            return None
        n_points = int(self.config.contact_smooth_points)
        if n_points < 2:
            return None
        cache = getattr(self, "_contact_smooth_cache", None)
        if cache is None:
            cache = {}
            self._contact_smooth_cache = cache
        key = str(case.case_id)
        interpolators = cache.get(key)
        if interpolators is None:
            times = np.asarray(case.contact.times, dtype=np.float64)
            low = np.asarray(case.contact.low, dtype=np.float64)
            up = np.asarray(case.contact.up, dtype=np.float64)
            order = np.argsort(times)
            times = times[order]
            low = low[order]
            up = up[order]
            if times.size < 2:
                return None
            from scipy.interpolate import PchipInterpolator

            interpolators = (
                PchipInterpolator(times, low),
                PchipInterpolator(times, up),
            )
            cache[key] = interpolators
        t = torch.linspace(
            float(case.t0), float(case.t_end), n_points, dtype=torch.float64
        )
        r0, rs, ds = self._joint_boundary_inputs(case, t)
        fields = self.contact_net(
            t.reshape(-1, 1), r0, rs, ds, closure,
            time_input=self._time_input(case), create_graph=True,
        )
        low_np = np.asarray(interpolators[0](t.detach().cpu().numpy()))
        up_np = np.asarray(interpolators[1](t.detach().cpu().numpy()))
        low = torch.as_tensor(low_np, dtype=torch.float64)
        up = torch.as_tensor(up_np, dtype=torch.float64)
        low, up = torch.minimum(low, up), torch.maximum(low, up)
        radius = fields.radius.reshape(-1)
        distance = (
            torch.clamp(low - radius, min=0.0)
            + torch.clamp(radius - up, min=0.0)
        )
        scale = float(case.charge_radius_m)
        term = torch.mean((distance / scale) ** 2)
        return TermResult(
            total=term,
            counts={"contact_smooth": int(n_points)},
            parts={"contact_smooth": float(term.detach())},
        )

    @staticmethod
    def _c_inf(case: CaseData) -> float:
        return math.sqrt(
            float(case.gamma_air) * float(case.ambient_pressure)
            / float(case.ambient_density)
        )

    def _shock_fields(
        self, case: CaseData, t: torch.Tensor, *, detach_parameters: bool,
    ) -> ShockFields:
        """Predicted ``R_s``/``D_s`` or the measured legacy trajectory.

        With a ShockNet this always uses the predicted branch.  In the air and
        contact stages the branch weights are frozen (``detach_parameters``),
        but the time dependence stays live; in the shock stage the weights are
        live.  Without a ShockNet the measured PCHIP trajectory is returned in
        the same dataclass so the callers share one code path.
        """
        t_flat = t.reshape(-1)
        if self.shock_net is None:
            measured_r, measured_d = case.shock_tensors(t_flat)
            return ShockFields(
                radius=measured_r.reshape(-1, 1),
                speed=measured_d.reshape(-1, 1),
                mach=measured_d.reshape(-1, 1) / self._c_inf(case),
            )
        r0 = _full(case.charge_radius_m, t_flat).reshape(-1, 1)
        time_input = self._time_input(case)
        # ``legacy`` ignores TimeInput; ``similarity`` uses the same per-case
        # origin/scale as AirNet, so the shock branch cannot invent its own
        # physical clock.
        if self.shock_net.time_input_mode == "legacy":
            time_input = None
        c_inf = self._c_inf(case)
        factor = float(self.config.shock_initial_decay_factor)
        return self.shock_net(
            t_flat.reshape(-1, 1), r0,
            t0=float(case.t0), c_inf=c_inf,
            time_input=time_input, detach_parameters=detach_parameters,
            mach_initial=(
                float(case.precursor["D_s_sep"]) / c_inf if factor > 0.0 else None
            ),
            decay_time=(factor * float(case.time_scale) if factor > 0.0 else None),
        )

    def _contact_inputs(self, case: CaseData, t: torch.Tensor):
        """Legacy measured-trajectory inputs (used only without ShockNet)."""
        t_flat = t.reshape(-1)
        r0 = _full(case.charge_radius_m, t_flat).reshape(-1, 1)
        rs, ds = case.shock_tensors(t_flat)
        return r0, rs.reshape(-1, 1), ds.reshape(-1, 1)

    def _joint_boundary_inputs(self, case: CaseData, t: torch.Tensor):
        """Boundary inputs for the old joint air/contact terms.

        The predicted shock defines the geometry, but its parameters are
        detached here: an air/contact loss must not update ShockNet.  This is
        the direct analogue of the old rule that an air loss does not update
        ContactNet.  ShockNet is trained by the separate L_shock term.
        """
        if self.shock_net is None:
            return self._contact_inputs(case, t)
        r0, rs, ds, _ = self._boundary_inputs(
            case, t, detach_parameters=True
        )
        return r0, rs.detach(), ds.detach()

    def _boundary_inputs(
        self, case: CaseData, t: torch.Tensor, *, detach_parameters: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ShockFields]:
        """Return ``(R0, R_s, D_s, shock_fields)`` at ``t``.

        Every stage calls this after the previous stage has finished, so the
        geometry cannot be reused from a stale forward pass.
        """
        t_flat = t.reshape(-1)
        r0 = _full(case.charge_radius_m, t_flat).reshape(-1, 1)
        shock = self._shock_fields(
            case, t, detach_parameters=detach_parameters
        )
        return r0, shock.radius, shock.speed, shock

    # -- gradient isolation ---------------------------------------------
    def _parameter_snapshot(self, net: torch.nn.Module) -> list[torch.Tensor]:
        return [parameter.detach().clone() for parameter in net.parameters()]

    def _restore_if_changed(self, net: torch.nn.Module, snapshot: list[torch.Tensor], name: str) -> None:
        for parameter, before in zip(net.parameters(), snapshot):
            if not torch.equal(parameter.detach(), before):
                raise TrainingError(
                    f"gradient isolation failed: {name} parameters changed in the wrong stage"
                )

    def _check_target_gradients(
        self, target: torch.nn.Module,
        other: torch.nn.Module | Sequence[torch.nn.Module], *, stage: str,
    ) -> str:
        """Validate the backward graph and return the stage update status.

        ``other`` may be one frozen network or a sequence of them (the shock
        model adds a third parameter set).  A completely absent target gradient
        means the enabled terms are not connected to the target network: that
        is a hard error.  All-zero gradients are different: the contact
        interval can be exactly satisfied, which legitimately gives a zero
        gradient.  Only experiment mode may accept that case; the caller then
        records it and skips the optimizer step instead of fabricating a loss
        or perturbing parameters.
        """
        others = [other] if isinstance(other, torch.nn.Module) else list(other)
        target_grads = [p.grad for p in target.parameters()]
        other_named = [
            (f"{module_name}.{name}", value)
            for module_name, module in zip(
                [f"frozen{index}" for index in range(len(others))], others
            )
            for name, value in module.named_parameters()
        ]
        other_grads = [parameter.grad for _, parameter in other_named]
        generated = [g for g in target_grads if g is not None]
        if not generated:
            raise TrainingError(
                f"{stage}: target network has no gradient at all; the enabled "
                "terms are not connected to the target parameters"
            )
        non_finite = [name for (name, _), g in zip(target.named_parameters(), target_grads)
                      if g is not None and not bool(torch.isfinite(g).all())]
        if non_finite:
            raise TrainingError(
                f"{stage}: non-finite gradients in the target network at {non_finite[:5]}"
            )
        leaked = [
            name for (name, _), g in zip(other_named, other_grads)
            if g is not None
        ]
        if leaked:
            raise TrainingError(
                f"{stage}: gradients leaked into the non-target network at {leaked[:3]}"
            )
        if not any(bool(g.abs().sum() > 0) for g in generated):
            if self.allow_zero_gradient_stage:
                return "zero_gradient"
            raise TrainingError(f"{stage}: target network has no usable gradient")
        return "applied"

    def _clip(self) -> None:
        if self.config.gradient_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(
                self.contact_net.parameters(), float(self.config.gradient_clip)
            )
            torch.nn.utils.clip_grad_norm_(
                self.air_net.parameters(), float(self.config.gradient_clip)
            )
            if self.shock_net is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.shock_net.parameters(), float(self.config.gradient_clip)
                )

    # -- one alternating loop -------------------------------------------
    def _combine_air_plan(
        self, *, pde, ic, interface, right, data, lambda_pde, lambda_data,
    ) -> TermResult:
        """Assemble only the enabled AirNet terms (full mode uses the original)."""
        if self.term_plan.name == "full":
            return combine_air(
                pde=pde, ic=ic, interface=interface, right=right, data=data,
                lambda_pde=lambda_pde, lambda_data=lambda_data,
            )
        total = ic.total
        counts = dict(ic.counts)
        parts = dict(ic.parts)
        if self.term_plan.pde:
            total = total + float(lambda_pde) * pde.total
            counts.update(pde.counts)
            parts.update(pde.parts)
        if self.term_plan.interface:
            total = total + interface.total
            counts.update(interface.counts)
            parts.update(interface.parts)
        if self.term_plan.right:
            total = total + right.total
            counts.update(right.counts)
            parts.update(right.parts)
        if self.term_plan.data:
            total = total + float(lambda_data) * data.total
            counts.update(data.counts)
            parts.update(data.parts)
        return TermResult(total=total, counts=counts, parts=parts)

    def _air_update(self, batches) -> tuple[TermResult, float, float]:
        """AirNet stage, exactly as used by :meth:`step`.

        Disabled terms are skipped before their expensive graph is built.  The
        sampling batch is always drawn in full, so changing the term plan never
        shifts the supervision RNG stream.
        """
        lambda_pde, lambda_data = schedule_weights(
            self.loop, self.config.n_schedule
        )
        plan = self.term_plan
        self.opt_contact.zero_grad(set_to_none=True)
        self.opt_air.zero_grad(set_to_none=True)
        if self.opt_shock is not None:
            self.opt_shock.zero_grad(set_to_none=True)
        contact_before = self._parameter_snapshot(self.contact_net)
        shock_before = (
            None if self.shock_net is None
            else self._parameter_snapshot(self.shock_net)
        )
        air_results: list[TermResult] = []
        for case, batch in batches:
            closure = self._closures[case.case_id]
            scales = self._scales[case.case_id]
            c_fields = None
            r0 = rs = ds = None
            if plan.pde or plan.interface:
                r0, rs, ds, _shock = self._boundary_inputs(
                    case, batch.t_pde, detach_parameters=True
                )
                c_fields = self.contact_net(
                    batch.t_pde.reshape(-1, 1), r0, rs, ds, closure,
                    time_input=self._time_input(case), create_graph=False,
                )
                c_fields = _detach_contact(c_fields)
            if plan.pde:
                geometry = build_geometry(
                    c_fields.radius, c_fields.speed, rs, ds,
                    batch.zeta_pde.reshape(-1, 1),
                )
                fields, derivatives = air_fields_with_derivatives(
                    self.air_net, batch.zeta_pde, batch.t_pde, r0, scales,
                    create_graph=True, time_input=self._time_input(case),
                )
                pde = pde_loss(
                    fields=fields, derivatives=derivatives, geometry=geometry,
                    case=case,
                )
            else:
                pde = None
            ic = (
                air_ic_loss(
                    self.air_net, batch, case, scales,
                    time_input=self._time_input(case),
                )
                if plan.air_ic else None
            )
            if plan.interface and batch.t_pde.numel():
                air0 = self.air_net(
                    torch.zeros_like(batch.t_pde).reshape(-1, 1),
                    batch.t_pde.reshape(-1, 1), r0.reshape(-1, 1), scales,
                    time_input=self._time_input(case),
                )
                interface = interface_loss(
                    air_at_contact=air0, contact=c_fields, case=case
                )
            elif plan.interface:
                interface = TermResult(
                    total=torch.zeros((), dtype=torch.float64)
                )
            else:
                interface = None
            if plan.right:
                if self.shock_net is None:
                    right = right_loss(
                        net=self.air_net, batch=batch, case=case, scales=scales,
                        time_input=self._time_input(case),
                    )
                else:
                    _t_right = batch.t_right.reshape(-1)
                    _right_shock = self._shock_fields(
                        case, _t_right, detach_parameters=True
                    )
                    right = right_loss(
                        net=self.air_net, batch=batch, case=case, scales=scales,
                        shock_speed=_right_shock.speed,
                        time_input=self._time_input(case),
                    )
            else:
                right = None
            if batch.t_data.numel():
                r0d, rsd, dsd, _shock_data = self._boundary_inputs(
                    case, batch.t_data, detach_parameters=True
                )
                c_data = self.contact_net(
                    batch.t_data.reshape(-1, 1), r0d, rsd, dsd, closure,
                    time_input=self._time_input(case), create_graph=False,
                )
                c_data = _detach_contact(c_data)
            else:
                c_data = None
            data = (
                air_data_loss(
                    self.air_net, batch, case, scales, c_data,
                    pressure_loss=self.config.pressure_data_loss,
                    shock_radius=rsd if c_data is not None else None,
                    time_input=self._time_input(case),
                )
                if c_data is not None and plan.data else None
            )
            air_results.append(self._combine_air_plan(
                pde=pde, ic=ic, interface=interface, right=right, data=data,
                lambda_pde=lambda_pde, lambda_data=lambda_data,
            ))
        air_total = _summarise(air_results, batches[0][1].t_ic)
        if not bool(torch.isfinite(air_total.total)):
            raise TrainingError("AirNet loss is not finite")
        air_total.total.backward()
        frozen = [self.contact_net]
        if self.shock_net is not None:
            frozen.append(self.shock_net)
        status = self._check_target_gradients(
            self.air_net, frozen, stage="air"
        )
        self.last_air_update_status = status
        if status == "applied":
            self._clip()
            self.opt_air.step()
        self._restore_if_changed(self.contact_net, contact_before, "ContactNet")
        if self.shock_net is not None and shock_before is not None:
            self._restore_if_changed(self.shock_net, shock_before, "ShockNet")
        return air_total, lambda_pde, lambda_data

    def contact_stage_terms(
        self, case: CaseData, batch: CaseBatch,
    ) -> dict[str, TermResult | None]:
        """The ContactNet-stage terms for one case batch.

        This is the single implementation shared by training and the read-only
        diagnostics.  The PDE term uses a functional AirNet with frozen
        parameters; all input derivatives and the contact geometry stay live.
        A term disabled by the experiment plan is ``None`` and its expensive
        derivative graph is not built.  The contact initial-condition term is
        always evaluated, independently of whether the PDE term is enabled.
        """
        plan = self.term_plan
        closure = self._closures[case.case_id]
        scales = self._scales[case.case_id]
        c_fields = None
        r0 = rs = ds = None
        if plan.pde or plan.interface:
            r0, rs, ds, _shock = self._boundary_inputs(
                case, batch.t_pde, detach_parameters=True
            )
            c_fields = self.contact_net(
                batch.t_pde.reshape(-1, 1), r0, rs, ds, closure,
                time_input=self._time_input(case), create_graph=True,
            )
        if plan.pde:
            geometry = build_geometry(
                c_fields.radius, c_fields.speed, rs, ds,
                batch.zeta_pde.reshape(-1, 1),
            )
            # Frozen AirNet parameters, live zeta/t derivatives and live geometry.
            a_fields, a_derivs = air_fields_with_derivatives(
                self.air_net, batch.zeta_pde, batch.t_pde, r0, scales,
                create_graph=True, functional=True, time_input=self._time_input(case),
            )
            pde = pde_loss(
                fields=a_fields, derivatives=a_derivs, geometry=geometry,
                case=case,
            )
        else:
            pde = None
        t0 = torch.full_like(batch.t_pde, float(case.t0))
        r00, rs0, ds0, _shock0 = self._boundary_inputs(
            case, t0, detach_parameters=True
        )
        c0 = self.contact_net(
            t0.reshape(-1, 1), r00, rs0, ds0, closure,
            time_input=self._time_input(case), create_graph=True,
        )
        ic = contact_ic_loss(c0, case)
        if plan.interface and batch.t_pde.numel():
            air0 = self.air_net.forward_functional(
                torch.zeros_like(batch.t_pde).reshape(-1, 1),
                batch.t_pde.reshape(-1, 1), r0.reshape(-1, 1), scales,
                detach_parameters=True, time_input=self._time_input(case),
            )
            interface = interface_loss(
                air_at_contact=air0, contact=c_fields, case=case
            )
        elif plan.interface:
            interface = TermResult(total=torch.zeros((), dtype=torch.float64))
        else:
            interface = None
        if batch.t_contact.numel():
            # L_c's data term is the contact-interval supervision, evaluated
            # at the label times.  Air observations belong to L_a only.
            r0c, rsc, dsc, _shockc = self._boundary_inputs(
                case, batch.t_contact, detach_parameters=True
            )
            c_contact = self.contact_net(
                batch.t_contact.reshape(-1, 1), r0c, rsc, dsc, closure,
                time_input=self._time_input(case), create_graph=True,
            )
            if self.config.contact_target == "point":
                data = contact_point_loss(
                    c_contact, batch, case,
                    scale=self.config.contact_point_scale,
                )
            else:
                data = contact_data_loss(
                    c_contact, batch, case,
                    normalization=self.config.contact_normalization,
                    loss_shape=self.config.contact_loss_shape,
                    beta=self.config.contact_loss_beta,
                    delta=self.config.contact_smooth_l1_delta,
                )
        else:
            data = TermResult(
                total=torch.zeros((), dtype=torch.float64),
                counts={"contact_data": 0},
            )
        smooth = self._contact_smooth_loss(case, closure)
        return {
            "pde": pde, "contact_ic": ic,
            "interface": interface, "contact_data": data,
            "contact_smooth": smooth,
        }

    def _combine_contact_plan(
        self, *, terms: Mapping[str, TermResult | None],
        lambda_pde: float, lambda_data: float,
    ) -> TermResult:
        """Assemble only the enabled ContactNet terms."""
        if self.term_plan.name == "full":
            combined = combine_contact(
                pde=terms["pde"], ic=terms["contact_ic"],
                interface=terms["interface"], data=terms["contact_data"],
                lambda_pde=lambda_pde, lambda_data=lambda_data,
                contact_data_weight=self.config.contact_data_weight,
            )
            smooth = terms.get("contact_smooth")
            if smooth is not None:
                smooth_weight = float(self.config.contact_smooth_weight)
                combined.total = (
                    combined.total + smooth_weight * smooth.total
                )
                combined.counts.update(smooth.counts)
                combined.parts.update(smooth.parts)
                combined.parts["contact_smooth_weight"] = smooth_weight
            return combined
        total = terms["contact_ic"].total
        counts = dict(terms["contact_ic"].counts)
        parts = dict(terms["contact_ic"].parts)
        if self.term_plan.pde:
            total = total + float(lambda_pde) * terms["pde"].total
            counts.update(terms["pde"].counts)
            parts.update(terms["pde"].parts)
        if self.term_plan.interface:
            total = total + terms["interface"].total
            counts.update(terms["interface"].counts)
            parts.update(terms["interface"].parts)
        if self.term_plan.contact_data:
            total = total + (
                float(lambda_data)
                * float(self.config.contact_data_weight)
                * terms["contact_data"].total
            )
            counts.update(terms["contact_data"].counts)
            parts.update(terms["contact_data"].parts)
            smooth = terms.get("contact_smooth")
            if smooth is not None:
                smooth_weight = float(self.config.contact_smooth_weight)
                total = total + smooth_weight * smooth.total
                counts.update(smooth.counts)
                parts.update(smooth.parts)
                parts["contact_smooth_weight"] = smooth_weight
        return TermResult(total=total, counts=counts, parts=parts)

    def contact_update(
        self, batches, *, lambda_pde: float, lambda_data: float,
        objective: str = "full", return_terms: bool = False,
    ) -> TermResult | tuple[TermResult, list[dict]]:
        """ContactNet stage, exactly as used by :meth:`step`.

        ``objective="contact_data_only"`` is an explicit diagnostic ablation:
        the backward target is only
        ``lambda_data * contact_data_weight * L_contact_data``.  The PDE, IC
        and interface terms are still evaluated and returned for logging, but
        they are not part of the backward graph.  The default ``"full"`` path
        is unchanged.  It is a diagnostic, not the ``supervised`` experiment
        mode, and cannot be combined with a non-full term plan.
        """
        if objective not in ("full", "contact_data_only"):
            raise TrainingError(f"unknown ContactNet objective {objective!r}")
        if objective == "contact_data_only" and self.term_plan.name != "full":
            raise TrainingError(
                "objective='contact_data_only' is a full-plan diagnostic and "
                "cannot be combined with an experiment term plan"
            )
        self.opt_contact.zero_grad(set_to_none=True)
        self.opt_air.zero_grad(set_to_none=True)
        if self.opt_shock is not None:
            self.opt_shock.zero_grad(set_to_none=True)
        air_before = self._parameter_snapshot(self.air_net)
        shock_before = (
            None if self.shock_net is None
            else self._parameter_snapshot(self.shock_net)
        )
        contact_results: list[TermResult] = []
        terms_by_case: list[dict[str, Any]] = []
        for case, batch in batches:
            terms = self.contact_stage_terms(case, batch)
            terms_by_case.append({"case_id": case.case_id, "terms": terms})
            if objective == "contact_data_only":
                zero = TermResult(total=torch.zeros((), dtype=torch.float64))
                contact_results.append(combine_contact(
                    pde=zero, ic=zero, interface=zero,
                    data=terms["contact_data"],
                    lambda_pde=lambda_pde, lambda_data=lambda_data,
                    contact_data_weight=self.config.contact_data_weight,
                ))
            else:
                contact_results.append(self._combine_contact_plan(
                    terms=terms, lambda_pde=lambda_pde, lambda_data=lambda_data,
                ))
        contact_total = _summarise(contact_results, batches[0][1].t_ic)
        if not bool(torch.isfinite(contact_total.total)):
            raise TrainingError("ContactNet loss is not finite")
        contact_total.total.backward()
        frozen = [self.air_net]
        if self.shock_net is not None:
            frozen.append(self.shock_net)
        status = self._check_target_gradients(
            self.contact_net, frozen, stage="contact"
        )
        self.last_contact_update_status = status
        if status == "applied":
            self._clip()
            self.opt_contact.step()
        self._restore_if_changed(self.air_net, air_before, "AirNet")
        if self.shock_net is not None and shock_before is not None:
            self._restore_if_changed(self.shock_net, shock_before, "ShockNet")
        self.last_contact_terms = terms_by_case
        if return_terms:
            return contact_total, terms_by_case
        return contact_total

    def effective_learning_rates(self) -> dict[str, float]:
        """Return the optimizers' actual learning rates, not config values."""
        rates = {
            "contact": float(self.opt_contact.param_groups[0]["lr"]),
            "air": float(self.opt_air.param_groups[0]["lr"]),
        }
        if self.opt_shock is not None:
            rates["shock"] = float(self.opt_shock.param_groups[0]["lr"])
        return rates

    def set_contact_learning_rate(self, rate: float) -> None:
        """Override only ContactNet's Adam learning rate.

        Intended to be called after :meth:`load`, because loading restores the
        optimizer state (including its old learning rate).  Network parameters,
        Adam moments/step, AirNet learning rate and RNG state are untouched.
        """
        value = float(rate)
        if not math.isfinite(value) or value <= 0.0:
            raise TrainingError(
                f"contact learning rate must be a finite positive number, got {rate!r}"
            )
        for group in self.opt_contact.param_groups:
            group["lr"] = value

    def set_shock_learning_rate(self, rate: float) -> None:
        """Override only the shock branch's Adam learning rate."""
        value = float(rate)
        if not math.isfinite(value) or value <= 0.0:
            raise TrainingError(
                f"shock learning rate must be a finite positive number, got {rate!r}"
            )
        if self.opt_shock is None:
            raise TrainingError("this trainer has no shock optimizer")
        for group in self.opt_shock.param_groups:
            group["lr"] = value

    def shock_stage_terms(
        self, case: CaseData, batch: CaseBatch, *,
        detach_air_contact: bool = True,
        allow_subcritical_rh: bool = False,
    ) -> dict[str, TermResult | None]:
        """The four shock terms for one case batch.

        ``detach_air_contact=True`` is the alternating shock-stage contract:
        AirNet/ContactNet weights are frozen but their inputs and geometry stay
        in the graph.  ``detach_air_contact=False`` is the unified joint mode:
        the shock loss may also update AirNet and ContactNet, so all three
        networks are coupled.  The predicted ``R_s`` always drives ``R_c``
        through :meth:`ContactNet.forward_functional`.
        """
        if self.shock_net is None:
            raise TrainingError("the shock stage requires a ShockNet")
        closure = self._closures[case.case_id]
        scales = self._scales[case.case_id]

        # PDE through the predicted boundary.  AirNet parameters are frozen;
        # the geometry and the predicted Rs/Ds are live.
        if batch.t_pde.numel():
            r0, rs, ds, _shock = self._boundary_inputs(
                case, batch.t_pde, detach_parameters=False
            )
            contact = self.contact_net.forward_functional(
                batch.t_pde.reshape(-1, 1), r0, rs, ds, closure,
                time_input=self._time_input(case), create_graph=True,
                detach_parameters=detach_air_contact,
            )
            geometry = build_geometry(
                contact.radius, contact.speed, rs, ds,
                batch.zeta_pde.reshape(-1, 1),
            )
            air_fields, air_derivs = air_fields_with_derivatives(
                self.air_net, batch.zeta_pde, batch.t_pde, r0, scales,
                create_graph=True, functional=detach_air_contact,
                time_input=self._time_input(case),
            )
            pde = pde_loss(
                fields=air_fields, derivatives=air_derivs,
                geometry=geometry, case=case,
            )
        else:
            pde = TermResult(total=torch.zeros((), dtype=torch.float64))

        # Shock initial position (soft, theoretical target).
        if batch.t_ic.numel():
            t_ic = batch.t_ic
        else:
            t_ic = torch.full((1,), float(case.t0), dtype=torch.float64)
        shock_ic = self._shock_fields(
            case, t_ic, detach_parameters=False
        )
        ic = shock_ic_loss(shock_ic, case)

        # Shock-position data at training-subset frame times.
        if batch.t_shock_data.numel():
            shock_data_fields = self._shock_fields(
                case, batch.t_shock_data, detach_parameters=False
            )
            data = shock_data_loss(shock_data_fields, batch, case)
        else:
            data = TermResult(
                total=torch.zeros((), dtype=torch.float64),
                counts={"shock_data": 0},
            )

        # Finite-Mach RH compatibility with the predicted speed.
        if batch.t_right.numel():
            right_shock = self._shock_fields(
                case, batch.t_right, detach_parameters=False
            )
            c_inf = self._c_inf(case)
            if (
                allow_subcritical_rh
                and not bool((right_shock.speed > c_inf).all())
            ):
                rh = TermResult(
                    total=torch.zeros((), dtype=torch.float64),
                    counts={"shock_rh": 0},
                    parts={
                        "shock_rh": 0.0,
                        "shock_rh_skipped_subcritical": 1.0,
                    },
                )
            else:
                rh = right_loss(
                    net=self.air_net, batch=batch, case=case, scales=scales,
                    functional=detach_air_contact,
                    shock_speed=right_shock.speed,
                    time_input=self._time_input(case),
                )
        else:
            rh = TermResult(total=torch.zeros((), dtype=torch.float64))
        if "right" in rh.parts:
            rh.parts.setdefault("shock_rh", rh.parts["right"])
        if (
            float(self.config.shock_speed_weight) > 0.0
            and batch.t_right.numel()
        ):
            speed = shock_speed_loss(
                self._shock_fields(
                    case, batch.t_right, detach_parameters=False
                ),
                batch,
                case,
            )
        else:
            speed = TermResult(
                total=torch.zeros((), dtype=torch.float64),
                counts={"shock_speed": 0},
            )
        if (
            float(self.config.shock_monotonicity_weight) > 0.0
            and batch.t_pde.numel()
        ):
            monotonicity = shock_monotonicity_loss(
                self._shock_fields(
                    case, batch.t_pde, detach_parameters=False
                ),
                case,
                margin_m_s=float(self.config.shock_speed_floor_margin),
            )
        else:
            monotonicity = TermResult(
                total=torch.zeros((), dtype=torch.float64),
                counts={"shock_monotonicity": 0},
            )
        return {
            "pde": pde,
            "shock_ic": ic,
            "shock_data": data,
            "rh": rh,
            "shock_speed": speed,
            "shock_monotonicity": monotonicity,
        }

    def shock_update(self, batches) -> TermResult:
        """ShockNet stage: update only the shock branch.

        ContactNet and AirNet parameters are frozen with live inputs, so the
        predicted ``R_s`` still drives ``R_c`` and the mapped PDE while only
        the shock branch receives parameter gradients.
        """
        if self.shock_net is None or self.opt_shock is None:
            raise TrainingError("shock_update called without a ShockNet")
        lambda_pde, lambda_data = schedule_weights(
            self.loop, self.config.n_schedule
        )
        self.opt_contact.zero_grad(set_to_none=True)
        self.opt_air.zero_grad(set_to_none=True)
        self.opt_shock.zero_grad(set_to_none=True)
        contact_before = self._parameter_snapshot(self.contact_net)
        air_before = self._parameter_snapshot(self.air_net)
        results: list[TermResult] = []
        terms_by_case: list[dict[str, Any]] = []
        for case, batch in batches:
            terms = self.shock_stage_terms(case, batch)
            terms_by_case.append({"case_id": case.case_id, "terms": terms})
            results.append(combine_shock(
                ic=terms["shock_ic"], data=terms["shock_data"],
                rh=terms["rh"], pde=terms["pde"],
                ic_weight=float(self.config.shock_ic_weight),
                data_weight=float(lambda_data) * float(
                    self.config.shock_data_weight
                ),
                rh_weight=float(self.config.shock_rh_weight),
                pde_weight=float(lambda_pde) * float(
                    self.config.shock_pde_weight
                ),
                speed=terms["shock_speed"],
                speed_weight=float(self.config.shock_speed_weight),
                monotonicity=terms["shock_monotonicity"],
                monotonicity_weight=float(
                    self.config.shock_monotonicity_weight
                ),
            ))
        total = _summarise(results, batches[0][1].t_ic)
        if not bool(torch.isfinite(total.total)):
            raise TrainingError("ShockNet loss is not finite")
        total.total.backward()
        status = self._check_target_gradients(
            self.shock_net, [self.contact_net, self.air_net], stage="shock"
        )
        self.last_shock_update_status = status
        if status == "applied":
            self._clip()
            self.opt_shock.step()
        self._restore_if_changed(self.contact_net, contact_before, "ContactNet")
        self._restore_if_changed(self.air_net, air_before, "AirNet")
        self.last_shock_terms = terms_by_case
        self.last_shock_weights = {
            "shock_ic": float(self.config.shock_ic_weight),
            "shock_data": float(lambda_data) * float(
                self.config.shock_data_weight
            ),
            "shock_rh": float(self.config.shock_rh_weight),
            "shock_pde": float(lambda_pde) * float(
                self.config.shock_pde_weight
            ),
            "shock_speed": float(self.config.shock_speed_weight),
            "shock_monotonicity": float(
                self.config.shock_monotonicity_weight
            ),
        }
        return total

    def _joint_terms(
        self, case: CaseData, batch: CaseBatch, *, lambda_pde: float,
        lambda_data: float, allow_subcritical_rh: bool = False,
    ) -> tuple[TermResult, TermResult]:
        """Flow and interface terms for one joint backward.

        The flow term uses a detached ContactNet geometry: the interface
        network is supervised by the contact-interval data only, while the
        flow network sees the current interface position and speed as fixed
        boundary data.  Both terms share one graph and one backward pass.
        """
        closure = self._closures[case.case_id]
        scales = self._scales[case.case_id]
        zero = TermResult(total=torch.zeros((), dtype=torch.float64))
        plan = self.term_plan
        # ``physics_terms='data_only'`` is the legacy full-label DataNN path.
        # In experiment mode the same behavior is represented by the
        # ``data_only`` TermPlan.  The joint path must honour both.
        legacy_data_only = self.config.physics_terms == "data_only"
        use_pde = False if legacy_data_only else bool(plan.pde)
        use_interface = False if legacy_data_only else bool(plan.interface)
        use_right = False if legacy_data_only else bool(plan.right)
        use_data = True if legacy_data_only else bool(plan.data)
        use_contact_data = bool(plan.contact_data)

        if use_data and batch.t_data.numel():
            r0d, rsd, dsd = self._joint_boundary_inputs(case, batch.t_data)
            c_data = self.contact_net(
                batch.t_data.reshape(-1, 1), r0d, rsd, dsd, closure,
                time_input=self._time_input(case), create_graph=False,
            )
            data = air_data_loss(
                self.air_net, batch, case, scales, _detach_contact(c_data),
                pressure_loss=self.config.pressure_data_loss,
                time_input=self._time_input(case),
                shock_radius=rsd,
            )
        else:
            data = zero

        pde = zero
        interface = zero
        right = zero
        if use_pde or use_interface or use_right:
            r0, rs, ds = self._joint_boundary_inputs(case, batch.t_pde)
            c_fields = None
            if use_pde or use_interface:
                c_fields = _detach_contact(self.contact_net(
                    batch.t_pde.reshape(-1, 1), r0, rs, ds, closure,
                    time_input=self._time_input(case), create_graph=False,
                ))
            if use_pde:
                geometry = build_geometry(
                    c_fields.radius, c_fields.speed, rs, ds,
                    batch.zeta_pde.reshape(-1, 1),
                )
                fields, derivatives = air_fields_with_derivatives(
                    self.air_net, batch.zeta_pde, batch.t_pde, r0, scales,
                    create_graph=True, time_input=self._time_input(case),
                )
                pde = pde_loss(
                    fields=fields, derivatives=derivatives,
                    geometry=geometry, case=case,
                )
            if use_interface and batch.t_pde.numel():
                air0 = self.air_net(
                    torch.zeros_like(batch.t_pde).reshape(-1, 1),
                    batch.t_pde.reshape(-1, 1), r0.reshape(-1, 1), scales,
                    time_input=self._time_input(case),
                )
                interface = interface_loss(
                    air_at_contact=air0, contact=c_fields, case=case
                )
            if use_right and batch.t_right.numel():
                _r0r, _rsr, _dsr = self._joint_boundary_inputs(
                    case, batch.t_right
                )
                if (
                    allow_subcritical_rh
                    and not bool((_dsr > self._c_inf(case)).all())
                ):
                    right = TermResult(
                        total=torch.zeros((), dtype=torch.float64),
                        counts={"right": 0},
                        parts={
                            "right": 0.0,
                            "right_skipped_subcritical": 1.0,
                        },
                    )
                else:
                    right = right_loss(
                        net=self.air_net, batch=batch, case=case, scales=scales,
                        time_input=self._time_input(case),
                        shock_speed=_dsr,
                    )
            elif use_right:
                right = right_loss(
                    net=self.air_net, batch=batch, case=case, scales=scales,
                    time_input=self._time_input(case),
                )
        air_ic = zero
        if plan.air_ic and float(self.config.air_ic_weight) > 0.0:
            air_ic_raw = air_ic_loss(
                self.air_net, batch, case, scales,
                time_input=self._time_input(case),
            )
            air_ic = TermResult(
                total=float(self.config.air_ic_weight) * air_ic_raw.total,
                counts=dict(air_ic_raw.counts),
                parts={"ic": float(air_ic_raw.total.detach())},
            )
        data_weight = (
            1.0
            if (
                legacy_data_only
                or (
                    plan.name == "data_only"
                    and not self.config.data_only_uses_schedule
                )
            )
            else lambda_data
        )
        flow = combine_air(
            pde=pde, ic=air_ic, interface=interface, right=right, data=data,
            lambda_pde=(0.0 if not use_pde else lambda_pde),
            lambda_data=data_weight,
        )

        contact_total = zero.total
        contact_counts: dict[str, int] = {}
        contact_parts: dict[str, float] = {}
        if use_contact_data and batch.t_contact.numel():
            r0c, rsc, dsc = self._joint_boundary_inputs(
                case, batch.t_contact
            )
            c_contact = self.contact_net(
                batch.t_contact.reshape(-1, 1), r0c, rsc, dsc, closure,
                time_input=self._time_input(case), create_graph=True,
            )
            contact_data = contact_data_loss(
                c_contact, batch, case,
                normalization=self.config.contact_normalization,
                loss_shape=self.config.contact_loss_shape,
                beta=self.config.contact_loss_beta,
                delta=self.config.contact_smooth_l1_delta,
            )
            contact_total = contact_total + (
                float(self.config.contact_data_weight) * contact_data.total
            )
            contact_counts.update(contact_data.counts)
            contact_parts.update(contact_data.parts)
        ic_weight = self._contact_ic_weight()
        if plan.contact_ic and ic_weight > 0.0:
            t0 = torch.full((1,), float(case.t0), dtype=torch.float64)
            r0i, rsi, dsi = self._joint_boundary_inputs(case, t0)
            c_ic = self.contact_net(
                t0.reshape(-1, 1), r0i, rsi, dsi, closure,
                time_input=self._time_input(case), create_graph=True,
            )
            contact_ic = contact_ic_loss(c_ic, case)
            contact_total = contact_total + ic_weight * contact_ic.total
            contact_counts.update(contact_ic.counts)
            contact_parts.update(contact_ic.parts)
            contact_parts["contact_ic_weight"] = ic_weight
        smooth = self._contact_smooth_loss(case, closure)
        if smooth is not None:
            smooth_weight = float(self.config.contact_smooth_weight)
            contact_total = contact_total + smooth_weight * smooth.total
            contact_counts.update(smooth.counts)
            contact_parts.update(smooth.parts)
            contact_parts["contact_smooth_weight"] = smooth_weight
        contact = TermResult(
            total=contact_total,
            counts=contact_counts,
            parts=contact_parts,
        )
        return flow, contact

    def joint_step(
        self, *, with_shock: bool | None = None,
    ) -> dict[str, Any]:
        """One unified flow + contact + shock loss (old joint recipe).

        The old joint total loss is kept: AirNet receives gradients from the
        flow term, ContactNet from the contact-interval term, and both Adam
        optimizers are stepped together.  When a ShockNet exists, its four
        shock terms are added to the *same* total loss, so one backward pass
        differentiates

            L = L_air + L_contact + L_shock.

        Air/contact use the PREDICTED shock geometry, but ``_joint_terms``
        detaches the predicted R_s/D_s, so L_air/L_contact cannot update
        ShockNet.  The shock terms deliberately do not detach AirNet/ContactNet:
        L_shock also trains the air and contact fields.  The resulting gradient
        contract is

            theta_air     <- L_air + L_shock
            theta_contact <- L_contact + L_shock
            theta_shock   <- L_shock

        Three persistent Adam optimizers are then stepped from this one
        backward.  Measured R_s is only a shock-position label and a validation
        reference; it is not the training geometry.
        """
        if with_shock is None:
            with_shock = self.shock_net is not None
        if with_shock and self.shock_net is None:
            raise TrainingError("joint_step with_shock requires a ShockNet")
        batches = self._batches()
        lambda_pde, lambda_data = schedule_weights(
            self.loop, self.config.n_schedule
        )
        data_only_mode = (
            self.config.physics_terms == "data_only"
            or self.term_plan.name == "data_only"
        )
        if data_only_mode:
            effective_pde = 0.0
            effective_data = (
                lambda_data if self.config.data_only_uses_schedule else 1.0
            )
        else:
            effective_pde, effective_data = lambda_pde, lambda_data
        self.opt_contact.zero_grad(set_to_none=True)
        self.opt_air.zero_grad(set_to_none=True)
        if self.opt_shock is not None:
            self.opt_shock.zero_grad(set_to_none=True)
        flow_results: list[TermResult] = []
        contact_results: list[TermResult] = []
        shock_results: list[TermResult] = []
        shock_terms_by_case: list[dict[str, Any]] = []
        for case, batch in batches:
            flow, contact = self._joint_terms(
                case, batch, lambda_pde=lambda_pde, lambda_data=lambda_data
            )
            flow_results.append(flow)
            contact_results.append(contact)
            if with_shock:
                terms = self.shock_stage_terms(
                    case, batch, detach_air_contact=False,
                )
                shock_terms_by_case.append({
                    "case_id": case.case_id, "terms": terms,
                })
                shock_results.append(combine_shock(
                    ic=terms["shock_ic"], data=terms["shock_data"],
                    rh=terms["rh"], pde=terms["pde"],
                    ic_weight=float(self.config.shock_ic_weight),
                    data_weight=float(lambda_data) * float(
                        self.config.shock_data_weight
                    ),
                    rh_weight=float(self.config.shock_rh_weight),
                    pde_weight=float(lambda_pde) * float(
                        self.config.shock_pde_weight
                    ),
                    speed=terms["shock_speed"],
                    speed_weight=float(self.config.shock_speed_weight),
                    monotonicity=terms["shock_monotonicity"],
                    monotonicity_weight=float(
                        self.config.shock_monotonicity_weight
                    ),
                ))
        flow_total = _summarise(flow_results, batches[0][1].t_ic)
        contact_total = _summarise(contact_results, batches[0][1].t_ic)
        shock_total = (
            _summarise(shock_results, batches[0][1].t_ic)
            if with_shock else None
        )
        total = flow_total.total + contact_total.total
        if shock_total is not None:
            total = total + shock_total.total
        if not bool(torch.isfinite(total)):
            raise TrainingError("joint loss is not finite")
        total.backward()
        for net, name in ((self.air_net, "AirNet"), (self.contact_net, "ContactNet")):
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            if not grads:
                raise TrainingError(f"joint: {name} has no gradient")
            if not all(bool(torch.isfinite(g).all()) for g in grads):
                raise TrainingError(f"joint: non-finite {name} gradient")
        shock_status = None
        if shock_total is not None:
            shock_grads = [
                p.grad for p in self.shock_net.parameters() if p.grad is not None
            ]
            if not shock_grads:
                raise TrainingError(
                    "joint: ShockNet has no gradient; the shock terms are not "
                    "connected to the shock parameters"
                )
            if not all(bool(torch.isfinite(g).all()) for g in shock_grads):
                raise TrainingError("joint: non-finite ShockNet gradient")
            if any(bool(g.abs().sum() > 0) for g in shock_grads):
                shock_status = "applied"
            elif self.allow_zero_gradient_stage:
                shock_status = "zero_gradient"
            else:
                raise TrainingError("joint: ShockNet has no usable gradient")
            self.last_shock_update_status = shock_status
            self.last_shock_terms = shock_terms_by_case
            self.last_shock_weights = {
                "shock_ic": float(self.config.shock_ic_weight),
                "shock_data": float(lambda_data) * float(
                    self.config.shock_data_weight
                ),
                "shock_rh": float(self.config.shock_rh_weight),
                "shock_pde": float(lambda_pde) * float(
                    self.config.shock_pde_weight
                ),
                "shock_speed": float(self.config.shock_speed_weight),
                "shock_monotonicity": float(
                    self.config.shock_monotonicity_weight
                ),
            }
        self._clip()
        self.opt_air.step()
        self.opt_contact.step()
        if shock_status == "applied":
            self.opt_shock.step()
        self.loop += 1
        parts = {**flow_total.parts, **contact_total.parts}
        counts = {**flow_total.counts, **contact_total.counts}
        record = {
            "loop": self.loop,
            "training_mode": self.config.training_mode,
            "physics_terms": self.config.physics_terms,
            "phase_weighting": "uniform",
            "contact_normalization": self.config.contact_normalization,
            "contact_loss_shape": self.config.contact_loss_shape,
            "contact_loss_beta": float(self.config.contact_loss_beta),
            "contact_smooth_l1_delta": float(
                self.config.contact_smooth_l1_delta
            ),
            "contact_target": self.config.contact_target,
            "contact_point_scale": self.config.contact_point_scale,
            "lambda_pde": effective_pde,
            "lambda_data": effective_data,
            "unified_loss": shock_total is not None,
            "total_loss": float(total.detach()),
            "contact_learning_rate": float(
                self.opt_contact.param_groups[0]["lr"]
            ),
            "air_learning_rate": float(self.opt_air.param_groups[0]["lr"]),
            "air_loss": float(flow_total.total.detach()),
            "contact_loss": float(contact_total.total.detach()),
            "air_parts": dict(flow_total.parts),
            "contact_parts": dict(contact_total.parts),
            "counts": {**{f"air.{k}": v for k, v in flow_total.counts.items()},
                       **{f"contact.{k}": v for k, v in contact_total.counts.items()}},
            "scales_by_case": {
                case.case_id: case.scale_dict() for case, _ in batches
            },
            "event_alignment_by_case": {
                case.case_id: dict(case.event_alignment) for case, _ in batches
            },
        }
        if shock_total is not None:
            record.update({
                "autonomous_shock": True,
                "shock_stage_update": self.last_shock_update_status,
                "shock_loss": float(shock_total.total.detach()),
                "shock_parts": dict(shock_total.parts),
                "shock_weights": dict(self.last_shock_weights),
                "shock_learning_rate": float(
                    self.opt_shock.param_groups[0]["lr"]
                ),
                "shock_counts": dict(shock_total.counts),
            })
            record["counts"].update(
                {f"shock.{k}": v for k, v in shock_total.counts.items()}
            )
        self.history.loops.append(record)
        return record

    def fixed_loss_record(self) -> dict[str, Any]:
        """Evaluate the four weighted loss components on the fixed batch.

        This mirrors :meth:`joint_step`'s forward pass exactly (same terms,
        same weights, same predicted-Rs geometry) but performs **no backward
        pass**, touches no optimizer state and does not advance any RNG.  It is
        called after the optimizer step, so the values describe the current
        parameters; the schedule is the one in force at the current loop.

        The returned record uses the same ``air_parts`` / ``contact_parts`` /
        ``shock_parts`` names as the per-loop training record, so the Figure 5
        generator can read either source without special cases.
        """
        if not self._fixed_loss_batches:
            raise TrainingError(
                "fixed_loss_record requires fixed_loss_every > 0 and at least "
                "one training case"
            )
        lambda_pde, lambda_data = schedule_weights(
            self.loop, self.config.n_schedule
        )
        if (
            self.config.physics_terms == "data_only"
            or self.term_plan.name == "data_only"
        ):
            effective_pde, effective_data = 0.0, 1.0
        else:
            effective_pde, effective_data = lambda_pde, lambda_data
        flow_results: list[TermResult] = []
        contact_results: list[TermResult] = []
        shock_results: list[TermResult] = []
        with torch.enable_grad():
            for case, batch in self._fixed_loss_batches:
                flow, contact = self._joint_terms(
                    case, batch,
                    lambda_pde=lambda_pde, lambda_data=lambda_data,
                )
                flow_results.append(flow)
                contact_results.append(contact)
                if self.shock_net is not None:
                    terms = self.shock_stage_terms(
                        case, batch, detach_air_contact=False,
                    )
                    shock_results.append(combine_shock(
                        ic=terms["shock_ic"], data=terms["shock_data"],
                        rh=terms["rh"], pde=terms["pde"],
                        ic_weight=float(self.config.shock_ic_weight),
                        data_weight=float(lambda_data) * float(
                            self.config.shock_data_weight
                        ),
                        rh_weight=float(self.config.shock_rh_weight),
                        pde_weight=float(lambda_pde) * float(
                            self.config.shock_pde_weight
                        ),
                        speed=terms.get("shock_speed"),
                        speed_weight=float(self.config.shock_speed_weight),
                        monotonicity=terms.get("shock_monotonicity"),
                        monotonicity_weight=float(
                            self.config.shock_monotonicity_weight
                        ),
                    ))
        like = self._fixed_loss_batches[0][1].t_ic
        flow_total = _summarise(flow_results, like)
        contact_total = _summarise(contact_results, like)
        shock_total = (
            _summarise(shock_results, like) if shock_results else None
        )
        total = flow_total.total + contact_total.total
        if shock_total is not None:
            total = total + shock_total.total
        record: dict[str, Any] = {
            "loop": int(self.loop),
            "fixed_batch": True,
            "lambda_pde": effective_pde,
            "lambda_data": effective_data,
            "total_loss": float(total.detach()),
            "air_loss": float(flow_total.total.detach()),
            "contact_loss": float(contact_total.total.detach()),
            "air_parts": dict(flow_total.parts),
            "contact_parts": dict(contact_total.parts),
            "counts": {
                **{f"air.{k}": v for k, v in flow_total.counts.items()},
                **{f"contact.{k}": v for k, v in contact_total.counts.items()},
            },
            "fixed_batch_points": {
                case.case_id: {
                    "n_pde": int(batch.t_pde.numel()),
                    "n_data": int(batch.t_data.numel()),
                    "n_contact": int(batch.t_contact.numel()),
                    "n_shock": int(batch.t_shock_data.numel()),
                }
                for case, batch in self._fixed_loss_batches
            },
        }
        if shock_total is not None:
            record.update({
                "shock_loss": float(shock_total.total.detach()),
                "shock_parts": dict(shock_total.parts),
                "shock_weights": {
                    "shock_ic": float(self.config.shock_ic_weight),
                    "shock_data": float(lambda_data) * float(
                        self.config.shock_data_weight
                    ),
                    "shock_rh": float(self.config.shock_rh_weight),
                    "shock_pde": float(lambda_pde) * float(
                        self.config.shock_pde_weight
                    ),
                },
                "shock_counts": dict(shock_total.counts),
            })
            record["counts"].update(
                {f"shock.{k}": v for k, v in shock_total.counts.items()}
            )
        return record

    def _should_log_fixed(self, loop: int) -> bool:
        """Whether this loop belongs to the fixed-batch logging schedule."""
        if (
            int(self.config.fixed_loss_every) <= 0
            or not self._fixed_loss_batches
            or self._fixed_loss_failed
        ):
            return False
        dense_every = int(self.config.fixed_loss_dense_every)
        dense_until = int(self.config.fixed_loss_dense_until)
        if dense_every > 0 and loop <= dense_until:
            return loop % dense_every == 0
        return loop % int(self.config.fixed_loss_every) == 0

    def _emit_fixed_loss(self) -> None:
        """Evaluate and publish one fixed-batch record (never raises)."""
        try:
            fixed_record = self.fixed_loss_record()
        except Exception as error:  # logging must not kill a long run
            self._fixed_loss_failed = True
            fixed_record = {
                "loop": int(self.loop),
                "fixed_batch": True,
                "error": f"{type(error).__name__}: {error}",
            }
            print(
                f"  fixed-batch loss logging failed at loop {self.loop}: "
                f"{fixed_record['error']} (further evaluations disabled)"
            )
        if self.on_fixed_loss is not None:
            self.on_fixed_loss(fixed_record)

    def step(self) -> dict[str, Any]:
        if self.config.training_mode == "joint_detached":
            if self.loop < int(self.config.boundary_warmup_loops):
                return self.boundary_warmup_step()
            return self.joint_detached_step()
        if self.config.training_mode == "joint":
            return self.joint_step()
        batches = self._batches()
        air_total, lambda_pde, lambda_data = self._air_update(batches)
        contact_total = self.contact_update(
            batches, lambda_pde=lambda_pde, lambda_data=lambda_data
        )
        shock_total = None
        if self.shock_net is not None:
            # A fresh forward pass: the shock geometry must not reuse the
            # contact stage's stale boundary/mapping.
            shock_total = self.shock_update(batches)
        self.loop += 1
        record = {
            "loop": self.loop,
            "physics_terms": self.config.physics_terms,
            "phase_weighting": "uniform",
            "contact_normalization": self.config.contact_normalization,
            "contact_loss_shape": self.config.contact_loss_shape,
            "contact_loss_beta": float(self.config.contact_loss_beta),
            "contact_smooth_l1_delta": float(
                self.config.contact_smooth_l1_delta
            ),
            "contact_target": self.config.contact_target,
            "contact_point_scale": self.config.contact_point_scale,
            "term_plan": self.term_plan.as_dict(),
            "air_stage_update": self.last_air_update_status,
            "contact_stage_update": self.last_contact_update_status,
            "effective_weights": {
                "air_pde": lambda_pde if self.term_plan.pde else None,
                "air_ic": 1.0,
                "air_interface": 1.0 if self.term_plan.interface else None,
                "air_right": 1.0,
                "air_data": lambda_data,
                "contact_pde": lambda_pde if self.term_plan.pde else None,
                "contact_ic": 1.0,
                "contact_interface": 1.0 if self.term_plan.interface else None,
                "contact_data": (
                    float(lambda_data) * float(self.config.contact_data_weight)
                    if self.term_plan.contact_data else None
                ),
            },
            "lambda_pde": lambda_pde,
            "lambda_data": lambda_data,
            "contact_learning_rate": float(
                self.opt_contact.param_groups[0]["lr"]
            ),
            "air_learning_rate": float(self.opt_air.param_groups[0]["lr"]),
            "air_loss": float(air_total.total.detach()),
            "contact_loss": float(contact_total.total.detach()),
            "air_parts": dict(air_total.parts),
            "contact_parts": dict(contact_total.parts),
            "counts": {**{f"air.{k}": v for k, v in air_total.counts.items()},
                       **{f"contact.{k}": v for k, v in contact_total.counts.items()}},
            "scales_by_case": {
                case.case_id: case.scale_dict() for case, _ in batches
            },
            "event_alignment_by_case": {
                case.case_id: dict(case.event_alignment) for case, _ in batches
            },
            "right_boundary_coverage_by_case": {
                case.case_id: _theta_coverage(case, batch.t_right)
                for case, batch in batches
            },
        }
        if shock_total is not None:
            record.update({
                "autonomous_shock": True,
                "shock_stage_update": self.last_shock_update_status,
                "shock_loss": float(shock_total.total.detach()),
                "shock_parts": dict(shock_total.parts),
                "shock_weights": dict(self.last_shock_weights),
                "shock_learning_rate": float(
                    self.opt_shock.param_groups[0]["lr"]
                ),
                "shock_counts": dict(shock_total.counts),
            })
            record["counts"].update(
                {f"shock.{k}": v for k, v in shock_total.counts.items()}
            )
        self.history.loops.append(record)
        return record

    @staticmethod
    def _set_optimizer_rate(optimizer, rate: float) -> None:
        for group in optimizer.param_groups:
            group["lr"] = float(rate)

    def boundary_warmup_step(self) -> dict[str, Any]:
        """Fit the two directly predicted boundaries before coupled physics."""
        contact_rate = self.config.boundary_warmup_learning_rate
        shock_rate = self.config.boundary_warmup_shock_learning_rate
        if contact_rate is not None:
            self._set_optimizer_rate(self.opt_contact, contact_rate)
            self._warmup_rates_active = True
        if shock_rate is not None:
            self._set_optimizer_rate(self.opt_shock, shock_rate)
            self._warmup_rates_active = True
        batches = self._batches()
        _, lambda_data = schedule_weights(
            self.loop, self.config.n_schedule
        )
        self.opt_contact.zero_grad(set_to_none=True)
        self.opt_air.zero_grad(set_to_none=True)
        self.opt_shock.zero_grad(set_to_none=True)
        contact_results: list[TermResult] = []
        shock_results: list[TermResult] = []
        shock_terms_by_case: list[dict[str, Any]] = []
        zero_like = batches[0][1].t_ic
        zero = TermResult(total=torch.zeros(
            (), dtype=zero_like.dtype, device=zero_like.device
        ))
        for case, batch in batches:
            closure = self._closures[case.case_id]
            t_contact = batch.t_contact.reshape(-1, 1)
            r0, rs, ds, _shock = self._boundary_inputs(
                case, batch.t_contact, detach_parameters=True
            )
            contact = self.contact_net(
                t_contact, r0, rs, ds, closure,
                time_input=self._time_input(case), create_graph=True,
            )
            data = contact_data_loss(
                contact, batch, case,
                normalization=self.config.contact_normalization,
                loss_shape=self.config.contact_loss_shape,
                beta=self.config.contact_loss_beta,
                delta=self.config.contact_smooth_l1_delta,
            )
            t0 = torch.full(
                (1, 1), float(case.t0), dtype=torch.float64
            )
            r0i, rsi, dsi, _ = self._boundary_inputs(
                case, t0.reshape(-1), detach_parameters=True
            )
            contact_ic = contact_ic_loss(
                self.contact_net(
                    t0, r0i, rsi, dsi, closure,
                    time_input=self._time_input(case), create_graph=True,
                ),
                case,
            )
            ic_weight = self._contact_ic_weight()
            contact_total = (
                float(lambda_data)
                * float(self.config.contact_data_weight)
                * data.total
                + float(ic_weight) * contact_ic.total
            )
            contact_results.append(TermResult(
                total=contact_total,
                counts={**data.counts, **contact_ic.counts},
                parts={
                    **data.parts,
                    **contact_ic.parts,
                    "contact_ic_weight": float(ic_weight),
                },
            ))

            t_shock = batch.t_shock_data.reshape(-1)
            shock_data = shock_data_loss(
                self._shock_fields(
                    case, t_shock, detach_parameters=False
                ),
                batch,
                case,
            )
            t_ic = batch.t_ic.reshape(-1)
            shock_ic = shock_ic_loss(
                self._shock_fields(
                    case, t_ic, detach_parameters=False
                ),
                case,
            )
            speed = TermResult(total=torch.zeros(
                (), dtype=torch.float64
            ), counts={"shock_speed": 0})
            if (
                float(self.config.shock_speed_weight) > 0.0
                and batch.t_right.numel()
            ):
                speed = shock_speed_loss(
                    self._shock_fields(
                        case, batch.t_right, detach_parameters=False
                    ),
                    batch,
                    case,
                )
            if float(self.config.shock_monotonicity_weight) > 0.0:
                floor_times = torch.linspace(
                    float(case.t0), float(case.t_end), 1024,
                    dtype=torch.float64,
                )
                monotonicity = shock_monotonicity_loss(
                    self._shock_fields(
                        case, floor_times, detach_parameters=False
                    ),
                    case,
                    margin_m_s=float(self.config.shock_speed_floor_margin),
                )
            else:
                monotonicity = TermResult(
                    total=torch.zeros((), dtype=torch.float64),
                    counts={"shock_monotonicity": 0},
                )
            shock_total = combine_shock(
                ic=shock_ic,
                data=shock_data,
                rh=zero,
                pde=zero,
                ic_weight=float(self.config.shock_ic_weight),
                data_weight=float(lambda_data)
                * float(self.config.shock_data_weight),
                rh_weight=0.0,
                pde_weight=0.0,
                speed=speed,
                speed_weight=float(self.config.shock_speed_weight),
                monotonicity=monotonicity,
                monotonicity_weight=float(
                    self.config.shock_monotonicity_weight
                ),
            )
            shock_results.append(shock_total)
            shock_terms_by_case.append({
                "case_id": case.case_id,
                "terms": {
                    "shock_ic": shock_ic,
                    "shock_data": shock_data,
                    "rh": zero,
                    "pde": zero,
                    "shock_speed": speed,
                    "shock_monotonicity": monotonicity,
                },
            })

        contact_total = _summarise(contact_results, zero_like)
        shock_total = _summarise(shock_results, zero_like)
        total = contact_total.total + shock_total.total
        if not bool(torch.isfinite(total)):
            raise TrainingError("boundary warmup loss is not finite")
        total.backward()
        for net, name in (
            (self.contact_net, "ContactNet"),
            (self.shock_net, "ShockNet"),
        ):
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            if not grads:
                raise TrainingError(f"boundary warmup: {name} has no gradient")
            if not all(bool(torch.isfinite(g).all()) for g in grads):
                raise TrainingError(
                    f"boundary warmup: non-finite {name} gradient"
                )
        if any(p.grad is not None for p in self.air_net.parameters()):
            raise TrainingError(
                "boundary warmup leaked gradients into AirNet"
            )
        self._clip()
        self.opt_contact.step()
        self.opt_shock.step()
        self.loop += 1
        self.last_shock_terms = shock_terms_by_case
        self.last_shock_weights = {
            "shock_ic": float(self.config.shock_ic_weight),
            "shock_data": float(lambda_data)
            * float(self.config.shock_data_weight),
            "shock_rh": 0.0,
            "shock_pde": 0.0,
            "shock_speed": float(self.config.shock_speed_weight),
            "shock_monotonicity": float(
                self.config.shock_monotonicity_weight
            ),
        }
        record = {
            "loop": self.loop,
            "training_mode": "joint_detached",
            "training_phase": "boundary_warmup",
            "lambda_data": float(lambda_data),
            "air_loss": 0.0,
            "contact_loss": float(contact_total.total.detach()),
            "shock_loss": float(shock_total.total.detach()),
            "total_loss": float(total.detach()),
            "air_parts": {},
            "contact_parts": dict(contact_total.parts),
            "shock_parts": dict(shock_total.parts),
            "counts": {
                **{f"contact.{k}": v for k, v in contact_total.counts.items()},
                **{f"shock.{k}": v for k, v in shock_total.counts.items()},
            },
        }
        self.history.loops.append(record)
        return record

    def joint_detached_terms(
        self,
        case: CaseData,
        batch: CaseBatch,
        *,
        lambda_pde: float,
        lambda_data: float,
    ) -> tuple[TermResult, TermResult, TermResult, dict[str, Any]]:
        """Return the three parameter-isolated loss terms for one case."""
        flow, _unused_contact = self._joint_terms(
            case, batch,
            lambda_pde=lambda_pde, lambda_data=lambda_data,
            allow_subcritical_rh=True,
        )
        contact_terms = self.contact_stage_terms(case, batch)
        contact = self._combine_contact_plan(
            terms=contact_terms,
            lambda_pde=lambda_pde,
            lambda_data=lambda_data,
        )
        shock_terms = self.shock_stage_terms(
            case, batch, detach_air_contact=True,
            allow_subcritical_rh=True,
        )
        shock = combine_shock(
            ic=shock_terms["shock_ic"],
            data=shock_terms["shock_data"],
            rh=shock_terms["rh"],
            pde=shock_terms["pde"],
            ic_weight=float(self.config.shock_ic_weight),
            data_weight=float(lambda_data)
            * float(self.config.shock_data_weight),
            rh_weight=float(self.config.shock_rh_weight),
            pde_weight=float(lambda_pde)
            * float(self.config.shock_pde_weight),
            speed=shock_terms["shock_speed"],
            speed_weight=float(self.config.shock_speed_weight),
            monotonicity=shock_terms["shock_monotonicity"],
            monotonicity_weight=float(
                self.config.shock_monotonicity_weight
            ),
        )
        return flow, contact, shock, shock_terms

    def joint_detached_step(self) -> dict[str, Any]:
        """One backward with parameter-isolated Air/Contact/Shock losses.

        Cross-network values remain available to every physical residual, but
        their parameters are detached in the loss that belongs to another
        network.  Consequently this is equivalent to

            theta_air     <- L_air
            theta_contact <- L_contact
            theta_shock   <- L_shock

        while still allowing all terms to share one total backward pass.
        """
        if self.shock_net is None or self.opt_shock is None:
            raise TrainingError(
                "joint_detached requires an autonomous ShockNet"
            )
        if self._warmup_rates_active:
            self._set_optimizer_rate(
                self.opt_contact,
                float(
                    self.config.learning_rate
                    if self.config.contact_learning_rate is None
                    else self.config.contact_learning_rate
                ),
            )
            self._set_optimizer_rate(
                self.opt_shock,
                float(
                    self.config.learning_rate
                    if self.config.shock_learning_rate is None
                    else self.config.shock_learning_rate
                ),
            )
            self._warmup_rates_active = False
        batches = self._batches()
        lambda_pde, lambda_data = schedule_weights(
            self.loop, self.config.n_schedule
        )
        self.opt_contact.zero_grad(set_to_none=True)
        self.opt_air.zero_grad(set_to_none=True)
        self.opt_shock.zero_grad(set_to_none=True)

        flow_results: list[TermResult] = []
        contact_results: list[TermResult] = []
        shock_results: list[TermResult] = []
        shock_terms_by_case: list[dict[str, Any]] = []
        for case, batch in batches:
            flow, contact, shock, terms = self.joint_detached_terms(
                case, batch,
                lambda_pde=lambda_pde,
                lambda_data=lambda_data,
            )
            flow_results.append(flow)
            contact_results.append(contact)
            shock_results.append(shock)
            shock_terms_by_case.append({
                "case_id": case.case_id,
                "terms": terms,
            })

        flow_total = _summarise(flow_results, batches[0][1].t_ic)
        contact_total = _summarise(contact_results, batches[0][1].t_ic)
        shock_total = _summarise(shock_results, batches[0][1].t_ic)
        total = flow_total.total + contact_total.total + shock_total.total
        if not bool(torch.isfinite(total)):
            raise TrainingError("detached joint loss is not finite")
        total.backward()

        tag = "joint_detached"
        for net, name in (
            (self.air_net, "AirNet"),
            (self.contact_net, "ContactNet"),
            (self.shock_net, "ShockNet"),
        ):
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            if not grads:
                raise TrainingError(f"{tag}: {name} has no gradient")
            if not all(bool(torch.isfinite(g).all()) for g in grads):
                raise TrainingError(f"{tag}: non-finite {name} gradient")

        self._clip()
        self.opt_air.step()
        self.opt_contact.step()
        self.opt_shock.step()
        self.loop += 1

        self.last_shock_terms = shock_terms_by_case
        self.last_shock_weights = {
            "shock_ic": float(self.config.shock_ic_weight),
            "shock_data": float(lambda_data)
            * float(self.config.shock_data_weight),
            "shock_rh": float(self.config.shock_rh_weight),
            "shock_pde": float(lambda_pde)
            * float(self.config.shock_pde_weight),
            "shock_speed": float(self.config.shock_speed_weight),
            "shock_monotonicity": float(
                self.config.shock_monotonicity_weight
            ),
        }
        self.last_shock_update_status = "applied"
        parts = {
            **flow_total.parts,
            **contact_total.parts,
            **shock_total.parts,
        }
        counts = {
            **flow_total.counts,
            **contact_total.counts,
            **shock_total.counts,
        }
        record = {
            "loop": self.loop,
            "training_mode": "joint_detached",
            "physics_terms": self.config.physics_terms,
            "phase_weighting": "uniform",
            "contact_normalization": self.config.contact_normalization,
            "contact_loss_shape": self.config.contact_loss_shape,
            "contact_loss_beta": float(self.config.contact_loss_beta),
            "contact_smooth_l1_delta": float(
                self.config.contact_smooth_l1_delta
            ),
            "contact_target": self.config.contact_target,
            "contact_point_scale": self.config.contact_point_scale,
            "lambda_pde": float(lambda_pde),
            "lambda_data": float(lambda_data),
            "unified_loss": True,
            "cross_network_detached": True,
            "total_loss": float(total.detach()),
            "air_loss": float(flow_total.total.detach()),
            "contact_loss": float(contact_total.total.detach()),
            "shock_loss": float(shock_total.total.detach()),
            "air_learning_rate": float(
                self.opt_air.param_groups[0]["lr"]
            ),
            "contact_learning_rate": float(
                self.opt_contact.param_groups[0]["lr"]
            ),
            "shock_learning_rate": float(
                self.opt_shock.param_groups[0]["lr"]
            ),
            "air_parts": dict(flow_total.parts),
            "contact_parts": dict(contact_total.parts),
            "shock_parts": dict(shock_total.parts),
            "shock_weights": dict(self.last_shock_weights),
            "counts": counts,
            "scales_by_case": {
                case.case_id: case.scale_dict()
                for case, _ in batches
            },
            "event_alignment_by_case": {
                case.case_id: dict(case.event_alignment)
                for case, _ in batches
            },
        }
        self.history.loops.append(record)
        return record

    # -- validation ------------------------------------------------------
    def _air_errors(self, case: CaseData, batch: CaseBatch) -> dict[str, Any]:
        if batch.t_data.numel() == 0:
            return {
                "air_rmse": None,
                "rho_rmse": None, "u_rmse": None, "p_rmse": None,
                "n_rho": 0, "n_u": 0, "n_p": 0,
                "n_outside_domain": 0,
            }
        scales = self._scales[case.case_id]
        with torch.enable_grad():
            r0d, rsd, dsd, _shock = self._boundary_inputs(
                case, batch.t_data, detach_parameters=True
            )
            c_data = self.contact_net(
                batch.t_data.reshape(-1, 1), r0d, rsd, dsd,
                self._closures[case.case_id],
                time_input=self._time_input(case), create_graph=False,
            )
        c_data = _detach_contact(c_data)
        zeta, inside, outside = data_coordinates(
            radius=batch.radius_data, t=batch.t_data, contact=c_data, case=case,
            shock_radius=rsd,
        )
        inside = inside.reshape(-1)
        r0 = _full(case.charge_radius_m, batch.t_data)
        with torch.no_grad():
            fields = self.air_net(
                zeta.detach(), batch.t_data.reshape(-1, 1), r0.reshape(-1, 1), scales,
                time_input=self._time_input(case),
            )
            rho_err, n_rho = masked_rmse(
                fields.density, batch.rho_data, batch.valid_rho & inside,
                case.rho_scale,
            )
            u_err, n_u = masked_rmse(
                fields.velocity, batch.u_data, batch.valid_u & inside,
                case.u_scale,
            )
            p_err, n_p = masked_rmse(
                fields.pressure, batch.p_data, batch.valid_p & inside,
                case.p_scale,
            )
        components = [value for value in (rho_err, u_err, p_err) if value is not None]
        radius_flat = batch.radius_data.reshape(-1)
        rc_flat = c_data.radius.reshape(-1)
        rs_flat = rsd.reshape(-1)
        inside_contact = int((radius_flat < rc_flat).detach().sum())
        outside_shock = int((radius_flat > rs_flat).detach().sum())
        return {
            "air_rmse": sum(components) / len(components) if components else None,
            "rho_rmse": rho_err, "u_rmse": u_err, "p_rmse": p_err,
            "n_rho": n_rho, "n_u": n_u, "n_p": n_p,
            "n_outside_domain": int(outside),
            "n_inside_contact": inside_contact,
            "n_outside_shock": outside_shock,
        }

    def _shock_errors(self, case: CaseData) -> dict[str, Any]:
        """Validation shock-trajectory error against held-out reference labels.

        The reference is read only here (validation scoring) and never enters
        the training graph.  Times come from ``case.contact.times``, which for
        a validation subset are exactly the held-out frames.
        """
        if self.shock_net is None:
            return {
                "shock_rmse_Rsep": None, "shock_max_abs_Rsep": None,
                "shock_n": 0, "shock_speed_ref_min": None,
                "shock_speed_ref_max": None,
            }
        times = np.asarray(case.contact.times, dtype=np.float64)
        if times.size == 0:
            return {
                "shock_rmse_Rsep": None, "shock_max_abs_Rsep": None,
                "shock_n": 0, "shock_speed_ref_min": None,
                "shock_speed_ref_max": None,
            }
        origin = (
            np.arange(times.size, dtype=np.int64)
            if case.contact.origin_index is None
            else np.asarray(case.contact.origin_index, dtype=np.int64)
        )
        usable = (
            np.asarray(case.shock.valid[origin], dtype=bool)
            & np.asarray([case.shock.has_slope(float(t)) for t in times], dtype=bool)
        )
        if not np.any(usable):
            return {
                "shock_rmse_Rsep": None, "shock_max_abs_Rsep": None,
                "shock_n": 0, "shock_speed_ref_min": None,
                "shock_speed_ref_max": None,
            }
        t_use = times[usable]
        with torch.enable_grad():
            predicted = self._shock_fields(
                case, torch.as_tensor(t_use, dtype=torch.float64),
                detach_parameters=True,
            )
        reference, reference_speed = case.shock.position_and_derivative_torch(
            torch.as_tensor(t_use, dtype=torch.float64)
        )
        error = (predicted.radius.detach().reshape(-1) - reference.reshape(-1))
        normalized = error / float(case.length_scale)
        speed_ref = reference_speed.detach().reshape(-1)
        return {
            "shock_rmse_Rsep": float(torch.sqrt(torch.mean(normalized ** 2))),
            "shock_max_abs_Rsep": float(torch.max(torch.abs(normalized))),
            "shock_n": int(t_use.size),
            "shock_speed_ref_min": float(torch.min(speed_ref)),
            "shock_speed_ref_max": float(torch.max(speed_ref)),
        }

    def evaluate(self) -> dict[str, Any]:
        if not self._validation:
            return {
                "score": None,
                "evaluable": False,
                "reason": "no independent validation frames were configured "
                          "(validation.holdout_fraction is 0 or no split exists)",
                "cases": [],
            }
        per_case: list[dict[str, Any]] = []
        for sample in self._validation:
            case = next(c for c in self.validation_cases if c.case_id == sample.case_id)
            batch = sample.batch
            air = self._air_errors(case, batch)
            shock = self._shock_errors(case)
            violation = None
            cells_violation = None
            point_violation = None
            n_contact = 0
            if batch.t_contact.numel():
                with torch.enable_grad():
                    r0, rs, ds, _shock_fields = self._boundary_inputs(
                        case, batch.t_contact, detach_parameters=True
                    )
                    c_fields = self.contact_net(
                        batch.t_contact.reshape(-1, 1), r0, rs, ds,
                        self._closures[case.case_id],
                        time_input=self._time_input(case), create_graph=False,
                    )
                c_fields = _detach_contact(c_fields)
                violation, n_contact = contact_violation_rmse(c_fields, batch, case)
                cells_violation, _ = contact_violation_cells_rmse(
                    c_fields, batch, case
                )
                point_violation, _ = contact_point_rmse(
                    c_fields, batch, case,
                    scale=self.config.contact_point_scale,
                )
            available = [
                value for value in (
                    air["air_rmse"], violation,
                    shock["shock_rmse_Rsep"] if self.shock_net is not None else None,
                ) if value is not None
            ]
            score = sum(available) if available else None
            per_case.append({
                "case_id": case.case_id,
                "evaluable": bool(available),
                **air,
                **shock,
                "contact_violation": violation,
                "contact_violation_cells": cells_violation,
                "contact_point_rmse": point_violation,
                "n_contact": n_contact,
                "score": score,
            })
        scores = [item["score"] for item in per_case if item["score"] is not None]
        return {
            "score": sum(scores) / len(scores) if scores else None,
            "evaluable": bool(scores),
            "n_cases": len(per_case),
            "n_evaluable": len(scores),
            "reason": (
                None if scores else
                "no validation case has any valid data or contact label; the score "
                "is not evaluable and must not be used for best-model selection"
            ),
            "cases": per_case,
        }

    def train(self, *, loops: int | None = None, resume_loop: int | None = None) -> dict[str, Any]:
        target = self.config.loops if loops is None else int(loops)
        if target < self.loop:
            raise TrainingError(f"target loops {target} is below current loop {self.loop}")
        records = []
        # Log the initial parameters too, so the curve starts at iteration 0
        # with the untrained loss instead of at the first post-step sample.
        if self.loop == 0 and self._should_log_fixed(0):
            self._emit_fixed_loss()
        while self.loop < target:
            record = self.step()
            # Record the optimizers' actual learning rates: they are not the
            # config values after a resume or a CLI override.  ``learning_rate``
            # is retained for older tools and means the ContactNet value.
            rates = self.effective_learning_rates()
            record["learning_rate"] = rates["contact"]
            record["contact_learning_rate"] = rates["contact"]
            record["air_learning_rate"] = rates["air"]
            if "shock" in rates:
                record["shock_learning_rate"] = rates["shock"]
            record["contact_data_weight"] = float(self.config.contact_data_weight)
            records.append(record)
            if self.on_loop is not None:
                self.on_loop(record)
            if self._should_log_fixed(self.loop):
                self._emit_fixed_loss()
            if self.config.log_every > 0 and self.loop % self.config.log_every == 0:
                parts = record.get("air_parts", {})
                shock_text = (
                    f"  shock={record['shock_loss']:.6e}"
                    if "shock_loss" in record else ""
                )
                print(
                    f"loop {self.loop:5d}  air={record['air_loss']:.6e}  "
                    f"contact={record['contact_loss']:.6e}{shock_text}  "
                    f"lambda_data={record['lambda_data']:.3f}  "
                    f"lr_contact={record['contact_learning_rate']:.3e}  "
                    f"lr_air={record['air_learning_rate']:.3e}  "
                    f"pde_norm m={parts.get('pde_mass_normalised', float('nan')):.3e} "
                    f"mom={parts.get('pde_momentum_normalised', float('nan')):.3e} "
                    f"e={parts.get('pde_energy_normalised', float('nan')):.3e}"
                )
            if self.config.validate_every > 0 and self.loop % self.config.validate_every == 0:
                verdict = self.evaluate()
                if self.on_validation is not None:
                    self.on_validation(self.loop, verdict)
                if verdict["evaluable"] and verdict["score"] is not None:
                    if verdict["score"] < self.history.best_score:
                        self.history.best_score = verdict["score"]
                        self.history.best_loop = self.loop
                        self.save(self.output_dir / "best.pt")
                    print(f"  validation score = {verdict['score']:.6e}")
                else:
                    print(
                        "  validation not evaluable: "
                        f"{verdict.get('reason') or 'no usable validation samples'}"
                    )
            if self.config.checkpoint_every > 0 and self.loop % self.config.checkpoint_every == 0:
                self.save(self.output_dir / "last.pt")
        self.save(self.output_dir / "last.pt")
        return {
            "loops": self.loop,
            "history": self.history.as_dict(),
            "last_validation": self.evaluate(),
        }

    # -- checkpoint ------------------------------------------------------
    @staticmethod
    def _case_signature(case: CaseData) -> str:
        digest = hashlib.sha256()

        def add(name: str, value) -> None:
            digest.update(name.encode("utf-8"))
            if isinstance(value, str):
                digest.update(value.encode("utf-8"))
                return
            array = np.ascontiguousarray(np.asarray(value))
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())

        add("case_id", case.case_id)
        add("role", case.role)
        add("charge_radius", np.asarray([case.charge_radius_m]))
        add("precursor", json.dumps(case.precursor, sort_keys=True, allow_nan=True))
        add("t0", np.asarray([case.t0]))
        add("t_end", np.asarray([case.t_end]))
        add("initial", np.asarray([
            case.initial.Rc0, case.initial.Rs0, case.initial.zeta_s0,
            case.initial.Rs_data_at_t0,
        ]))
        add("shock_times", case.shock.times)
        add("shock_radii", case.shock.radii)
        add("shock_valid", case.shock.valid)
        add("contact_times", case.contact.times)
        add("contact_low", case.contact.low)
        add("contact_up", case.contact.up)
        add("contact_valid", case.contact.valid)
        add(
            "raw_times",
            np.zeros(0) if case.raw_times_s is None else case.raw_times_s,
        )
        add("obs_time", case.observations.time)
        add("obs_radius", case.observations.radius)
        add("obs_density", case.observations.density)
        add("obs_velocity", case.observations.velocity)
        add("obs_pressure", case.observations.pressure)
        add("obs_valid_density", case.observations.valid_density)
        add("obs_valid_velocity", case.observations.valid_velocity)
        add("obs_valid_pressure", case.observations.valid_pressure)
        add("obs_frame", case.observations.frame_index)
        add("event_alignment", json.dumps(case.event_alignment, sort_keys=True, allow_nan=True))
        add("contact_config", json.dumps(case.contact_config, sort_keys=True))
        add("shock_config", json.dumps(case.shock_config, sort_keys=True))
        add("notes", "\n".join(case.notes))
        add("tolerances", json.dumps(case.tolerances, sort_keys=True))
        return digest.hexdigest()

    @staticmethod
    def _batch_payload(batch: CaseBatch) -> dict[str, Any]:
        names = (
            "t_pde", "zeta_pde", "t_ic", "zeta_ic", "t_right", "t_data",
            "radius_data", "rho_data", "u_data", "p_data", "valid_rho",
            "valid_u", "valid_p", "t_contact", "low_contact", "up_contact",
            "t_shock_data",
        )
        payload: dict[str, Any] = {"case_id": batch.case_id}
        for name in names:
            value = getattr(batch, name)
            if value is None:
                payload[name] = None
            elif hasattr(value, "detach"):
                payload[name] = value.detach().cpu().numpy()
            else:
                payload[name] = np.asarray(value)
        reference = getattr(batch, "contact_reference", None)
        payload["contact_reference"] = (
            None if reference is None
            else torch.as_tensor(reference).detach().cpu().numpy()
        )
        for name in ("data_row_index", "contact_row_index", "shock_row_index"):
            value = getattr(batch, name, None)
            payload[name] = (
                None
                if value is None
                else np.asarray(value, dtype=np.int64)
            )
        return payload

    @staticmethod
    def _batch_from_payload(payload: Mapping[str, Any]) -> CaseBatch:
        def array(name: str, dtype: str):
            value = np.asarray(payload[name])
            return torch.as_tensor(value, dtype=getattr(torch, dtype))

        return CaseBatch(
            case_id=str(payload["case_id"]),
            t_pde=array("t_pde", "float64"), zeta_pde=array("zeta_pde", "float64"),
            t_ic=array("t_ic", "float64"), zeta_ic=array("zeta_ic", "float64"),
            t_right=array("t_right", "float64"),
            t_data=array("t_data", "float64"), radius_data=array("radius_data", "float64"),
            rho_data=array("rho_data", "float64"), u_data=array("u_data", "float64"),
            p_data=array("p_data", "float64"),
            valid_rho=array("valid_rho", "bool"), valid_u=array("valid_u", "bool"),
            valid_p=array("valid_p", "bool"),
            t_contact=array("t_contact", "float64"),
            low_contact=array("low_contact", "float64"),
            up_contact=array("up_contact", "float64"),
            contact_reference=(
                None if payload.get("contact_reference") is None
                else array("contact_reference", "float64")
            ),
            data_row_index=(
                None if payload.get("data_row_index") is None
                else np.asarray(payload["data_row_index"], dtype=np.int64)
            ),
            contact_row_index=(
                None if payload.get("contact_row_index") is None
                else np.asarray(payload["contact_row_index"], dtype=np.int64)
            ),
            t_shock_data=(
                torch.zeros(0, dtype=torch.float64)
                if payload.get("t_shock_data") is None
                else array("t_shock_data", "float64")
            ),
            shock_row_index=(
                None if payload.get("shock_row_index") is None
                else np.asarray(payload["shock_row_index"], dtype=np.int64)
            ),
        )

    @staticmethod
    def _check_state_dict(module: torch.nn.Module, state: Mapping[str, Any], name: str) -> None:
        current = module.state_dict()
        if set(state) != set(current):
            missing = sorted(set(current) - set(state))
            extra = sorted(set(state) - set(current))
            raise TrainingError(
                f"checkpoint {name} keys do not match the current architecture; "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        for key, value in current.items():
            saved = state[key]
            if tuple(saved.shape) != tuple(value.shape) or saved.dtype != value.dtype:
                raise TrainingError(
                    f"checkpoint {name} architecture mismatch at {key!r}: saved "
                    f"shape {tuple(saved.shape)} / dtype {saved.dtype}, current is "
                    f"{tuple(value.shape)} / {value.dtype}"
                )

    @staticmethod
    def _check_optimizer(
        optimizer: torch.optim.Optimizer, state: Mapping[str, Any],
        module: torch.nn.Module, name: str,
    ) -> None:
        parameters = list(module.parameters())
        groups = state.get("param_groups", [])
        if len(groups) != 1 or len(groups[0].get("params", [])) != len(parameters):
            raise TrainingError(
                f"checkpoint {name} optimizer parameter groups do not match the model"
            )
        for key, entry in state.get("state", {}).items():
            if int(key) >= len(parameters):
                raise TrainingError(f"checkpoint {name} optimizer references unknown parameter {key}")
            parameter = parameters[int(key)]
            for field_name in ("exp_avg", "exp_avg_sq"):
                value = entry.get(field_name)
                if value is not None and tuple(value.shape) != tuple(parameter.shape):
                    raise TrainingError(
                        f"checkpoint {name} optimizer state {field_name}[{key}] has "
                        f"shape {tuple(value.shape)}, parameter has {tuple(parameter.shape)}"
                    )

    # -- experiment checkpoint extension hooks ---------------------------
    def _checkpoint_extra_payload(self) -> dict[str, Any]:
        """Extra checkpoint fields (experiment identity).  Default: none."""
        return {}

    def _validate_checkpoint_extra(self, payload: Mapping[str, Any]) -> None:
        """Reject an incompatible experiment checkpoint before restoring state."""
        if "experiment" in payload and not self.is_experiment:
            raise TrainingError(
                "checkpoint belongs to a controlled experiment run; a default "
                "trainer must not resume it"
            )

    def _restore_checkpoint_extra(self, payload: Mapping[str, Any]) -> None:
        """Restore accessory experiment state after the networks/RNGs."""
        return None

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        version = 6 if self.shock_net is not None else 5
        payload = {
            "format": "spherical_blast_pinn.contact_air_checkpoint",
            "version": version,
            "autonomous_shock": bool(self.shock_net is not None),
            "loop": self.loop,
            "stage_state": self.stage_state,
            "term_plan": self.term_plan.as_dict(),
            "contact_net": self.contact_net.state_dict(),
            "air_net": self.air_net.state_dict(),
            "opt_contact": self.opt_contact.state_dict(),
            "opt_air": self.opt_air.state_dict(),
            "contact_net_describe": self.contact_net.describe(),
            "air_net_describe": self.air_net.describe(),
            "config": {
                name: getattr(self.config, name)
                for name in self.config.__dataclass_fields__
            },
            "case_ids": [case.case_id for case in self.cases],
            "case_signatures": [self._case_signature(case) for case in self.cases],
            "case_metadata": [case.as_dict() for case in self.cases],
            "validation_case_ids": [case.case_id for case in self.validation_cases],
            "validation_case_signatures": [
                self._case_signature(case) for case in self.validation_cases
            ],
            "validation": [
                {"case_id": sample.case_id, "batch": self._batch_payload(sample.batch)}
                for sample in self._validation
            ],
            "history": self.history.as_dict(),
            "effective_learning_rates": self.effective_learning_rates(),
            "torch_rng": torch.get_rng_state(),
            "generator": self.generator.get_state(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        }
        if self.shock_net is not None and self.opt_shock is not None:
            payload.update({
                "shock_net": self.shock_net.state_dict(),
                "opt_shock": self.opt_shock.state_dict(),
                "shock_net_describe": self.shock_net.describe(),
                "shock_task": {
                    "mode": "autonomous_shock_v1",
                    "predicted_fields": ["R_s", "D_s"],
                    "reference_used_as": "training label and diagnostic only",
                    "parameterization": self.shock_net.describe()["parameterization"],
                },
            })
        if self.sampling_streams is not None:
            payload["sampling_streams"] = self.sampling_streams.state_dict()
        payload.update(self._checkpoint_extra_payload())
        torch.save(payload, path)
        return path

    def load(self, path: Path | str) -> dict[str, Any]:
        path = Path(path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format") != "spherical_blast_pinn.contact_air_checkpoint":
            raise TrainingError(f"{path}: not a contact-air checkpoint")
        version = payload.get("version")
        if version not in (5, 6):
            raise TrainingError(
                f"{path}: checkpoint version {version!r} is not supported. "
                "Retrain: version 5 is the conditional measured-shock model and "
                "version 6 is the autonomous-shock model"
            )
        if version == 5 and self.shock_net is not None:
            raise TrainingError(
                f"{path}: this is a version-5 conditional checkpoint with no "
                "shock branch; it cannot be resumed as an autonomous-shock model. "
                "Retrain from scratch (or load it with autonomous_shock=false)."
            )
        if version == 6:
            if self.shock_net is None:
                raise TrainingError(
                    f"{path}: this checkpoint contains an autonomous shock branch; "
                    "a conditional (measured-trajectory) run must not adopt it"
                )
            if not isinstance(payload.get("shock_task"), Mapping):
                raise TrainingError(
                    f"{path}: version-6 checkpoint has no shock_task identity block"
                )
        if "experiment" in payload and not self.is_experiment:
            raise TrainingError(
                f"{path}: this checkpoint belongs to a controlled experiment "
                "run; the default trainer refuses to adopt it"
            )
        saved_plan = payload.get("term_plan")
        if saved_plan is not None and saved_plan != self.term_plan.as_dict():
            raise TrainingError(
                f"{path}: checkpoint term plan {saved_plan.get('name')!r} does "
                f"not match the current plan {self.term_plan.name!r}"
            )
        if saved_plan is None and self.term_plan.name != "full":
            raise TrainingError(
                f"{path}: checkpoint has no term plan, but the current run uses "
                f"{self.term_plan.name!r}; refusing to resume"
            )
        self._validate_checkpoint_extra(payload)
        expected = [case.case_id for case in self.cases]
        if list(payload.get("case_ids", [])) != expected:
            raise TrainingError(
                f"{path}: checkpoint case ids {payload.get('case_ids')!r} do not match "
                f"the current training cases {expected!r}"
            )
        if list(payload.get("case_signatures", [])) != [
            self._case_signature(case) for case in self.cases
        ]:
            raise TrainingError(
                f"{path}: training data / precursor / shock trajectory / split "
                "signature does not match the current cases (including the full raw "
                "output clock); refusing to resume on different data"
            )
        validation_ids = [case.case_id for case in self.validation_cases]
        if list(payload.get("validation_case_ids", [])) != validation_ids:
            raise TrainingError(
                f"{path}: checkpoint validation case ids do not match the current split"
            )
        if list(payload.get("validation_case_signatures", [])) != [
            self._case_signature(case) for case in self.validation_cases
        ]:
            raise TrainingError(
                f"{path}: checkpoint validation split/data signature differs from the "
                "current one (including the full raw output clock); the fixed "
                "validation frames would change"
            )
        saved_config = payload.get("config", {})
        for key in (
            "validation_holdout_fraction", "validation_data_points",
            "validation_contact_points", "n_schedule", "n_pde", "n_ic",
            "n_right", "n_data", "n_contact", "seed",
        ):
            saved = saved_config.get(key)
            current = getattr(self.config, key)
            if saved is None or float(saved) != float(current):
                raise TrainingError(
                    f"{path}: checkpoint {key}={saved!r} does not match the current "
                    f"{current!r}; the training/validation split or sampling changed"
                )
        saved_contact_weight = saved_config.get("contact_data_weight", 1.0)
        if float(saved_contact_weight) != float(self.config.contact_data_weight):
            raise TrainingError(
                f"{path}: checkpoint contact_data_weight="
                f"{saved_contact_weight!r} does not match the current "
                f"{self.config.contact_data_weight!r}; pass the same "
                "--contact-data-weight (or configure it) before resuming"
            )
        for key, default in (
            ("contact_normalization", "separation_radius"),
            ("contact_loss_shape", "quadratic"),
            ("contact_target", "interval"),
            ("contact_point_scale", "separation_radius"),
        ):
            saved = saved_config.get(key, default)
            current = getattr(self.config, key)
            if str(saved) != str(current):
                raise TrainingError(
                    f"{path}: checkpoint {key}={saved!r} does not match the "
                    f"current {current!r}; the contact-loss convention changed"
                )
        for key, default in (
            ("contact_loss_beta", 1.0),
            ("contact_smooth_l1_delta", 1.0),
        ):
            saved = saved_config.get(key, default)
            current = getattr(self.config, key)
            if float(saved) != float(current):
                raise TrainingError(
                    f"{path}: checkpoint {key}={saved!r} does not match the "
                    f"current {current!r}; the contact-loss convention changed"
                )
        saved = saved_config.get("pressure_data_loss", "linear")
        current = self.config.pressure_data_loss
        if str(saved) != str(current):
            raise TrainingError(
                f"{path}: checkpoint pressure_data_loss={saved!r} does not match "
                f"the current {current!r}; the pressure data loss changed"
            )
        saved = saved_config.get("physics_terms", "full")
        current = self.config.physics_terms
        if str(saved) != str(current):
            raise TrainingError(
                f"{path}: checkpoint physics_terms={saved!r} does not match "
                f"the current {current!r}; a data-only baseline cannot resume "
                "from a physics-informed checkpoint"
            )
        saved_auto = bool(saved_config.get("autonomous_shock", False))
        if saved_auto != bool(self.config.autonomous_shock):
            raise TrainingError(
                f"{path}: checkpoint autonomous_shock={saved_auto} does not match "
                f"the current {self.config.autonomous_shock}; the task changed"
            )
        if version == 6:
            saved_mode = str(
                saved_config.get("training_mode", "alternating")
            )
            if saved_mode != self.config.training_mode:
                raise TrainingError(
                    f"{path}: checkpoint training_mode={saved_mode!r} does not "
                    f"match the current {self.config.training_mode!r}; the shock "
                    "stage would move from integrated to post-hoc training (or "
                    "the reverse)"
                )
        saved_window = saved_config.get("time_input_window_s")
        current_window = self.config.time_input_window_s
        if (saved_window is None) != (current_window is None):
            raise TrainingError(
                f"{path}: checkpoint time_input_window_s={saved_window!r} does not "
                f"match the current {current_window!r}; the time normalization "
                "would change"
            )
        if (
            saved_window is not None
            and float(saved_window) != float(current_window)
        ):
            raise TrainingError(
                f"{path}: checkpoint time_input_window_s={saved_window!r} does not "
                f"match the current {current_window!r}; the time normalization "
                "would change"
            )
        if version == 6:
            for key in (
                "n_shock_data", "shock_ic_weight", "shock_data_weight",
                "shock_rh_weight", "shock_pde_weight",
                "shock_initial_decay_factor",
            ):
                saved = saved_config.get(key)
                current = getattr(self.config, key)
                if saved is None or float(saved) != float(current):
                    raise TrainingError(
                        f"{path}: checkpoint {key}={saved!r} does not match the "
                        f"current {current!r}; the shock-stage budget changed"
                    )
        # The time scale is a plain attribute, not a state_dict entry, so the
        # shape check alone cannot detect a 0.01 checkpoint resumed into a 1.0
        # network.  Check the model metadata before restoring anything.
        describe_modules = [
            ("contact_net", self.contact_net), ("air_net", self.air_net),
        ]
        if self.shock_net is not None:
            describe_modules.append(("shock_net", self.shock_net))
        for key, module in describe_modules:
            if not describe_matches(payload.get(f"{key}_describe"), module.describe()):
                raise TrainingError(
                    f"{path}: {key} model metadata (time_reference_s / architecture) "
                    "does not match the current network; refusing to resume"
                )
        self._check_state_dict(self.contact_net, payload["contact_net"], "contact_net")
        self._check_state_dict(self.air_net, payload["air_net"], "air_net")
        self._check_optimizer(
            self.opt_contact, payload["opt_contact"], self.contact_net, "opt_contact"
        )
        self._check_optimizer(self.opt_air, payload["opt_air"], self.air_net, "opt_air")
        if version == 6:
            if "shock_net" not in payload or "opt_shock" not in payload:
                raise TrainingError(
                    f"{path}: version-6 checkpoint is missing the shock branch or "
                    "its optimizer state"
                )
            self._check_state_dict(
                self.shock_net, payload["shock_net"], "shock_net"
            )
            self._check_optimizer(
                self.opt_shock, payload["opt_shock"], self.shock_net, "opt_shock"
            )
        saved_validation = payload.get("validation", [])
        if [entry.get("case_id") for entry in saved_validation] != validation_ids:
            raise TrainingError(
                f"{path}: saved validation samples do not match the current validation cases"
            )
        restored_validation = [
            ValidationSample(
                case_id=str(entry["case_id"]),
                batch=self._batch_from_payload(entry["batch"]),
            )
            for entry in saved_validation
        ]
        self.contact_net.load_state_dict(payload["contact_net"])
        self.air_net.load_state_dict(payload["air_net"])
        self.opt_contact.load_state_dict(payload["opt_contact"])
        self.opt_air.load_state_dict(payload["opt_air"])
        if version == 6:
            self.shock_net.load_state_dict(payload["shock_net"])
            self.opt_shock.load_state_dict(payload["opt_shock"])
        self.loop = int(payload["loop"])
        self.stage_state = str(payload.get("stage_state", "alternating"))
        history = payload.get("history", {})
        saved_best = history.get("best_score", None)
        best_score = float("inf") if saved_best is None else float(saved_best)
        self.history = TrainingHistory(
            loops=list(history.get("loops", [])),
            best_score=best_score,
            best_loop=history.get("best_loop"),
        )
        self._validation = restored_validation
        if "torch_rng" in payload:
            torch.set_rng_state(payload["torch_rng"])
        if "generator" in payload:
            self.generator.set_state(payload["generator"])
        if "numpy_rng" in payload:
            np.random.set_state(payload["numpy_rng"])
        if "python_rng" in payload:
            random.setstate(payload["python_rng"])
        if self.sampling_streams is not None:
            if "sampling_streams" not in payload:
                raise TrainingError(
                    f"{path}: checkpoint has no experiment sampling-stream state; "
                    "it cannot resume a stream-separated run"
                )
            self.sampling_streams.load_state_dict(payload["sampling_streams"])
        elif "sampling_streams" in payload:
            raise TrainingError(
                f"{path}: checkpoint carries experiment sampling streams, but "
                "the current trainer does not"
            )
        self._restore_checkpoint_extra(payload)
        return {"loop": self.loop, "case_ids": expected, "stage_state": self.stage_state}


__all__ = [
    "AlternatingTrainer",
    "EXPERIMENT_MODES",
    "TermPlan",
    "TrainConfig",
    "TrainingError",
    "TrainingHistory",
    "LossError",
]
