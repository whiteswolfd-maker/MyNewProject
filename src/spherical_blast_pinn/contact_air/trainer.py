"""Joint and alternating ContactNet/AirNet training.

Joint mode can build two separate residual graphs before either optimizer
steps. Each uses fixed values from the other network at the same samples.

In alternating mode one loop has two independent updates:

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
from dataclasses import dataclass, field, replace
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
    contact_data_loss,
    contact_ic_loss,
    contact_violation_cells_rmse,
    contact_violation_rmse,
    data_coordinates,
    interface_loss,
    masked_rmse,
    pde_loss,
    right_loss,
    schedule_weights,
)
from .mapping import build_geometry
from .models import (
    AirFields,
    AirNet,
    ContactFields,
    ContactNet,
    JWLClosure,
    Scales,
    air_fields_with_derivatives,
    closure_from_precursor,
    scales_from_precursor,
)
from .sampling import (
    CaseBatch,
    SamplingStreams,
    move_case_batch,
    sample_case_batch,
    split_counts,
)


class TrainingError(RuntimeError):
    """Training cannot start or an isolation check failed."""


#: The three controlled experiment modes.  ``full`` is the existing physical
#: model and is also the default for every unchanged code path.  ``ann`` is the
#: same-architecture data-supervised control: it keeps both data losses and the
#: shared output transforms, but removes PDE, interface, initial-condition and
#: shock-RH losses.  ``data_only`` remains an internal joint-training term plan;
#: it is intentionally not a fourth public experiment mode.
EXPERIMENT_MODES = ("ann", "no_pde", "full")


@dataclass(frozen=True)
class TermPlan:
    """Which loss terms are evaluated and back-propagated in each stage.

    A disabled term is **not computed**: no PDE derivative graph, no interface
    forward, no zero-multiplied expensive work.  ``full`` matches the existing
    trainer exactly.  ``no_pde`` removes only the two PDE targets; the initial,
    interface, right-boundary and data terms remain.  ``ann`` is the
    same-architecture data-supervised control and keeps only air/contact data.
    ``data_only`` is the legacy internal name for the joint-training version of
    the same objective.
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
        if self.name not in ("full", "no_pde", "ann", "data_only", "custom"):
            raise TrainingError(f"unknown term plan {self.name!r}")
        if self.name in ("ann", "data_only"):
            # The ordinary-network control keeps only the two data terms.
            # It is intentionally not allowed to compute PDE, interface, IC
            # or shock-RH losses; otherwise it would not be the old DataNN
            # ablation.
            if not self.data or not self.contact_data:
                raise TrainingError(
                    f"{self.name} must keep air data and contact data"
                )
            if (
                self.pde or self.interface or self.air_ic or self.right
                or self.contact_ic
            ):
                raise TrainingError(
                    f"{self.name} must disable PDE, interface, air IC, right "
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
        if value == "ann":
            return cls(
                name="ann", pde=False, interface=False, air_ic=False,
                right=False, data=True, contact_ic=False, contact_data=True,
            )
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

    def as_dict(self, *, joint: bool = False) -> dict[str, Any]:
        contact = self.status("contact")
        if joint:
            contact["interface"] = "not_computed"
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
            "contact_stage": contact,
        }


def controlled_term_weights(
    plan: TermPlan,
    *,
    lambda_pde: float,
    lambda_data: float,
    joint: bool = False,
    air_ic_weight: float = 1.0,
    contact_ic_weight: float = 1.0,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return the numeric coefficients used by every backward expression.

    Disabled terms are represented by the number zero.  This is deliberately
    different from the older ``None`` log convention: logs must describe the
    objective that was actually differentiated.
    """
    air = {
        "pde": float(lambda_pde) if plan.pde else 0.0,
        "ic": float(air_ic_weight) if plan.air_ic else 0.0,
        "interface": 1.0 if plan.interface else 0.0,
        "right": 1.0 if plan.right else 0.0,
        "data": float(lambda_data) if plan.data else 0.0,
    }
    contact = {
        "pde": float(lambda_pde) if plan.pde else 0.0,
        "ic": float(contact_ic_weight) if plan.contact_ic else 0.0,
        "interface": 0.0 if joint else (1.0 if plan.interface else 0.0),
        "data": float(lambda_data) if plan.contact_data else 0.0,
    }
    return air, contact


def _flat_effective_weights(
    air: Mapping[str, float], contact: Mapping[str, float],
) -> dict[str, float]:
    return {
        "air_pde": float(air["pde"]),
        "air_ic": float(air["ic"]),
        "air_interface": float(air["interface"]),
        "air_right": float(air["right"]),
        "air_data": float(air["data"]),
        "contact_pde": float(contact["pde"]),
        "contact_ic": float(contact["ic"]),
        "contact_interface": float(contact["interface"]),
        "contact_data": float(contact["data"]),
    }


def _weighted_contributions(
    weights: Mapping[str, float],
    terms: Mapping[str, TermResult | None],
) -> dict[str, float]:
    return {
        name: (
            0.0
            if terms.get(name) is None
            else float(weights[name]) * float(terms[name].total.detach())
        )
        for name in weights
    }


def _attach_contributions(
    result: TermResult, contributions: Mapping[str, float],
) -> TermResult:
    # TermResult is intentionally a small transport object owned by losses.py.
    # Attaching the audit breakdown here avoids changing any physical loss.
    setattr(result, "weighted_contributions", dict(contributions))
    return result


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
        relative_volume=(
            None
            if fields.relative_volume is None
            else fields.relative_volume.detach()
        ),
    )


def _detach_derivatives(derivatives: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value.detach() for name, value in derivatives.items()}


def _full(value: float, like: torch.Tensor) -> torch.Tensor:
    return torch.full_like(like, float(value))


def _training_time_statistics(cases: Sequence[CaseData]) -> dict[str, float | int]:
    """Count each eligible frame once per case, independent of spatial sampling."""
    times = np.concatenate([
        np.unique([
            float(t) for t in case.contact.times[case.contact.indices()]
            if case.t0 <= t <= case.t_end and case.shock.has_slope(float(t))
        ]) for case in cases
    ])
    if times.size < 2:
        raise TrainingError("zscore needs at least two training time frames")
    mean, std = float(times.mean()), float(times.std(ddof=0))
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise TrainingError("invalid training time statistics for zscore")
    return {"mean_s": mean, "std_s": std, "n_frames": int(times.size), "ddof": 0}


def _training_field_statistics(
    cases: Sequence[CaseData], *, include_initial: bool,
) -> dict[str, dict[str, float | int]]:
    """Fit each channel on valid training rows after budget and gap filtering."""
    result = {}
    for key, attr in (("rho", "density"), ("u", "velocity"), ("p", "pressure")):
        parts = []
        for case in cases:
            obs = case.observations
            start = case.t0 if include_initial else math.nextafter(case.t0, case.t_end)
            mask = (obs.time >= start) & (obs.time <= case.t_end)
            mask &= getattr(obs, "valid_" + attr)
            parts.append(np.asarray(getattr(obs, attr)[mask], dtype=np.float64))
        values = np.concatenate(parts)
        if values.size < 2 or not np.isfinite(values).all():
            raise TrainingError(f"zscore requires finite valid training labels for {key} (n >= 2)")
        mean, std = float(values.mean()), float(values.std(ddof=0))
        if not math.isfinite(std) or std <= 0 or values.min() == values.max():
            raise TrainingError(f"zscore requires positive training standard deviation for {key}")
        result[key] = {"mean": mean, "std": std, "n": int(values.size), "ddof": 0}
    return result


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
    summary = TermResult(total=total, counts=counts, parts=parts)
    breakdowns = [
        getattr(result, "weighted_contributions", None) for result in results
    ]
    if breakdowns and all(value is not None for value in breakdowns):
        names = set().union(*(value.keys() for value in breakdowns))
        _attach_contributions(
            summary,
            {
                name: sum(float(value.get(name, 0.0)) for value in breakdowns)
                / float(len(breakdowns))
                for name in names
            },
        )
    return summary


@dataclass
class TrainConfig:
    n_pde: int = 512
    n_ic: int = 128
    n_right: int = 128
    n_data: int = 128
    n_contact: int = 128
    loops: int = 2000
    learning_rate: float = 1.0e-4
    min_learning_rate: float = 1.0e-5
    lr_schedule: str = "constant"
    lr_decay_loops: int = 0
    n_schedule: int = 2000
    log_every: int = 50
    checkpoint_every: int = 100
    validate_every: int = 100
    seed: int = 0
    gradient_clip: float = 0.0
    validation_holdout_fraction: float = 0.3
    validation_data_points: int = 256
    validation_contact_points: int = 256
    training_mode: str = "alternating"
    pressure_data_loss: str = "linear"
    physics_terms: str = "full"
    joint_contact_physics: bool = False
    joint_air_ic_source: str = "observations"
    joint_pde_paths: str = "shared"
    air_ic_weight: float = 1.0
    contact_ic_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.joint_pde_paths not in ("shared", "separate"):
            raise TrainingError("joint_pde_paths must be 'shared' or 'separate'")
        if self.joint_pde_paths == "separate" and not self.joint_contact_physics:
            raise TrainingError("separate PDE paths require joint_contact_physics")
        if self.joint_air_ic_source not in ("observations", "precursor"):
            raise TrainingError("joint_air_ic_source must be 'observations' or 'precursor'")
        if self.joint_air_ic_source == "precursor" and self.training_mode != "joint":
            raise TrainingError("joint_air_ic_source='precursor' requires joint training")
        if not isinstance(self.joint_contact_physics, bool):
            raise TrainingError("joint_contact_physics must be a boolean")
        if self.joint_contact_physics and self.training_mode != "joint":
            raise TrainingError("joint_contact_physics requires training_mode='joint'")
        for name in ("air_ic_weight", "contact_ic_weight"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise TrainingError(
                    f"initial-condition weight {name} must be finite and non-negative"
                )
        for name in ("n_pde", "n_ic", "n_right", "n_data", "n_contact"):
            if int(getattr(self, name)) < 0:
                raise TrainingError(f"{name} must be non-negative")
        if self.loops < 0:
            raise TrainingError("loops must be non-negative")
        if not math.isfinite(float(self.learning_rate)) or float(
            self.learning_rate
        ) <= 0.0:
            raise TrainingError("learning_rate must be finite and positive")
        if not math.isfinite(float(self.min_learning_rate)) or not (
            0.0 < float(self.min_learning_rate) <= float(self.learning_rate)
        ):
            raise TrainingError(
                "min_learning_rate must be finite and in "
                "(0, learning_rate]"
            )
        if self.lr_schedule not in ("constant", "cosine"):
            raise TrainingError("lr_schedule must be 'constant' or 'cosine'")
        if int(self.lr_decay_loops) < 0:
            raise TrainingError("lr_decay_loops must be non-negative")
        if not math.isfinite(float(self.gradient_clip)) or float(
            self.gradient_clip
        ) < 0.0:
            raise TrainingError("gradient_clip must be finite and non-negative")
        if self.n_schedule <= 0:
            raise TrainingError("n_schedule must be positive")
        if not math.isfinite(float(self.validation_holdout_fraction)) or not (
            0.0 <= float(self.validation_holdout_fraction) < 1.0
        ):
            raise TrainingError("validation_holdout_fraction must lie in [0, 1)")
        for name in ("validation_data_points", "validation_contact_points"):
            if int(getattr(self, name)) < 0:
                raise TrainingError(f"{name} must be non-negative")
        if self.training_mode not in ("alternating", "joint"):
            raise TrainingError(
                "training_mode must be 'alternating' or 'joint'"
            )
        if self.pressure_data_loss not in ("linear", "log"):
            raise TrainingError(
                "pressure_data_loss must be 'linear' or 'log'"
            )
        if self.physics_terms not in ("full", "data_only"):
            raise TrainingError(
                "physics_terms must be 'full' or 'data_only'"
            )
        if self.physics_terms == "data_only" and self.training_mode != "joint":
            raise TrainingError(
                "physics_terms='data_only' is implemented only for "
                "training_mode='joint'"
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

    def as_dict(self) -> dict[str, Any]:
        return {"loops": self.loops}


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
        external_validation_cases: Sequence[CaseData] = (),
        fixed_validation: Sequence[ValidationSample] | None = None,
        term_plan: TermPlan | None = None,
        sampling_streams: SamplingStreams | None = None,
        access_tracker: Any | None = None,
        allow_zero_gradient_stage: bool = False,
    ) -> None:
        if not cases:
            raise TrainingError("at least one training case is required")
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
        # External validation cases are used only for monitoring. They are
        # never sampled for training or assigned a training case ID.
        validation_cases.extend(external)
        contact_device = next(contact_net.parameters()).device
        air_device = next(air_net.parameters()).device
        if contact_device != air_device:
            raise TrainingError(
                "ContactNet and AirNet must be on the same device, got "
                f"{contact_device} and {air_device}"
            )
        self.device = contact_device
        self._zero = torch.zeros(
            (), dtype=next(contact_net.parameters()).dtype, device=self.device
        )
        # Both the experiment manifest and any internal holdout have been
        # applied here. Never use the full case or the validation samples.
        self.time_statistics = None
        if contact_net.time_input_mode == "zscore" or air_net.time_input_mode == "zscore":
            if contact_net.time_input_mode != air_net.time_input_mode:
                raise TrainingError("both networks must use the same zscore time input")
            stats = _training_time_statistics(train_cases)
            self.time_statistics = stats
            for net in (contact_net, air_net):
                net.time_stats.copy_(net.time_stats.new_tensor([stats["mean_s"], stats["std_s"]]))
        self.field_statistics = None
        if air_net.field_normalization == "zscore":
            fields = _training_field_statistics(
                train_cases, include_initial=config.joint_air_ic_source == "observations",
            )
            stats_tensor = air_net.field_stats.new_tensor([
                [fields[key]["mean"], fields[key]["std"]] for key in ("rho", "u", "p")
            ])
            if not air_net.valid_field_stats(stats_tensor):
                raise TrainingError("invalid training field statistics for zscore")
            air_net.field_stats.copy_(stats_tensor)
            self.field_statistics = fields
        self.cases = train_cases
        self.validation_cases = validation_cases
        self.contact_net = contact_net
        self.air_net = air_net
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.opt_contact = torch.optim.Adam(
            self.contact_net.parameters(), lr=float(config.learning_rate)
        )
        self.opt_air = torch.optim.Adam(
            self.air_net.parameters(), lr=float(config.learning_rate)
        )
        for group in self.opt_contact.param_groups:
            group["initial_lr"] = float(config.learning_rate)
        for group in self.opt_air.param_groups:
            group["initial_lr"] = float(config.learning_rate)
        self.generator = torch.Generator().manual_seed(int(config.seed))
        seed_everything(config.seed)
        self.loop = 0
        self.stage_state = config.training_mode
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
        self.last_air_update_status = "applied"
        self.last_contact_update_status = "applied"
        self.last_air_gradient_metrics: dict[str, float | None] = {}
        self.last_contact_gradient_metrics: dict[str, float | None] = {}
        self.last_joint_gradient_metrics: dict[str, float | None] = {}
        if fixed_validation is not None:
            fixed_ids = [sample.case_id for sample in fixed_validation]
            expected_ids = [case.case_id for case in validation_cases]
            if fixed_ids != expected_ids:
                raise TrainingError(
                    "fixed validation batches do not match the configured "
                    f"validation cases: {fixed_ids!r} vs {expected_ids!r}"
                )
            self._validation = [
                ValidationSample(
                    case_id=sample.case_id,
                    batch=move_case_batch(sample.batch, self.device),
                )
                for sample in fixed_validation
            ]
        else:
            self._validation = self._build_validation()
        like = torch.zeros(
            1, 1, dtype=next(air_net.parameters()).dtype, device=self.device
        )
        scored_cases = list(self.cases) + list(self.validation_cases)
        self._closures = {
            case.case_id: closure_from_precursor(case.precursor, like=like)
            for case in scored_cases
        }
        self._scales = {
            case.case_id: scales_from_precursor(case.precursor, like=like)
            for case in scored_cases
        }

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
        }
        result = []
        for index, case in enumerate(self.cases):
            batch = sample_case_batch(
                case,
                n_pde=counts["pde"][index], n_ic=counts["ic"][index],
                n_right=counts["right"][index], n_data=counts["data"][index],
                n_contact=counts["contact"][index],
                generator=self.generator if generator is None else generator,
                streams=self.sampling_streams,
                pde_time_range=pde_time_range,
                contact_time_range=contact_time_range,
                include_initial_observations=cfg.joint_air_ic_source == "observations",
            )
            if self.access_tracker is not None:
                self.access_tracker.record_batch(case, batch)
            result.append((case, move_case_batch(batch, self.device)))
        return result

    @staticmethod
    def _row_summary(row_ids: np.ndarray) -> dict[str, Any]:
        values = np.asarray(row_ids, dtype=np.int64).reshape(-1)
        return {
            "n": int(values.size),
            "unique_n": int(np.unique(values).size),
            "row_ids": [int(value) for value in values],
            "digest": hashlib.sha256(
                np.ascontiguousarray(values).tobytes()
            ).hexdigest(),
        }

    def effective_observation_masks(
        self, batches: Sequence[tuple[CaseData, CaseBatch]],
    ) -> dict[str, dict[str, Any]]:
        """Classify every candidate occurrence by actual data-loss validity.

        The predicted contact radius defines the moving domain.  A row is
        effective for a variable only when the original label is valid, the
        row lies in the predicted domain, and its prediction is finite.
        """
        output: dict[str, dict[str, Any]] = {}
        for case, batch in batches:
            n = int(batch.t_data.numel())
            candidate = np.asarray(batch.data_row_index, dtype=np.int64)
            fields: dict[str, Any] = {}
            if n == 0:
                for name in ("rho", "u", "p"):
                    fields[name] = {
                        "mask": np.zeros(0, dtype=bool),
                        **self._row_summary(np.zeros(0, dtype=np.int64)),
                    }
                output[case.case_id] = {
                    "candidate": self._row_summary(np.zeros(0, dtype=np.int64)),
                    "fields": fields,
                }
                continue
            closure = self._closures[case.case_id]
            scales = self._scales[case.case_id]
            r0, rs, ds = self._contact_inputs(case, batch.t_data)
            with torch.enable_grad():
                contact = self.contact_net(
                    batch.t_data.reshape(-1, 1), r0, rs, ds, closure,
                    time_input=case.time_input, create_graph=False,
                )
            zeta, inside, _outside = data_coordinates(
                radius=batch.radius_data,
                t=batch.t_data,
                contact=_detach_contact(contact),
                case=case,
            )
            inside_np = inside.detach().reshape(-1).cpu().numpy().astype(bool)
            with torch.no_grad():
                predicted = self.air_net(
                    zeta.detach().reshape(-1, 1),
                    batch.t_data.reshape(-1, 1),
                    scales,
                    time_input=case.time_input,
                )
                predictions = {
                    "rho": predicted.density,
                    "u": predicted.velocity,
                    "p": predicted.pressure,
                }
            for name, prediction in predictions.items():
                original = getattr(
                    batch, {"rho": "valid_rho", "u": "valid_u", "p": "valid_p"}[name]
                )
                original_np = original.detach().reshape(-1).cpu().numpy().astype(bool)
                finite = np.isfinite(
                    prediction.detach().reshape(-1).cpu().numpy()
                )
                effective = original_np & inside_np & finite
                bad = original_np & inside_np & ~finite
                if np.any(bad):
                    raise TrainingError(
                        f"{case.case_id}: non-finite AirNet prediction for "
                        f"{name} on {int(bad.sum())} candidate row(s); data loss "
                        "cannot silently exclude a non-finite prediction"
                    )
                status = np.zeros(n, dtype=np.int8)
                status[original_np & ~inside_np] = 2
                status[bad] = 3
                status[effective] = 1
                fields[name] = {
                    "mask": effective,
                    **self._row_summary(candidate[effective]),
                    "reasons": {
                        "not_originally_valid": int(
                            np.count_nonzero(~finite & ~original_np)
                        ) + int(np.count_nonzero(~original_np)),
                        "outside_predicted_domain": int(
                            np.count_nonzero(original_np & ~inside_np)
                        ),
                        "nonfinite_prediction": int(np.count_nonzero(bad)),
                    },
                    "row_ids_by_reason": {
                        "not_originally_valid": [
                            int(v) for v in candidate[~original_np]
                        ],
                        "outside_predicted_domain": [
                            int(v) for v in candidate[original_np & ~inside_np]
                        ],
                        "nonfinite_prediction": [
                            int(v) for v in candidate[bad]
                        ],
                    },
                }
            output[case.case_id] = {
                "candidate": self._row_summary(candidate),
                "fields": fields,
            }
        return output

    @staticmethod
    def _apply_valid_masks(
        batch: CaseBatch, masks: Mapping[str, np.ndarray],
    ) -> CaseBatch:
        def tensor(name: str):
            value = np.asarray(masks[name], dtype=bool).reshape(-1)
            if value.size != int(batch.t_data.numel()):
                raise TrainingError(
                    f"effective mask {name!r} has {value.size} rows, batch has "
                    f"{int(batch.t_data.numel())}"
                )
            return torch.as_tensor(
                value, dtype=batch.valid_rho.dtype,
                device=batch.valid_rho.device,
            )

        return replace(
            batch,
            valid_rho=tensor("rho"),
            valid_u=tensor("u"),
            valid_p=tensor("p"),
        )

    def observation_accounting(
        self,
        batches: Sequence[tuple[CaseData, CaseBatch]],
        *,
        actual: Mapping[str, Mapping[str, Any]],
        common: Mapping[str, Mapping[str, Any]] | None = None,
        pairing_scope: str,
    ) -> dict[str, Any]:
        """Create JSON-safe membership records for one optimizer loop."""
        entries = []
        for case, _batch in batches:
            allowed = np.asarray(case.observations.origin_index, dtype=np.int64)
            actual_case = actual[case.case_id]
            common_case = (
                None if common is None else common[case.case_id]
            )
            if isinstance(common_case, Mapping) and "fields" in common_case:
                common_fields = common_case["fields"]
            else:
                common_fields = common_case
            entries.append({
                "case_id": case.case_id,
                "pairing_scope": pairing_scope,
                "allowed_case_rows": {
                    "n": int(allowed.size),
                    "unique_n": int(np.unique(allowed).size),
                    "digest": hashlib.sha256(
                        np.ascontiguousarray(allowed).tobytes()
                    ).hexdigest(),
                    "note": (
                        "complete allowed rows are declared by the manifest; "
                        "this restricted case view also contains common initial rows"
                    ),
                },
                "candidate": actual_case["candidate"],
                "actual_effective": {
                    name: {
                        key: value
                        for key, value in actual_case["fields"][name].items()
                        if key not in ("mask",)
                    }
                    for name in ("rho", "u", "p")
                },
                "common_effective": (
                    None if common_fields is None else {
                        name: {
                            key: value
                            for key, value in common_fields[name].items()
                            if key != "mask"
                        }
                        for name in ("rho", "u", "p")
                    }
                ),
            })
        return entries[0] if len(entries) == 1 else {"cases": entries}

    def _build_validation(self) -> list[ValidationSample]:
        generator = torch.Generator().manual_seed(int(self.config.seed) + 20261110)
        samples: list[ValidationSample] = []
        for case in self.validation_cases:
            batch = sample_case_batch(
                case, n_pde=0, n_ic=0, n_right=0,
                n_data=int(self.config.validation_data_points),
                n_contact=int(self.config.validation_contact_points),
                generator=generator,
            )
            samples.append(ValidationSample(
                case_id=case.case_id,
                batch=move_case_batch(batch, self.device),
            ))
        return samples

    def _contact_inputs(self, case: CaseData, t: torch.Tensor):
        t_flat = t.reshape(-1)
        r0 = _full(case.charge_radius_m, t_flat).reshape(-1, 1)
        rs, ds = case.shock_tensors(t_flat)
        return r0, rs.reshape(-1, 1), ds.reshape(-1, 1)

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
        self, target: torch.nn.Module, other: torch.nn.Module, *, stage: str
    ) -> str:
        """Validate the backward graph and return the stage update status.

        A completely absent target gradient means the enabled terms are not
        connected to the target network: that is a hard error.  All-zero
        gradients are different: the contact interval can be exactly satisfied,
        which legitimately gives a zero gradient.  Only experiment mode may
        accept that case; the caller then records it and skips the optimizer
        step instead of fabricating a loss or perturbing parameters.
        """
        target_grads = [p.grad for p in target.parameters()]
        other_grads = [p.grad for p in other.parameters()]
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
        leaked = [name for (name, _), g in zip(other.named_parameters(), other_grads)
                  if g is not None]
        if leaked:
            raise TrainingError(
                f"{stage}: gradients leaked into the non-target network at {leaked[:3]}"
            )
        if not any(bool(g.abs().sum() > 0) for g in generated):
            if self.allow_zero_gradient_stage:
                return "zero_gradient"
            raise TrainingError(f"{stage}: target network has no usable gradient")
        return "applied"

    @staticmethod
    def _gradient_norm(net: torch.nn.Module) -> float | None:
        squares = [
            torch.sum(parameter.grad.detach() ** 2)
            for parameter in net.parameters()
            if parameter.grad is not None
        ]
        if not squares:
            return None
        return float(torch.sqrt(torch.stack(squares).sum()))

    def _clip(self) -> dict[str, dict[str, float | None]]:
        """Apply gradient clipping and return pre/post norm diagnostics."""
        metrics: dict[str, dict[str, float | None]] = {}
        limit = float(self.config.gradient_clip)
        for name, net in (
            ("contact", self.contact_net),
            ("air", self.air_net),
        ):
            before = self._gradient_norm(net)
            if limit > 0.0 and before is not None:
                torch.nn.utils.clip_grad_norm_(net.parameters(), limit)
            after = self._gradient_norm(net)
            metrics[name] = {
                "gradient_norm_before_clip": before,
                "gradient_norm_after_clip": after,
                "gradient_clip_limit": limit if limit > 0.0 else None,
            }
        return metrics

    def _apply_learning_rate_schedule(self) -> None:
        if self.config.lr_schedule == "constant":
            return
        decay_loops = int(self.config.lr_decay_loops) or int(self.config.loops)
        denominator = max(decay_loops - 1, 1)
        progress = min(max(float(self.loop) / float(denominator), 0.0), 1.0)
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        for optimizer in (self.opt_contact, self.opt_air):
            for group in optimizer.param_groups:
                initial = float(
                    group.get("initial_lr", self.config.learning_rate)
                )
                group["lr"] = float(self.config.min_learning_rate) + (
                    initial - float(self.config.min_learning_rate)
                ) * factor

    # -- one alternating loop -------------------------------------------
    def _combine_air_plan(
        self, *, pde, ic, interface, right, data, lambda_pde, lambda_data,
    ) -> TermResult:
        """Assemble only the enabled AirNet terms (full mode uses the original)."""
        air_weights, _ = controlled_term_weights(
            self.term_plan,
            lambda_pde=lambda_pde,
            lambda_data=lambda_data,
            air_ic_weight=self.config.air_ic_weight,
            contact_ic_weight=self.config.contact_ic_weight,
        )
        contributions = _weighted_contributions(
            air_weights,
            {
                "pde": pde, "ic": ic, "interface": interface,
                "right": right, "data": data,
            },
        )
        if self.term_plan.name == "full":
            return _attach_contributions(
                combine_air(
                    pde=pde, ic=ic, interface=interface, right=right, data=data,
                    lambda_pde=lambda_pde, lambda_data=lambda_data,
                    ic_weight=self.config.air_ic_weight,
                ),
                contributions,
            )
        total = torch.zeros((), dtype=data.total.dtype, device=data.total.device)
        counts: dict[str, int] = {}
        parts: dict[str, float] = {}
        if self.term_plan.air_ic and ic is not None:
            total = total + float(air_weights["ic"]) * ic.total
            counts.update(ic.counts)
            parts.update(ic.parts)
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
            total = total + float(air_weights["data"]) * data.total
            counts.update(data.counts)
            parts.update(data.parts)
        return _attach_contributions(
            TermResult(total=total, counts=counts, parts=parts),
            contributions,
        )

    def _air_update(
        self,
        batches,
        effective_masks: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    ) -> tuple[TermResult, float, float]:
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
        contact_before = self._parameter_snapshot(self.contact_net)
        air_results: list[TermResult] = []
        for case, batch in batches:
            closure = self._closures[case.case_id]
            scales = self._scales[case.case_id]
            c_fields = None
            r0 = rs = ds = None
            if plan.pde or plan.interface:
                r0, rs, ds = self._contact_inputs(case, batch.t_pde)
                c_fields = self.contact_net(
                    batch.t_pde.reshape(-1, 1), r0, rs, ds, closure,
                    time_input=case.time_input, create_graph=False,
                )
                c_fields = _detach_contact(c_fields)
            if plan.pde:
                geometry = build_geometry(
                    c_fields.radius, c_fields.speed, rs, ds,
                    batch.zeta_pde.reshape(-1, 1),
                )
                fields, derivatives = air_fields_with_derivatives(
                    self.air_net, batch.zeta_pde, batch.t_pde, scales,
                    create_graph=True, time_input=case.time_input,
                )
                pde = pde_loss(
                    fields=fields, derivatives=derivatives, geometry=geometry,
                    case=case,
                )
            else:
                pde = None
            ic = (
                air_ic_loss(self.air_net, batch, case, scales)
                if plan.air_ic else None
            )
            if plan.interface and batch.t_pde.numel():
                air0 = self.air_net(
                    torch.zeros_like(batch.t_pde).reshape(-1, 1),
                    batch.t_pde.reshape(-1, 1), scales,
                    time_input=case.time_input,
                )
                interface = interface_loss(
                    air_at_contact=air0, contact=c_fields, case=case
                )
            elif plan.interface:
                interface = TermResult(
                    total=self._zero
                )
            else:
                interface = None
            right = (
                right_loss(net=self.air_net, batch=batch, case=case, scales=scales)
                if plan.right else None
            )
            if batch.t_data.numel():
                r0d, rsd, dsd = self._contact_inputs(case, batch.t_data)
                c_data = self.contact_net(
                    batch.t_data.reshape(-1, 1), r0d, rsd, dsd, closure,
                    time_input=case.time_input, create_graph=False,
                )
                c_data = _detach_contact(c_data)
            else:
                c_data = None
            loss_batch = (
                batch if effective_masks is None
                else self._apply_valid_masks(
                    batch, effective_masks[case.case_id]
                )
            )
            data = (
                air_data_loss(
                    self.air_net, loss_batch, case, scales, c_data,
                    pressure_loss=self.config.pressure_data_loss,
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
        status = self._check_target_gradients(
            self.air_net, self.contact_net, stage="air"
        )
        self.last_air_update_status = status
        if status == "applied":
            self.last_air_gradient_metrics = self._clip()
            self.opt_air.step()
        else:
            self.last_air_gradient_metrics = {}
        self._restore_if_changed(self.contact_net, contact_before, "ContactNet")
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
            r0, rs, ds = self._contact_inputs(case, batch.t_pde)
            c_fields = self.contact_net(
                batch.t_pde.reshape(-1, 1), r0, rs, ds, closure,
                time_input=case.time_input, create_graph=True,
            )
        if plan.pde:
            geometry = build_geometry(
                c_fields.radius, c_fields.speed, rs, ds,
                batch.zeta_pde.reshape(-1, 1),
            )
            # Frozen AirNet parameters, live zeta/t derivatives and live geometry.
            a_fields, a_derivs = air_fields_with_derivatives(
                self.air_net, batch.zeta_pde, batch.t_pde, scales,
                create_graph=True, functional=True, time_input=case.time_input,
            )
            pde = pde_loss(
                fields=a_fields, derivatives=a_derivs, geometry=geometry,
                case=case,
            )
        else:
            pde = None
        if plan.contact_ic:
            t0 = torch.full_like(batch.t_pde, float(case.t0))
            r00, rs0, ds0 = self._contact_inputs(case, t0)
            c0 = self.contact_net(
                t0.reshape(-1, 1), r00, rs0, ds0, closure,
                time_input=case.time_input, create_graph=True,
            )
            ic = contact_ic_loss(c0, case)
        else:
            ic = None
        if plan.interface and batch.t_pde.numel():
            air0 = self.air_net.forward_functional(
                torch.zeros_like(batch.t_pde).reshape(-1, 1),
                batch.t_pde.reshape(-1, 1), scales,
                detach_parameters=True, time_input=case.time_input,
            )
            interface = interface_loss(
                air_at_contact=air0, contact=c_fields, case=case
            )
        elif plan.interface:
            interface = TermResult(total=self._zero)
        else:
            interface = None
        if batch.t_contact.numel():
            # L_c's data term is the contact-interval supervision, evaluated
            # at the label times.  Air observations belong to L_a only.
            r0c, rsc, dsc = self._contact_inputs(case, batch.t_contact)
            c_contact = self.contact_net(
                batch.t_contact.reshape(-1, 1), r0c, rsc, dsc, closure,
                time_input=case.time_input, create_graph=True,
            )
            data = contact_data_loss(c_contact, batch, case)
        else:
            data = TermResult(
                total=self._zero,
                counts={"contact_data": 0},
            )
        return {
            "pde": pde, "contact_ic": ic,
            "interface": interface, "contact_data": data,
        }

    def _combine_contact_plan(
        self, *, terms: Mapping[str, TermResult | None],
        lambda_pde: float, lambda_data: float,
    ) -> TermResult:
        """Assemble only the enabled ContactNet terms."""
        _, contact_weights = controlled_term_weights(
            self.term_plan,
            lambda_pde=lambda_pde,
            lambda_data=lambda_data,
            air_ic_weight=self.config.air_ic_weight,
            contact_ic_weight=self.config.contact_ic_weight,
        )
        contributions = _weighted_contributions(
            contact_weights,
            {
                "pde": terms["pde"], "ic": terms["contact_ic"],
                "interface": terms["interface"], "data": terms["contact_data"],
            },
        )
        if self.term_plan.name == "full":
            return _attach_contributions(
                combine_contact(
                    pde=terms["pde"], ic=terms["contact_ic"],
                    interface=terms["interface"], data=terms["contact_data"],
                    lambda_pde=lambda_pde, lambda_data=lambda_data,
                    ic_weight=self.config.contact_ic_weight,
                ),
                contributions,
            )
        data_total = terms["contact_data"]
        total = torch.zeros(
            (), dtype=data_total.total.dtype, device=data_total.total.device
        )
        counts: dict[str, int] = {}
        parts: dict[str, float] = {}
        if self.term_plan.contact_ic and terms["contact_ic"] is not None:
            total = total + float(contact_weights["ic"]) * terms["contact_ic"].total
            counts.update(terms["contact_ic"].counts)
            parts.update(terms["contact_ic"].parts)
        if self.term_plan.pde:
            total = total + float(lambda_pde) * terms["pde"].total
            counts.update(terms["pde"].counts)
            parts.update(terms["pde"].parts)
        if self.term_plan.interface:
            total = total + terms["interface"].total
            counts.update(terms["interface"].counts)
            parts.update(terms["interface"].parts)
        if self.term_plan.contact_data:
            total = total + float(contact_weights["data"]) * data_total.total
            counts.update(data_total.counts)
            parts.update(data_total.parts)
        return _attach_contributions(
            TermResult(total=total, counts=counts, parts=parts),
            contributions,
        )

    def contact_update(
        self, batches, *, lambda_pde: float, lambda_data: float,
        objective: str = "full", return_terms: bool = False,
    ) -> TermResult | tuple[TermResult, list[dict]]:
        """ContactNet stage, exactly as used by :meth:`step`.

        ``objective="contact_data_only"`` is an explicit diagnostic ablation:
        the backward target is only
        ``lambda_data * L_contact_data``.  The PDE, IC
        and interface terms are still evaluated and returned for logging, but
        they are not part of the backward graph.  The default ``"full"`` path
        is unchanged.  It is a diagnostic, not the ``ann`` experiment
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
        air_before = self._parameter_snapshot(self.air_net)
        contact_results: list[TermResult] = []
        terms_by_case: list[dict[str, Any]] = []
        for case, batch in batches:
            terms = self.contact_stage_terms(case, batch)
            terms_by_case.append({"case_id": case.case_id, "terms": terms})
            if objective == "contact_data_only":
                zero = TermResult(total=self._zero)
                contact_results.append(combine_contact(
                    pde=zero, ic=zero, interface=zero,
                    data=terms["contact_data"],
                    lambda_pde=lambda_pde, lambda_data=lambda_data,
                ))
            else:
                contact_results.append(self._combine_contact_plan(
                    terms=terms, lambda_pde=lambda_pde, lambda_data=lambda_data,
                ))
        contact_total = _summarise(contact_results, batches[0][1].t_ic)
        if not bool(torch.isfinite(contact_total.total)):
            raise TrainingError("ContactNet loss is not finite")
        contact_total.total.backward()
        status = self._check_target_gradients(
            self.contact_net, self.air_net, stage="contact"
        )
        self.last_contact_update_status = status
        if status == "applied":
            self.last_contact_gradient_metrics = self._clip()
            self.opt_contact.step()
        else:
            self.last_contact_gradient_metrics = {}
        self._restore_if_changed(self.air_net, air_before, "AirNet")
        self.last_contact_terms = terms_by_case
        if return_terms:
            return contact_total, terms_by_case
        return contact_total

    def effective_learning_rates(self) -> dict[str, float]:
        """Return the optimizers' actual learning rates, not config values."""
        return {
            "contact": float(self.opt_contact.param_groups[0]["lr"]),
            "air": float(self.opt_air.param_groups[0]["lr"]),
        }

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
            group["initial_lr"] = value

    def _joint_terms(
        self, case: CaseData, batch: CaseBatch, *, lambda_pde: float,
        lambda_data: float,
        effective_masks: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[TermResult, TermResult]:
        """Build both losses from the same pre-update network state.

        Separate paths reuse field values and input derivatives, but each
        residual graph contains parameters of exactly one network.
        """
        closure = self._closures[case.case_id]
        scales = self._scales[case.case_id]
        zero = TermResult(total=self._zero)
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
        contact_pde = self.config.joint_contact_physics and use_pde
        separate = self.config.joint_pde_paths == "separate"
        contact_residual = None
        use_contact_ic = (
            self.config.joint_contact_physics and not legacy_data_only and plan.contact_ic
        )

        if use_data and batch.t_data.numel():
            r0d, rsd, dsd = self._contact_inputs(case, batch.t_data)
            c_data = self.contact_net(
                batch.t_data.reshape(-1, 1), r0d, rsd, dsd, closure,
                time_input=case.time_input, create_graph=False,
            )
            loss_batch = (
                batch if effective_masks is None
                else self._apply_valid_masks(batch, effective_masks)
            )
            data = air_data_loss(
                self.air_net, loss_batch, case, scales, _detach_contact(c_data),
                pressure_loss=self.config.pressure_data_loss,
            )
        else:
            data = zero

        pde = zero
        interface = zero
        right = zero
        if use_pde or use_interface or use_right:
            r0, rs, ds = self._contact_inputs(case, batch.t_pde)
            c_fields = None
            if use_pde or use_interface:
                c_fields = self.contact_net(
                    batch.t_pde.reshape(-1, 1), r0, rs, ds, closure,
                    time_input=case.time_input, create_graph=contact_pde,
                )
            if use_pde:
                flow_contact = (
                    c_fields if contact_pde and not separate else _detach_contact(c_fields)
                )
                geometry = build_geometry(
                    flow_contact.radius, flow_contact.speed, rs, ds,
                    batch.zeta_pde.reshape(-1, 1),
                )
                fields, derivatives = air_fields_with_derivatives(
                    self.air_net, batch.zeta_pde, batch.t_pde, scales,
                    create_graph=True, time_input=case.time_input,
                )
                pde = pde_loss(
                    fields=fields, derivatives=derivatives,
                    geometry=geometry, case=case,
                )
                if separate and contact_pde:
                    contact_geometry = build_geometry(
                        c_fields.radius, c_fields.speed, rs, ds,
                        batch.zeta_pde.reshape(-1, 1),
                    )
                    contact_residual = pde_loss(
                        fields=_detach_fields(fields),
                        derivatives=_detach_derivatives(derivatives),
                        geometry=contact_geometry, case=case,
                    )
            if use_interface and batch.t_pde.numel():
                air0 = self.air_net(
                    torch.zeros_like(batch.t_pde).reshape(-1, 1),
                    batch.t_pde.reshape(-1, 1), scales,
                    time_input=case.time_input,
                )
                interface = interface_loss(
                    air_at_contact=air0, contact=_detach_contact(c_fields), case=case
                )
            if use_right:
                right = right_loss(
                    net=self.air_net, batch=batch, case=case, scales=scales
                )
        air_ic = zero
        if (
            self.config.joint_air_ic_source == "precursor"
            and not legacy_data_only and plan.air_ic
        ):
            if not batch.zeta_ic.numel():
                raise TrainingError(
                    f"{case.case_id}: precursor air IC requires n_ic >= 1 per case"
                )
            air_ic = air_ic_loss(self.air_net, batch, case, scales)
        flow = combine_air(
            pde=pde, ic=air_ic, interface=interface, right=right, data=data,
            lambda_pde=(0.0 if not use_pde else lambda_pde),
            lambda_data=lambda_data,
            ic_weight=self.config.air_ic_weight,
        )

        if use_contact_data and batch.t_contact.numel():
            r0c, rsc, dsc = self._contact_inputs(case, batch.t_contact)
            c_contact = self.contact_net(
                batch.t_contact.reshape(-1, 1), r0c, rsc, dsc, closure,
                time_input=case.time_input, create_graph=True,
            )
            contact_data = contact_data_loss(c_contact, batch, case)
            contact = TermResult(
                total=float(lambda_data) * contact_data.total,
                counts=dict(contact_data.counts),
                parts=dict(contact_data.parts),
            )
        else:
            contact_data = zero
            contact = zero
        if use_contact_ic:
            # One independent initial position per case, regardless of how
            # many PDE points or initial air observations were sampled.
            t0 = batch.t_contact.new_full((1, 1), float(case.t0))
            c0 = self.contact_net(
                t0, *self._contact_inputs(case, t0), closure,
                time_input=case.time_input, create_graph=True,
            )
            ic = contact_ic_loss(c0, case)
            contact = TermResult(
                total=contact.total + float(self.config.contact_ic_weight) * ic.total,
                counts={**contact.counts, **ic.counts},
                parts={**contact.parts, **ic.parts},
            )
        if contact_residual is not None:
            contact = TermResult(
                total=contact.total + float(lambda_pde) * contact_residual.total,
                counts={**contact.counts, **contact_residual.counts},
                parts={**contact.parts, **contact_residual.parts},
            )
        air_contributions = {
            "pde": float(lambda_pde if use_pde else 0.0) * float(pde.total.detach()),
            "ic": float(self.config.air_ic_weight) * float(air_ic.total.detach()),
            "interface": float(interface.total.detach()),
            "right": float(right.total.detach()),
            "data": float(use_data) * float(lambda_data) * float(data.total.detach()),
        }
        contact_contributions = {
            "pde": (
                0.0 if contact_residual is None
                else float(lambda_pde) * float(contact_residual.total.detach())
            ),
            "ic": (
                0.0 if not use_contact_ic
                else float(self.config.contact_ic_weight) * float(ic.total.detach())
            ),
            "interface": 0.0,
            "data": (
                float(lambda_data) * float(contact_data.total.detach())
                if use_contact_data and batch.t_contact.numel() else 0.0
            ),
        }
        _attach_contributions(flow, air_contributions)
        _attach_contributions(contact, contact_contributions)
        return flow, contact

    def joint_step(
        self,
        *,
        batches=None,
        effective_masks: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        observation_accounting: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """One simultaneous flow + interface update.

        In separate mode both backward passes precede either optimizer step.
        The log sums both objectives, including their equal PDE values.
        """
        self._apply_learning_rate_schedule()
        batches = self._batches() if batches is None else list(batches)
        if effective_masks is None:
            actual = self.effective_observation_masks(batches)
            effective_masks = {
                case_id: {name: entry["mask"] for name, entry in value["fields"].items()}
                for case_id, value in actual.items()
            }
            if observation_accounting is None:
                observation_accounting = self.observation_accounting(
                    batches, actual=actual, common=None,
                    pairing_scope="independent_model_only",
                )
        lambda_pde, lambda_data = schedule_weights(
            self.loop, self.config.n_schedule
        )
        air_weights, contact_weights = controlled_term_weights(
            self.term_plan,
            lambda_pde=lambda_pde,
            lambda_data=lambda_data,
            joint=True,
            air_ic_weight=self.config.air_ic_weight,
            contact_ic_weight=self.config.contact_ic_weight,
        )
        if self.config.physics_terms == "data_only":
            air_weights = {
                "pde": 0.0, "ic": 0.0, "interface": 0.0,
                "right": 0.0, "data": float(lambda_data),
            }
            contact_weights = {
                "pde": 0.0, "ic": 0.0, "interface": 0.0,
                "data": float(lambda_data),
            }
        if self.config.joint_air_ic_source != "precursor":
            air_weights["ic"] = 0.0
        if not self.config.joint_contact_physics:
            contact_weights["ic"] = 0.0
            contact_weights["pde"] = 0.0
        effective_weights = _flat_effective_weights(
            air_weights, contact_weights
        )
        self.opt_contact.zero_grad(set_to_none=True)
        self.opt_air.zero_grad(set_to_none=True)
        flow_results: list[TermResult] = []
        contact_results: list[TermResult] = []
        for case, batch in batches:
            flow, contact = self._joint_terms(
                case, batch, lambda_pde=lambda_pde, lambda_data=lambda_data,
                effective_masks=effective_masks[case.case_id],
            )
            flow_results.append(flow)
            contact_results.append(contact)
        flow_total = _summarise(flow_results, batches[0][1].t_ic)
        contact_total = _summarise(contact_results, batches[0][1].t_ic)
        total = flow_total.total + contact_total.total
        if not bool(torch.isfinite(total)):
            raise TrainingError("joint loss is not finite")
        separate = self.config.joint_pde_paths == "separate"
        if separate:
            flow_total.total.backward()
            if any(p.grad is not None for p in self.contact_net.parameters()):
                raise TrainingError("joint: air loss reached ContactNet")
            contact_total.total.backward()
        else:
            total.backward()
        for net, name in ((self.air_net, "AirNet"), (self.contact_net, "ContactNet")):
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            if not grads:
                raise TrainingError(f"joint: {name} has no gradient")
            if not all(bool(torch.isfinite(g).all()) for g in grads):
                raise TrainingError(f"joint: non-finite {name} gradient")
        self.last_joint_gradient_metrics = self._clip()
        self.opt_air.step()
        self.opt_contact.step()
        self.loop += 1
        record = {
            "loop": self.loop,
            "training_mode": "joint",
            "joint_contact_physics": self.config.joint_contact_physics,
            "joint_air_ic_source": self.config.joint_air_ic_source,
            "air_ic_active": "ic" in flow_total.parts,
            "joint_pde_paths": self.config.joint_pde_paths,
            "shared_pde": (
                not separate and self.config.joint_contact_physics and self.term_plan.pde
                and self.config.physics_terms != "data_only"
            ),
            "total_loss": float(total.detach()),
            "physics_terms": self.config.physics_terms,
            "phase_weighting": "uniform",
            "effective_weights": effective_weights,
            "term_contributions": {
                "air": dict(getattr(
                    flow_total, "weighted_contributions",
                    {"pde": 0.0, "ic": 0.0, "interface": 0.0,
                     "right": 0.0, "data": 0.0},
                )),
                "contact": dict(getattr(
                    contact_total, "weighted_contributions",
                    {"pde": 0.0, "ic": 0.0, "interface": 0.0, "data": 0.0},
                )),
            },
            "lambda_pde": lambda_pde,
            "lambda_data": lambda_data,
            "observation_accounting": dict(observation_accounting or {}),
            "lr_schedule": self.config.lr_schedule,
            "min_learning_rate": float(self.config.min_learning_rate),
            "lr_decay_loops": int(self.config.lr_decay_loops),
            "gradient_clip": float(self.config.gradient_clip),
            "contact_learning_rate": float(
                self.opt_contact.param_groups[0]["lr"]
            ),
            "air_learning_rate": float(self.opt_air.param_groups[0]["lr"]),
            "air_loss": float(flow_total.total.detach()),
            "contact_loss": float(contact_total.total.detach()),
            "air_parts": dict(flow_total.parts),
            "contact_parts": dict(contact_total.parts),
            "gradient_metrics": self.last_joint_gradient_metrics,
            "counts": {**{f"air.{k}": v for k, v in flow_total.counts.items()},
                       **{f"contact.{k}": v for k, v in contact_total.counts.items()}},
            "scales_by_case": {
                case.case_id: case.scale_dict() for case, _ in batches
            },
            "event_alignment_by_case": {
                case.case_id: dict(case.event_alignment) for case, _ in batches
            },
        }
        self.history.loops.append(record)
        return record

    def step(
        self,
        *,
        batches=None,
        effective_masks: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        observation_accounting: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.config.training_mode == "joint":
            return self.joint_step(
                batches=batches,
                effective_masks=effective_masks,
                observation_accounting=observation_accounting,
            )
        self._apply_learning_rate_schedule()
        batches = self._batches() if batches is None else list(batches)
        if effective_masks is None:
            actual = self.effective_observation_masks(batches)
            effective_masks = {
                case_id: {name: entry["mask"] for name, entry in value["fields"].items()}
                for case_id, value in actual.items()
            }
            if observation_accounting is None:
                observation_accounting = self.observation_accounting(
                    batches, actual=actual, common=None,
                    pairing_scope="independent_model_only",
                )
        air_total, lambda_pde, lambda_data = self._air_update(
            batches, effective_masks=effective_masks
        )
        contact_total = self.contact_update(
            batches, lambda_pde=lambda_pde, lambda_data=lambda_data
        )
        self.loop += 1
        air_weights, contact_weights = controlled_term_weights(
            self.term_plan,
            lambda_pde=lambda_pde,
            lambda_data=lambda_data,
            air_ic_weight=self.config.air_ic_weight,
            contact_ic_weight=self.config.contact_ic_weight,
        )
        effective_weights = _flat_effective_weights(
            air_weights, contact_weights
        )
        record = {
            "loop": self.loop,
            "physics_terms": self.config.physics_terms,
            "phase_weighting": "uniform",
            "term_plan": self.term_plan.as_dict(joint=self.config.joint_pde_paths == "separate"),
            "air_stage_update": self.last_air_update_status,
            "contact_stage_update": self.last_contact_update_status,
            "effective_weights": effective_weights,
            "term_contributions": {
                "air": dict(getattr(
                    air_total, "weighted_contributions",
                    {"pde": 0.0, "ic": 0.0, "interface": 0.0,
                     "right": 0.0, "data": 0.0},
                )),
                "contact": dict(getattr(
                    contact_total, "weighted_contributions",
                    {"pde": 0.0, "ic": 0.0, "interface": 0.0, "data": 0.0},
                )),
            },
            "lambda_pde": lambda_pde,
            "lambda_data": lambda_data,
            "observation_accounting": dict(observation_accounting or {}),
            "lr_schedule": self.config.lr_schedule,
            "min_learning_rate": float(self.config.min_learning_rate),
            "lr_decay_loops": int(self.config.lr_decay_loops),
            "gradient_clip": float(self.config.gradient_clip),
            "contact_learning_rate": float(
                self.opt_contact.param_groups[0]["lr"]
            ),
            "air_learning_rate": float(self.opt_air.param_groups[0]["lr"]),
            "air_loss": float(air_total.total.detach()),
            "contact_loss": float(contact_total.total.detach()),
            "air_parts": dict(air_total.parts),
            "contact_parts": dict(contact_total.parts),
            "air_gradient_metrics": self.last_air_gradient_metrics,
            "contact_gradient_metrics": self.last_contact_gradient_metrics,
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
            r0d, rsd, dsd = self._contact_inputs(case, batch.t_data)
            c_data = self.contact_net(
                batch.t_data.reshape(-1, 1), r0d, rsd, dsd,
                self._closures[case.case_id],
                time_input=case.time_input, create_graph=False,
            )
        c_data = _detach_contact(c_data)
        zeta, inside, outside = data_coordinates(
            radius=batch.radius_data, t=batch.t_data, contact=c_data, case=case
        )
        inside = inside.reshape(-1)
        with torch.no_grad():
            fields = self.air_net(
                zeta.detach(), batch.t_data.reshape(-1, 1), scales,
                time_input=case.time_input,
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
        return {
            "air_rmse": sum(components) / len(components) if components else None,
            "rho_rmse": rho_err, "u_rmse": u_err, "p_rmse": p_err,
            "n_rho": n_rho, "n_u": n_u, "n_p": n_p,
            "n_outside_domain": int(outside),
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
            violation = None
            cells_violation = None
            n_contact = 0
            if batch.t_contact.numel():
                with torch.enable_grad():
                    r0, rs, ds = self._contact_inputs(case, batch.t_contact)
                    c_fields = self.contact_net(
                        batch.t_contact.reshape(-1, 1), r0, rs, ds,
                        self._closures[case.case_id],
                        time_input=case.time_input, create_graph=False,
                    )
                c_fields = _detach_contact(c_fields)
                violation, n_contact = contact_violation_rmse(c_fields, batch, case)
                cells_violation, _ = contact_violation_cells_rmse(
                    c_fields, batch, case
                )
            available = [
                value for value in (air["air_rmse"], violation) if value is not None
            ]
            score = sum(available) if available else None
            per_case.append({
                "case_id": case.case_id,
                "evaluable": bool(available),
                **air,
                "contact_violation": violation,
                "contact_violation_cells": cells_violation,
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
                "is not evaluable"
            ),
            "cases": per_case,
        }

    def train(self, *, loops: int | None = None, resume_loop: int | None = None) -> dict[str, Any]:
        target = self.config.loops if loops is None else int(loops)
        if target < self.loop:
            raise TrainingError(f"target loops {target} is below current loop {self.loop}")
        records = []
        while self.loop < target:
            record = self.step()
            # Record the optimizers' actual learning rates: they are not the
            # config values after a resume or a CLI override.  ``learning_rate``
            # is retained for older tools and means the ContactNet value.
            rates = self.effective_learning_rates()
            record["learning_rate"] = rates["contact"]
            record["contact_learning_rate"] = rates["contact"]
            record["air_learning_rate"] = rates["air"]
            records.append(record)
            if self.on_loop is not None:
                self.on_loop(record)
            if self.config.log_every > 0 and self.loop % self.config.log_every == 0:
                parts = record.get("air_parts", {})
                print(
                    f"loop {self.loop:5d}  air={record['air_loss']:.6e}  "
                    f"contact={record['contact_loss']:.6e}  "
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
                if not verdict["evaluable"]:
                    print(
                        "  validation not evaluable: "
                        f"{verdict.get('reason') or 'no usable validation samples'}"
                    )
                else:
                    print("  validation monitoring updated (no scalar score)")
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
        )
        payload: dict[str, Any] = {"case_id": batch.case_id}
        for name in names:
            value = getattr(batch, name)
            payload[name] = (
                value.detach().cpu().numpy() if hasattr(value, "detach")
                else np.asarray(value)
            )
        reference = getattr(batch, "contact_reference", None)
        payload["contact_reference"] = (
            None if reference is None
            else torch.as_tensor(reference).detach().cpu().numpy()
        )
        for name in ("data_row_index", "contact_row_index"):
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
        payload = {
            "format": "spherical_blast_pinn.contact_air_checkpoint",
            "version": 7,
            "protocol": "controlled_fixed_physical_v4",
            "loop": self.loop,
            "stage_state": self.stage_state,
            "term_plan": self.term_plan.as_dict(joint=self.config.joint_pde_paths == "separate"),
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
        if payload.get("version") != 7:
            raise TrainingError(
                f"{path}: checkpoint version {payload.get('version')!r} is not "
                "supported. Controlled fixed-physical protocol requires version 7; "
                "legacy experiment checkpoints are rejected"
            )
        if "experiment" in payload and not self.is_experiment:
            raise TrainingError(
                f"{path}: this checkpoint belongs to a controlled experiment "
                "run; the default trainer refuses to adopt it"
            )
        saved_paths = payload.get("config", {}).get("joint_pde_paths", "shared")
        if saved_paths != self.config.joint_pde_paths:
            raise TrainingError(f"{path}: checkpoint joint_pde_paths does not match this run")
        saved_plan = payload.get("term_plan")
        if saved_plan is not None and saved_plan != self.term_plan.as_dict(joint=self.config.joint_pde_paths == "separate"):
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
        if saved_config.get("joint_air_ic_source", "observations") != self.config.joint_air_ic_source:
            raise TrainingError(
                f"{path}: checkpoint joint_air_ic_source differs from the current "
                "objective. Start a fresh run or use the original configuration."
            )
        if saved_config.get("joint_contact_physics", False) != self.config.joint_contact_physics:
            raise TrainingError(
                f"{path}: checkpoint joint_contact_physics differs from the "
                "current objective. Start a fresh run or use the original configuration."
            )
        for key in (
            "validation_holdout_fraction", "validation_data_points",
            "validation_contact_points", "n_schedule", "n_pde", "n_ic",
            "n_right", "n_data", "n_contact", "seed", "learning_rate",
            "min_learning_rate", "lr_decay_loops", "gradient_clip",
            "air_ic_weight", "contact_ic_weight",
        ):
            saved = saved_config.get(key)
            if saved is None:
                # Version-6 checkpoints created before optimizer scheduling was
                # configurable used a constant learning rate and no clipping.
                if key == "min_learning_rate":
                    saved = float(self.config.min_learning_rate)
                elif key == "lr_decay_loops":
                    saved = 0
                elif key == "gradient_clip":
                    saved = 0.0
                elif key in ("air_ic_weight", "contact_ic_weight"):
                    saved = 1.0
            current = getattr(self.config, key)
            if saved is None or float(saved) != float(current):
                raise TrainingError(
                    f"{path}: checkpoint {key}={saved!r} does not match the current "
                    f"{current!r}; the training/validation split or sampling changed"
                )
        saved = saved_config.get("lr_schedule", "constant")
        current = self.config.lr_schedule
        if str(saved) != str(current):
            raise TrainingError(
                f"{path}: checkpoint lr_schedule={saved!r} does not match the "
                f"current {current!r}; the optimizer schedule changed"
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
        # The time scale is a plain attribute, not a state_dict entry, so the
        # shape check alone cannot detect a 0.01 checkpoint resumed into a 1.0
        # network.  Check the model metadata before restoring anything.
        for key, module in (
            ("contact_net", self.contact_net), ("air_net", self.air_net),
        ):
            if not describe_matches(payload.get(f"{key}_describe"), module.describe()):
                raise TrainingError(
                    f"{path}: {key} model metadata (time_reference_s / architecture) "
                    "does not match the current network; refusing to resume"
                )
        self._check_state_dict(self.contact_net, payload["contact_net"], "contact_net")
        self._check_state_dict(self.air_net, payload["air_net"], "air_net")
        if self.field_statistics is not None and not torch.equal(
            payload["air_net"]["field_stats"].cpu(), self.air_net.field_stats.cpu()
        ):
            raise TrainingError(f"{path}: training field statistics mismatch")
        if self.time_statistics is not None:
            for key, net in (("contact_net", self.contact_net), ("air_net", self.air_net)):
                if not torch.equal(payload[key]["time_stats"].cpu(), net.time_stats.cpu()):
                    raise TrainingError(f"{path}: {key} training time statistics mismatch")
        self._check_optimizer(
            self.opt_contact, payload["opt_contact"], self.contact_net, "opt_contact"
        )
        self._check_optimizer(self.opt_air, payload["opt_air"], self.air_net, "opt_air")
        saved_validation = payload.get("validation", [])
        if [entry.get("case_id") for entry in saved_validation] != validation_ids:
            raise TrainingError(
                f"{path}: saved validation samples do not match the current validation cases"
            )
        restored_validation = [
            ValidationSample(
                case_id=str(entry["case_id"]),
                batch=move_case_batch(
                    self._batch_from_payload(entry["batch"]), self.device
                ),
            )
            for entry in saved_validation
        ]
        self.contact_net.load_state_dict(payload["contact_net"])
        self.air_net.load_state_dict(payload["air_net"])
        self.opt_contact.load_state_dict(payload["opt_contact"])
        self.opt_air.load_state_dict(payload["opt_air"])
        self.loop = int(payload["loop"])
        self.stage_state = str(payload.get("stage_state", "alternating"))
        history = payload.get("history", {})
        self.history = TrainingHistory(
            loops=list(history.get("loops", [])),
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
