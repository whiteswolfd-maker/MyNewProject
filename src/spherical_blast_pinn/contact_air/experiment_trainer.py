"""Trainer subclass for the controlled physics/data experiments.

It reuses :class:`AlternatingTrainer` unchanged for both persistent Adam
optimizers, the two-stage gradient isolation and the checkpoint machinery.  It
adds only:

* a fixed term plan (supervised / no_pde / full);
* fixed validation batches drawn from the split manifest (never resampled by
  the training seed);
* a fixed validation gate and score rule;
* an experiment identity block and the access tracker in the checkpoint.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .experiment_eval import (
    EvaluationSettings,
    aggregate_reports,
    evaluate_batch,
)
from .experiments import LabelAccessTracker, identity_matches
from .sampling import SamplingStreams
from .trainer import AlternatingTrainer, TermPlan, TrainingError, ValidationSample


class ExperimentTrainer(AlternatingTrainer):
    is_experiment = True

    def __init__(
        self,
        *,
        identity: Mapping[str, Any],
        initial_parameter_sha256: str,
        evaluation_settings: EvaluationSettings,
        access_tracker: LabelAccessTracker | None,
        term_plan: TermPlan,
        sampling_streams: SamplingStreams,
        fixed_validation: Sequence[ValidationSample],
        **kwargs: Any,
    ) -> None:
        self.identity = dict(identity)
        self.initial_parameter_sha256 = str(initial_parameter_sha256)
        self.evaluation_settings = evaluation_settings
        super().__init__(
            fixed_validation=fixed_validation,
            term_plan=term_plan,
            sampling_streams=sampling_streams,
            access_tracker=access_tracker,
            allow_zero_gradient_stage=True,
            **kwargs,
        )
        self.access_tracker = access_tracker
        self.validation_history: list[dict[str, Any]] = []
        self.last_validation_report: dict[str, Any] | None = None
        if int(self.config.n_pde) <= 0:
            raise TrainingError(
                "controlled experiment modes need n_pde > 0: the same collocation "
                "set carries the contact initial condition (and, in mode B, the "
                "interface constraint).  Setting n_pde=0 would silently delete "
                "common constraints when the PDE term is disabled."
            )

    # -- evaluation ------------------------------------------------------
    def evaluate(self) -> dict[str, Any]:
        reports: list[dict[str, Any]] = []
        for sample in self._validation:
            case = next(
                (value for value in self.validation_cases
                 if value.case_id == sample.case_id),
                None,
            )
            if case is None:
                raise TrainingError(
                    f"validation sample {sample.case_id!r} has no case object"
                )
            shock_fn = None
            if self.shock_net is not None:
                shock_fn = (
                    lambda t, _case=case: self._shock_fields(
                        _case, t, detach_parameters=True
                    )
                )
            report = evaluate_batch(
                case, sample.batch, self.contact_net, self.air_net,
                settings=self.evaluation_settings,
                include_pde=False,
                shock_fn=shock_fn,
                time_input=self._time_input(case),
            )
            # Per-row arrays are for the independent test report; the
            # validation loop only needs aggregates and must stay JSON-clean.
            report.pop("_per_row", None)
            reports.append(report)
        aggregate = aggregate_reports(reports, self.evaluation_settings)
        self.last_validation_report = aggregate
        # ``score`` is None below the coverage gate, so the base training loop
        # cannot save best.pt for an unqualified model.
        return {
            "score": aggregate["score"],
            "evaluable": aggregate["evaluable"],
            "qualified": aggregate["qualified"],
            "reason": aggregate["reason"],
            "gate": aggregate.get("gate"),
            "settings": self.evaluation_settings.as_dict(),
            "cases": reports,
        }

    # -- checkpoint identity --------------------------------------------
    def _checkpoint_extra_payload(self) -> dict[str, Any]:
        return {
            "experiment": dict(self.identity),
            "initial_parameter_sha256": self.initial_parameter_sha256,
            "access_tracker": (
                None if self.access_tracker is None
                else self.access_tracker.state_dict()
            ),
        }

    def _validate_checkpoint_extra(self, payload: Mapping[str, Any]) -> None:
        saved = payload.get("experiment")
        if not isinstance(saved, Mapping):
            raise TrainingError(
                "checkpoint has no experiment identity block; it cannot resume "
                "a controlled experiment (old full-label weights are rejected)"
            )
        matched, problems = identity_matches(saved, self.identity)
        if not matched:
            raise TrainingError(
                "checkpoint experiment identity does not match this run: "
                + "; ".join(problems[:6])
            )
        saved_init = payload.get("initial_parameter_sha256")
        if str(saved_init) != str(self.initial_parameter_sha256):
            raise TrainingError(
                "checkpoint initial-parameter fingerprint does not match the "
                "freshly initialised networks; resume would not continue the "
                "same experiment"
            )
        tracker = payload.get("access_tracker")
        if self.access_tracker is not None:
            if not isinstance(tracker, Mapping):
                raise TrainingError(
                    "checkpoint has no label access tracker state"
                )
            if int(tracker.get("n_observation_rows", -1)) != (
                self.access_tracker.n_observation_rows
            ) or int(tracker.get("n_contact_frames", -1)) != (
                self.access_tracker.n_contact_frames
            ):
                raise TrainingError(
                    "checkpoint label access tracker shape does not match the "
                    "current data"
                )

    def _restore_checkpoint_extra(self, payload: Mapping[str, Any]) -> None:
        tracker = payload.get("access_tracker")
        if self.access_tracker is not None and isinstance(tracker, Mapping):
            self.access_tracker.load_state_dict(tracker)


__all__ = ["ExperimentTrainer"]
