"""Opt-in lockstep common-mask training for three controlled models.

Independent formal processes cannot know the other models' predicted domains
at the same loop.  This coordinator is the explicit in-process alternative:
it previews all three networks on identical candidate occurrences, intersects
their real per-variable effective masks, and updates all three with that fixed
common mask.  Formal independent-process metadata must not claim this scope.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


REQUIRED_MODES = ("ann", "no_pde", "full")


class PairingError(RuntimeError):
    """Three-model common-mask preparation or application failed."""


@dataclass
class PairedStep:
    batches: dict[str, list[tuple[Any, Any]]]
    common_mask: dict[str, dict[str, dict[str, Any]]]
    model_effective: dict[str, Any]
    accounting: dict[str, Any]


class PairedExperimentTrainer:
    """Coordinate one experiment condition's three trainers in one process."""

    def __init__(self, trainers: Mapping[str, Any]) -> None:
        if set(trainers) != set(REQUIRED_MODES):
            raise PairingError(
                f"strict pairing requires exactly {REQUIRED_MODES}, got "
                f"{sorted(trainers)}"
            )
        self.trainers = {mode: trainers[mode] for mode in REQUIRED_MODES}

    def preview(self) -> PairedStep:
        batches = {
            mode: self.trainers[mode]._batches()
            for mode in REQUIRED_MODES
        }
        reference = batches["ann"]
        for mode in ("no_pde", "full"):
            other = batches[mode]
            if len(other) != len(reference):
                raise PairingError("modes sampled a different number of cases")
            for (case_a, batch_a), (case_b, batch_b) in zip(reference, other):
                if case_a.case_id != case_b.case_id:
                    raise PairingError("modes sampled different case order")
                rows_a = np.asarray(batch_a.data_row_index, dtype=np.int64)
                rows_b = np.asarray(batch_b.data_row_index, dtype=np.int64)
                if not np.array_equal(rows_a, rows_b):
                    raise PairingError(
                        "modes did not sample the same original observation rows"
                    )
                if (
                    not np.array_equal(
                        batch_a.radius_data.detach().cpu().numpy(),
                        batch_b.radius_data.detach().cpu().numpy(),
                    )
                    or not np.array_equal(
                        batch_a.t_data.detach().cpu().numpy(),
                        batch_b.t_data.detach().cpu().numpy(),
                    )
                ):
                    raise PairingError(
                        "same row numbers have different observation condition values"
                    )
        actual = {
            mode: self.trainers[mode].effective_observation_masks(batches[mode])
            for mode in REQUIRED_MODES
        }
        common_by_case: dict[str, dict[str, Any]] = {}
        for case_index, (case, batch) in enumerate(reference):
            case_id = case.case_id
            rows = np.asarray(batch.data_row_index, dtype=np.int64)
            fields: dict[str, Any] = {}
            for name in ("rho", "u", "p"):
                masks = [
                    np.asarray(
                        actual[mode][case_id]["fields"][name]["mask"],
                        dtype=bool,
                    )
                    for mode in REQUIRED_MODES
                ]
                common = np.logical_and.reduce(masks)
                fields[name] = {
                    "mask": common,
                    **self.trainers["ann"]._row_summary(rows[common]),
                }
            common_by_case[case_id] = fields

        def compact(mode: str) -> Any:
            actual_mode = actual[mode]
            if len(reference) == 1:
                entry = actual_mode[reference[0][0].case_id]
                return {
                    name: {
                        key: value
                        for key, value in entry["fields"][name].items()
                        if key != "mask"
                    }
                    for name in ("rho", "u", "p")
                }
            return {
                case_id: {
                    name: {
                        key: value
                        for key, value in entry["fields"][name].items()
                        if key != "mask"
                    }
                    for name in ("rho", "u", "p")
                }
                for case_id, entry in actual_mode.items()
            }

        model_effective = {mode: compact(mode) for mode in REQUIRED_MODES}
        accounting = {}
        for mode in REQUIRED_MODES:
            accounting[mode] = self.trainers[mode].observation_accounting(
                batches[mode],
                actual=actual[mode],
                common={
                    case_id: {"fields": fields}
                    for case_id, fields in common_by_case.items()
                },
                pairing_scope="strict_lockstep_three_model_common_effective",
            )
        if len(reference) == 1:
            common_display = {
                name: {
                    key: value
                    for key, value in common_by_case[
                        reference[0][0].case_id
                    ][name].items()
                    if key != "mask"
                }
                for name in ("rho", "u", "p")
            }
        else:
            common_display = {
                case_id: {
                    name: {
                        key: value
                        for key, value in fields[name].items()
                        if key != "mask"
                    }
                    for name in ("rho", "u", "p")
                }
                for case_id, fields in common_by_case.items()
            }
        return PairedStep(
            batches=batches,
            common_mask={
                case_id: fields for case_id, fields in common_by_case.items()
            },
            model_effective={
                **model_effective,
                "common": common_display,
            },
            accounting=accounting,
        )

    def step(self) -> dict[str, dict[str, Any]]:
        preview = self.preview()
        records: dict[str, dict[str, Any]] = {}
        for mode in REQUIRED_MODES:
            masks = {
                case_id: {
                    name: fields[name]["mask"]
                    for name in ("rho", "u", "p")
                }
                for case_id, fields in preview.common_mask.items()
            }
            records[mode] = self.trainers[mode].step(
                batches=preview.batches[mode],
                effective_masks=masks,
                observation_accounting=preview.accounting[mode],
            )
        loops = {mode: self.trainers[mode].loop for mode in REQUIRED_MODES}
        if len(set(loops.values())) != 1:
            raise PairingError(f"paired trainers advanced unevenly: {loops}")
        return records


__all__ = ["PairedExperimentTrainer", "PairedStep", "PairingError"]
