"""Versioned, reproducible split manifests and controlled-experiment plumbing.

This module implements the data-side machinery for the ANN / no-PDE / full
comparison.  It does **not** create a second physical model:

* the shock trajectory, initial conditions, right-boundary state and the three
  PDE residuals stay exactly the sources already used by the trainer;
* a split manifest only decides which existing observation rows and contact
  labels are allowed into the training pool, which are fixed validation rows
  and which are the reserved test set;
* the physical solve interval ``[t0, t_end]`` and the given ``R_s`` trajectory
  are never shortened by label restriction.  Pools are built on
  :class:`CaseData` copies; ``subset_frames`` is deliberately not used because
  it recomputes ``t_end``.

Stable identifiers are cache-global, not subset-local:

``frame``
    ``<case_id>:frame:<raw_index>:<raw_time_s>``
``observation``
    ``<case_id>:obs:<global_cache_row>`` where the cache SHA-256 identifies the
    row table.  Every pool stores these cache-global rows.
``contact``
    ``<case_id>:contact:<raw_index>:<raw_time_s>``.

The manifest itself is one compressed ``.npz`` (a JSON ``metadata`` member plus
index arrays) and a human-readable ``.json`` sidecar.  Its digest is computed
from the split-defining metadata and array bytes, **not** from the ZIP
timestamps, so regenerating the same split yields the same digest.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from decimal import Decimal, ROUND_HALF_UP
import subprocess
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:  # pragma: no cover
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .data import AirObservationStore, CaseData
from .geometry import ContactIntervalTable
from .sampling import CaseBatch


MANIFEST_FORMAT = "spherical_blast_pinn.contact_air_split_manifest"
MANIFEST_VERSION = 3
IDENTITY_SCHEMA_VERSION = 2
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_CODES = {"train": 0, "validation": 1, "test": 2}


class ExperimentError(RuntimeError):
    """A split, manifest, identity or experiment request is inconsistent."""


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------
def canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str,
        ensure_ascii=False,
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path | str | None) -> str | None:
    if path is None:
        return None
    target = Path(path)
    if not target.is_file():
        return None
    hasher = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def array_digest(*arrays: np.ndarray) -> str:
    hasher = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(np.asarray(array))
        hasher.update(value.dtype.str.encode("ascii"))
        hasher.update(str(value.shape).encode("ascii"))
        hasher.update(value.tobytes())
    return hasher.hexdigest()


def code_fingerprint(root: Path | str) -> dict[str, Any]:
    """Record the actual code state.

    In a git clone this is the commit plus a hash of the working-tree diff.  In
    a non-git working copy (the current tree) it is a content hash over
    ``src/spherical_blast_pinn/**/*.py``.  The value is recorded in every
    manifest and run, so "which code produced this result" is never a guess.
    """
    repo = Path(root)
    try:
        probe = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        probe = None
    if probe is not None and probe.returncode == 0 and probe.stdout.strip() == "true":
        def git(*args: str) -> str:
            result = subprocess.run(
                ["git", "-C", str(repo), *args],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode != 0:
                raise ExperimentError(
                    f"git {' '.join(args)} failed: {result.stderr.strip()}"
                )
            return result.stdout

        head = git("rev-parse", "HEAD").strip()
        branch = git("rev-parse", "--abbrev-ref", "HEAD").strip()
        status = git("status", "--porcelain")
        diff = git("diff", "HEAD")
        return {
            "vcs": "git",
            "head": head,
            "branch": branch,
            "dirty": bool(status.strip()),
            "status_sha256": sha256_text(status),
            "diff_sha256": sha256_text(diff),
        }
    sources = sorted(
        path for path in (repo / "src" / "spherical_blast_pinn").rglob("*.py")
        if path.is_file()
    )
    hasher = hashlib.sha256()
    for path in sources:
        relative = path.relative_to(repo).as_posix()
        hasher.update(relative.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return {
        "vcs": "none",
        "source_tree_sha256": hasher.hexdigest(),
        "n_source_files": len(sources),
        "note": (
            "working tree is not a git repository; the hash covers the current "
            "spherical_blast_pinn Python sources"
        ),
    }


def parameter_fingerprint(networks: Mapping[str, Any]) -> str:
    """SHA-256 over every named parameter tensor of the supplied networks."""
    hasher = hashlib.sha256()
    for name in sorted(networks):
        state = networks[name].state_dict()
        for key in sorted(state):
            value = state[key].detach().cpu().numpy()
            hasher.update(name.encode("utf-8"))
            hasher.update(key.encode("utf-8"))
            hasher.update(value.dtype.str.encode("ascii"))
            hasher.update(str(value.shape).encode("ascii"))
            hasher.update(np.ascontiguousarray(value).tobytes())
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def budget_key(fraction: float) -> str:
    return f"{float(fraction):.2f}"


def budget_tag(fraction: float) -> str:
    return f"air{int(round(float(fraction) * 100)):03d}"


@dataclass(frozen=True)
class SplitSettings:
    split_seed: int
    subset_seed: int
    validation_seed: int
    test_seed: int
    diagnostic_seed: int
    block_frames: int = 10
    n_strata: int = 3
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    budgets: tuple[float, ...] = (0.10, 0.50, 1.00)
    validation_max_points_per_case: int = 8192
    test_max_points_per_case: int = 16384
    min_candidate_frames: int = 9
    gap_zeta_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for name in (
            "split_seed", "subset_seed", "validation_seed", "test_seed",
            "diagnostic_seed",
        ):
            if int(getattr(self, name)) < 0:
                raise ExperimentError(f"{name} must be non-negative")
        if int(self.block_frames) < 1:
            raise ExperimentError("block_frames must be at least 1")
        if int(self.n_strata) < 1:
            raise ExperimentError("n_strata must be at least 1")
        fractions = (
            float(self.train_fraction), float(self.validation_fraction),
            float(self.test_fraction),
        )
        if any(not math.isfinite(value) or value < 0.0 for value in fractions):
            raise ExperimentError("split fractions must be finite and non-negative")
        if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1.0e-9):
            raise ExperimentError(
                f"split fractions must sum to 1, got {fractions!r}"
            )
        if self.train_fraction <= 0.0:
            raise ExperimentError("the training fraction must be positive")
        if self.validation_fraction <= 0.0 or self.test_fraction <= 0.0:
            raise ExperimentError(
                "validation and test fractions must be positive; this experiment "
                "requires both fixed held-out sets"
            )
        budgets = tuple(float(value) for value in self.budgets)
        if not budgets or any(not (0.0 < value <= 1.0) for value in budgets):
            raise ExperimentError("budgets must lie in (0, 1]")
        if len(set(budget_key(value) for value in budgets)) != len(budgets):
            raise ExperimentError("budgets must be unique at two decimals")
        if any(float(budget_key(value)) != value for value in budgets):
            raise ExperimentError("budgets must be representable at two decimals")
        if 1.0 not in budgets:
            raise ExperimentError("the budget list must include 1.00")
        if tuple(sorted(budgets)) != budgets:
            raise ExperimentError("budgets must be sorted ascending")
        if int(self.validation_max_points_per_case) < 0:
            raise ExperimentError("validation_max_points_per_case must be non-negative")
        if int(self.test_max_points_per_case) < 0:
            raise ExperimentError("test_max_points_per_case must be non-negative")
        if int(self.min_candidate_frames) < int(self.n_strata):
            raise ExperimentError(
                "min_candidate_frames must be at least n_strata"
            )
        if self.gap_zeta_range is not None:
            bounds = self.gap_zeta_range
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ExperimentError("gap.zeta_range requires two endpoints")
            try:
                lo, hi = map(float, bounds)
            except (TypeError, ValueError) as exc:
                raise ExperimentError("invalid gap.zeta_range") from exc
            if not 0 < lo < hi < 1:
                raise ExperimentError("gap.zeta_range must satisfy 0 < a < b < 1")
            object.__setattr__(self, "gap_zeta_range", (lo, hi))

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "SplitSettings":
        payload = dict(payload or {})
        fractions = dict(payload.get("fractions", {}) or {})
        gap = payload.get("gap", {}) or {}
        if "sensor_count" in payload or {"radius_range_m", "radius_quantile_range"} & gap.keys():
            raise ExperimentError("retired sampling configuration; use per-frame budgets and gap.zeta_range")
        gap_range = gap.get("zeta_range") if gap.get("enabled", False) else None
        if gap.get("enabled", False) and gap_range is None:
            raise ExperimentError("gap.enabled=true requires gap.zeta_range")
        return cls(
            split_seed=int(payload.get("split_seed", 20261201)),
            subset_seed=int(payload.get("subset_seed", 20261202)),
            validation_seed=int(payload.get("validation_seed", 20261203)),
            test_seed=int(payload.get("test_seed", 20261204)),
            diagnostic_seed=int(payload.get("diagnostic_seed", 20261205)),
            block_frames=int(payload.get("block_frames", 10)),
            n_strata=int(payload.get("n_strata", 3)),
            train_fraction=float(fractions.get("train", 0.70)),
            validation_fraction=float(fractions.get("validation", 0.15)),
            test_fraction=float(fractions.get("test", 0.15)),
            budgets=tuple(
                float(value) for value in payload.get(
                    "budgets", (0.10, 0.50, 1.00)
                )
            ),
            validation_max_points_per_case=int(
                payload.get("validation_max_points_per_case", 8192)
            ),
            test_max_points_per_case=int(
                payload.get("test_max_points_per_case", 16384)
            ),
            min_candidate_frames=int(payload.get("min_candidate_frames", 9)),
            gap_zeta_range=gap_range,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "split_seed": self.split_seed,
            "subset_seed": self.subset_seed,
            "validation_seed": self.validation_seed,
            "test_seed": self.test_seed,
            "diagnostic_seed": self.diagnostic_seed,
            "block_frames": self.block_frames,
            "n_strata": self.n_strata,
            "fractions": {
                "train": self.train_fraction,
                "validation": self.validation_fraction,
                "test": self.test_fraction,
            },
            "budgets": [budget_key(value) for value in self.budgets],
            "validation_max_points_per_case": self.validation_max_points_per_case,
            "test_max_points_per_case": self.test_max_points_per_case,
            "min_candidate_frames": self.min_candidate_frames,
            "gap": {
                "enabled": self.gap_zeta_range is not None,
                "zeta_range": list(self.gap_zeta_range) if self.gap_zeta_range else None,
            },
            "algorithm": (
                "contiguous frame blocks assigned to train/validation/test in "
                "three equal-count time strata; block assignment shuffled with "
                "split_seed; the first block is forced to train so the t0 "
                "initial-condition frame is never a held-out test label"
            ),
            "budget_sampling": "per_frame_nested_zeta",
            "coordinate": "(radius - contact.up) / (observed Rs - contact.up), split only",
            "rounding": "max(1, floor(fraction * valid_rows_in_frame + 0.5))",
            "stable_id_definitions": {
                "frame": "<case_id>:frame:<raw_index>:<raw_time_s>",
                "observation": (
                    "<case_id>:obs:<global_cache_row>; the cache SHA-256 "
                    "identifies the row table, so this is never a subset-local index"
                ),
                "contact": "<case_id>:contact:<raw_index>:<raw_time_s>",
            },
        }


# ---------------------------------------------------------------------------
# Frame candidates, block split and pools
# ---------------------------------------------------------------------------
def _tolerance(value: float) -> float:
    return 1.0e-15 * max(1.0, abs(float(value)))


def candidate_frames(case: CaseData) -> np.ndarray:
    """Frames in the solve range that can carry any supervision.

    A frame is a candidate when it has an air observation row or a valid
    contact interval on a frame where the shock has a slope.  Frames outside
    ``[t0, t_end]`` are excluded; they are before event alignment or beyond the
    continuous shock segment.
    """
    times = np.asarray(case.contact.times, dtype=np.float64)
    n = times.size
    has_observation = np.zeros(n, dtype=bool)
    if case.observations.size:
        has_observation[np.asarray(case.observations.frame_index, np.int64)] = True
    lo = float(case.t0) - _tolerance(case.t0)
    hi = float(case.t_end) + _tolerance(case.t_end)
    in_range = (times >= lo) & (times <= hi)
    contact_ok = np.asarray(case.contact.valid, bool) & np.asarray(
        [case.shock.has_slope(float(t)) for t in times], dtype=bool
    )
    return np.flatnonzero(in_range & (has_observation | contact_ok))


def _allocate_counts(
    total: int, sizes: Sequence[int], *, ensure_one: bool = True,
) -> list[int]:
    """Deterministic largest-remainder allocation with at least one per stratum."""
    sizes = [int(value) for value in sizes]
    count = len(sizes)
    if total < 0:
        raise ExperimentError("cannot allocate a negative count")
    if total == 0:
        return [0] * count
    if total > sum(sizes):
        raise ExperimentError(
            f"cannot allocate {total} blocks into strata with sizes {sizes}"
        )
    allocation = [0] * count
    remaining = int(total)
    order = sorted(range(count), key=lambda i: (-sizes[i], i))
    if ensure_one and remaining >= count:
        for index in order:
            if sizes[index] > 0 and remaining > 0:
                allocation[index] = 1
                remaining -= 1
    if remaining:
        spare = [sizes[i] - allocation[i] for i in range(count)]
        active = [i for i in range(count) if spare[i] > 0]
        if not active:
            raise ExperimentError("no stratum has spare capacity for the allocation")
        weights = {i: max(sizes[i], 1) for i in active}
        raw = {
            i: remaining * weights[i] / sum(weights[i] for i in active)
            for i in active
        }
        base = {i: int(math.floor(raw[i])) for i in active}
        for i in active:
            base[i] = min(base[i], spare[i])
            allocation[i] += base[i]
            remaining -= base[i]
        leftovers = sorted(
            (i for i in active if spare[i] > allocation[i]),
            key=lambda i: (-(raw[i] - math.floor(raw[i])), -sizes[i], i),
        )
        while remaining > 0:
            progressed = False
            for i in leftovers:
                if remaining <= 0:
                    break
                if allocation[i] < sizes[i]:
                    allocation[i] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                raise ExperimentError(
                    f"could not allocate {total} blocks into strata {sizes}"
                )
    return allocation


def build_frame_split(
    frames: np.ndarray,
    settings: SplitSettings,
    *,
    n_frames: int | None = None,
) -> dict[str, Any]:
    """Assign contiguous candidate-frame blocks to train/validation/test."""
    frames = np.asarray(frames, dtype=np.int64)
    if frames.size < int(settings.min_candidate_frames):
        raise ExperimentError(
            f"only {frames.size} candidate frame(s); the split needs at least "
            f"{settings.min_candidate_frames} to form time blocks and held-out sets"
        )
    if np.any(np.diff(frames) <= 0):
        raise ExperimentError("candidate frames must be strictly increasing")
    total_frames = int(n_frames if n_frames is not None else frames.max() + 1)
    blocks = [
        frames[index:index + int(settings.block_frames)]
        for index in range(0, frames.size, int(settings.block_frames))
    ]
    n_blocks = len(blocks)
    if n_blocks < int(settings.n_strata):
        raise ExperimentError(
            f"{n_blocks} block(s) cannot fill {settings.n_strata} time strata"
        )
    strata = [
        min(int(settings.n_strata) - 1, index * int(settings.n_strata) // n_blocks)
        for index in range(n_blocks)
    ]
    sizes = [
        sum(1 for value in strata if value == stratum)
        for stratum in range(int(settings.n_strata))
    ]
    n_validation = int(math.floor(
        float(settings.validation_fraction) * n_blocks + 0.5
    ))
    n_test = int(math.floor(float(settings.test_fraction) * n_blocks + 0.5))
    if n_validation < 1 or n_test < 1:
        raise ExperimentError(
            "the frame split produced an empty validation or test block set; "
            "increase the fraction or provide more candidate frames"
        )
    if n_validation + n_test >= n_blocks:
        raise ExperimentError(
            "the split left no training blocks; reduce the held-out fractions"
        )
    validation_alloc = _allocate_counts(n_validation, sizes)
    test_alloc = _allocate_counts(n_test, sizes)
    train_alloc = [
        sizes[index] - validation_alloc[index] - test_alloc[index]
        for index in range(len(sizes))
    ]
    if any(value < 0 for value in train_alloc):
        raise ExperimentError("the stratified allocation overfilled a stratum")
    if sum(train_alloc) < 1:
        raise ExperimentError("the split left no training frames")
    assignment = np.full(n_blocks, -1, dtype=np.int8)
    for stratum in range(int(settings.n_strata)):
        indices = [i for i, value in enumerate(strata) if value == stratum]
        if not indices:
            continue
        rng = np.random.default_rng(int(settings.split_seed) + 1009 * (stratum + 1))
        order = [indices[i] for i in rng.permutation(len(indices))]
        position = 0
        for block in order[:validation_alloc[stratum]]:
            assignment[block] = SPLIT_CODES["validation"]
        position += validation_alloc[stratum]
        for block in order[position:position + test_alloc[stratum]]:
            assignment[block] = SPLIT_CODES["test"]
        position += test_alloc[stratum]
        for block in order[position:]:
            assignment[block] = SPLIT_CODES["train"]
    # The t0/initial-condition frame is the first candidate frame.  It is
    # forced into train so the measured initial frame can never masquerade as a
    # held-out test label.
    if assignment[0] != SPLIT_CODES["train"]:
        same_stratum = [
            index for index, value in enumerate(strata)
            if value == strata[0] and assignment[index] == SPLIT_CODES["train"]
        ]
        elsewhere = [
            index for index in range(n_blocks)
            if assignment[index] == SPLIT_CODES["train"]
        ]
        swap_with = (same_stratum or elsewhere)
        if not swap_with:
            raise ExperimentError("the initial frame block is not assigned to train")
        assignment[0], assignment[swap_with[0]] = (
            assignment[swap_with[0]], assignment[0]
        )
    frame_split = np.full(total_frames, -1, dtype=np.int8)
    frame_stratum = np.full(total_frames, -1, dtype=np.int8)
    block_records: list[dict[str, Any]] = []
    for index, block in enumerate(blocks):
        code = int(assignment[index])
        frame_split[block] = code
        frame_stratum[block] = int(strata[index])
        block_records.append({
            "block": int(index),
            "stratum": int(strata[index]),
            "split": SPLIT_NAMES[code],
            "first_frame": int(block[0]),
            "last_frame": int(block[-1]),
            "n_frames": int(block.size),
        })
    counts = {
        name: int(np.count_nonzero(assignment == code))
        for name, code in SPLIT_CODES.items()
    }
    frame_counts = {
        name: int(np.count_nonzero(frame_split == code))
        for name, code in SPLIT_CODES.items()
    }
    if counts["train"] < 1 or counts["validation"] < 1 or counts["test"] < 1:
        raise ExperimentError(f"empty split block set: {counts!r}")
    strata_summary = []
    for stratum in range(int(settings.n_strata)):
        stratum_blocks = [
            record for record in block_records if record["stratum"] == stratum
        ]
        strata_summary.append({
            "stratum": int(stratum),
            "blocks": len(stratum_blocks),
            "train": sum(r["split"] == "train" for r in stratum_blocks),
            "validation": sum(r["split"] == "validation" for r in stratum_blocks),
            "test": sum(r["split"] == "test" for r in stratum_blocks),
            "frame_range": (
                None if not stratum_blocks else [
                    stratum_blocks[0]["first_frame"],
                    stratum_blocks[-1]["last_frame"],
                ]
            ),
        })
    return {
        "frame_split": frame_split,
        "frame_stratum": frame_stratum,
        "blocks": block_records,
        "block_counts": counts,
        "frame_counts": frame_counts,
        "strata": strata_summary,
        "fractions_actual": {
            name: (counts[name] / float(n_blocks)) for name in SPLIT_CODES
        },
        "candidate_frames": frames,
        "n_blocks": int(n_blocks),
    }


def _field_masks(store: AirObservationStore) -> dict[str, np.ndarray]:
    return {
        "rho": np.asarray(store.valid_density, bool),
        "u": np.asarray(store.valid_velocity, bool),
        "p": np.asarray(store.valid_pressure, bool),
    }


def _valid_any(store: AirObservationStore) -> np.ndarray:
    return (
        np.asarray(store.valid_density, bool)
        | np.asarray(store.valid_velocity, bool)
        | np.asarray(store.valid_pressure, bool)
    )


def _field_counts(store: AirObservationStore, rows: np.ndarray) -> dict[str, int]:
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        return {"rho": 0, "u": 0, "p": 0}
    return {
        name: int(np.count_nonzero(mask[rows]))
        for name, mask in _field_masks(store).items()
    }


def _unique_frames(store: AirObservationStore, rows: np.ndarray) -> int:
    if np.asarray(rows).size == 0:
        return 0
    return int(np.unique(np.asarray(store.frame_index)[np.asarray(rows, np.int64)]).size)


def _stratified_eval_rows(
    rows: np.ndarray,
    frame_index: np.ndarray,
    cap: int,
    seed: int,
) -> np.ndarray:
    """Fixed, frame-stratified evaluation subset (pre-declared, seed-fixed)."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        return rows
    if int(cap) <= 0 or rows.size <= int(cap):
        return np.sort(rows)
    frames = np.unique(np.asarray(frame_index)[rows])
    grouped = {
        int(frame): np.sort(rows[np.asarray(frame_index)[rows] == frame])
        for frame in frames
    }
    rng = np.random.default_rng(int(seed))
    if int(cap) < frames.size:
        chosen_frames = frames[: int(cap)]
        picks = [
            int(grouped[int(frame)][
                int(rng.integers(0, grouped[int(frame)].size))
            ])
            for frame in chosen_frames
        ]
        return np.sort(np.asarray(picks, dtype=np.int64))
    sizes = np.asarray([grouped[int(frame)].size for frame in frames], dtype=np.int64)
    base = np.maximum(
        1, np.floor(int(cap) * sizes / float(sizes.sum())).astype(np.int64)
    )
    # Distribute the remainder by largest fractional part, respecting caps.
    fractional = int(cap) * sizes / float(sizes.sum()) - np.floor(
        int(cap) * sizes / float(sizes.sum())
    )
    remaining = int(cap) - int(base.sum())
    order = sorted(
        range(frames.size), key=lambda i: (-fractional[i], -int(sizes[i]), i)
    )
    if remaining > 0:
        for index in order:
            if remaining <= 0:
                break
            if base[index] < sizes[index]:
                base[index] += 1
                remaining -= 1
    if remaining < 0:
        for index in reversed(order):
            while remaining < 0 and base[index] > 1:
                base[index] -= 1
                remaining += 1
    if remaining != 0:
        # caps made the exact request impossible; report the reduced effective cap
        pass
    picks: list[np.ndarray] = []
    for position, frame in enumerate(frames):
        take = int(min(base[position], grouped[int(frame)].size))
        order_rows = rng.permutation(grouped[int(frame)])
        picks.append(order_rows[:take])
    return np.sort(np.concatenate(picks).astype(np.int64))


def _frame_count(fraction: float, total: int) -> int:
    """Round the retained count half up, always relative to the full frame."""
    return max(1, int((Decimal(str(fraction)) * total).to_integral_value(rounding=ROUND_HALF_UP)))


def _relative_positions(case: CaseData, rows: np.ndarray) -> np.ndarray:
    """Fixed mask coordinates from cache geometry, never from learned radii.

    These are the boundaries used by data.py to admit pure-air cells. They
    describe the sampling mask only. Training/evaluation still use physical
    radii and each model's predicted geometry.
    """
    frames = np.asarray(case.observations.frame_index)[rows]
    used = np.unique(frames)
    left = np.asarray(case.contact.up, dtype=np.float64)
    right = np.full(left.size, np.nan)
    for frame in used:
        right[frame] = case.shock.position(float(case.contact.times[frame]))
    if not np.all(case.contact.valid[used] & (right[used] > left[used])):
        raise ExperimentError("invalid moving-domain bounds for air observations")
    zeta = (case.observations.radius[rows] - left[frames]) / (right[frames] - left[frames])
    if not np.all(np.isfinite(zeta) & (zeta >= -1e-10) & (zeta <= 1 + 1e-10)):
        raise ExperimentError("observation outside the reference moving domain")
    return zeta


def _spread_indices(zeta: np.ndarray, count: int) -> np.ndarray:
    """Nearest original rows to equal-width bin centres, in increasing order.

    Reserve enough rows for later targets even on irregular grids. Ties go
    to the left. No interpolation or duplicated rows.
    """
    if count == zeta.size:
        return np.arange(count)
    rank = np.arange(count)
    targets = (rank + 0.5) / count
    right = np.searchsorted(zeta, targets).clip(0, zeta.size - 1)
    left = np.maximum(0, right - 1)
    nearest = np.where(abs(zeta[left] - targets) <= abs(zeta[right] - targets), left, right)
    offsets = np.clip(nearest - rank, 0, zeta.size - count)
    return rank + np.maximum.accumulate(offsets)


def _frame_budgets(case, candidate, zeta, settings):
    if not candidate.size:
        raise ExperimentError("empty air training pool")
    frames = case.observations.frame_index[candidate]
    order = np.lexsort((candidate, zeta[candidate], frames))
    groups = np.split(candidate[order], np.flatnonzero(np.diff(frames[order])) + 1)
    tiers = {budget_key(value): [] for value in settings.budgets}
    for frame_rows in groups:
        selected = frame_rows
        for value in reversed(settings.budgets):
            count = _frame_count(value, frame_rows.size)
            if count < selected.size:
                selected = selected[_spread_indices(zeta[selected], count)]
            tiers[budget_key(value)].append(selected)
    return {key: np.sort(np.concatenate(parts)) for key, parts in tiers.items()}


def build_label_pools(
    case: CaseData,
    frame_split: np.ndarray,
    settings: SplitSettings,
) -> dict[str, np.ndarray]:
    """Air budgets, held-out rows and contact indices for one case."""
    store = case.observations
    n_obs = int(store.size)
    n_frames = int(case.contact.times.size)
    frame_split = np.asarray(frame_split, dtype=np.int8)
    if frame_split.size != n_frames:
        raise ExperimentError(
            f"case {case.case_id!r}: frame split has {frame_split.size} entries, "
            f"the contact/frame table has {n_frames}"
        )
    obs_frame = np.asarray(store.frame_index, dtype=np.int64)
    if obs_frame.size and (obs_frame.min() < 0 or obs_frame.max() >= n_frames):
        raise ExperimentError("observation frame indices are out of range")
    obs_time = np.asarray(store.time, dtype=np.float64)
    obs_radius = np.asarray(store.radius, dtype=np.float64)
    t0 = float(case.t0)
    t_end = float(case.t_end)
    tol = _tolerance(t0)
    initial = np.abs(obs_time - t0) <= tol
    valid_any = _valid_any(store)

    def frame_mask(name: str) -> np.ndarray:
        code = SPLIT_CODES[name]
        return frame_split[obs_frame] == code

    in_range = (obs_time >= t0 - tol) & (obs_time <= t_end + tol)
    train_mask = frame_mask("train") & in_range & ~initial
    candidate = np.flatnonzero(valid_any & train_mask)
    common_initial = np.flatnonzero(initial & in_range)

    def split_rows(name: str) -> np.ndarray:
        return np.flatnonzero(valid_any & frame_mask(name) & ~initial & in_range)

    validation_rows_raw = split_rows("validation")
    test_rows = split_rows("test")
    eligible = np.flatnonzero(valid_any & in_range)
    zeta = np.full(n_obs, np.nan)
    zeta[eligible] = _relative_positions(case, eligible)
    gap_zeta_range = settings.gap_zeta_range
    validation_rows_in_gap = np.zeros(0, dtype=np.int64)
    in_gap_all = None
    if gap_zeta_range is not None:
        lo, hi = gap_zeta_range
        # Subtraction of nearly equal radii can round a boundary point
        # a few ulps outside a closed interval. Tolerance is in zeta units.
        in_gap_all = (zeta >= lo - 1e-12) & (zeta <= hi + 1e-12)
        validation_rows_in_gap = validation_rows_raw[
            in_gap_all[validation_rows_raw]
        ]
        validation_rows = validation_rows_raw[
            ~in_gap_all[validation_rows_raw]
        ]
        if validation_rows.size == 0:
            raise ExperimentError(
                "the gap leaves no air validation rows outside the gap"
            )
    else:
        validation_rows = validation_rows_raw
    budget_rows = _frame_budgets(case, candidate, zeta, settings)
    keys = list(budget_rows)

    validation_eval = _stratified_eval_rows(
        validation_rows, obs_frame, int(settings.validation_max_points_per_case),
        int(settings.validation_seed),
    )
    if validation_eval.size == 0:
        raise ExperimentError(
            "no fixed validation evaluation point remains after gap exclusion"
        )
    # Select one canonical stratified test set before partitioning a spatial
    # gap.  The non-gap A/B/C manifest and the gap manifest therefore expose
    # exactly the same full-test row set; the gap only partitions those rows
    # into inside/outside.  This prevents misleading cross-run comparisons
    # caused by two independent stratified samples of the same test pool.
    base_test_eval = _stratified_eval_rows(
        test_rows, obs_frame, int(settings.test_max_points_per_case),
        int(settings.test_seed),
    )
    gap_test_rows = np.zeros(0, dtype=np.int64)
    gap_outside_test_rows = np.zeros(0, dtype=np.int64)
    gap_train_rows = np.zeros(0, dtype=np.int64)
    gap_removed_train_rows = np.zeros(0, dtype=np.int64)
    if gap_zeta_range is None:
        test_eval = base_test_eval
    else:
        if in_gap_all is None:
            raise ExperimentError("internal spatial gap mask was not constructed")
        gap_test_rows = np.asarray(
            base_test_eval[in_gap_all[base_test_eval]], dtype=np.int64
        )
        gap_outside_test_rows = np.asarray(
            base_test_eval[~in_gap_all[base_test_eval]], dtype=np.int64
        )
        if gap_test_rows.size == 0 or gap_outside_test_rows.size == 0:
            raise ExperimentError(
                "the canonical fixed test set leaves an empty inside or outside "
                "gap partition; increase the test budget or move the gap"
            )
        test_eval = base_test_eval
        full_key = budget_key(1.0)
        if full_key not in budget_rows:
            raise ExperimentError("spatial gap requires a 100% per-frame budget")
        full_rows = budget_rows[full_key]
        full_inside = in_gap_all[full_rows]
        gap_removed_train_rows = np.asarray(
            full_rows[full_inside], dtype=np.int64
        )
        gap_train_rows = np.asarray(
            full_rows[~full_inside], dtype=np.int64
        )
        if gap_removed_train_rows.size == 0 or gap_train_rows.size == 0:
            raise ExperimentError(
                "the requested relative gap removes no training rows or all training rows"
            )

    contact_valid = np.asarray(case.contact.valid, bool)
    contact_times = np.asarray(case.contact.times, dtype=np.float64)
    # A contact label is only usable where the given shock trajectory has a
    # slope: the contact network is parameterised by R_s at that time and the
    # evaluator needs R_c <= R_s there.  Frames without a continuous R_s
    # segment are excluded from every contact split, not silently evaluated.
    contact_usable = contact_valid & np.asarray(
        [case.shock.has_slope(float(time)) for time in contact_times], dtype=bool
    )
    contact_initial = np.flatnonzero(
        contact_usable & (np.abs(contact_times - t0) <= tol)
    )
    contact_train = np.flatnonzero(
        contact_usable & (frame_split == SPLIT_CODES["train"])
    )
    contact_validation = np.flatnonzero(
        contact_usable & (frame_split == SPLIT_CODES["validation"])
    )
    contact_test = np.flatnonzero(
        contact_usable & (frame_split == SPLIT_CODES["test"])
    )
    if contact_train.size == 0:
        raise ExperimentError(f"case {case.case_id!r}: no contact training labels")
    if contact_validation.size == 0 or contact_test.size == 0:
        raise ExperimentError(
            f"case {case.case_id!r}: the split left an empty contact held-out set"
        )

    out = {
        "frame_split": frame_split,
        "air_candidate_rows": candidate.astype(np.int64),
        "air_common_initial_rows": common_initial.astype(np.int64),
        "air_validation_rows_raw": validation_rows_raw.astype(np.int64),
        "air_validation_rows_in_gap": validation_rows_in_gap.astype(np.int64),
        "air_validation_rows": validation_rows.astype(np.int64),
        "air_test_rows": test_rows.astype(np.int64),
        "air_validation_eval_rows": validation_eval.astype(np.int64),
        "air_test_eval_rows": test_eval.astype(np.int64),
        "contact_usable": np.flatnonzero(contact_usable).astype(np.int64),
        "contact_train": contact_train.astype(np.int64),
        "contact_validation": contact_validation.astype(np.int64),
        "contact_test": contact_test.astype(np.int64),
        "contact_initial": contact_initial.astype(np.int64),
    }
    for key in keys:
        out[f"air_budget_rows::{key}"] = budget_rows[key]
        counts = np.bincount(obs_frame[budget_rows[key]], minlength=n_frames)
        out[f"air_budget_counts::{key}"] = counts
        out[f"air_budget_present_frames::{key}"] = np.array([np.count_nonzero(counts)])
    out["air_candidate_zeta"] = zeta[candidate]
    out["air_test_eval_zeta"] = zeta[test_eval]
    if gap_zeta_range is not None:
        out["gap_zeta_range"] = np.asarray(gap_zeta_range, dtype=np.float64)
        out["gap_test_rows"] = gap_test_rows
        out["gap_outside_test_rows"] = gap_outside_test_rows
        out["gap_train_rows"] = gap_train_rows
        kept = np.bincount(obs_frame[gap_train_rows], minlength=n_frames)
        removed = np.bincount(obs_frame[gap_removed_train_rows], minlength=n_frames)
        if np.any((kept == 0) & (removed > 0)):
            raise ExperimentError("relative gap removes every observation in a training frame")
        out["gap_train_counts"] = kept
        out["gap_removed_counts"] = removed
        out["gap_removed_train_rows"] = gap_removed_train_rows
    return out


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
@dataclass
class SplitManifest:
    metadata: dict[str, Any]
    arrays: dict[str, np.ndarray]
    path: Path | None = None

    def case_entry(self, case_id: str) -> dict[str, Any]:
        for entry in self.metadata.get("cases", []):
            if str(entry.get("case_id")) == str(case_id):
                return entry
        raise ExperimentError(f"manifest has no case {case_id!r}")

    def case_array(self, case_id: str, name: str) -> np.ndarray:
        key = f"{case_id}::{name}"
        if key not in self.arrays:
            raise ExperimentError(f"manifest has no array {key!r}")
        return np.asarray(self.arrays[key])

    def digest(self) -> str:
        return manifest_digest(self.metadata, self.arrays)


def manifest_digest(metadata: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> str:
    filtered = {
        key: copy.deepcopy(value)
        for key, value in metadata.items()
        if key not in ("manifest_digest", "created_utc")
    }
    hasher = hashlib.sha256()
    hasher.update(canonical_json(filtered).encode("utf-8"))
    for key in sorted(arrays):
        value = np.ascontiguousarray(np.asarray(arrays[key]))
        hasher.update(key.encode("utf-8"))
        hasher.update(value.dtype.str.encode("ascii"))
        hasher.update(str(value.shape).encode("ascii"))
        hasher.update(value.tobytes())
    return hasher.hexdigest()


def _frame_ids(case: CaseData) -> np.ndarray:
    raw = (
        np.asarray(case.raw_times_s, dtype=np.float64)
        if case.raw_times_s is not None
        else np.zeros(case.contact.times.size, dtype=np.float64)
    )
    return np.asarray([
        f"{case.case_id}:frame:{index:06d}:{float(raw[index]):.16e}"
        for index in range(case.contact.times.size)
    ])


def _contact_ids(case: CaseData) -> np.ndarray:
    raw = (
        np.asarray(case.raw_times_s, dtype=np.float64)
        if case.raw_times_s is not None
        else np.zeros(case.contact.times.size, dtype=np.float64)
    )
    return np.asarray([
        f"{case.case_id}:contact:{index:06d}:{float(raw[index]):.16e}"
        for index in range(case.contact.times.size)
    ])


def _standard_metadata(path: Path | str | None) -> dict[str, Any] | None:
    if path is None:
        return None
    target = Path(path)
    if not target.exists():
        return None
    if target.is_dir():
        metadata_path = target / "metadata.json"
        if not metadata_path.is_file():
            return None
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(target, allow_pickle=False) as archive:
        if "metadata" not in archive.files:
            return None
        return json.loads(str(archive["metadata"]))


def _standard_digest(path: Path | str | None) -> dict[str, Any] | None:
    if path is None:
        return None
    target = Path(path)
    if not target.exists():
        return None
    from .one_d import standard_source_digest

    try:
        return standard_source_digest(target)
    except Exception as error:  # pragma: no cover - defensive provenance path
        return {"error": str(error)}


def case_cache_fingerprint(
    case: CaseData, cache_path: Path | str,
) -> dict[str, Any]:
    path = Path(cache_path)
    return {
        "cache": str(path),
        "cache_sha256": file_sha256(path),
        "cache_size_bytes": int(path.stat().st_size) if path.is_file() else None,
        "case_id": case.case_id,
        "role": case.role,
        "synthetic": bool(case.source.get("synthetic", False)),
        "n_contact_frames": int(case.contact.times.size),
        "n_observation_rows": int(case.observations.size),
        "standard_data_digest": case.source.get("standard_data_digest"),
        "shock_trajectory_sha256": array_digest(
            case.shock.times, case.shock.radii, case.shock.valid
        ),
    }


def build_manifest(
    cases: Sequence[CaseData],
    settings: SplitSettings,
    *,
    cache_paths: Mapping[str, Path | str],
    standard_paths: Mapping[str, Path | str] | None = None,
    config: Mapping[str, Any] | None = None,
    code: Mapping[str, Any] | None = None,
    repo_root: Path | str | None = None,
) -> SplitManifest:
    if not cases:
        raise ExperimentError("at least one case is required for a split manifest")
    standard_paths = dict(standard_paths or {})
    metadata: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "version": MANIFEST_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code": dict(code or {}),
        "config": dict(config or {}),
        "settings": settings.as_dict(),
        "cases": [],
        "scope": (
            "same-condition reconstruction given the measured shock trajectory "
            "Rs(t) and dRs/dt.  Rs and Ds are common external inputs, not model "
            "predictions.  Label restriction never changes t0, t_end, Rs, or "
            "the PDE sampling range."
        ),
    }
    arrays: dict[str, np.ndarray] = {}
    for case in cases:
        frames = candidate_frames(case)
        split = build_frame_split(
            frames, settings, n_frames=int(case.contact.times.size)
        )
        pools = build_label_pools(case, split["frame_split"], settings)
        cache_path = cache_paths.get(case.case_id)
        if cache_path is None:
            raise ExperimentError(
                f"case {case.case_id!r}: no cache path was supplied for its "
                "data fingerprint"
            )
        standard_path = standard_paths.get(case.case_id)
        standard_meta = _standard_metadata(standard_path)
        standard_digest = _standard_digest(standard_path)
        cache_digest = case.source.get("standard_data_digest")
        digest_matches = None
        if standard_digest is not None and cache_digest is not None:
            digest_matches = (
                standard_digest.get("algorithm") == cache_digest.get("algorithm")
                and standard_digest.get("sha256") == cache_digest.get("sha256")
            )
        store = case.observations
        observation_ids = [
            f"{case.case_id}:obs:{int(row)}" for row in range(store.size)
        ] if store.size <= 200_000 else None
        entry = {
            **case_cache_fingerprint(case, cache_path),
            "standard": {
                "path": None if standard_path is None else str(standard_path),
                "exists": standard_meta is not None,
                "metadata": standard_meta,
                "digest": standard_digest,
                "digest_matches_cached_standard": digest_matches,
            },
            "solve_range_s": [float(case.t0), float(case.t_end)],
            "event_alignment": dict(case.event_alignment),
            "frame_split": {
                "candidate_frames": int(frames.size),
                "excluded_frames": int(case.contact.times.size - frames.size),
                "blocks": int(split["n_blocks"]),
                "block_counts": dict(split["block_counts"]),
                "frame_counts": dict(split["frame_counts"]),
                "fractions_actual": dict(split["fractions_actual"]),
                "strata": split["strata"],
                "block_table": split["blocks"],
            },
            "labels": {
                "air_observation_rows": int(store.size),
                "air_observation_frames": int(
                    np.unique(store.frame_index).size
                ) if store.size else 0,
                "air_valid": _field_counts(
                    store, np.arange(store.size, dtype=np.int64)
                ),
                "air_candidate_train_rows": int(pools["air_candidate_rows"].size),
                "air_candidate_frames": _unique_frames(
                    store, pools["air_candidate_rows"]
                ),
                "air_common_initial_rows": int(
                    pools["air_common_initial_rows"].size
                ),
                "air_validation_rows_raw": int(
                    pools["air_validation_rows_raw"].size
                ),
                "air_validation_rows_in_gap": int(
                    pools["air_validation_rows_in_gap"].size
                ),
                "air_validation_rows": int(pools["air_validation_rows"].size),
                "air_test_rows": int(pools["air_test_rows"].size),
                "air_validation_eval_rows": int(
                    pools["air_validation_eval_rows"].size
                ),
                "air_test_eval_rows": int(pools["air_test_eval_rows"].size),
                "contact_valid": int(np.count_nonzero(case.contact.valid)),
                "contact_usable": int(pools["contact_usable"].size),
                "contact_train": int(pools["contact_train"].size),
                "contact_validation": int(pools["contact_validation"].size),
                "contact_test": int(pools["contact_test"].size),
                "contact_initial": int(pools["contact_initial"].size),
                "air_budget": {},
            },
            "external_inputs": {
                "shock_trajectory": {
                    "source": (
                        "cache shock_times/shock_radius/shock_valid, identified "
                        "from the raw -dp/dr peak on valid air cells; given input"
                    ),
                    "n_valid": int(np.count_nonzero(case.shock.valid)),
                    "time_range_s": [
                        float(np.min(case.shock.times[case.shock.valid])),
                        float(np.max(case.shock.times[case.shock.valid])),
                    ] if np.any(case.shock.valid) else None,
                    "sha256": array_digest(
                        case.shock.times, case.shock.radii, case.shock.valid
                    ),
                    "not_a_model_prediction": True,
                },
                "right_boundary": {
                    "source": "finite-Mach RH post-shock state from given D_s",
                },
                "initial_conditions": {
                    "source": "precursor + initial geometry (common given data)",
                    "t0_s": float(case.t0),
                    "Rc0_m": float(case.initial.Rc0),
                    "Rs0_m": float(case.initial.Rs0),
                    "rho_a_sep": float(case.rho_scale),
                    "u_a_sep": float(case.u_scale),
                    "p_a_sep": float(case.p_scale),
                },
                "normalisation": {
                    "source": (
                        "Physical reference scales for residuals and reporting. "
                        "Network scaling is recorded separately for each training pool."
                    ),
                    "scales": case.scale_dict(),
                },
                "contact_labels": (
                    "measured mixing interval [R_c,low, R_c,up]; no midpoint is "
                    "created or used"
                ),
            },
            "initial_condition_rows": {
                "air_rows": int(pools["air_common_initial_rows"].size),
                "contact_frames": int(pools["contact_initial"].size),
                "note": (
                    "these rows are common given initial information, are never "
                    "validation/test labels, and are outside the air budget counts"
                ),
            },
            "stable_ids": {
                "frame_ids_member": f"{case.case_id}::frame_ids",
                "contact_ids_member": f"{case.case_id}::contact_ids",
                "observation_id_rule": (
                    f"{case.case_id}:obs:<global_cache_row>; cache sha256 "
                    f"{file_sha256(cache_path)} identifies the row table"
                ),
            },
        }
        for key in [budget_key(value) for value in settings.budgets]:
            rows = pools[f"air_budget_rows::{key}"]
            counts = pools[f"air_budget_counts::{key}"]
            present_frames = int(np.count_nonzero(counts))
            source_frames = entry["labels"]["air_candidate_frames"]
            entry["labels"]["air_budget"][key] = {
                "target_fraction": float(key),
                "actual_fraction": float(rows.size / pools["air_candidate_rows"].size),
                "min_points_per_frame": int(counts[counts > 0].min()),
                "max_points_per_frame": int(counts.max()),
                "rows": int(rows.size),
                "frames": _unique_frames(store, rows),
                "present_frames": present_frames,
                "source_frames": source_frames,
                "frame_coverage": (
                    float(present_frames / source_frames)
                    if source_frames else None
                ),
                "frame_coverage_complete": bool(
                    source_frames > 0 and present_frames == source_frames
                ),
                "valid": _field_counts(store, rows),
                "time_range_model_s": (
                    None if rows.size == 0 else [
                        float(np.min(store.time[rows])),
                        float(np.max(store.time[rows])),
                    ]
                ),
            }
        if settings.gap_zeta_range is not None:
            gap_rows = pools["gap_test_rows"]
            gap_outside_rows = pools["gap_outside_test_rows"]
            gap_train_rows = pools["gap_train_rows"]
            removed_train_rows = pools["gap_removed_train_rows"]
            gap_frames = np.unique(store.frame_index[gap_rows])
            raw_times = (
                np.asarray(case.raw_times_s, dtype=np.float64)
                if case.raw_times_s is not None else None
            )
            lo, hi = settings.gap_zeta_range
            entry["labels"]["gap"] = {
                "zeta_range": [lo, hi],
                "zeta_width": hi - lo,
                "training_frames": _unique_frames(store, gap_train_rows),
                "frames_with_removed_rows": _unique_frames(store, removed_train_rows),
                "removed_training_fraction": float(removed_train_rows.size / pools["air_candidate_rows"].size),
                "inside_test_frames": int(gap_frames.size),
                "outside_test_frames": _unique_frames(store, gap_outside_rows),
                "model_time_range_s": [
                    float(np.min(store.time[gap_rows])),
                    float(np.max(store.time[gap_rows])),
                ],
                "raw_time_range_s": (
                    None if raw_times is None else [
                        float(np.min(raw_times[gap_frames])),
                        float(np.max(raw_times[gap_frames])),
                    ]
                ),
                "removed_rows": int(gap_rows.size),
                "removed_frames": int(gap_frames.size),
                "removed_valid": _field_counts(store, gap_rows),
                "removed_training_rows": int(removed_train_rows.size),
                "train_rows_outside_gap": int(gap_train_rows.size),
                "outside_test_rows": int(gap_outside_rows.size),
                "test_rows_evaluated": int(gap_rows.size + gap_outside_rows.size),
                "validation_rows_excluded": int(
                    pools["air_validation_rows_in_gap"].size
                ),
                "validation_rows_outside_gap": int(
                    pools["air_validation_rows"].size
                ),
                "note": (
                    "Air observations inside the same closed relative interval "
                    "are excluded from training and from "
                    "validation; fixed held-out test rows are "
                    "partitioned into inside-gap and outside-gap reports.  The "
                    "shock trajectory, contact labels, initial and boundary "
                    "conditions remain.  This is continuous missing-observation "
                    "reconstruction, not blind extrapolation."
                ),
            }
        metadata["cases"].append(entry)
        for name, value in pools.items():
            arrays[f"{case.case_id}::{name}"] = np.asarray(value)
        arrays[f"{case.case_id}::frame_ids"] = _frame_ids(case)
        arrays[f"{case.case_id}::contact_ids"] = _contact_ids(case)
        arrays[f"{case.case_id}::frame_times_model_s"] = np.asarray(
            case.contact.times, dtype=np.float64
        )
        arrays[f"{case.case_id}::frame_times_raw_s"] = np.asarray(
            case.raw_times_s if case.raw_times_s is not None
            else np.zeros(case.contact.times.size),
            dtype=np.float64,
        )
        if observation_ids is not None:
            arrays[f"{case.case_id}::observation_ids"] = np.asarray(observation_ids)
    metadata["repo_root"] = str(repo_root) if repo_root is not None else None
    metadata["manifest_digest"] = manifest_digest(metadata, arrays)
    return SplitManifest(metadata=metadata, arrays=arrays)


def save_manifest(manifest: SplitManifest, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = copy.deepcopy(manifest.metadata)
    metadata["manifest_digest"] = manifest.digest()
    payload = {"metadata": np.asarray(json.dumps(metadata, default=str))}
    payload.update({
        key: np.asarray(value) for key, value in manifest.arrays.items()
    })
    np.savez_compressed(path, **payload)
    sidecar = path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(metadata, indent=2, default=str),
        encoding="utf-8",
    )
    manifest.metadata = metadata
    manifest.path = path
    return path


def load_manifest(path: Path | str) -> SplitManifest:
    path = Path(path)
    if not path.is_file():
        raise ExperimentError(f"split manifest {path} does not exist")
    with np.load(path, allow_pickle=False) as archive:
        if "metadata" not in archive.files:
            raise ExperimentError(f"{path}: split manifest has no metadata member")
        metadata = json.loads(str(archive["metadata"]))
        if metadata.get("format") != MANIFEST_FORMAT:
            raise ExperimentError(f"{path}: not a contact-air split manifest")
        if metadata.get("version") != MANIFEST_VERSION:
            raise ExperimentError(
                f"{path}: manifest version {metadata.get('version')!r} is not "
                f"supported (expected {MANIFEST_VERSION})"
            )
        arrays = {
            name: np.asarray(archive[name])
            for name in archive.files if name != "metadata"
        }
    return SplitManifest(metadata=metadata, arrays=arrays, path=path)


def check_manifest(
    manifest: SplitManifest,
    cases: Sequence[CaseData],
    *,
    cache_paths: Mapping[str, Path | str],
    config_sha256: str | None = None,
    code: Mapping[str, Any] | None = None,
    require_code_match: bool = True,
) -> dict[str, Any]:
    """Verify a manifest against the current data, config and code."""
    problems: list[str] = []
    warnings: list[str] = []
    recomputed = manifest.digest()
    recorded = manifest.metadata.get("manifest_digest")
    if recorded != recomputed:
        problems.append(
            f"manifest digest mismatch: recorded {recorded!r}, "
            f"recomputed {recomputed!r}"
        )
    if config_sha256 is not None:
        recorded_config = manifest.metadata.get("config", {}).get("sha256")
        if recorded_config != config_sha256:
            problems.append(
                f"configuration fingerprint mismatch: manifest {recorded_config!r}, "
                f"current {config_sha256!r}"
            )
    if code is not None:
        recorded_code = manifest.metadata.get("code")
        if recorded_code != dict(code):
            message = (
                "code fingerprint differs from the manifest; regenerate the split "
                "with the current code before running experiments"
            )
            if require_code_match:
                problems.append(message)
            else:
                warnings.append(message)
    case_map = {case.case_id: case for case in cases}
    rows: list[dict[str, Any]] = []
    for entry in manifest.metadata.get("cases", []):
        case_id = str(entry.get("case_id"))
        row: dict[str, Any] = {"case_id": case_id, "problems": [], "warnings": []}
        case = case_map.get(case_id)
        if case is None:
            row["problems"].append("case is not configured in the current run")
            problems.append(f"case {case_id!r}: not configured")
            rows.append(row)
            continue
        cache_path = cache_paths.get(case_id)
        current = case_cache_fingerprint(case, cache_path) if cache_path else {}
        for key in ("cache_sha256", "cache_size_bytes", "n_observation_rows"):
            if entry.get(key) != current.get(key):
                message = (
                    f"{key}: manifest {entry.get(key)!r}, current "
                    f"{current.get(key)!r}"
                )
                row["problems"].append(message)
                problems.append(f"case {case_id!r}: {message}")
        if entry.get("shock_trajectory_sha256") != current.get(
            "shock_trajectory_sha256"
        ):
            message = "given shock trajectory differs from the manifest"
            row["problems"].append(message)
            problems.append(f"case {case_id!r}: {message}")
        if list(entry.get("solve_range_s", [])) != [
            float(case.t0), float(case.t_end)
        ]:
            message = (
                f"solve range: manifest {entry.get('solve_range_s')!r}, current "
                f"{[case.t0, case.t_end]!r}"
            )
            row["problems"].append(message)
            problems.append(f"case {case_id!r}: {message}")
        n_obs = int(case.observations.size)
        n_contact = int(case.contact.times.size)
        n_frames = int(case.contact.times.size)
        try:
            frame_split = manifest.case_array(case_id, "frame_split")
            candidate = manifest.case_array(case_id, "air_candidate_rows")
            common = manifest.case_array(case_id, "air_common_initial_rows")
            val_rows_raw = manifest.case_array(
                case_id, "air_validation_rows_raw"
            )
            val_rows_in_gap = manifest.case_array(
                case_id, "air_validation_rows_in_gap"
            )
            val_rows = manifest.case_array(case_id, "air_validation_rows")
            test_rows = manifest.case_array(case_id, "air_test_rows")
            val_eval = manifest.case_array(case_id, "air_validation_eval_rows")
            test_eval = manifest.case_array(case_id, "air_test_eval_rows")
            budgets = {
                key: manifest.case_array(case_id, f"air_budget_rows::{key}")
                for key in entry.get("labels", {}).get("air_budget", {})
            }
            contact_usable = manifest.case_array(case_id, "contact_usable")
            contact_train = manifest.case_array(case_id, "contact_train")
            contact_validation = manifest.case_array(case_id, "contact_validation")
            contact_test = manifest.case_array(case_id, "contact_test")
            contact_initial = manifest.case_array(case_id, "contact_initial")
        except ExperimentError as error:
            row["problems"].append(str(error))
            problems.append(f"case {case_id!r}: {error}")
            rows.append(row)
            continue
        if frame_split.size != n_frames:
            row["problems"].append(
                f"frame_split has {frame_split.size} entries, data has {n_frames}"
            )
        for name, values in (
            ("air_candidate_rows", candidate),
            ("air_common_initial_rows", common),
            ("air_validation_rows_raw", val_rows_raw),
            ("air_validation_rows_in_gap", val_rows_in_gap),
            ("air_validation_rows", val_rows),
            ("air_test_rows", test_rows),
            ("air_validation_eval_rows", val_eval),
            ("air_test_eval_rows", test_eval),
            *[(f"air_budget_rows::{key}", value) for key, value in budgets.items()],
        ):
            if values.size and (values.min() < 0 or values.max() >= n_obs):
                row["problems"].append(f"{name} has rows outside [0, {n_obs})")
        for name, values in (
            ("contact_usable", contact_usable),
            ("contact_train", contact_train),
            ("contact_validation", contact_validation),
            ("contact_test", contact_test),
            ("contact_initial", contact_initial),
        ):
            if values.size and (values.min() < 0 or values.max() >= n_contact):
                row["problems"].append(f"{name} has frames outside [0, {n_contact})")
        try:
            frame_ids = manifest.case_array(case_id, "frame_ids")
            contact_ids = manifest.case_array(case_id, "contact_ids")
            frame_times = manifest.case_array(case_id, "frame_times_model_s")
            if not np.array_equal(frame_ids, _frame_ids(case)):
                row["problems"].append(
                    "stored frame stable IDs do not match the current cache"
                )
            if not np.array_equal(contact_ids, _contact_ids(case)):
                row["problems"].append(
                    "stored contact stable IDs do not match the current cache"
                )
            if not np.array_equal(
                np.asarray(frame_times, dtype=np.float64),
                np.asarray(case.contact.times, dtype=np.float64),
            ):
                row["problems"].append(
                    "stored model frame times do not match the current cache"
                )
            if f"{case_id}::observation_ids" in manifest.arrays:
                observation_ids = manifest.case_array(case_id, "observation_ids")
                if observation_ids.size != n_obs:
                    row["problems"].append(
                        "stored observation stable IDs do not cover every cache row"
                    )
        except ExperimentError as error:
            row["problems"].append(str(error))
        labels = entry.get("labels", {})
        keys = sorted(budgets)
        # Reconstruct from cache so even a re-signed but stale mask fails.
        try:
            expected = SplitSettings.from_mapping(manifest.metadata["settings"])
            canonical = build_frame_split(candidate_frames(case), expected, n_frames=n_frames)
            rebuilt = build_label_pools(case, canonical["frame_split"], expected)
            for name, values in rebuilt.items():
                if not np.array_equal(values, manifest.case_array(case_id, name)):
                    row["problems"].append(f"{name} differs from the per-frame split")
            if set(keys) != {budget_key(v) for v in expected.budgets}:
                row["problems"].append("missing or unexpected per-frame budget")
            if labels.get("gap", {}).get("zeta_range") != expected.as_dict()["gap"]["zeta_range"]:
                row["problems"].append("gap zeta range metadata mismatch")
            if (labels.get("gap") is not None) != (expected.gap_zeta_range is not None):
                row["problems"].append("gap metadata does not match settings")
        except (ExperimentError, KeyError, ValueError, TypeError) as error:
            row["problems"].append(str(error))
        sets = {
            "train": candidate,
            "validation": val_rows,
            "test": test_rows,
        }
        for left in sets:
            for right in sets:
                if left >= right:
                    continue
                overlap = np.intersect1d(sets[left], sets[right])
                if overlap.size:
                    row["problems"].append(
                        f"{left}/{right} air rows overlap: {overlap.size}"
                    )
        if np.intersect1d(common, candidate).size:
            row["problems"].append("common initial rows overlap the candidate pool")
        if np.intersect1d(common, np.concatenate([val_rows, test_rows])).size:
            row["problems"].append("common initial rows overlap held-out rows")
        if not np.array_equal(
            np.sort(np.concatenate([val_rows, val_rows_in_gap])),
            np.sort(val_rows_raw),
        ):
            row["problems"].append(
                "validation rows and gap-excluded validation rows do not "
                "partition the raw validation pool"
            )
        if np.intersect1d(val_rows, val_rows_in_gap).size:
            row["problems"].append(
                "gap-excluded validation rows overlap the retained validation rows"
            )
        if labels.get("gap"):
            if labels.get("gap", {}).get("validation_rows_excluded") != int(
                val_rows_in_gap.size
            ):
                row["problems"].append(
                    "gap validation_rows_excluded metadata does not match the array"
                )
        if not np.all(np.isin(val_eval, val_rows)):
            row["problems"].append("validation eval rows are not a subset of val rows")
        if not np.all(np.isin(test_eval, test_rows)):
            row["problems"].append("test eval rows are not a subset of test rows")
        contact_sets = {
            "train": contact_train,
            "validation": contact_validation,
            "test": contact_test,
        }
        for left in contact_sets:
            for right in contact_sets:
                if left >= right:
                    continue
                if np.intersect1d(contact_sets[left], contact_sets[right]).size:
                    row["problems"].append(
                        f"{left}/{right} contact frames overlap"
                    )
        expected_counts = {
            "air_candidate_train_rows": candidate.size,
            "air_common_initial_rows": common.size,
            "air_validation_rows_raw": val_rows_raw.size,
            "air_validation_rows_in_gap": val_rows_in_gap.size,
            "air_validation_rows": val_rows.size,
            "air_test_rows": test_rows.size,
            "air_validation_eval_rows": val_eval.size,
            "air_test_eval_rows": test_eval.size,
            "contact_usable": contact_usable.size,
            "contact_train": contact_train.size,
            "contact_validation": contact_validation.size,
            "contact_test": contact_test.size,
            "contact_initial": contact_initial.size,
        }
        for name, value in expected_counts.items():
            if labels.get(name) != int(value):
                row["problems"].append(
                    f"{name}: metadata {labels.get(name)!r}, array {int(value)}"
                )
        for key, values in budgets.items():
            budget_meta = labels.get("air_budget", {}).get(key, {})
            recorded_count = budget_meta.get("rows")
            if recorded_count != int(values.size):
                row["problems"].append(
                    f"air_budget[{key}] rows: metadata {recorded_count!r}, "
                    f"array {int(values.size)}"
                )
            if (
                budget_meta.get("present_frames") != labels.get("air_candidate_frames")
                or not budget_meta.get("frame_coverage_complete")
            ):
                row["problems"].append(f"air_budget[{key}] frame coverage metadata mismatch")
        if f"{case_id}::gap_test_rows" in manifest.arrays:
            gap_rows = manifest.case_array(case_id, "gap_test_rows")
            gap_outside_test = manifest.case_array(
                case_id, "gap_outside_test_rows"
            )
            gap_train = manifest.case_array(case_id, "gap_train_rows")
            gap_removed_train = manifest.case_array(
                case_id, "gap_removed_train_rows"
            )
            if not np.array_equal(
                np.sort(np.concatenate([gap_rows, gap_outside_test])),
                np.sort(test_eval),
            ):
                row["problems"].append(
                    "inside-gap and outside-gap rows do not partition the fixed "
                    "test evaluation set"
                )
            if np.intersect1d(gap_rows, gap_outside_test).size:
                row["problems"].append(
                    "inside-gap test rows overlap outside-gap test rows"
                )
            full_key = budget_key(1.0)
            if full_key not in budgets:
                row["problems"].append(
                    "spatial gap manifest has no 100% per-frame budget"
                )
            else:
                if not np.array_equal(
                    np.sort(np.concatenate([gap_train, gap_removed_train])),
                    np.sort(budgets[full_key]),
                ):
                    row["problems"].append(
                        "retained and removed spatial-gap rows do not partition "
                        "the full training pool"
                    )
                if np.intersect1d(gap_train, gap_removed_train).size:
                    row["problems"].append(
                        "removed spatial-gap rows overlap retained training rows"
                    )
            if labels.get("gap"):
                if labels.get("gap", {}).get("removed_rows") != int(
                    gap_rows.size
                ):
                    row["problems"].append(
                        "gap removed_rows metadata does not match the test array"
                    )
                if labels.get("gap", {}).get(
                    "removed_training_rows"
                ) != int(gap_removed_train.size):
                    row["problems"].append(
                        "gap removed_training_rows metadata mismatch"
                    )
        elif labels.get("gap"):
            row["problems"].append(
                "manifest metadata declares a gap but stores no gap arrays"
            )
        if row["problems"]:
            problems.extend(f"case {case_id!r}: {message}" for message in row["problems"])
        rows.append(row)
    return {
        "ok": not problems,
        "manifest_digest": recorded,
        "recomputed_digest": recomputed,
        "config_sha256": config_sha256,
        "cases": rows,
        "problems": problems,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Case views and fixed batches
# ---------------------------------------------------------------------------
def subset_contact_table(
    contact: ContactIntervalTable, indices: np.ndarray,
) -> ContactIntervalTable:
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size and np.any(np.diff(indices) <= 0):
        raise ExperimentError("contact pool indices must be strictly increasing")
    return ContactIntervalTable(
        case_id=contact.case_id,
        times=contact.times[indices],
        low=contact.low[indices],
        up=contact.up[indices],
        valid=contact.valid[indices],
        reasons=(
            [contact.reasons[index] for index in indices]
            if contact.reasons else []
        ),
        reference=(
            None if contact.reference is None else contact.reference[indices]
        ),
        reference_source=(
            None if contact.reference_source is None
            else contact.reference_source[indices]
        ),
        origin_index=indices,
    )


def training_case(
    case: CaseData,
    manifest: SplitManifest,
    *,
    budget: float | None = None,
    gap: bool = False,
) -> CaseData:
    """Return a case whose **supervision pools only** are restricted.

    ``t_end``, the shock trajectory, the initial geometry and the contact
    geometry remain those of the full case.  The observation store is replaced
    by the fixed pool (plus common initial rows); the contact table is replaced
    by the fixed training frames.  No ``subset_frames`` call is involved.
    """
    case_id = case.case_id
    if gap:
        allowed = manifest.case_array(case_id, "gap_train_rows")
    else:
        if budget is None:
            raise ExperimentError("a budget fraction is required for training_case")
        allowed = manifest.case_array(case_id, f"air_budget_rows::{budget_key(budget)}")
    initial = manifest.case_array(case_id, "air_common_initial_rows")
    rows = np.union1d(
        np.asarray(allowed, dtype=np.int64), np.asarray(initial, dtype=np.int64)
    )
    mask = np.zeros(case.observations.size, dtype=bool)
    mask[rows] = True
    pooled = case.observations.subset(mask)
    contact_indices = manifest.case_array(case_id, "contact_train")
    contact = subset_contact_table(case.contact, contact_indices)
    return replace(case, observations=pooled, contact=contact)


def validation_case(case: CaseData) -> CaseData:
    """Case view used for scoring; supervision pools are the fixed val rows."""
    return replace(case, role="validation")


def make_fixed_batch(
    case: CaseData,
    rows: Sequence[int],
    contact_indices: Sequence[int],
) -> CaseBatch:
    """Build a batch from pre-declared cache rows; no RNG, no sampling."""
    if torch is None:  # pragma: no cover
        raise ExperimentError("PyTorch is required")
    rows = np.asarray(rows, dtype=np.int64)
    contact_indices = np.asarray(contact_indices, dtype=np.int64)
    store = case.observations
    empty = torch.zeros(0, dtype=torch.float64)
    empty_bool = torch.zeros(0, dtype=torch.bool)
    contact_times = torch.as_tensor(
        case.contact.times[contact_indices], dtype=torch.float64
    )
    low = torch.as_tensor(case.contact.low[contact_indices], dtype=torch.float64)
    up = torch.as_tensor(case.contact.up[contact_indices], dtype=torch.float64)
    reference = (
        None if case.contact.reference is None
        else torch.as_tensor(
            case.contact.reference[contact_indices], dtype=torch.float64
        )
    )
    return CaseBatch(
        case_id=case.case_id,
        t_pde=empty, zeta_pde=empty, t_ic=empty, zeta_ic=empty, t_right=empty,
        t_data=torch.as_tensor(store.time[rows], dtype=torch.float64),
        radius_data=torch.as_tensor(store.radius[rows], dtype=torch.float64),
        rho_data=torch.as_tensor(store.density[rows], dtype=torch.float64),
        u_data=torch.as_tensor(store.velocity[rows], dtype=torch.float64),
        p_data=torch.as_tensor(store.pressure[rows], dtype=torch.float64),
        valid_rho=torch.as_tensor(store.valid_density[rows], dtype=torch.bool),
        valid_u=torch.as_tensor(store.valid_velocity[rows], dtype=torch.bool),
        valid_p=torch.as_tensor(store.valid_pressure[rows], dtype=torch.bool),
        t_contact=contact_times, low_contact=low, up_contact=up,
        contact_reference=reference,
        data_row_index=rows,
        contact_row_index=contact_indices,
    )


def fixed_batch_for_split(
    case: CaseData, manifest: SplitManifest, split: str,
) -> CaseBatch:
    if split == "validation":
        rows = manifest.case_array(case.case_id, "air_validation_eval_rows")
        contact = manifest.case_array(case.case_id, "contact_validation")
    elif split == "test":
        rows = manifest.case_array(case.case_id, "air_test_eval_rows")
        contact = manifest.case_array(case.case_id, "contact_test")
    elif split == "gap":
        if f"{case.case_id}::gap_test_rows" not in manifest.arrays:
            raise ExperimentError(
                "this manifest has no gap-test rows; rebuild it with "
                "contact_air.experiments.gap.enabled=true"
            )
        rows = manifest.case_array(case.case_id, "gap_test_rows")
        # The gap experiment evaluates the missing AIR observations only.
        # These rows come from held-out test frames inside the fixed relative
        # interval; contact labels remain training inputs by design.
        contact = np.zeros(0, dtype=np.int64)
    else:
        raise ExperimentError(
            f"fixed batches exist only for validation/test/gap, got {split!r}"
        )
    return make_fixed_batch(case, rows, contact)


# ---------------------------------------------------------------------------
# Label access accounting
# ---------------------------------------------------------------------------
class LabelAccessTracker:
    """Count which cache-global labels the training loop actually drew."""

    def __init__(
        self, case_id: str, n_observation_rows: int, n_contact_frames: int,
        *,
        valid_masks: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self.case_id = str(case_id)
        self.n_observation_rows = int(n_observation_rows)
        self.n_contact_frames = int(n_contact_frames)
        self.air_visits = np.zeros(self.n_observation_rows, dtype=bool)
        self.contact_visits = np.zeros(self.n_contact_frames, dtype=bool)
        self.air_draws = 0
        self.contact_draws = 0
        self.air_field_draws = {"rho": 0, "u": 0, "p": 0}
        self.valid_masks = None
        if valid_masks is not None:
            self.valid_masks = {
                name: np.asarray(value, dtype=bool).reshape(-1)
                for name, value in valid_masks.items()
            }
            for name, value in self.valid_masks.items():
                if value.size != self.n_observation_rows:
                    raise ExperimentError(
                        f"valid mask {name!r} has {value.size} entries, expected "
                        f"{self.n_observation_rows}"
                    )

    def _mask(self, case: CaseData, field: str) -> np.ndarray:
        if self.valid_masks is not None:
            return self.valid_masks[field]
        store = case.observations
        value = {
            "rho": store.valid_density,
            "u": store.valid_velocity,
            "p": store.valid_pressure,
        }[field]
        mask = np.asarray(value, dtype=bool).reshape(-1)
        if mask.size != self.n_observation_rows:
            raise ExperimentError(
                "the access tracker was given a restricted case view; construct "
                "it with the original observation valid masks"
            )
        return mask

    def record_batch(self, case: CaseData, batch: CaseBatch) -> None:
        rows = getattr(batch, "data_row_index", None)
        if rows is not None:
            rows = np.asarray(rows, dtype=np.int64)
            if rows.size:
                if rows.min() < 0 or rows.max() >= self.n_observation_rows:
                    raise ExperimentError(
                        "training batch references observation rows outside the "
                        "original cache; stable label accounting is broken"
                    )
                self.air_visits[rows] = True
                self.air_draws += int(rows.size)
                for field in ("rho", "u", "p"):
                    mask = self._mask(case, field)
                    self.air_field_draws[field] += int(
                        np.count_nonzero(mask[rows])
                    )
        frames = getattr(batch, "contact_row_index", None)
        if frames is not None:
            frames = np.asarray(frames, dtype=np.int64)
            if frames.size:
                if frames.min() < 0 or frames.max() >= self.n_contact_frames:
                    raise ExperimentError(
                        "training batch references contact frames outside the "
                        "original cache; stable label accounting is broken"
                    )
                self.contact_visits[frames] = True
                self.contact_draws += int(frames.size)

    def summary(
        self,
        *,
        allowed_air_rows: np.ndarray | None = None,
        common_initial_rows: np.ndarray | None = None,
        allowed_contact_frames: np.ndarray | None = None,
        case: CaseData | None = None,
    ) -> dict[str, Any]:
        allowed = (
            np.zeros(0, dtype=np.int64)
            if allowed_air_rows is None
            else np.asarray(allowed_air_rows, dtype=np.int64)
        )
        initial = (
            np.zeros(0, dtype=np.int64)
            if common_initial_rows is None
            else np.asarray(common_initial_rows, dtype=np.int64)
        )
        allowed_contact = (
            np.zeros(0, dtype=np.int64)
            if allowed_contact_frames is None
            else np.asarray(allowed_contact_frames, dtype=np.int64)
        )
        visited_budget = (
            int(np.count_nonzero(self.air_visits[allowed])) if allowed.size else 0
        )
        visited_initial = (
            int(np.count_nonzero(self.air_visits[initial])) if initial.size else 0
        )
        result: dict[str, Any] = {
            "case_id": self.case_id,
            "allowed_air_budget_rows": int(allowed.size),
            "allowed_common_initial_rows": int(initial.size),
            "allowed_contact_frames": int(allowed_contact.size),
            "visited_unique_air_rows": int(np.count_nonzero(self.air_visits)),
            "visited_budget_rows": visited_budget,
            "visited_common_initial_rows": visited_initial,
            "unvisited_budget_rows": int(allowed.size - visited_budget),
            "total_air_draws": int(self.air_draws),
            "air_field_valid_draws": dict(self.air_field_draws),
            "visited_contact_frames": int(np.count_nonzero(self.contact_visits)),
            "total_contact_draws": int(self.contact_draws),
            "note": (
                "draws count repeated samples; unique rows are the distinct "
                "cache-global labels actually seen by the optimizer"
            ),
        }
        if case is not None or self.valid_masks is not None:
            for field in ("rho", "u", "p"):
                mask = self._mask(case, field)
                result[f"visited_valid_{field}"] = int(
                    np.count_nonzero(self.air_visits & mask)
                )
                result[f"allowed_valid_{field}"] = int(
                    np.count_nonzero(mask[allowed])
                ) if allowed.size else 0
        return result

    def state_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "n_observation_rows": self.n_observation_rows,
            "n_contact_frames": self.n_contact_frames,
            "air_visits": self.air_visits,
            "contact_visits": self.contact_visits,
            "air_draws": self.air_draws,
            "contact_draws": self.contact_draws,
            "air_field_draws": dict(self.air_field_draws),
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        if str(payload.get("case_id")) != self.case_id:
            raise ExperimentError("access tracker checkpoint belongs to another case")
        air = np.asarray(payload.get("air_visits"), dtype=bool)
        contact = np.asarray(payload.get("contact_visits"), dtype=bool)
        if air.size != self.n_observation_rows or contact.size != self.n_contact_frames:
            raise ExperimentError(
                "access tracker checkpoint shape does not match the current data"
            )
        self.air_visits = air.copy()
        self.contact_visits = contact.copy()
        self.air_draws = int(payload.get("air_draws", 0))
        self.contact_draws = int(payload.get("contact_draws", 0))
        self.air_field_draws = {
            key: int(value)
            for key, value in dict(payload.get("air_field_draws", {})).items()
        }


# ---------------------------------------------------------------------------
# Experiment identity and matrix
# ---------------------------------------------------------------------------
def experiment_id(
    case_id: str, mode: str, budget: float, train_seed: int, *, gap: bool = False,
) -> str:
    prefix = "gap_" if gap else ""
    return f"{prefix}{case_id}__{mode}__{budget_tag(budget)}__seed{int(train_seed)}"


def training_signature(
    config: Any,
    *,
    networks: Mapping[str, Any],
    time_input: Mapping[str, Any],
) -> dict[str, Any]:
    """Optimization-relevant config; excluded fields are output paths only."""
    values = {
        name: getattr(config, name) for name in config.__dataclass_fields__
    }
    return {
        "train_config": values,
        "networks": {
            name: {
                "describe": value.describe(),
                "dtype": str(value.dtype),
            }
            for name, value in networks.items()
        },
        "time_input": dict(time_input),
        "contact_interval": {
            "loss_target": "interval_low_up",
            "midpoint_used": False,
        },
    }


def build_identity(
    *,
    experiment: str,
    case_id: str,
    cache_sha256: str | None,
    manifest_digest: str,
    mode: str,
    budget: float,
    train_seed: int,
    init_seed: int,
    sampling_seed: int,
    settings: SplitSettings,
    signature: Mapping[str, Any],
    term_plan: Mapping[str, Any],
    initial_parameter_sha256: str,
    loops: int,
    gap: bool,
    code: Mapping[str, Any],
    config_sha256: str | None,
    config_path: str | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    core = {
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "experiment_id": experiment,
        "case_id": case_id,
        "cache_sha256": cache_sha256,
        "manifest_digest": manifest_digest,
        "mode": mode,
        "budget_fraction": float(budget),
        "budget_key": budget_key(budget),
        "gap": bool(gap),
        "gap_zeta_range": (
            None if settings.gap_zeta_range is None
            else list(settings.gap_zeta_range)
        ),
        "sampling": "per_frame_nested_zeta",
        "split_seed": settings.split_seed,
        "subset_seed": settings.subset_seed,
        "validation_seed": settings.validation_seed,
        "test_seed": settings.test_seed,
        "diagnostic_seed": settings.diagnostic_seed,
        "train_seed": int(train_seed),
        "init_seed": int(init_seed),
        "train_sampling_seed": int(sampling_seed),
        "loops": int(loops),
        "training_signature": dict(signature),
        "term_plan": dict(term_plan),
        "initial_parameter_sha256": initial_parameter_sha256,
        "normalisation": {
            "time_input": signature.get("time_input", {}).get("mode", "legacy"),
            "air_fields": signature.get("networks", {}).get("air", {}).get(
                "describe", {}
            ).get("field_normalization", "physical"),
            "contact_interval": signature.get("train_config", {}).get("contact_normalization"),
            "contact_ic": signature.get("train_config", {}).get("contact_ic_normalization"),
            "statistics_source": "training subset only for zscore",
        },
        "ratio_note": (
            "Each fraction applies to all valid original rows in each training frame. "
            "D removes a fixed relative interval from the full pool."
        ),
        **dict(extra or {}),
    }
    return {
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "experiment_id": experiment,
        "core": core,
        "core_sha256": sha256_text(canonical_json(core)),
        "code": dict(code),
        "config_path": config_path,
        "config_sha256": config_sha256,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def identity_matches(saved: Mapping[str, Any], current: Mapping[str, Any]) -> tuple[bool, list[str]]:
    problems: list[str] = []
    if saved.get("schema_version") != current.get("schema_version"):
        problems.append("identity schema version differs")
    if saved.get("core_sha256") != current.get("core_sha256"):
        problems.append("identity core hash differs")
    saved_core = saved.get("core", {})
    current_core = current.get("core", {})
    for key in sorted(set(saved_core) | set(current_core)):
        if saved_core.get(key) != current_core.get(key):
            problems.append(f"{key}: checkpoint={saved_core.get(key)!r}, current={current_core.get(key)!r}")
    return (not problems), problems


def build_matrix(
    *,
    case_id: str,
    manifest_digest: str,
    settings: SplitSettings,
    modes: Sequence[str],
    train_seed: int,
    output_root: Path | str,
    target_loops: int,
    init_seed_offset: int = 0,
    sampling_seed_offset: int = 100000,
    gap: bool = False,
) -> dict[str, Any]:
    from .trainer import EXPERIMENT_MODES

    if int(target_loops) <= 0:
        raise ExperimentError("target_loops must be positive")
    modes = [str(value) for value in modes]
    if not modes or any(value not in EXPERIMENT_MODES for value in modes):
        raise ExperimentError(f"modes must be from {EXPERIMENT_MODES}, got {modes!r}")
    seed = int(train_seed)
    if gap and settings.gap_zeta_range is None:
        raise ExperimentError("gap matrix requested without gap.zeta_range")
    budget_list = (
        (1.0,) if gap else tuple(float(value) for value in settings.budgets)
    )

    def spec(mode: str, budget: float, seed: int) -> dict[str, Any]:
        identifier = experiment_id(
            case_id, mode, budget, seed, gap=gap
        )
        init_seed = int(seed) + int(init_seed_offset)
        sampling_seed = int(seed) + int(sampling_seed_offset)
        return {
            "experiment_id": identifier,
            "case_id": case_id,
            "mode": mode,
            "budget_fraction": float(budget),
            "budget_key": budget_key(budget),
            "train_seed": int(seed),
            "init_seed": init_seed,
            "train_sampling_seed": sampling_seed,
            "target_loops": int(target_loops),
            "gap": bool(gap),
            "output_dir": str(Path(output_root) / "runs" / identifier),
            "manifest_digest": manifest_digest,
        }

    official = [
        spec(mode, budget, seed)
        for mode in modes
        for budget in budget_list
    ]
    expected = len(modes) * len(budget_list)
    if len(official) != expected:
        raise ExperimentError("matrix construction produced an inconsistent count")
    return {
        "schema_version": 2,
        "case_id": case_id,
        "manifest_digest": manifest_digest,
        "settings": settings.as_dict(),
        "modes": modes,
        "budgets": [budget_key(value) for value in budget_list],
        "output_root": str(output_root),
        "official": official,
        "counts": {
            "official": len(official),
        },
        "note": (
            "One run per observation/model combination at a fixed 6600-loop "
            "budget. The internal random state supports reproducibility and "
            "resume only; it is not an experimental factor. No setting is "
            "selected by test performance."
        ),
    }


# ---------------------------------------------------------------------------
# Data audit
# ---------------------------------------------------------------------------
def audit_case(
    case: CaseData,
    *,
    cache_path: Path | str,
    standard_path: Path | str | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    """Read-only audit of the cache, standard provenance and supervision."""
    cache_path = Path(cache_path)
    problems: list[str] = []
    warnings: list[str] = []
    cache_meta: dict[str, Any] = {}
    try:
        with np.load(cache_path, allow_pickle=False) as archive:
            if "metadata" in archive.files:
                cache_meta = json.loads(str(archive["metadata"]))
    except Exception as error:  # pragma: no cover - corrupt input path
        problems.append(f"cannot read cache metadata: {error}")
    cache_digest = case.source.get("standard_data_digest")
    standard_meta = _standard_metadata(standard_path)
    standard_digest = _standard_digest(standard_path)
    if standard_path is None or not Path(standard_path).exists():
        warnings.append(
            "the standard 1D source path recorded by the cache does not exist; "
            "the cache digest cannot be re-verified on this machine"
        )
        digest_matches = None
    elif standard_digest is None:
        warnings.append("could not compute the standard source digest")
        digest_matches = None
    else:
        digest_matches = (
            cache_digest is not None
            and standard_digest.get("algorithm") == cache_digest.get("algorithm")
            and standard_digest.get("sha256") == cache_digest.get("sha256")
        )
        if not digest_matches:
            problems.append(
                "the cache standard_data_digest does not match the current "
                "standard source; this cache is stale or was built from another file"
            )
    if cache_digest is None:
        problems.append("cache metadata has no standard_data_digest")
    if cache_meta.get("version") != 7:
        problems.append(
            f"cache version {cache_meta.get('version')!r} is not the current version 7"
        )
    source = cache_meta.get("case", {}).get("source", {}) if cache_meta else {}
    if bool(source.get("synthetic", False)) or bool(case.source.get("synthetic", False)):
        problems.append(
            "this case is a synthetic engineering fixture, not real TNT data"
        )
    standard_source = (standard_meta or {}).get("source", {})
    raw_count = standard_source.get("raw_frame_count")
    imported_count = standard_source.get("imported_frame_count")
    dropped = standard_source.get("dropped_frame_count")
    policy = standard_source.get("frame_selection_policy")
    if raw_count is not None and imported_count is not None:
        if int(raw_count) != int(imported_count):
            problems.append(
                f"standard imported {imported_count}/{raw_count} raw frames; "
                "the all-frames contract is violated"
            )
        if dropped not in (0, None):
            problems.append(f"standard dropped {dropped} raw frames")
    if policy not in (None, "all_states", "all_frames"):
        warnings.append(f"unexpected frame_selection_policy {policy!r}")
    if case.raw_times_s is not None and imported_count is not None:
        if int(case.raw_times_s.size) != int(imported_count):
            problems.append(
                f"cache carries {case.raw_times_s.size} raw frame times, the "
                f"standard imported {imported_count}"
            )
    units = (standard_meta or {}).get("units", {}) or {}
    expected_units = {
        "length": "m", "time": "s", "density": "kg/m^3",
        "velocity": "m/s", "pressure": "Pa",
    }
    for key, expected in expected_units.items():
        actual = units.get(key)
        if actual is None:
            problems.append(f"standard metadata has no {key} unit")
        elif str(actual).strip().lower() != expected.lower():
            problems.append(
                f"standard {key} unit is {actual!r}, expected {expected!r}"
            )
    coordinate = (standard_meta or {}).get("coordinate")
    if coordinate != "radial_r":
        problems.append(
            f"standard coordinate is {coordinate!r}, expected 'radial_r'"
        )
    velocity_component = (standard_meta or {}).get("velocity_component")
    if velocity_component != "radial_u":
        problems.append(
            "standard velocity_component is "
            f"{velocity_component!r}, expected 'radial_u'"
        )
    if (standard_meta or {}).get("absolute_pressure") is not True:
        problems.append("standard pressure is not marked absolute_pressure=true")
    store = case.observations
    fields = _field_counts(store, np.arange(store.size, dtype=np.int64))
    missing = {
        name: int(store.size - value) for name, value in fields.items()
    }
    contact_valid = np.asarray(case.contact.valid, bool)
    contact_usable = contact_valid & np.asarray(
        [case.shock.has_slope(float(t)) for t in case.contact.times],
        dtype=bool,
    )
    shock_valid = np.asarray(case.shock.valid, bool)
    segment_summary = case.shock.as_dict() if hasattr(case.shock, "as_dict") else {}
    gaps = np.diff(np.asarray(case.contact.times, float))
    return {
        "case_id": case.case_id,
        "role": role or case.role,
        "cache": {
            "path": str(cache_path),
            "exists": cache_path.is_file(),
            "size_bytes": int(cache_path.stat().st_size) if cache_path.is_file() else None,
            "sha256": file_sha256(cache_path),
            "version": cache_meta.get("version"),
            "format": cache_meta.get("format"),
            "case_id": cache_meta.get("case", {}).get("case_id"),
            "synthetic": bool(case.source.get("synthetic", False)),
        },
        "standard": {
            "path": None if standard_path is None else str(standard_path),
            "exists": standard_meta is not None,
            "metadata": standard_meta,
            "digest": standard_digest,
            "cached_digest": cache_digest,
            "digest_matches": digest_matches,
            "frame_selection_policy": policy,
            "raw_frame_count": raw_count,
            "imported_frame_count": imported_count,
            "dropped_frame_count": dropped,
        },
        "units": {
            "standard": (standard_meta or {}).get("units"),
            "coordinate": (standard_meta or {}).get("coordinate"),
            "velocity_component": (standard_meta or {}).get("velocity_component"),
            "absolute_pressure": (standard_meta or {}).get("absolute_pressure"),
            "position_type": (standard_meta or {}).get("position_type"),
            "cache_units": cache_meta.get("units"),
        },
        "frames": {
            "cache_contact_frames": int(case.contact.times.size),
            "cache_raw_times": (
                None if case.raw_times_s is None else int(case.raw_times_s.size)
            ),
            "time_range_model_s": [
                float(case.t0), float(case.t_end)
            ],
            "time_range_raw_s": (
                None if case.raw_times_s is None
                else [float(case.raw_times_s.min()), float(case.raw_times_s.max())]
            ),
            "strictly_increasing_model_frames": bool(np.all(gaps > 0.0)),
            "min_frame_spacing_s": float(gaps.min()) if gaps.size else None,
            "max_frame_spacing_s": float(gaps.max()) if gaps.size else None,
            "event_alignment": dict(case.event_alignment),
        },
        "fields": {
            "observation_rows": int(store.size),
            "observation_frames": int(np.unique(store.frame_index).size) if store.size else 0,
            "valid_counts": fields,
            "missing_counts": missing,
            "valid_fraction": {
                name: (value / store.size if store.size else None)
                for name, value in fields.items()
            },
        },
        "contact": {
            "frames": int(case.contact.times.size),
            "valid": int(np.count_nonzero(contact_valid)),
            "usable_with_shock_slope": int(np.count_nonzero(contact_usable)),
            "without_shock_slope": int(
                np.count_nonzero(contact_valid & ~contact_usable)
            ),
            "invalid": int(np.count_nonzero(~contact_valid)),
            "valid_time_range_s": (
                None if not np.any(contact_valid) else [
                    float(case.contact.times[contact_valid].min()),
                    float(case.contact.times[contact_valid].max()),
                ]
            ),
            "zero_width_frames": int(np.count_nonzero(
                np.asarray(case.contact.up - case.contact.low) == 0.0
            )),
        },
        "shock": {
            "frames": int(case.shock.times.size),
            "valid": int(np.count_nonzero(shock_valid)),
            "valid_time_range_s": (
                None if not np.any(shock_valid) else [
                    float(case.shock.times[shock_valid].min()),
                    float(case.shock.times[shock_valid].max()),
                ]
            ),
            "segments": segment_summary.get("segments"),
            "continuous_intervals": segment_summary.get("continuous_intervals"),
            "solve_interval_is_single_segment": True,
        },
        "known_limitations": {
            "note": (
                "the audit reads the cache arrays and the standard metadata/digest; "
                "the standard's per-cell field arrays are verified by the stored "
                "content digest, not re-read cell by cell"
            ),
        },
        "problems": problems,
        "warnings": warnings,
        "ok": not problems,
    }


__all__ = [
    "ExperimentError",
    "IDENTITY_SCHEMA_VERSION",
    "LabelAccessTracker",
    "MANIFEST_FORMAT",
    "MANIFEST_VERSION",
    "SplitManifest",
    "SplitSettings",
    "array_digest",
    "audit_case",
    "budget_key",
    "budget_tag",
    "build_frame_split",
    "build_identity",
    "build_label_pools",
    "build_manifest",
    "build_matrix",
    "candidate_frames",
    "canonical_json",
    "case_cache_fingerprint",
    "check_manifest",
    "code_fingerprint",
    "experiment_id",
    "file_sha256",
    "fixed_batch_for_split",
    "identity_matches",
    "load_manifest",
    "make_fixed_batch",
    "manifest_digest",
    "parameter_fingerprint",
    "save_manifest",
    "sha256_text",
    "subset_contact_table",
    "training_case",
    "training_signature",
    "validation_case",
]
