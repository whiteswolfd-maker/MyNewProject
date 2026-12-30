"""Fixed-physical controlled-experiment protocol.

This module owns experiment membership only.  It does not implement or alter
the physical model, data conversion, cache generation, shock detection, or
gradient propagation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:  # pragma: no cover - exercised in the dependency-complete test runtime
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .data import AirObservationStore, CaseData
from .geometry import ContactIntervalTable
from .sampling import CaseBatch


PROTOCOL_NAME = "controlled_fixed_physical_v4"
MANIFEST_FORMAT = "spherical_blast_pinn.contact_air_split_manifest"
MANIFEST_VERSION = 4
IDENTITY_SCHEMA_VERSION = 3
MATRIX_SCHEMA_VERSION = 3
CONDITIONS = ("A", "B", "C", "D")
MODE_BY_NUMBER = {"full": 1, "no_pde": 2, "ann": 3}
NUMBER_BY_MODE = {value: key for key, value in MODE_BY_NUMBER.items()}
CONDITION_FRACTIONS = {"A": 1.0, "B": 0.50, "C": 0.10, "D": 1.0}
STATION_NOT_OBSERVED = 0
STATION_VALID = 1
STATION_ORIGINAL_INVALID = 2
STATION_DUPLICATE_AMBIGUOUS = 3
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_CODES = {"train": 0, "validation": 1, "test": 2}


class ExperimentError(RuntimeError):
    """A controlled-experiment contract is violated."""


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
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(np.asarray(array))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(str(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def code_fingerprint(root: Path | str) -> dict[str, Any]:
    repo = Path(root)
    try:
        probe = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        probe = None
    if probe is not None and probe.returncode == 0 and probe.stdout.strip() == "true":
        def git(*args: str) -> str:
            result = subprocess.run(
                ["git", "-C", str(repo), *args],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=30, check=True,
            )
            return result.stdout

        status = git("status", "--porcelain")
        return {
            "vcs": "git",
            "head": git("rev-parse", "HEAD").strip(),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
            "dirty": bool(status.strip()),
            "status_sha256": sha256_text(status),
            "diff_sha256": sha256_text(git("diff", "HEAD")),
        }
    digest = hashlib.sha256()
    sources = sorted(
        path for path in (repo / "src" / "spherical_blast_pinn").rglob("*.py")
        if path.is_file()
    )
    for path in sources:
        digest.update(path.relative_to(repo).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "vcs": "none",
        "source_tree_sha256": digest.hexdigest(),
        "n_source_files": len(sources),
    }


def parameter_fingerprint(networks: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in sorted(networks):
        for key, value in sorted(networks[name].state_dict().items()):
            array = value.detach().cpu().numpy()
            digest.update(name.encode("utf-8"))
            digest.update(key.encode("utf-8"))
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def budget_key(fraction: float) -> str:
    return f"{float(fraction):.2f}"


def budget_tag(fraction: float) -> str:
    return f"{int(round(float(fraction) * 100)):03d}"


@dataclass(frozen=True)
class SplitSettings:
    split_seed: int
    validation_seed: int
    test_seed: int
    diagnostic_seed: int
    block_frames: int = 10
    n_strata: int = 3
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    station_fractions: tuple[float, ...] = (1.0, 0.50, 0.10)
    station_position_tolerance_m: float = 1.0e-9
    min_station_frames: int = 1
    validation_max_points_per_case: int = 8192
    test_max_points_per_case: int = 16384
    min_candidate_frames: int = 9
    gap_requested: bool = False
    gap_physical_interval_m: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for name in (
            "split_seed", "validation_seed", "test_seed", "diagnostic_seed",
        ):
            if int(getattr(self, name)) < 0:
                raise ExperimentError(f"{name} must be non-negative")
        if int(self.block_frames) < 1 or int(self.n_strata) < 1:
            raise ExperimentError("block_frames and n_strata must be positive")
        fractions = (
            float(self.train_fraction),
            float(self.validation_fraction),
            float(self.test_fraction),
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in fractions):
            raise ExperimentError("all split fractions must be finite and positive")
        if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1.0e-9):
            raise ExperimentError("split fractions must sum to one")
        station_fractions = tuple(float(value) for value in self.station_fractions)
        if station_fractions != (1.0, 0.50, 0.10):
            raise ExperimentError(
                "station_fractions are fixed to (1.00, 0.50, 0.10)"
            )
        tolerance = float(self.station_position_tolerance_m)
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ExperimentError(
                "station_position_tolerance_m must be finite and positive"
            )
        if int(self.min_station_frames) < 1:
            raise ExperimentError("min_station_frames must be positive")
        for name in (
            "validation_max_points_per_case", "test_max_points_per_case",
        ):
            if int(getattr(self, name)) < 0:
                raise ExperimentError(f"{name} must be non-negative")
        if int(self.min_candidate_frames) < int(self.n_strata):
            raise ExperimentError("min_candidate_frames must cover all strata")
        bounds = self.gap_physical_interval_m
        if bounds is not None:
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ExperimentError(
                    "gap.physical_interval_m requires two endpoints in metres"
                )
            lo, hi = float(bounds[0]), float(bounds[1])
            if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo < hi):
                raise ExperimentError(
                    "gap.physical_interval_m must satisfy 0 <= low < high"
                )
            object.__setattr__(self, "gap_physical_interval_m", (lo, hi))
            object.__setattr__(self, "gap_requested", True)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "SplitSettings":
        payload = dict(payload or {})
        if "budgets" in payload or "subset_seed" in payload:
            raise ExperimentError(
                "retired per-frame budget/subset configuration; use fixed "
                "physical stations and station_fractions=(1.0, 0.5, 0.1)"
            )
        gap = dict(payload.get("gap", {}) or {})
        if "zeta_range" in gap or "radius_range_m" in gap:
            raise ExperimentError(
                "gap.zeta_range/radius_range_m is retired; configure one "
                "explicit gap.physical_interval_m in metres"
            )
        fractions = dict(payload.get("fractions", {}) or {})
        return cls(
            split_seed=int(payload.get("split_seed", 20261201)),
            validation_seed=int(payload.get("validation_seed", 20261203)),
            test_seed=int(payload.get("test_seed", 20261204)),
            diagnostic_seed=int(payload.get("diagnostic_seed", 20261205)),
            block_frames=int(payload.get("block_frames", 10)),
            n_strata=int(payload.get("n_strata", 3)),
            train_fraction=float(fractions.get("train", 0.70)),
            validation_fraction=float(fractions.get("validation", 0.15)),
            test_fraction=float(fractions.get("test", 0.15)),
            station_fractions=tuple(
                float(value) for value in payload.get(
                    "station_fractions", (1.0, 0.50, 0.10)
                )
            ),
            station_position_tolerance_m=float(
                payload.get("station_position_tolerance_m", 1.0e-9)
            ),
            min_station_frames=int(payload.get("min_station_frames", 1)),
            validation_max_points_per_case=int(
                payload.get("validation_max_points_per_case", 8192)
            ),
            test_max_points_per_case=int(
                payload.get("test_max_points_per_case", 16384)
            ),
            min_candidate_frames=int(payload.get("min_candidate_frames", 9)),
            gap_requested=bool(gap.get("enabled", False)),
            gap_physical_interval_m=(
                gap.get("physical_interval_m")
                if gap.get("enabled", False) else None
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "split_seed": self.split_seed,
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
            "station_fractions": list(self.station_fractions),
            "station_position_tolerance_m": self.station_position_tolerance_m,
            "min_station_frames": self.min_station_frames,
            "validation_max_points_per_case": self.validation_max_points_per_case,
            "test_max_points_per_case": self.test_max_points_per_case,
            "min_candidate_frames": self.min_candidate_frames,
            "gap": {
                "enabled": self.gap_requested,
                "physical_interval_m": (
                    None if self.gap_physical_interval_m is None
                    else list(self.gap_physical_interval_m)
                ),
                "closed_interval": True,
            },
            "algorithm": (
                "contiguous time blocks stratified to 70/15/15; the initial "
                "block is forced to train"
            ),
            "station_policy": (
                "stable physical positions derived only from training rows; "
                "A=100%, B=50% subset of A, C=10% subset of B"
            ),
            "gap_policy": (
                "one closed physical interval in metres; identical boundaries "
                "on every frame; original-invalid and removed rows are separate"
            ),
        }


def _tolerance(value: float) -> float:
    return 1.0e-15 * max(1.0, abs(float(value)))


def candidate_frames(case: CaseData) -> np.ndarray:
    times = np.asarray(case.contact.times, dtype=np.float64)
    has_observation = np.zeros(times.size, dtype=bool)
    if case.observations.size:
        has_observation[np.asarray(case.observations.frame_index, np.int64)] = True
    in_range = (
        (times >= float(case.t0) - _tolerance(case.t0))
        & (times <= float(case.t_end) + _tolerance(case.t_end))
    )
    contact_ok = np.asarray(case.contact.valid, bool) & np.asarray(
        [case.shock.has_slope(float(t)) for t in times], dtype=bool
    )
    return np.flatnonzero(in_range & (has_observation | contact_ok))


def _allocate_counts(
    total: int, sizes: Sequence[int], *, ensure_one: bool = True,
) -> list[int]:
    sizes = [int(value) for value in sizes]
    count = len(sizes)
    if total < 0 or total > sum(sizes):
        raise ExperimentError("invalid block allocation request")
    if total == 0:
        return [0] * count
    allocation = [0] * count
    remaining = int(total)
    order = sorted(range(count), key=lambda i: (-sizes[i], i))
    if ensure_one and remaining >= count:
        for index in order:
            if sizes[index] and remaining:
                allocation[index] = 1
                remaining -= 1
    spare = [sizes[i] - allocation[i] for i in range(count)]
    active = [i for i in range(count) if spare[i] > 0]
    weights = {i: max(sizes[i], 1) for i in active}
    raw = {i: remaining * weights[i] / sum(weights.values()) for i in active}
    for index in active:
        take = min(int(math.floor(raw[index])), spare[index])
        allocation[index] += take
        remaining -= take
    leftovers = sorted(
        (i for i in active if allocation[i] < sizes[i]),
        key=lambda i: (-(raw[i] - math.floor(raw[i])), -sizes[i], i),
    )
    while remaining:
        progressed = False
        for index in leftovers:
            if remaining and allocation[index] < sizes[index]:
                allocation[index] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise ExperimentError("could not allocate time blocks")
    return allocation


def build_frame_split(
    frames: np.ndarray,
    settings: SplitSettings,
    *,
    n_frames: int | None = None,
) -> dict[str, Any]:
    frames = np.asarray(frames, dtype=np.int64)
    if frames.size < settings.min_candidate_frames or np.any(np.diff(frames) <= 0):
        raise ExperimentError("candidate frames are insufficient or not ordered")
    total_frames = int(n_frames if n_frames is not None else frames.max() + 1)
    blocks = [
        frames[index:index + settings.block_frames]
        for index in range(0, frames.size, settings.block_frames)
    ]
    n_blocks = len(blocks)
    if n_blocks < settings.n_strata:
        raise ExperimentError("not enough blocks for all time strata")
    strata = [
        min(settings.n_strata - 1, index * settings.n_strata // n_blocks)
        for index in range(n_blocks)
    ]
    sizes = [strata.count(value) for value in range(settings.n_strata)]
    n_validation = int(math.floor(settings.validation_fraction * n_blocks + 0.5))
    n_test = int(math.floor(settings.test_fraction * n_blocks + 0.5))
    if n_validation < 1 or n_test < 1 or n_validation + n_test >= n_blocks:
        raise ExperimentError("time-block split must leave all three sets nonempty")
    validation_alloc = _allocate_counts(n_validation, sizes)
    test_alloc = _allocate_counts(n_test, sizes)
    train_alloc = [
        sizes[i] - validation_alloc[i] - test_alloc[i]
        for i in range(len(sizes))
    ]
    if any(value <= 0 for value in train_alloc):
        raise ExperimentError("each time stratum needs at least one train block")
    assignment = np.full(n_blocks, -1, dtype=np.int8)
    for stratum in range(settings.n_strata):
        indices = [i for i, value in enumerate(strata) if value == stratum]
        rng = np.random.default_rng(settings.split_seed + 1009 * (stratum + 1))
        order = [indices[i] for i in rng.permutation(len(indices))]
        cursor = 0
        for block in order[:validation_alloc[stratum]]:
            assignment[block] = SPLIT_CODES["validation"]
        cursor += validation_alloc[stratum]
        for block in order[cursor:cursor + test_alloc[stratum]]:
            assignment[block] = SPLIT_CODES["test"]
        cursor += test_alloc[stratum]
        for block in order[cursor:]:
            assignment[block] = SPLIT_CODES["train"]
    if assignment[0] != SPLIT_CODES["train"]:
        swap = next(
            (i for i in range(n_blocks) if assignment[i] == SPLIT_CODES["train"]),
            None,
        )
        if swap is None:
            raise ExperimentError("initial block cannot be assigned to training")
        assignment[0], assignment[swap] = assignment[swap], assignment[0]
    frame_split = np.full(total_frames, -1, dtype=np.int8)
    blocks_meta = []
    for index, block in enumerate(blocks):
        frame_split[block] = assignment[index]
        blocks_meta.append({
            "block": index,
            "stratum": int(strata[index]),
            "split": SPLIT_NAMES[int(assignment[index])],
            "frames": [int(block[0]), int(block[-1])],
            "n_frames": int(block.size),
        })
    return {
        "frame_split": frame_split,
        "blocks": blocks_meta,
        "block_counts": {
            name: int(np.count_nonzero(assignment == code))
            for name, code in SPLIT_CODES.items()
        },
        "frame_counts": {
            name: int(np.count_nonzero(frame_split == code))
            for name, code in SPLIT_CODES.items()
        },
        "candidate_frames": frames,
    }


def _valid_any(store: AirObservationStore) -> np.ndarray:
    return (
        np.asarray(store.valid_density, bool)
        | np.asarray(store.valid_velocity, bool)
        | np.asarray(store.valid_pressure, bool)
    )


def _field_counts(store: AirObservationStore, rows: np.ndarray) -> dict[str, int]:
    rows = np.asarray(rows, dtype=np.int64)
    return {
        "rho": int(np.count_nonzero(np.asarray(store.valid_density, bool)[rows])),
        "u": int(np.count_nonzero(np.asarray(store.valid_velocity, bool)[rows])),
        "p": int(np.count_nonzero(np.asarray(store.valid_pressure, bool)[rows])),
    }


def _frame_count(fraction: float, total: int) -> int:
    return max(
        1,
        int((Decimal(str(fraction)) * int(total)).to_integral_value(
            rounding=ROUND_HALF_UP
        )),
    )


def _spread_indices(values: np.ndarray, count: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if count == values.size:
        return np.arange(count)
    ranks = np.arange(count)
    targets = (ranks + 0.5) / count
    right = np.searchsorted(values, targets).clip(0, values.size - 1)
    left = np.maximum(0, right - 1)
    nearest = np.where(
        np.abs(values[left] - targets) <= np.abs(values[right] - targets),
        left, right,
    )
    offsets = np.clip(nearest - ranks, 0, values.size - count)
    return ranks + np.maximum.accumulate(offsets)


def _stratified_eval_rows(
    rows: np.ndarray,
    frame_index: np.ndarray,
    cap: int,
    seed: int,
) -> np.ndarray:
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    if not cap or rows.size <= cap:
        return rows
    frames = np.unique(frame_index[rows])
    rng = np.random.default_rng(seed)
    grouped = {int(f): rows[frame_index[rows] == f] for f in frames}
    if frames.size > cap:
        picked = []
        for frame in frames[:cap]:
            values = grouped[int(frame)]
            picked.append(int(values[int(rng.integers(values.size))]))
        return np.sort(np.asarray(picked, dtype=np.int64))
    sizes = np.asarray([grouped[int(f)].size for f in frames], dtype=np.int64)
    raw = cap * sizes / float(sizes.sum())
    base = np.maximum(1, np.floor(raw).astype(np.int64))
    remaining = cap - int(base.sum())
    order = sorted(
        range(frames.size), key=lambda i: (-(raw[i] - math.floor(raw[i])), -sizes[i], i)
    )
    if remaining > 0:
        for index in order:
            if remaining and base[index] < sizes[index]:
                base[index] += 1
                remaining -= 1
    if remaining < 0:
        for index in reversed(order):
            while remaining < 0 and base[index] > 1:
                base[index] -= 1
                remaining += 1
    picks = []
    for index, frame in enumerate(frames):
        values = grouped[int(frame)]
        picks.append(rng.permutation(values)[:int(base[index])])
    return np.sort(np.concatenate(picks).astype(np.int64))


def _station_registry(
    case: CaseData,
    training_rows: np.ndarray,
    settings: SplitSettings,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    radius = np.asarray(case.observations.radius, dtype=np.float64)
    training_rows = np.asarray(training_rows, dtype=np.int64)
    if training_rows.size == 0:
        raise ExperimentError("training rows define no physical stations")
    unique = np.unique(radius[training_rows])
    groups: list[list[float]] = []
    tolerance = settings.station_position_tolerance_m
    for value in unique:
        if not groups or abs(value - groups[-1][-1]) > tolerance:
            groups.append([float(value)])
        else:
            groups[-1].append(float(value))
    positions = np.asarray([float(np.mean(group)) for group in groups], dtype=np.float64)
    right = np.searchsorted(positions, radius).clip(0, positions.size - 1)
    left = np.maximum(0, right - 1)
    nearest = np.where(
        np.abs(radius - positions[left]) <= np.abs(radius - positions[right]),
        left, right,
    )
    mapped = np.where(np.abs(radius - positions[nearest]) <= tolerance, nearest, -1)
    bad = training_rows[mapped[training_rows] < 0]
    if bad.size:
        raise ExperimentError(
            f"case {case.case_id!r}: {bad.size} training rows do not map to a "
            "fixed physical station within station_position_tolerance_m"
        )
    frames = np.asarray(case.observations.frame_index, dtype=np.int64)
    pairs = np.unique(np.stack([frames[training_rows], mapped[training_rows]], axis=1), axis=0)
    station_frames = np.bincount(pairs[:, 1], minlength=positions.size)
    if np.any(station_frames < settings.min_station_frames):
        bad_stations = np.flatnonzero(
            station_frames < settings.min_station_frames
        )
        raise ExperimentError(
            f"case {case.case_id!r}: {bad_stations.size} physical station(s) "
            f"appear in fewer than {settings.min_station_frames} training frame(s)"
        )
    ids = np.asarray([
        f"{case.case_id}:station:{index:06d}:{value:.16e}"
        for index, value in enumerate(positions)
    ])
    return positions, ids, {
        "id_source": "derived_from_training_physical_positions",
        "training_only": True,
        "original_cell_id_used": False,
        "position_tolerance_m": tolerance,
        "min_frames_observed": int(station_frames.min()),
        "max_frames_observed": int(station_frames.max()),
        "n_positions_repeated_across_frames": int(
            np.count_nonzero(station_frames >= 2)
        ),
        "n_stations": int(positions.size),
    }


def _nested_station_indices(
    positions: np.ndarray, settings: SplitSettings,
) -> dict[str, np.ndarray]:
    current = np.arange(positions.size, dtype=np.int64)
    tiers = {"1.00": current.copy()}
    for fraction in settings.station_fractions[1:]:
        count = min(current.size, _frame_count(fraction, positions.size))
        local = _spread_indices(positions[current], count)
        current = current[local]
        tiers[budget_key(fraction)] = current.copy()
    return tiers


def build_label_pools(
    case: CaseData,
    frame_split: np.ndarray,
    settings: SplitSettings,
) -> dict[str, np.ndarray]:
    store = case.observations
    n_frames = int(case.contact.times.size)
    frame_split = np.asarray(frame_split, dtype=np.int8)
    if frame_split.size != n_frames:
        raise ExperimentError("frame split does not cover the case")
    frames = np.asarray(store.frame_index, dtype=np.int64)
    times = np.asarray(store.time, dtype=np.float64)
    radius = np.asarray(store.radius, dtype=np.float64)
    tolerance = _tolerance(float(case.t0))
    in_range = (
        (times >= float(case.t0) - tolerance)
        & (times <= float(case.t_end) + tolerance)
    )
    initial = np.abs(times - float(case.t0)) <= tolerance
    valid_any = _valid_any(store)
    in_train = frame_split[frames] == SPLIT_CODES["train"]
    candidate = np.flatnonzero(in_range & in_train & ~initial & valid_any)
    positions, station_ids, station_meta = _station_registry(
        case, candidate, settings
    )

    # Recompute mapping here so every original row, including held-out rows,
    # has an explicit registry lookup.  Unmatched test rows retain -1.
    right = np.searchsorted(positions, radius).clip(0, positions.size - 1)
    left = np.maximum(0, right - 1)
    nearest = np.where(
        np.abs(radius - positions[left]) <= np.abs(radius - positions[right]),
        left, right,
    )
    station_index = np.where(
        np.abs(radius - positions[nearest])
        <= settings.station_position_tolerance_m,
        nearest, -1,
    ).astype(np.int64)

    station_sets = _nested_station_indices(positions, settings)
    out: dict[str, np.ndarray] = {
        "frame_split": frame_split,
        "station_positions_m": positions,
        "station_ids": station_ids,
        "observation_station_index": station_index,
        "air_candidate_rows": candidate,
        "air_common_initial_rows": np.flatnonzero(
            in_range & initial & valid_any
        ),
        "contact_usable": np.flatnonzero(
            np.asarray(case.contact.valid, bool)
            & np.asarray([
                case.shock.has_slope(float(value))
                for value in case.contact.times
            ], dtype=bool)
        ),
    }
    candidate_station_rows = np.flatnonzero(in_range & in_train & ~initial)
    for key, selected in station_sets.items():
        allowed_stations = np.zeros(positions.size, dtype=bool)
        allowed_stations[selected] = True
        rows = candidate_station_rows[
            valid_any[candidate_station_rows]
            & (station_index[candidate_station_rows] >= 0)
            & allowed_stations[np.maximum(station_index[candidate_station_rows], 0)]
        ]
        out[f"station_indices::{key}"] = selected.astype(np.int64)
        out[f"air_budget_rows::{key}"] = np.sort(rows.astype(np.int64))
        out[f"air_budget_counts::{key}"] = np.bincount(
            frames[rows], minlength=n_frames
        ).astype(np.int64)

    # Station status is kept for every frame.  Original invalidity and absence
    # are distinct states; gap removal is stored separately.
    seen = np.zeros((n_frames, positions.size), dtype=np.int16)
    seen_valid = np.zeros((n_frames, positions.size), dtype=bool)
    usable_rows = np.flatnonzero(
        in_range & (station_index >= 0) & (frames >= 0) & (frames < n_frames)
    )
    np.add.at(
        seen,
        (frames[usable_rows], station_index[usable_rows]),
        1,
    )
    valid_rows = usable_rows[valid_any[usable_rows]]
    seen_valid[frames[valid_rows], station_index[valid_rows]] = True
    status = np.full((n_frames, positions.size), STATION_NOT_OBSERVED, dtype=np.int8)
    present = seen > 0
    status[present & (seen == 1) & seen_valid] = STATION_VALID
    status[present & (seen == 1) & ~seen_valid] = STATION_ORIGINAL_INVALID
    status[present & (seen > 1)] = STATION_DUPLICATE_AMBIGUOUS
    out["station_frame_status"] = status

    def split_rows(name: str, *, before_gap: bool = False) -> np.ndarray:
        mask = (
            in_range & ~initial & valid_any
            & (frame_split[frames] == SPLIT_CODES[name])
        )
        return np.flatnonzero(mask)

    validation_before = split_rows("validation", before_gap=True)
    test_before = split_rows("test", before_gap=True)
    validation_eval_base = _stratified_eval_rows(
        validation_before, frames, settings.validation_max_points_per_case,
        settings.validation_seed,
    )
    test_eval = _stratified_eval_rows(
        test_before, frames, settings.test_max_points_per_case,
        settings.test_seed,
    )
    out.update({
        "air_validation_rows_before_gap": validation_before.astype(np.int64),
        "air_validation_eval_rows_before_gap": validation_eval_base.astype(np.int64),
        "air_test_rows": test_before.astype(np.int64),
        "air_test_eval_rows": test_eval.astype(np.int64),
    })
    if settings.gap_physical_interval_m is None:
        out["gap_membership_mask"] = np.zeros(store.size, dtype=bool)
        out["gap_removed_train_rows"] = np.zeros(0, dtype=np.int64)
        out["gap_train_rows"] = out["air_budget_rows::1.00"].copy()
        out["gap_train_counts"] = out["air_budget_counts::1.00"].copy()
        out["gap_removed_counts"] = np.zeros(n_frames, dtype=np.int64)
        out["air_validation_rows_in_gap"] = np.zeros(0, dtype=np.int64)
        out["air_validation_rows"] = validation_before.astype(np.int64)
        out["air_validation_eval_rows"] = validation_eval_base.astype(np.int64)
        out["gap_test_rows"] = np.zeros(0, dtype=np.int64)
        out["gap_outside_test_rows"] = test_eval.copy()
        out["gap_removed_train_reason"] = np.zeros(store.size, dtype=np.int8)
    else:
        lo, hi = settings.gap_physical_interval_m
        tolerance_m = settings.station_position_tolerance_m
        inside = (radius >= lo - tolerance_m) & (radius <= hi + tolerance_m)
        out["gap_membership_mask"] = inside
        full = out["air_budget_rows::1.00"]
        removed = full[inside[full]]
        kept = full[~inside[full]]
        if removed.size == 0 or kept.size == 0:
            raise ExperimentError(
                "fixed physical gap removes no A training rows or removes all"
            )
        out["gap_removed_train_rows"] = removed.astype(np.int64)
        out["gap_train_rows"] = kept.astype(np.int64)
        out["gap_train_counts"] = np.bincount(
            frames[kept], minlength=n_frames
        ).astype(np.int64)
        out["gap_removed_counts"] = np.bincount(
            frames[removed], minlength=n_frames
        ).astype(np.int64)
        val_in = validation_before[inside[validation_before]]
        val_out = validation_before[~inside[validation_before]]
        val_eval_out = _stratified_eval_rows(
            val_out, frames, settings.validation_max_points_per_case,
            settings.validation_seed,
        )
        if not val_out.size or not val_eval_out.size:
            raise ExperimentError("fixed physical gap leaves no validation rows outside")
        gap_test = test_eval[inside[test_eval]]
        outside_test = test_eval[~inside[test_eval]]
        if not gap_test.size or not outside_test.size:
            raise ExperimentError(
                "fixed physical gap leaves an empty inside/outside canonical test set"
            )
        out["air_validation_rows_in_gap"] = val_in.astype(np.int64)
        out["air_validation_rows"] = val_out.astype(np.int64)
        out["air_validation_eval_rows"] = val_eval_out.astype(np.int64)
        out["gap_test_rows"] = gap_test.astype(np.int64)
        out["gap_outside_test_rows"] = outside_test.astype(np.int64)
        reason = np.zeros(store.size, dtype=np.int8)
        reason[removed] = 1
        out["gap_removed_train_reason"] = reason
    contact_valid = np.asarray(case.contact.valid, bool)
    slope = np.asarray([
        case.shock.has_slope(float(value)) for value in case.contact.times
    ], dtype=bool)
    usable = contact_valid & slope
    out.update({
        "contact_train": np.flatnonzero(
            usable & (frame_split == SPLIT_CODES["train"])
        ),
        "contact_validation": np.flatnonzero(
            usable & (frame_split == SPLIT_CODES["validation"])
        ),
        "contact_test": np.flatnonzero(
            usable & (frame_split == SPLIT_CODES["test"])
        ),
        "contact_initial": np.flatnonzero(
            usable & (np.abs(case.contact.times - float(case.t0)) <= tolerance)
        ),
    })
    if not all(out[name].size for name in ("contact_train", "contact_validation", "contact_test")):
        raise ExperimentError("time split left an empty contact split")
    # Keep station metadata available to build_manifest without a second scan.
    out["_station_meta"] = np.asarray([canonical_json(station_meta)])
    return out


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


def manifest_digest(
    metadata: Mapping[str, Any], arrays: Mapping[str, np.ndarray],
) -> str:
    digest = hashlib.sha256()
    filtered = {
        key: copy.deepcopy(value)
        for key, value in metadata.items()
        if key not in ("manifest_digest", "created_utc")
    }
    digest.update(canonical_json(filtered).encode("utf-8"))
    for key in sorted(arrays):
        value = np.ascontiguousarray(np.asarray(arrays[key]))
        digest.update(key.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(str(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def _frame_ids(case: CaseData) -> np.ndarray:
    raw = (
        np.asarray(case.raw_times_s, dtype=np.float64)
        if case.raw_times_s is not None else np.zeros(case.contact.times.size)
    )
    return np.asarray([
        f"{case.case_id}:frame:{index:06d}:{float(value):.16e}"
        for index, value in enumerate(raw)
    ])


def _contact_ids(case: CaseData) -> np.ndarray:
    return np.asarray([
        value.replace(":frame:", ":contact:")
        for value in _frame_ids(case)
    ])


def _standard_metadata(path: Path | str | None) -> dict[str, Any] | None:
    if path is None or not Path(path).exists():
        return None
    target = Path(path)
    if target.is_dir():
        file = target / "metadata.json"
        return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None
    with np.load(target, allow_pickle=False) as archive:
        return json.loads(str(archive["metadata"])) if "metadata" in archive.files else None


def _standard_digest(path: Path | str | None) -> dict[str, Any] | None:
    if path is None or not Path(path).exists():
        return None
    from .one_d import standard_source_digest
    try:
        return standard_source_digest(Path(path))
    except Exception as error:  # pragma: no cover - provenance failure path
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
        raise ExperimentError("at least one case is required")
    standard_paths = dict(standard_paths or {})
    metadata: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "version": MANIFEST_VERSION,
        "protocol": PROTOCOL_NAME,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code": dict(code or {}),
        "config": dict(config or {}),
        "settings": settings.as_dict(),
        "cases": [],
    }
    arrays: dict[str, np.ndarray] = {}
    for case in cases:
        frames = candidate_frames(case)
        split = build_frame_split(
            frames, settings, n_frames=int(case.contact.times.size)
        )
        pools = build_label_pools(case, split["frame_split"], settings)
        station_meta = json.loads(str(pools.pop("_station_meta")[0]))
        cache_path = cache_paths.get(case.case_id)
        if cache_path is None:
            raise ExperimentError(f"case {case.case_id!r} has no cache fingerprint")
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
        full = pools["air_budget_rows::1.00"]
        gap = settings.gap_physical_interval_m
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
            "frame_split": {
                "candidate_frames": int(frames.size),
                "blocks": split["blocks"],
                "block_counts": split["block_counts"],
                "frame_counts": split["frame_counts"],
            },
            "stations": station_meta,
            "labels": {
                "air_observation_rows": int(store.size),
                "air_valid": _field_counts(
                    store, np.arange(store.size, dtype=np.int64)
                ),
                "air_candidate_train_rows": int(
                    pools["air_candidate_rows"].size
                ),
                "air_validation_rows_before_gap": int(
                    pools["air_validation_rows_before_gap"].size
                ),
                "air_validation_rows_in_gap": int(
                    pools["air_validation_rows_in_gap"].size
                ),
                "air_validation_rows": int(pools["air_validation_rows"].size),
                "air_validation_eval_rows_before_gap": int(
                    pools["air_validation_eval_rows_before_gap"].size
                ),
                "air_validation_eval_rows": int(
                    pools["air_validation_eval_rows"].size
                ),
                "air_test_rows": int(pools["air_test_rows"].size),
                "air_test_eval_rows": int(pools["air_test_eval_rows"].size),
                "contact_train": int(pools["contact_train"].size),
                "contact_validation": int(pools["contact_validation"].size),
                "contact_test": int(pools["contact_test"].size),
                "air_budget": {},
            },
            "stable_ids": {
                "observation": (
                    "(case_id, original_row_index) qualified by cache_sha256"
                ),
                "frame": "<case_id>:frame:<raw_index>:<raw_time_s>",
                "contact": "<case_id>:contact:<raw_index>:<raw_time_s>",
            },
        }
        for key in ("1.00", "0.50", "0.10"):
            rows = pools[f"air_budget_rows::{key}"]
            stations = pools[f"station_indices::{key}"]
            counts = pools[f"air_budget_counts::{key}"]
            entry["labels"]["air_budget"][key] = {
                "station_fraction": float(key),
                "station_rows": int(stations.size),
                "rows": int(rows.size),
                "valid": _field_counts(store, rows),
                "present_frames": int(np.count_nonzero(counts)),
                "min_points_per_present_frame": int(counts[counts > 0].min()),
                "max_points_per_present_frame": int(counts.max()),
            }
        if gap is not None:
            removed = pools["gap_removed_train_rows"]
            gap_test = pools["gap_test_rows"]
            outside = pools["gap_outside_test_rows"]
            entry["labels"]["gap"] = {
                "physical_interval_m": list(gap),
                "closed_interval": True,
                "boundary_tolerance_m": settings.station_position_tolerance_m,
                "removed_training_rows": int(removed.size),
                "train_rows_outside_gap": int(pools["gap_train_rows"].size),
                "validation_rows_excluded": int(
                    pools["air_validation_rows_in_gap"].size
                ),
                "validation_rows_outside_gap": int(
                    pools["air_validation_rows"].size
                ),
                "inside_test_rows": int(gap_test.size),
                "outside_test_rows": int(outside.size),
                "test_rows_evaluated": int(gap_test.size + outside.size),
                "removed_rows_are_original_valid": True,
                "original_invalid_state_is_separate": True,
                "note": (
                    "the same closed physical-radius interval is removed from "
                    "all training and validation frames; test references remain"
                ),
            }
        else:
            entry["labels"]["gap"] = None
        metadata["cases"].append(entry)
        for name, value in pools.items():
            arrays[f"{case.case_id}::{name}"] = np.asarray(value)
        arrays[f"{case.case_id}::frame_ids"] = _frame_ids(case)
        arrays[f"{case.case_id}::contact_ids"] = _contact_ids(case)
        arrays[f"{case.case_id}::frame_times_model_s"] = np.asarray(
            case.contact.times, dtype=np.float64
        )
    metadata["repo_root"] = None if repo_root is None else str(repo_root)
    metadata["manifest_digest"] = manifest_digest(metadata, arrays)
    return SplitManifest(metadata=metadata, arrays=arrays)


def save_manifest(manifest: SplitManifest, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = copy.deepcopy(manifest.metadata)
    metadata["manifest_digest"] = manifest.digest()
    payload = {"metadata": np.asarray(json.dumps(metadata, default=str))}
    payload.update({key: np.asarray(value) for key, value in manifest.arrays.items()})
    np.savez_compressed(path, **payload)
    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    manifest.metadata = metadata
    manifest.path = path
    return path


def load_manifest(path: Path | str) -> SplitManifest:
    path = Path(path)
    if not path.is_file():
        raise ExperimentError(f"split manifest {path} does not exist")
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if metadata.get("format") != MANIFEST_FORMAT:
            raise ExperimentError("file is not a split manifest")
        if metadata.get("version") != MANIFEST_VERSION:
            raise ExperimentError(
                f"manifest version {metadata.get('version')!r} is not "
                f"{MANIFEST_VERSION}; old experiment products are not accepted"
            )
        arrays = {
            name: np.asarray(archive[name])
            for name in archive.files if name != "metadata"
        }
    if metadata.get("protocol") != PROTOCOL_NAME:
        raise ExperimentError("manifest belongs to a retired experiment protocol")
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
    problems: list[str] = []
    if manifest.digest() != manifest.metadata.get("manifest_digest"):
        problems.append("manifest digest mismatch")
    if config_sha256 is not None:
        if manifest.metadata.get("config", {}).get("sha256") != config_sha256:
            problems.append("configuration fingerprint mismatch")
    if code is not None and manifest.metadata.get("code") != dict(code):
        message = "code fingerprint differs from the manifest"
        if require_code_match:
            problems.append(message)
    try:
        settings = SplitSettings.from_mapping(manifest.metadata.get("settings"))
        rebuilt = build_manifest(
            cases,
            settings,
            cache_paths=cache_paths,
            config=manifest.metadata.get("config"),
            code=manifest.metadata.get("code"),
            repo_root=manifest.metadata.get("repo_root"),
        )
        if set(rebuilt.arrays) != set(manifest.arrays):
            problems.append("manifest array membership differs from rebuilt pools")
        else:
            for key in sorted(rebuilt.arrays):
                if not np.array_equal(
                    np.asarray(rebuilt.arrays[key]),
                    np.asarray(manifest.arrays[key]),
                ):
                    problems.append(f"{key} differs from rebuilt membership")
    except (ExperimentError, KeyError, ValueError, TypeError) as error:
        problems.append(str(error))
    return {
        "ok": not problems,
        "manifest_digest": manifest.metadata.get("manifest_digest"),
        "recomputed_digest": manifest.digest(),
        "problems": problems,
        "cases": [
            {"case_id": case.case_id, "problems": problems}
            for case in cases
        ],
    }


def subset_contact_table(
    contact: ContactIntervalTable, indices: np.ndarray,
) -> ContactIntervalTable:
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size and np.any(np.diff(indices) <= 0):
        raise ExperimentError("contact indices must be strictly increasing")
    return ContactIntervalTable(
        case_id=contact.case_id,
        times=contact.times[indices],
        low=contact.low[indices],
        up=contact.up[indices],
        valid=contact.valid[indices],
        reasons=[contact.reasons[i] for i in indices] if contact.reasons else [],
        reference=None if contact.reference is None else contact.reference[indices],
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
    if gap:
        if manifest.case_entry(case.case_id).get("labels", {}).get("gap") is None:
            raise ExperimentError("gap training requested without a fixed physical interval")
        allowed = manifest.case_array(case.case_id, "gap_train_rows")
    else:
        if budget is None:
            raise ExperimentError("budget fraction is required")
        allowed = manifest.case_array(
            case.case_id, f"air_budget_rows::{budget_key(budget)}"
        )
    initial = manifest.case_array(case.case_id, "air_common_initial_rows")
    rows = np.union1d(allowed, initial)
    mask = np.zeros(case.observations.size, dtype=bool)
    mask[rows] = True
    return replace(
        case,
        observations=case.observations.subset(mask),
        contact=subset_contact_table(
            case.contact, manifest.case_array(case.case_id, "contact_train")
        ),
    )


def validation_case(case: CaseData) -> CaseData:
    return replace(case, role="validation")


def make_fixed_batch(
    case: CaseData,
    rows: Sequence[int],
    contact_indices: Sequence[int],
) -> CaseBatch:
    if torch is None:  # pragma: no cover
        raise ExperimentError("PyTorch is required")
    rows = np.asarray(rows, dtype=np.int64)
    contacts = np.asarray(contact_indices, dtype=np.int64)
    store = case.observations
    empty = torch.zeros(0, dtype=torch.float64)
    return CaseBatch(
        case_id=case.case_id,
        t_pde=empty,
        zeta_pde=empty,
        t_ic=empty,
        zeta_ic=empty,
        t_right=empty,
        t_data=torch.as_tensor(store.time[rows], dtype=torch.float64),
        radius_data=torch.as_tensor(store.radius[rows], dtype=torch.float64),
        rho_data=torch.as_tensor(store.density[rows], dtype=torch.float64),
        u_data=torch.as_tensor(store.velocity[rows], dtype=torch.float64),
        p_data=torch.as_tensor(store.pressure[rows], dtype=torch.float64),
        valid_rho=torch.as_tensor(store.valid_density[rows], dtype=torch.bool),
        valid_u=torch.as_tensor(store.valid_velocity[rows], dtype=torch.bool),
        valid_p=torch.as_tensor(store.valid_pressure[rows], dtype=torch.bool),
        t_contact=torch.as_tensor(case.contact.times[contacts], dtype=torch.float64),
        low_contact=torch.as_tensor(case.contact.low[contacts], dtype=torch.float64),
        up_contact=torch.as_tensor(case.contact.up[contacts], dtype=torch.float64),
        contact_reference=(
            None if case.contact.reference is None
            else torch.as_tensor(case.contact.reference[contacts], dtype=torch.float64)
        ),
        data_row_index=rows,
        contact_row_index=contacts,
    )


def fixed_batch_for_split(
    case: CaseData,
    manifest: SplitManifest,
    split: str,
    *,
    gap: bool = False,
) -> CaseBatch:
    if split == "validation":
        rows = manifest.case_array(
            case.case_id,
            "air_validation_eval_rows" if gap
            else "air_validation_eval_rows_before_gap",
        )
        contacts = manifest.case_array(case.case_id, "contact_validation")
    elif split == "test":
        rows = manifest.case_array(case.case_id, "air_test_eval_rows")
        contacts = manifest.case_array(case.case_id, "contact_test")
    elif split == "gap":
        if manifest.case_entry(case.case_id).get("labels", {}).get("gap") is None:
            raise ExperimentError("gap split requires a fixed physical interval")
        rows = manifest.case_array(case.case_id, "gap_test_rows")
        contacts = np.zeros(0, dtype=np.int64)
    else:
        raise ExperimentError(f"unknown split {split!r}")
    return make_fixed_batch(case, rows, contacts)


class LabelAccessTracker:
    """Stable original-row accounting independent of a restricted case view."""

    def __init__(
        self,
        case_id: str,
        n_observation_rows: int,
        n_contact_frames: int,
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
                key: np.asarray(value, dtype=bool).reshape(-1)
                for key, value in valid_masks.items()
            }
            for key, value in self.valid_masks.items():
                if value.size != self.n_observation_rows:
                    raise ExperimentError(f"valid mask {key!r} has wrong length")

    def record_batch(self, case: CaseData, batch: CaseBatch) -> None:
        rows = getattr(batch, "data_row_index", None)
        if rows is not None:
            rows = np.asarray(rows, dtype=np.int64)
            if rows.size and (rows.min() < 0 or rows.max() >= self.n_observation_rows):
                raise ExperimentError("batch row index is outside the original cache")
            self.air_visits[rows] = True
            self.air_draws += int(rows.size)
            masks = self.valid_masks or {
                "rho": case.observations.valid_density,
                "u": case.observations.valid_velocity,
                "p": case.observations.valid_pressure,
            }
            for key, mask in masks.items():
                self.air_field_draws[key] += int(np.count_nonzero(mask[rows]))
        frames = getattr(batch, "contact_row_index", None)
        if frames is not None:
            frames = np.asarray(frames, dtype=np.int64)
            if frames.size and (
                frames.min() < 0 or frames.max() >= self.n_contact_frames
            ):
                raise ExperimentError("contact row index is outside the original cache")
            self.contact_visits[frames] = True
            self.contact_draws += int(frames.size)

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
        if payload.get("case_id") != self.case_id:
            raise ExperimentError("label tracker checkpoint belongs to another case")
        air = np.asarray(payload.get("air_visits"), dtype=bool)
        contact = np.asarray(payload.get("contact_visits"), dtype=bool)
        if air.size != self.n_observation_rows or contact.size != self.n_contact_frames:
            raise ExperimentError("label tracker checkpoint shape mismatch")
        self.air_visits = air.copy()
        self.contact_visits = contact.copy()
        self.air_draws = int(payload.get("air_draws", 0))
        self.contact_draws = int(payload.get("contact_draws", 0))
        self.air_field_draws = {
            key: int(value)
            for key, value in dict(payload.get("air_field_draws", {})).items()
        }

    def summary(
        self,
        *,
        allowed_air_rows: np.ndarray | None = None,
        common_initial_rows: np.ndarray | None = None,
        allowed_contact_frames: np.ndarray | None = None,
        case: CaseData | None = None,
    ) -> dict[str, Any]:
        allowed = np.asarray(
            [] if allowed_air_rows is None else allowed_air_rows, dtype=np.int64
        )
        initial = np.asarray(
            [] if common_initial_rows is None else common_initial_rows, dtype=np.int64
        )
        contacts = np.asarray(
            [] if allowed_contact_frames is None else allowed_contact_frames,
            dtype=np.int64,
        )
        return {
            "case_id": self.case_id,
            "allowed_unique_air_rows": int(allowed.size),
            "allowed_common_initial_rows": int(initial.size),
            "visited_unique_air_rows": int(np.count_nonzero(self.air_visits)),
            "visited_allowed_rows": int(
                np.count_nonzero(self.air_visits[allowed])
            ) if allowed.size else 0,
            "total_air_draws": int(self.air_draws),
            "air_field_valid_draws": dict(self.air_field_draws),
            "allowed_contact_frames": int(contacts.size),
            "visited_contact_frames": int(np.count_nonzero(self.contact_visits)),
            "total_contact_draws": int(self.contact_draws),
        }


def experiment_id(condition: str, mode: str) -> str:
    if condition not in CONDITIONS or mode not in MODE_BY_NUMBER:
        raise ExperimentError(f"invalid condition/mode {condition!r}/{mode!r}")
    return f"{condition}{MODE_BY_NUMBER[mode]}"


def training_signature(
    config: Any,
    *,
    networks: Mapping[str, Any],
    time_input: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL_NAME,
        "train_config": {
            name: getattr(config, name) for name in config.__dataclass_fields__
        },
        "networks": {
            name: {"describe": value.describe(), "dtype": str(value.dtype)}
            for name, value in networks.items()
        },
        "time_input": dict(time_input),
        "data_weight_policy": {
            "function": "schedule_weights",
            "initial_data": 0.9,
            "final_data": 0.3,
            "cosine_length_steps": 3300,
            "holds_after_schedule": True,
            "applies_to": ["air_data", "contact_data"],
            "applies_to_all_modes": True,
        },
        "pairing_training_scope": "independent_processes_not_forced_common",
        "pairing_evaluation_scope": "common_original_rows_per_variable_and_frame",
    }


def build_identity(
    *,
    condition: str,
    mode: str,
    case_id: str,
    cache_sha256: str | None,
    manifest_digest: str,
    train_seed: int,
    init_seed: int,
    sampling_seed: int,
    settings: SplitSettings,
    signature: Mapping[str, Any],
    term_plan: Mapping[str, Any],
    initial_parameter_sha256: str,
    loops: int,
    code: Mapping[str, Any],
    config_sha256: str | None,
    config_path: str | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    gap = condition == "D"
    core = {
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "protocol": PROTOCOL_NAME,
        "experiment_id": experiment_id(condition, mode),
        "condition": condition,
        "mode": mode,
        "case_id": case_id,
        "cache_sha256": cache_sha256,
        "manifest_digest": manifest_digest,
        "station_fraction": CONDITION_FRACTIONS[condition],
        "visible_station_fraction": (
            0.0 if gap else CONDITION_FRACTIONS[condition]
        ),
        "gap_physical_interval_m": (
            list(settings.gap_physical_interval_m) if gap else None
        ),
        "train_seed": int(train_seed),
        "init_seed": int(init_seed),
        "train_sampling_seed": int(sampling_seed),
        "loops": int(loops),
        "training_signature": dict(signature),
        "term_plan": dict(term_plan),
        "initial_parameter_sha256": initial_parameter_sha256,
        "strict_common_training_mask": False,
        "training_pairing_conflict": (
            "independent training processes cannot know the other two models' "
            "predicted-domain masks at the same loop; formal matrix records this "
            "and never labels independent sampling as forced common support"
        ),
        "evaluation_pairing": "common_original_row_ids_per_variable_and_frame",
        **dict(extra or {}),
    }
    return {
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "protocol": PROTOCOL_NAME,
        "experiment_id": core["experiment_id"],
        "core": core,
        "core_sha256": sha256_text(canonical_json(core)),
        "code": dict(code),
        "config_path": config_path,
        "config_sha256": config_sha256,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def identity_is_current(identity: Mapping[str, Any]) -> bool:
    return (
        identity.get("schema_version") == IDENTITY_SCHEMA_VERSION
        and identity.get("protocol") == PROTOCOL_NAME
        and (identity.get("core") or {}).get("protocol") == PROTOCOL_NAME
    )


def identity_matches(
    saved: Mapping[str, Any], current: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    problems: list[str] = []
    if not identity_is_current(saved):
        problems.append("saved identity uses a retired protocol/schema")
    if saved.get("protocol") != current.get("protocol"):
        problems.append("protocol differs")
    if saved.get("core_sha256") != current.get("core_sha256"):
        problems.append("identity core hash differs")
    return not problems, problems


def build_matrix(
    *,
    case_id: str,
    manifest_digest: str,
    settings: SplitSettings,
    train_seed: int,
    output_root: Path | str,
    target_loops: int,
    init_seed_offset: int = 0,
    sampling_seed_offset: int = 100000,
) -> dict[str, Any]:
    if int(target_loops) <= 0:
        raise ExperimentError("target_loops must be positive")
    if settings.gap_physical_interval_m is None:
        raise ExperimentError(
            "formal 12-group matrix requires an explicit "
            "gap.physical_interval_m=[low_m, high_m]; relative zeta values "
            "cannot be converted or filled automatically"
        )
    official = []
    for condition in CONDITIONS:
        for mode in ("full", "no_pde", "ann"):
            identifier = experiment_id(condition, mode)
            official.append({
                "experiment_id": identifier,
                "condition": condition,
                "mode": mode,
                "case_id": case_id,
                "station_fraction": CONDITION_FRACTIONS[condition],
                "budget_key": budget_key(CONDITION_FRACTIONS[condition]),
                "gap": condition == "D",
                "gap_physical_interval_m": (
                    list(settings.gap_physical_interval_m)
                    if condition == "D" else None
                ),
                "train_seed": int(train_seed),
                "init_seed": int(train_seed) + int(init_seed_offset),
                "train_sampling_seed": (
                    int(train_seed) + int(sampling_seed_offset)
                ),
                "target_loops": int(target_loops),
                "manifest_digest": manifest_digest,
                "output_dir": str(Path(output_root) / "runs" / identifier),
            })
    if len({item["experiment_id"] for item in official}) != 12:
        raise ExperimentError("formal matrix identities are not unique")
    return {
        "schema_version": MATRIX_SCHEMA_VERSION,
        "protocol": PROTOCOL_NAME,
        "case_id": case_id,
        "manifest_digest": manifest_digest,
        "settings": settings.as_dict(),
        "output_root": str(output_root),
        "official": official,
        "counts": {"official": 12},
        "strict_training_common_mask": False,
        "training_architecture_conflict": (
            "one independent process per experiment cannot guarantee a "
            "three-model common effective mask at every loop"
        ),
        "evaluation_pairing": "common_original_row_ids_per_variable_and_frame",
        "note": (
            "exactly one run for each of A/B/C/D x Full/no-PDE/ANN; internal "
            "seed is reproducibility state, never an experimental factor"
        ),
    }


def audit_case(
    case: CaseData,
    *,
    cache_path: Path | str,
    standard_path: Path | str | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    """Preserve the existing data-integrity audit decisions."""
    cache_path = Path(cache_path)
    problems: list[str] = []
    warnings: list[str] = []
    cache_meta: dict[str, Any] = {}
    try:
        with np.load(cache_path, allow_pickle=False) as archive:
            if "metadata" in archive.files:
                cache_meta = json.loads(str(archive["metadata"]))
    except Exception as error:  # pragma: no cover
        problems.append(f"cannot read cache metadata: {error}")
    cache_digest = case.source.get("standard_data_digest")
    standard_meta = _standard_metadata(standard_path)
    standard_digest = _standard_digest(standard_path)
    if standard_path is None or not Path(standard_path).exists():
        warnings.append("the standard source recorded by the cache is unavailable")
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
            problems.append("cache standard_data_digest does not match source")
    if cache_digest is None:
        problems.append("cache metadata has no standard_data_digest")
    if cache_meta.get("version") != 7:
        problems.append(f"cache version {cache_meta.get('version')!r} is not 7")
    source = cache_meta.get("case", {}).get("source", {}) if cache_meta else {}
    if source.get("synthetic") or case.source.get("synthetic"):
        problems.append("synthetic engineering fixture is not real TNT data")
    standard_source = (standard_meta or {}).get("source", {})
    raw_count = standard_source.get("raw_frame_count")
    imported_count = standard_source.get("imported_frame_count")
    dropped = standard_source.get("dropped_frame_count")
    policy = standard_source.get("frame_selection_policy")
    if raw_count is not None and imported_count is not None:
        if int(raw_count) != int(imported_count):
            problems.append("standard did not import every raw frame")
        if dropped not in (0, None):
            problems.append("standard dropped raw frames")
    if policy not in (None, "all_states", "all_frames"):
        warnings.append(f"unexpected frame_selection_policy {policy!r}")
    if case.raw_times_s is not None and imported_count is not None:
        if case.raw_times_s.size != int(imported_count):
            problems.append("cache raw clock length differs from imported frames")
    units = (standard_meta or {}).get("units", {}) or {}
    expected_units = {
        "length": "m", "time": "s", "density": "kg/m^3",
        "velocity": "m/s", "pressure": "Pa",
    }
    for key, expected in expected_units.items():
        if str(units.get(key, "")).lower() != expected.lower():
            problems.append(f"standard {key} unit is missing or not SI")
    if (standard_meta or {}).get("coordinate") != "radial_r":
        problems.append("standard coordinate is not radial_r")
    if (standard_meta or {}).get("velocity_component") != "radial_u":
        problems.append("standard velocity_component is not radial_u")
    if (standard_meta or {}).get("absolute_pressure") is not True:
        problems.append("standard pressure is not absolute")
    store = case.observations
    all_rows = np.arange(store.size, dtype=np.int64)
    fields = _field_counts(store, all_rows)
    contact_valid = np.asarray(case.contact.valid, bool)
    contact_usable = contact_valid & np.asarray([
        case.shock.has_slope(float(t)) for t in case.contact.times
    ], dtype=bool)
    return {
        "case_id": case.case_id,
        "role": role or case.role,
        "cache": {
            "path": str(cache_path),
            "sha256": file_sha256(cache_path),
            "version": cache_meta.get("version"),
            "synthetic": bool(case.source.get("synthetic", False)),
        },
        "standard": {
            "path": None if standard_path is None else str(standard_path),
            "digest": standard_digest,
            "cached_digest": cache_digest,
            "digest_matches": digest_matches,
            "frame_selection_policy": policy,
        },
        "fields": {
            "observation_rows": int(store.size),
            "valid_counts": fields,
            "missing_counts": {
                key: int(store.size - value) for key, value in fields.items()
            },
        },
        "contact": {
            "frames": int(case.contact.times.size),
            "valid": int(np.count_nonzero(contact_valid)),
            "usable_with_shock_slope": int(np.count_nonzero(contact_usable)),
            "invalid": int(np.count_nonzero(~contact_valid)),
        },
        "shock": {
            "frames": int(case.shock.times.size),
            "valid": int(np.count_nonzero(case.shock.valid)),
        },
        "problems": problems,
        "warnings": warnings,
        "ok": not problems,
    }


__all__ = [
    "CONDITION_FRACTIONS", "CONDITIONS", "ExperimentError",
    "IDENTITY_SCHEMA_VERSION", "LabelAccessTracker", "MANIFEST_FORMAT",
    "MANIFEST_VERSION", "MATRIX_SCHEMA_VERSION", "MODE_BY_NUMBER",
    "PROTOCOL_NAME", "SPLIT_CODES", "SplitManifest", "SplitSettings",
    "STATION_DUPLICATE_AMBIGUOUS", "STATION_NOT_OBSERVED",
    "STATION_ORIGINAL_INVALID", "STATION_VALID", "array_digest",
    "audit_case", "budget_key", "budget_tag", "build_frame_split",
    "build_identity", "build_label_pools", "build_manifest", "build_matrix",
    "candidate_frames", "canonical_json", "case_cache_fingerprint",
    "check_manifest", "code_fingerprint", "experiment_id", "file_sha256",
    "fixed_batch_for_split", "identity_is_current", "identity_matches",
    "load_manifest", "make_fixed_batch", "manifest_digest",
    "parameter_fingerprint", "save_manifest", "sha256_text",
    "subset_contact_table", "training_case", "training_signature",
    "validation_case",
]
