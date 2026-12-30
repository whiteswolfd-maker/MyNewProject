"""One-dimensional radial ALE data entry, contact labels and shock detection.

This module is the data-side boundary of the ContactNet/AirNet scheme.  It
never samples a 3-D field, never assigns spherical shells and never averages
across directions.  A *standard 1-D frame* carries the radial cells of one raw
output state:

* ``cell_id``, ``r_left``, ``r_right`` and the representative radius;
* product/air volume fractions and an optional material identifier;
* density, radial velocity and **absolute** pressure;
* independent per-field validity masks;
* the position type (cell representative or node) and explicit units.

The binary LS-DYNA ``ALE1D`` layout is **not** guessed here.  A real reader must
first establish the file sample, field mapping and software version.  Until
then the supported entry is the documented intermediate exchange format below,
read by :func:`read_standard_1d`.  Synthetic fixtures produced by tests are
marked ``synthetic`` and are never TNT validation data.
"""
from __future__ import annotations

import hashlib
import json
import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

STANDARD_FORMAT = "spherical_blast_pinn.standard_1d_source"
STANDARD_VERSION = 1
READER_VERSION = "one_d.standard/1"


def npz_content_digest(path: Path | str) -> dict[str, Any]:
    """Fingerprint every stored member of an ``.npz`` archive.

    An ``.npz`` file is a ZIP archive and the central directory records the
    CRC-32 and size of every member (``metadata``, ``frame_offsets`` and each
    per-cell array).  Hashing those entries is O(directory) rather than
    O(bytes), so a multi-gigabyte standard can be checked in milliseconds.
    Any edited member changes its recorded CRC-32 (barring a 32-bit CRC
    collision), so stale arrays are detected without re-reading gigabytes.
    The digest is only for provenance ("was this cache built from this
    standard?"); it is not a substitute for re-reading and comparing arrays.
    """
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as archive:
            members = sorted(
                (info.filename, int(info.CRC), int(info.file_size))
                for info in archive.infolist()
            )
    except (OSError, zipfile.BadZipFile) as exc:
        raise OneDDataError(f"{path}: cannot read npz members: {exc}") from exc
    hasher = hashlib.sha256()
    for name, crc, size in members:
        hasher.update(f"{name}\t{crc:08x}\t{size}\n".encode("utf-8"))
    return {
        "algorithm": "sha256(npz member name|crc32|size)",
        "sha256": hasher.hexdigest(),
        "members": len(members),
        "uncompressed_bytes": int(sum(size for _, _, size in members)),
    }


def standard_source_digest(path: Path | str) -> dict[str, Any]:
    """Fingerprint a standard source in either supported layout.

    A ``.npz`` source uses the member directory digest above.  A directory
    source (``metadata.json`` + ``data.npz``) folds the small metadata file and
    the ``data.npz`` digest into one value.  Callers compare the returned
    ``algorithm`` and ``sha256``; the other fields are diagnostics.
    """
    path = Path(path)
    if not path.is_dir():
        return npz_content_digest(path)
    metadata_path = path / "metadata.json"
    data_path = path / "data.npz"
    if not metadata_path.is_file() or not data_path.is_file():
        raise OneDDataError(
            f"{path}: a directory source needs metadata.json and data.npz"
        )
    data_digest = npz_content_digest(data_path)
    hasher = hashlib.sha256()
    hasher.update(metadata_path.read_bytes())
    hasher.update(b"\0")
    hasher.update(str(data_digest["sha256"]).encode("ascii"))
    return {
        "algorithm": "sha256(metadata.json|sha256(npz member name|crc32|size))",
        "sha256": hasher.hexdigest(),
        "members": data_digest["members"],
        "uncompressed_bytes": int(data_digest["uncompressed_bytes"])
        + int(metadata_path.stat().st_size),
    }


#: Multipliers to SI.  Unit names are normalised (lower-case, ``µ`` -> ``u``).
_LENGTH = {"m": 1.0, "meter": 1.0, "metre": 1.0, "mm": 1.0e-3, "cm": 1.0e-2}
_TIME = {"s": 1.0, "sec": 1.0, "second": 1.0, "ms": 1.0e-3, "us": 1.0e-6}
_DENSITY = {
    "kg/m^3": 1.0, "kg/m3": 1.0, "kg_m3": 1.0,
    "g/cm^3": 1.0e3, "g/cm3": 1.0e3, "g_cm3": 1.0e3,
    "t/mm^3": 1.0e12, "t/mm3": 1.0e12,
}
_VELOCITY = {
    "m/s": 1.0, "m_s": 1.0,
    "mm/us": 1.0e3, "mm_us": 1.0e3, "km/s": 1.0e3, "km_s": 1.0e3,
    "cm/us": 1.0e4, "cm_us": 1.0e4,
}
_PRESSURE = {
    "pa": 1.0, "kpa": 1.0e3, "mpa": 1.0e6, "gpa": 1.0e9,
    "bar": 1.0e5, "kbar": 1.0e8,
}


class OneDDataError(RuntimeError):
    """A 1-D source is missing, inconsistent or not in SI after conversion."""


#: Absolute/relative tolerance for deciding whether two radial cells share a
#: boundary.  A positive gap larger than this is a real spatial gap and must
#: break the run; a negative gap smaller than ``-tolerance`` is an overlap.
GEOMETRY_TOLERANCE_M = 1.0e-9

#: The current two-medium model supports product + air only.  When an explicit
#: ``alpha_air`` is supplied, ``alpha_product + alpha_air`` must equal 1 within
#: this tolerance.  Voids and third materials are not supported, and the reader
#: never renormalizes or fills fractions.
VOLUME_FRACTION_TOLERANCE = 1.0e-4


def cell_gap_m(frame: "RadialFrame", left: int, right: int) -> float:
    """Signed gap from cell ``left`` right edge to cell ``right`` left edge."""
    if int(right) != int(left) + 1:
        return float("inf")
    return float(frame.r_left[int(right)]) - float(frame.r_right[int(left)])


def cells_geometrically_adjacent(
    frame: "RadialFrame", left: int, right: int, *, tolerance_m: float,
) -> bool:
    """True only when consecutive cells share a boundary within tolerance."""
    if int(right) != int(left) + 1:
        return False
    width = 0.5 * (
        float(frame.r_right[int(left)] - frame.r_left[int(left)])
        + float(frame.r_right[int(right)] - frame.r_left[int(right)])
    )
    tolerance = max(float(tolerance_m), 0.0) + 1.0e-9 * max(width, 1.0e-30)
    return abs(cell_gap_m(frame, left, right)) <= tolerance


def _geometric_runs(
    frame: "RadialFrame", indices: np.ndarray, *, tolerance_m: float,
) -> list[np.ndarray]:
    """Split sorted cell indices at both array gaps and real spatial gaps.

    Vectorised form of the scalar ``cells_geometrically_adjacent`` predicate.
    The all-frame cache build calls this for every frame; the scalar loop was
    the dominant cost there.  The rule is unchanged: consecutive indices only,
    and the shared boundary must agree within the same tolerance.
    """
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return []
    if indices.size == 1:
        return [indices]
    consecutive = np.diff(indices) == 1
    left = indices[:-1]
    right = indices[1:]
    widths = 0.5 * (
        (frame.r_right[left] - frame.r_left[left])
        + (frame.r_right[right] - frame.r_left[right])
    )
    tolerance = (
        np.maximum(float(tolerance_m), 0.0)
        + 1.0e-9 * np.maximum(widths, 1.0e-30)
    )
    gaps = frame.r_left[right] - frame.r_right[left]
    adjacent = consecutive & (np.abs(gaps) <= tolerance)
    breaks = np.flatnonzero(~adjacent)
    return [run for run in np.split(indices, breaks + 1) if run.size]


def _unit(value: Any, table: Mapping[str, float], *, what: str) -> float:
    if value is None:
        raise OneDDataError(
            f"{what} unit is not declared; units are never inferred from file "
            "names or numeric magnitudes"
        )
    key = str(value).strip().lower().replace("µ", "u").replace("μ", "u")
    key = key.replace("per ", "/")
    if key not in table:
        raise OneDDataError(
            f"{what} unit {value!r} is not supported; supported units are "
            f"{sorted(table)}"
        )
    return float(table[key])


@dataclass
class RadialFrame:
    """One raw output state expressed on its own radial cells."""

    case_id: str
    charge_radius_m: float
    frame_index: int
    time_raw_s: float
    cell_id: np.ndarray
    r_left: np.ndarray
    r_right: np.ndarray
    radius: np.ndarray
    alpha_product: np.ndarray
    alpha_air: np.ndarray | None
    material: np.ndarray | None
    density: np.ndarray
    velocity: np.ndarray
    pressure: np.ndarray
    valid_density: np.ndarray
    valid_velocity: np.ndarray
    valid_pressure: np.ndarray
    position_type: str
    units: dict[str, str]
    source: dict[str, Any] = field(default_factory=dict)

    def _first_index(self, mask: np.ndarray) -> int:
        indices = np.flatnonzero(np.asarray(mask, dtype=bool))
        return int(indices[0]) if indices.size else -1

    def validate_material(self) -> None:
        """Validate the supported two-medium volume-fraction convention.

        The model has product and air only.  If ``alpha_air`` is explicit, the
        two fractions must sum to one within ``VOLUME_FRACTION_TOLERANCE``.
        Voids, third materials and inconsistent fractions are rejected, never
        renormalized or filled.  If ``alpha_air`` is absent, the remaining
        fraction is implicitly air (recorded as such by the reader).
        """
        alpha_p = np.asarray(self.alpha_product, dtype=np.float64)
        if alpha_p.ndim != 1:
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: alpha_product "
                "must be a 1-D per-cell array"
            )
        if not np.all(np.isfinite(alpha_p)):
            index = self._first_index(~np.isfinite(alpha_p))
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: alpha_product"
                f"[{index}] is not finite"
            )
        bad_p = (alpha_p < -1.0e-9) | (alpha_p > 1.0 + 1.0e-9)
        if np.any(bad_p):
            index = self._first_index(bad_p)
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: alpha_product"
                f"[{index}]={alpha_p[index]!r} is outside [0,1]"
            )
        if self.alpha_air is None:
            return
        alpha_a = np.asarray(self.alpha_air, dtype=np.float64)
        if alpha_a.ndim != 1 or alpha_a.size != alpha_p.size:
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: alpha_air must be "
                f"a 1-D array of length {alpha_p.size}, got shape {alpha_a.shape}"
            )
        if not np.all(np.isfinite(alpha_a)):
            index = self._first_index(~np.isfinite(alpha_a))
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: alpha_air"
                f"[{index}] is not finite"
            )
        bad_a = (alpha_a < -1.0e-9) | (alpha_a > 1.0 + 1.0e-9)
        if np.any(bad_a):
            index = self._first_index(bad_a)
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: alpha_air"
                f"[{index}]={alpha_a[index]!r} is outside [0,1]"
            )
        total = alpha_p + alpha_a
        bad_sum = np.abs(total - 1.0) > VOLUME_FRACTION_TOLERANCE
        if np.any(bad_sum):
            index = self._first_index(bad_sum)
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: cell {index} has "
                f"alpha_product={alpha_p[index]!r} and alpha_air={alpha_a[index]!r}; "
                f"their sum {total[index]!r} is not 1 within "
                f"{VOLUME_FRACTION_TOLERANCE:g}. The current model supports product + "
                "air only (no void/third material); fractions are not renormalized "
                "or filled"
            )

    def material_masks(
        self, pure_product_threshold: float, pure_air_threshold: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(pure_product, pure_air, mixed)`` from one convention.

        When ``alpha_air`` is explicit it is authoritative for air: a small
        ``alpha_product`` alone does not prove a pure-air cell.  All consumers
        (contact interval, shock detection, event search, observations) use this
        method so the material semantics cannot diverge.
        """
        if not (0.0 < float(pure_product_threshold) <= 1.0):
            raise OneDDataError("pure_product_threshold must lie in (0, 1]")
        if not (0.0 < float(pure_air_threshold) <= 1.0):
            raise OneDDataError("pure_air_threshold must lie in (0, 1]")
        if (1.0 - float(pure_air_threshold)) >= float(pure_product_threshold):
            raise OneDDataError(
                "pure_air_threshold and pure_product_threshold leave no mixing band"
            )
        self.validate_material()
        alpha_p = np.asarray(self.alpha_product, dtype=np.float64)
        product = alpha_p >= float(pure_product_threshold)
        if self.alpha_air is not None:
            air = np.asarray(self.alpha_air, dtype=np.float64) >= float(
                pure_air_threshold
            )
        else:
            air = alpha_p <= (1.0 - float(pure_air_threshold))
        both = product & air
        if np.any(both):
            index = self._first_index(both)
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: cell {index} is "
                "simultaneously classified as pure product and pure air; the "
                "volume-fraction data are inconsistent"
            )
        mixed = (~product) & (~air)
        return product, air, mixed

    def air_mask(self, pure_air_threshold: float) -> np.ndarray:
        """Air occupancy from the unified two-medium material convention.

        When ``alpha_air`` is explicit it is authoritative; a small
        ``alpha_product`` alone never proves air.
        """
        if not (0.0 < float(pure_air_threshold) <= 1.0):
            raise OneDDataError("pure_air_threshold must lie in (0, 1]")
        self.validate_material()
        if self.alpha_air is not None:
            return np.asarray(self.alpha_air, dtype=np.float64) >= float(
                pure_air_threshold
            )
        return np.asarray(self.alpha_product, dtype=np.float64) <= (
            1.0 - float(pure_air_threshold)
        )

    def require_monotone(self) -> None:
        if self.radius.size < 2:
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: fewer than two "
                "radial cells cannot define a profile"
            )
        n = int(self.radius.size)
        checked = (
            ("cell_id", self.cell_id), ("r_left", self.r_left),
            ("r_right", self.r_right), ("radius", self.radius),
            ("alpha_product", self.alpha_product), ("density", self.density),
            ("velocity", self.velocity), ("pressure", self.pressure),
            ("valid_density", self.valid_density),
            ("valid_velocity", self.valid_velocity),
            ("valid_pressure", self.valid_pressure),
        )
        for name, value in checked:
            array = np.asarray(value)
            if array.ndim != 1:
                raise OneDDataError(
                    f"case {self.case_id!r} frame {self.frame_index}: {name} must "
                    f"be a 1-D per-cell array, got shape {array.shape}"
                )
            if array.size != n:
                raise OneDDataError(
                    f"case {self.case_id!r} frame {self.frame_index}: {name} has "
                    f"{array.size} entries, expected {n}"
                )
        if self.alpha_air is not None:
            array = np.asarray(self.alpha_air)
            if array.ndim != 1 or array.size != n:
                raise OneDDataError(
                    f"case {self.case_id!r} frame {self.frame_index}: alpha_air must "
                    f"be a 1-D array of length {n}, got shape {array.shape}"
                )
        if self.material is not None:
            array = np.asarray(self.material)
            if array.ndim != 1 or array.size != n:
                raise OneDDataError(
                    f"case {self.case_id!r} frame {self.frame_index}: material must "
                    f"be a 1-D array of length {n}, got shape {array.shape}"
                )
            if not np.issubdtype(array.dtype, np.integer):
                raise OneDDataError(
                    f"case {self.case_id!r} frame {self.frame_index}: material must "
                    f"be integer, got dtype {array.dtype}"
                )

        cell_id = np.asarray(self.cell_id)
        if not np.issubdtype(cell_id.dtype, np.integer):
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: cell_id must be "
                f"integer, got dtype {cell_id.dtype}"
            )
        if np.unique(cell_id).size != cell_id.size:
            values, counts = np.unique(cell_id, return_counts=True)
            duplicate = values[counts > 1][0]
            first = int(np.flatnonzero(cell_id == duplicate)[0])
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: duplicate cell_id "
                f"{duplicate!r} at array index {first}"
            )

        for name, array in (
            ("r_left", np.asarray(self.r_left, dtype=np.float64)),
            ("r_right", np.asarray(self.r_right, dtype=np.float64)),
            ("radius", np.asarray(self.radius, dtype=np.float64)),
        ):
            if not np.all(np.isfinite(array)):
                index = self._first_index(~np.isfinite(array))
                raise OneDDataError(
                    f"case {self.case_id!r} frame {self.frame_index}: {name}"
                    f"[{index}]={array[index]!r} is not finite"
                )
        if np.any(self.r_left < 0.0):
            index = self._first_index(np.asarray(self.r_left) < 0.0)
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: r_left[{index}]"
                f"={self.r_left[index]!r} is negative; radial coordinates must be "
                "non-negative"
            )
        if np.any(self.r_right <= 0.0):
            index = self._first_index(np.asarray(self.r_right) <= 0.0)
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: r_right[{index}]"
                f"={self.r_right[index]!r} is not positive"
            )
        if np.any(np.diff(self.radius) <= 0.0):
            index = int(np.flatnonzero(np.diff(self.radius) <= 0.0)[0]) + 1
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: radial positions "
                f"must be strictly increasing; radius[{index}]="
                f"{self.radius[index]!r} does not exceed the previous cell"
            )
        if np.any(self.r_right <= self.r_left):
            index = self._first_index(np.asarray(self.r_right) <= np.asarray(self.r_left))
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: cell {index} has "
                f"r_right={self.r_right[index]!r} <= r_left={self.r_left[index]!r}; "
                "cell width must be positive"
            )
        inside = (self.radius < self.r_left) | (self.radius > self.r_right)
        if np.any(inside):
            index = self._first_index(inside)
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: representative "
                f"radius[{index}]={self.radius[index]!r} lies outside "
                f"[{self.r_left[index]!r}, {self.r_right[index]!r}]"
            )
        width = np.maximum(self.r_right - self.r_left, 1.0e-30)
        tolerance = GEOMETRY_TOLERANCE_M + 1.0e-9 * float(np.max(width))
        overlap = self.r_left[1:] < (self.r_right[:-1] - tolerance)
        if np.any(overlap):
            index = int(np.flatnonzero(overlap)[0]) + 1
            raise OneDDataError(
                f"case {self.case_id!r} frame {self.frame_index}: cell {index} "
                f"r_left={self.r_left[index]!r} overlaps the previous r_right="
                f"{self.r_right[index - 1]!r}; an overlapping mesh is rejected "
                "(a positive gap is allowed and handled as a spatial break)"
            )
        self.validate_material()


@dataclass
class RadialCase:
    case_id: str
    charge_radius_m: float
    frames: list[RadialFrame]
    units: dict[str, str]
    position_type: str
    source: dict[str, Any] = field(default_factory=dict)


def _frame_arrays(
    archive, metadata: Mapping[str, Any], *, path: Path,
) -> list[dict[str, np.ndarray]]:
    """Validate offsets and per-cell arrays before slicing.

    No ``astype(int)`` or silent truncation is used: the offsets must already
    be an integer dtype, and every per-cell array must have exactly the
    concatenated length declared by the offsets.
    """
    if "frame_offsets" not in archive.files:
        raise OneDDataError(f"{path}: standard 1-D source has no frame_offsets")
    raw_offsets = np.asarray(archive["frame_offsets"])
    if raw_offsets.ndim != 1:
        raise OneDDataError(
            f"{path}: frame_offsets must be a 1-D array, got shape "
            f"{raw_offsets.shape}"
        )
    if not np.issubdtype(raw_offsets.dtype, np.integer):
        raise OneDDataError(
            f"{path}: frame_offsets must have an integer dtype, got "
            f"{raw_offsets.dtype}; values are not coerced"
        )
    offsets = np.asarray(raw_offsets, dtype=np.int64)
    if offsets.size < 2:
        raise OneDDataError(
            f"{path}: frame_offsets must contain at least two entries "
            f"(start and one frame end), got {offsets.size}"
        )
    if int(offsets[0]) != 0:
        raise OneDDataError(
            f"{path}: frame_offsets[0]={int(offsets[0])} must be 0"
        )
    differences = np.diff(offsets)
    bad_order = differences <= 0
    if np.any(bad_order):
        index = int(np.flatnonzero(bad_order)[0])
        raise OneDDataError(
            f"{path}: frame_offsets must be strictly increasing; "
            f"offset[{index}]={int(offsets[index])}, "
            f"offset[{index + 1}]={int(offsets[index + 1])}"
        )

    per_cell_names = [
        name for name in archive.files
        if name not in ("metadata", "frame_offsets")
    ]
    if "radius" not in per_cell_names:
        raise OneDDataError(f"{path}: per-cell array 'radius' is missing")
    total_cells = None
    concatenated: dict[str, np.ndarray] = {}
    for name in per_cell_names:
        array = np.asarray(archive[name])
        if array.ndim != 1:
            raise OneDDataError(
                f"{path}: per-cell array {name!r} must be 1-D, got shape "
                f"{array.shape}"
            )
        if total_cells is None:
            total_cells = int(array.size)
        elif int(array.size) != total_cells:
            raise OneDDataError(
                f"{path}: per-cell array {name!r} has {array.size} entries, "
                f"expected {total_cells} (the same concatenated length as radius)"
            )
        # Load each concatenated array exactly once.  Re-reading it inside the
        # per-frame loop below turns a large real source into O(frames x size)
        # I/O; the slices are the same either way.
        concatenated[name] = array
    assert total_cells is not None
    if int(offsets[-1]) != total_cells:
        raise OneDDataError(
            f"{path}: frame_offsets[-1]={int(offsets[-1])} does not equal the "
            f"concatenated per-cell length {total_cells}"
        )

    cells_per_frame = metadata.get("cells_per_frame")
    if isinstance(cells_per_frame, (str, bytes)) or not isinstance(
        cells_per_frame, Sequence
    ):
        raise OneDDataError(
            f"{path}: metadata.cells_per_frame must be a sequence of integers"
        )
    n_frames = int(offsets.size - 1)
    if len(cells_per_frame) != n_frames:
        raise OneDDataError(
            f"{path}: metadata.cells_per_frame has {len(cells_per_frame)} "
            f"entries but frame_offsets defines {n_frames} frames"
        )
    for index, value in enumerate(cells_per_frame):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise OneDDataError(
                f"{path}: metadata.cells_per_frame[{index}]={value!r} is not an "
                "integer; values are not coerced"
            )
        expected = int(differences[index])
        if int(value) != expected:
            raise OneDDataError(
                f"{path}: metadata.cells_per_frame[{index}]={int(value)} does not "
                f"match frame_offsets[{index + 1}]-frame_offsets[{index}]="
                f"{expected}"
            )

    frames = []
    for index in range(n_frames):
        start, stop = int(offsets[index]), int(offsets[index + 1])
        frame_arrays = {}
        for name in per_cell_names:
            frame_arrays[name] = concatenated[name][start:stop].copy()
            if frame_arrays[name].size != stop - start:
                raise OneDDataError(
                    f"{path}: frame {index} array {name!r} has "
                    f"{frame_arrays[name].size} entries, expected {stop - start}"
                )
        frames.append(frame_arrays)
    return frames


def read_standard_1d(path: Path | str) -> RadialCase:
    """Read the documented intermediate exchange format into SI.

    Supported layouts:

    * ``<path>.npz`` containing ``metadata`` and the concatenated arrays;
    * a directory with ``metadata.json`` and ``data.npz``.

    Required metadata keys: ``format``, ``version``, ``case_id``,
    ``charge_radius_m``, ``units`` (length/time/density/velocity/pressure),
    ``position_type`` and ``absolute_pressure``.  Missing or unknown units are
    hard errors.  A per-field mask that is true over a non-finite value is an
    error, not a silently dropped sample.
    """
    path = Path(path)
    if path.is_dir():
        metadata_path = path / "metadata.json"
        data_path = path / "data.npz"
        if not metadata_path.is_file() or not data_path.is_file():
            raise OneDDataError(
                f"{path}: a directory source needs metadata.json and data.npz"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        archive_context = np.load(data_path, allow_pickle=False)
    else:
        if not path.is_file():
            raise OneDDataError(f"1-D source {path} does not exist")
        archive_context = np.load(path, allow_pickle=False)
        if "metadata" not in archive_context.files:
            raise OneDDataError(f"{path}: standard 1-D source has no metadata")
        metadata = json.loads(str(archive_context["metadata"]))
    with archive_context as archive:
        if metadata.get("format") != STANDARD_FORMAT:
            raise OneDDataError(
                f"{path}: not a {STANDARD_FORMAT} source (got {metadata.get('format')!r})"
            )
        if int(metadata.get("version", -1)) != STANDARD_VERSION:
            raise OneDDataError(
                f"{path}: standard 1-D version {metadata.get('version')!r} is not "
                f"supported (expected {STANDARD_VERSION})"
            )
        units = metadata.get("units")
        if not isinstance(units, Mapping):
            raise OneDDataError(f"{path}: units must be an explicit mapping")
        length_factor = _unit(units.get("length"), _LENGTH, what="length")
        time_factor = _unit(units.get("time"), _TIME, what="time")
        density_factor = _unit(units.get("density"), _DENSITY, what="density")
        velocity_factor = _unit(units.get("velocity"), _VELOCITY, what="velocity")
        pressure_factor = _unit(units.get("pressure"), _PRESSURE, what="pressure")
        if metadata.get("absolute_pressure") is not True:
            raise OneDDataError(
                f"{path}: absolute_pressure must be explicitly true; gauge/overpressure "
                "values must be converted before import"
            )
        if "coordinate" not in metadata or not str(metadata.get("coordinate")).strip():
            raise OneDDataError(
                f"{path}: coordinate is required (e.g. radial_r); a missing key is "
                "not silently treated as the radial coordinate"
            )
        coordinate = str(metadata["coordinate"]).strip().lower()
        if coordinate not in ("radial_r", "radial", "r"):
            raise OneDDataError(
                f"{path}: coordinate={coordinate!r} is not the radial coordinate; "
                "an x-axis model must be mapped to radius explicitly before import"
            )
        if (
            "velocity_component" not in metadata
            or not str(metadata.get("velocity_component")).strip()
        ):
            raise OneDDataError(
                f"{path}: velocity_component is required (e.g. radial_u); a missing "
                "key is not silently treated as the radial velocity, and a full "
                "speed magnitude is never accepted"
            )
        velocity_component = str(metadata["velocity_component"]).strip().lower()
        if velocity_component not in ("radial_u", "radial", "u_r"):
            raise OneDDataError(
                f"{path}: velocity_component={velocity_component!r} is not the "
                "radial velocity; a full speed magnitude is not accepted"
            )
        position_type = str(metadata.get("position_type", "")).strip().lower()
        if position_type not in ("cell", "cell_center", "node"):
            raise OneDDataError(
                f"{path}: position_type must be cell/cell_center/node, got "
                f"{position_type!r}"
            )
        node_convention = str(metadata.get("node_to_cell_convention", "")).strip()
        if position_type == "node" and node_convention not in (
            "preconverted_cell_representatives",
        ):
            raise OneDDataError(
                f"{path}: node sources must be explicitly preconverted to cell "
                "representatives and boundaries; the only accepted "
                "node_to_cell_convention is 'preconverted_cell_representatives'. "
                "Recording an arbitrary convention string is not a conversion"
            )
        case_id = str(metadata.get("case_id", "")).strip()
        if not case_id:
            raise OneDDataError(f"{path}: metadata.case_id is empty")
        charge_radius = float(metadata.get("charge_radius_m", float("nan")))
        if not (math.isfinite(charge_radius) and charge_radius > 0.0):
            raise OneDDataError(f"{path}: charge_radius_m must be finite and positive")
        frames_meta = _frame_arrays(archive, metadata, path=path)
        raw_times = metadata.get("frame_times")
        if isinstance(raw_times, (str, bytes)) or not isinstance(raw_times, Sequence):
            raise OneDDataError(
                f"{path}: metadata.frame_times must be a sequence"
            )
        if len(raw_times) != len(frames_meta):
            raise OneDDataError(
                f"{path}: frame_times has {len(raw_times)} entries but there are "
                f"{len(frames_meta)} frames"
            )
        times = np.empty(len(raw_times), dtype=np.float64)
        for index, value in enumerate(raw_times):
            try:
                converted = float(value)
            except (TypeError, ValueError) as exc:
                raise OneDDataError(
                    f"{path}: frame_times[{index}]={value!r} is not a number"
                ) from exc
            if not math.isfinite(converted):
                raise OneDDataError(
                    f"{path}: frame_times[{index}]={value!r} is not finite"
                )
            times[index] = converted
        bad_time = np.diff(times) <= 0.0
        if np.any(bad_time):
            index = int(np.flatnonzero(bad_time)[0])
            raise OneDDataError(
                f"{path}: frame_times must be strictly increasing; "
                f"frame_times[{index}]={times[index]!r}, "
                f"frame_times[{index + 1}]={times[index + 1]!r}"
            )
    radial_frames: list[RadialFrame] = []
    alpha_air_presence = ["alpha_air" in arrays for arrays in frames_meta]
    if any(alpha_air_presence) and not all(alpha_air_presence):
        raise OneDDataError(
            f"{path}: alpha_air is present in some frames but not others; the "
            "material convention must be identical for every frame"
        )
    all_alpha_air = bool(all(alpha_air_presence))
    generated_cell_id_frames: list[int] = []
    cell_id_sources: list[str] = []
    for index, (arrays, time) in enumerate(zip(frames_meta, times)):
        for required in ("radius", "r_left", "r_right", "alpha_product",
                         "density", "velocity", "pressure"):
            if required not in arrays:
                raise OneDDataError(
                    f"{path}: frame {index} has no {required!r} array"
                )

        def float_array(name: str, factor: float = 1.0) -> np.ndarray:
            try:
                values = np.asarray(arrays[name], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise OneDDataError(
                    f"{path}: frame {index} field {name!r} is not numeric"
                ) from exc
            if values.ndim != 1:
                raise OneDDataError(
                    f"{path}: frame {index} field {name!r} must be 1-D, got "
                    f"shape {values.shape}"
                )
            return values * float(factor)

        radius = float_array("radius", length_factor)
        r_left = float_array("r_left", length_factor)
        r_right = float_array("r_right", length_factor)
        alpha_product = float_array("alpha_product")
        alpha_air = float_array("alpha_air") if all_alpha_air else None
        density = float_array("density", density_factor)
        velocity = float_array("velocity", velocity_factor)
        pressure = float_array("pressure", pressure_factor)
        if "material" in arrays:
            raw_material = np.asarray(arrays["material"])
            if raw_material.ndim != 1 or not np.issubdtype(
                raw_material.dtype, np.integer
            ):
                raise OneDDataError(
                    f"{path}: frame {index} field 'material' must be a 1-D integer "
                    f"array, got shape {raw_material.shape} / dtype "
                    f"{raw_material.dtype}"
                )
            material = raw_material.astype(np.int64, copy=False)
        else:
            material = None
        if "cell_id" in arrays:
            raw_cell_id = np.asarray(arrays["cell_id"])
            if raw_cell_id.ndim != 1 or not np.issubdtype(
                raw_cell_id.dtype, np.integer
            ):
                raise OneDDataError(
                    f"{path}: frame {index} field 'cell_id' must be a 1-D integer "
                    f"array, got shape {raw_cell_id.shape} / dtype "
                    f"{raw_cell_id.dtype}"
                )
            cell_id = raw_cell_id.astype(np.int64, copy=False)
            cell_id_source = "provided"
        else:
            cell_id = np.arange(radius.size, dtype=np.int64)
            cell_id_source = "generated"
            generated_cell_id_frames.append(index)
        cell_id_sources.append(cell_id_source)

        def mask(name: str, values: np.ndarray, label: str) -> np.ndarray:
            if name in arrays:
                provided = np.asarray(arrays[name], dtype=bool)
            else:
                provided = np.isfinite(values)
            if provided.shape != values.shape:
                raise OneDDataError(
                    f"{path}: frame {index} {name} does not match the radial length"
                )
            bad = provided & ~np.isfinite(values)
            if np.any(bad):
                raise OneDDataError(
                    f"{path}: frame {index} marks {int(np.count_nonzero(bad))} "
                    f"non-finite {label} value(s) as valid"
                )
            return provided

        valid_density = mask("valid_density", density, "density")
        valid_velocity = mask("valid_velocity", velocity, "velocity")
        valid_pressure = mask("valid_pressure", pressure, "pressure")
        bad_alpha = ~np.isfinite(alpha_product) | (alpha_product < -1.0e-9) | (
            alpha_product > 1.0 + 1.0e-9
        )
        if np.any(bad_alpha):
            raise OneDDataError(
                f"{path}: frame {index} has product volume fractions outside [0,1]"
            )
        if alpha_air is not None and np.any(
            ~np.isfinite(alpha_air) | (alpha_air < -1.0e-9) | (alpha_air > 1.0 + 1.0e-9)
        ):
            raise OneDDataError(
                f"{path}: frame {index} has air volume fractions outside [0,1]"
            )
        frame = RadialFrame(
            case_id=case_id, charge_radius_m=charge_radius, frame_index=index,
            time_raw_s=float(time) * time_factor, cell_id=cell_id,
            r_left=r_left, r_right=r_right, radius=radius,
            alpha_product=alpha_product, alpha_air=alpha_air,
            material=material, density=density, velocity=velocity, pressure=pressure,
            valid_density=valid_density, valid_velocity=valid_velocity,
            valid_pressure=valid_pressure, position_type=position_type,
            units=dict(units),
            source={
                "kind": "standard_1d_exchange",
                "reader_version": READER_VERSION,
                "path": str(path),
                "raw_source": metadata.get("source"),
                "cell_id_source": cell_id_source,
                "alpha_air_source": (
                    "provided" if all_alpha_air
                    else "implicit_1_minus_alpha_product"
                ),
            },
        )
        frame.require_monotone()
        radial_frames.append(frame)
    if len(radial_frames) < 2:
        raise OneDDataError(
            f"{path}: at least two frames are required to build a shock trajectory"
        )
    raw_times = np.asarray([frame.time_raw_s for frame in radial_frames])
    if not np.all(np.isfinite(raw_times)):
        index = int(np.flatnonzero(~np.isfinite(raw_times))[0])
        raise OneDDataError(
            f"{path}: frame {index} converted time is not finite"
        )
    if np.any(np.diff(raw_times) <= 0.0):
        index = int(np.flatnonzero(np.diff(raw_times) <= 0.0)[0])
        raise OneDDataError(
            f"{path}: converted frame times must be strictly increasing; "
            f"frames {index} and {index + 1} are not"
        )
    raw_source = metadata.get("source") or {}
    return RadialCase(
        case_id=case_id, charge_radius_m=charge_radius, frames=radial_frames,
        units=dict(units), position_type=position_type,
        source={
            "format": STANDARD_FORMAT,
            "version": STANDARD_VERSION,
            "reader_version": READER_VERSION,
            "alpha_air_available": all_alpha_air,
            "alpha_air_source": (
                "provided" if all_alpha_air
                else "implicit_1_minus_alpha_product"
            ),
            "cell_id_sources": cell_id_sources,
            "generated_cell_id_frames": generated_cell_id_frames,
            "volume_fraction_tolerance": VOLUME_FRACTION_TOLERANCE,
            "two_medium_scope": (
                "product + air only; with explicit alpha_air their sum must be 1 "
                "within volume_fraction_tolerance; void/third material unsupported"
            ),
            "coordinate": coordinate,
            "velocity_component": velocity_component,
            "node_to_cell_convention": (
                node_convention if position_type == "node" else None
            ),
            "synthetic": bool(
                isinstance(raw_source, Mapping) and raw_source.get("synthetic", False)
            ),
            "metadata": raw_source,
        },
    )


def write_standard_1d(
    path: Path | str,
    *,
    case_id: str,
    charge_radius_m: float,
    frames: Sequence[Mapping[str, np.ndarray]],
    frame_times: Sequence[float],
    position_type: str = "cell_center",
    units: Mapping[str, str] | None = None,
    source: Mapping[str, Any] | None = None,
    node_to_cell_convention: str | None = None,
) -> Path:
    """Write the intermediate exchange format (used by tests and fixtures).

    The caller supplies SI arrays; ``units`` defaults to SI and every declared
    unit is still read back and checked by :func:`read_standard_1d`.
    """
    units = dict(units or {
        "length": "m", "time": "s", "density": "kg/m^3",
        "velocity": "m/s", "pressure": "Pa",
    })
    times = np.asarray(frame_times, dtype=np.float64)
    if times.size != len(frames):
        raise OneDDataError("frame_times and frames have different lengths")
    arrays: dict[str, list[np.ndarray]] = {}
    offsets = [0]
    for frame in frames:
        for key, value in frame.items():
            arrays.setdefault(key, []).append(np.asarray(value))
        offsets.append(offsets[-1] + int(np.asarray(frame["radius"]).size))
    payload = {key: np.concatenate(values) for key, values in arrays.items()}
    metadata = {
        "format": STANDARD_FORMAT,
        "version": STANDARD_VERSION,
        "case_id": str(case_id),
        "charge_radius_m": float(charge_radius_m),
        "units": units,
        "position_type": str(position_type),
        "absolute_pressure": True,
        "coordinate": "radial_r",
        "velocity_component": "radial_u",
        "node_to_cell_convention": node_to_cell_convention,
        "frame_times": times.tolist(),
        "cells_per_frame": [int(np.asarray(frame["radius"]).size) for frame in frames],
        "source": dict(source or {"kind": "synthetic_or_test_fixture"}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path, metadata=np.asarray(json.dumps(metadata)), frame_offsets=np.asarray(offsets),
        **payload,
    )
    return path


def contact_interval_from_fractions(
    frame: RadialFrame,
    *,
    pure_product_threshold: float = 0.95,
    pure_air_threshold: float = 0.95,
    geometry_tolerance_m: float = GEOMETRY_TOLERANCE_M,
) -> tuple[float, float, bool, str]:
    """Locate the contact mixing segment from the volume fractions.

    Only the mixing segment connected to the **outer edge of the central
    product region** is considered.  ``low`` is the actual cell boundary
    between the last pure-product cell and the first mixed cell; ``up`` is the
    actual boundary between the last mixed cell and the first pure-air cell.
    A direct pure-product/pure-air transition uses the shared cell boundary.
    No midpoint is returned or stored: the training object never sees one.
    """
    n = int(frame.radius.size)
    product_frac = np.asarray(frame.alpha_product, dtype=float)
    product, pure_air, _mixed = frame.material_masks(
        pure_product_threshold, pure_air_threshold
    )
    # Numerical advection can make alpha_product dip slightly inside the
    # product or leave detached product fragments beyond a pure-air gap.
    # Follow the product-containing component connected to the blast centre,
    # then identify the mixed tail at its outer edge.  The first alpha threshold
    # crossing inside the product is not a material interface.
    residual_product = 1.0e-6
    empty = np.flatnonzero(product_frac <= residual_product)
    main_stop = int(empty[0]) if empty.size else n
    if main_stop < 2 or not bool(product[0]):
        return float("nan"), float("nan"), False, (
            "the central radially connected product component cannot be established"
        )
    # The entire prefix through its last product-containing cell must share real
    # cell boundaries.
    edge_count = max(main_stop - 1, 0)
    if edge_count > 0:
        left = np.arange(edge_count, dtype=np.int64)
        right = left + 1
        widths = 0.5 * (
            (frame.r_right[left] - frame.r_left[left])
            + (frame.r_right[right] - frame.r_left[right])
        )
        tolerance = (
            np.maximum(float(geometry_tolerance_m), 0.0)
            + 1.0e-9 * np.maximum(widths, 1.0e-30)
        )
        gaps = frame.r_left[right] - frame.r_right[left]
        if np.any(np.abs(gaps) > tolerance):
            return float("nan"), float("nan"), False, (
                "a spatial gap or overlap interrupts the central product component"
            )
    outer = main_stop - 1
    if bool(pure_air[main_stop]) if main_stop < n else False:
        # The first empty cell is externally adjacent pure air.
        pass
    elif main_stop < n:
        return float("nan"), float("nan"), False, (
            "the central product component is not followed by pure air"
        )
    # Find the trailing run of cells that are not pure product.  Cells beyond
    # main_stop are excluded even if they contain detached product fragments.
    last_pure_product = outer
    while last_pure_product >= 0 and not bool(product[last_pure_product]):
        last_pure_product -= 1
    if last_pure_product < 0:
        return float("nan"), float("nan"), False, (
            "the central component has no pure-product anchor"
        )
    if last_pure_product == outer:
        # Direct pure-product / pure-air transition at the shared boundary.
        boundary = float(frame.r_right[outer])
        if boundary <= 0.0:
            return float("nan"), float("nan"), False, (
                "the direct material-transition boundary is non-positive"
            )
        return boundary, boundary, True, (
            "direct pure-product/pure-air transition; both interval bounds are "
            "the shared actual cell boundary"
        )
    mixed_start = last_pure_product + 1
    low = float(frame.r_right[last_pure_product])
    up = float(frame.r_right[outer])
    if not (low > 0.0 and up >= low):
        return float("nan"), float("nan"), False, (
            "the mixing-tail boundaries are not positive and ordered"
        )
    return low, up, True, (
        "outer mixing tail of the radially connected central product component; "
        "bounds are actual cell boundaries; internal dips and detached outer "
        "fragments are excluded"
    )


def pure_air_run_between(
    frame: RadialFrame, *, low: float, high: float, pure_air_threshold: float,
    minimum: int, geometry_tolerance_m: float = GEOMETRY_TOLERANCE_M,
) -> tuple[bool, int]:
    """Largest geometrically continuous, valid pure-air run in ``(low, high)``.

    The run must be contiguous in the array *and* share real cell boundaries.
    Counting disconnected valid cells as one interval would treat a mesh void as
    pure air.
    """
    air = frame.air_mask(pure_air_threshold)
    usable = (
        air
        & (frame.radius > float(low))
        & (frame.radius < float(high))
        & frame.valid_pressure
        & np.isfinite(frame.pressure)
    )
    indices = np.flatnonzero(usable)
    runs = _geometric_runs(
        frame, indices, tolerance_m=float(geometry_tolerance_m)
    )
    largest = max((int(run.size) for run in runs), default=0)
    return largest >= int(minimum), largest




__all__ = [
    "OneDDataError",
    "RadialCase",
    "RadialFrame",
    "READER_VERSION",
    "STANDARD_FORMAT",
    "STANDARD_VERSION",
    "contact_interval_from_fractions",
    "GEOMETRY_TOLERANCE_M",
    "cell_gap_m",
    "cells_geometrically_adjacent",
    "pure_air_run_between",
    "read_standard_1d",
    "write_standard_1d",
]
