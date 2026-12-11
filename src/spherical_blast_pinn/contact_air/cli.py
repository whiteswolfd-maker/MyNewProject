"""Command line for the one-dimensional ContactNet/AirNet scheme.

Commands (run from the repository root):

.. code-block:: text

    python -m spherical_blast_pinn.contact_air.cli precheck \
        --config configs/contact_air/base.yaml --all

    python -m spherical_blast_pinn.contact_air.cli build-cache \
        --config configs/contact_air/base.yaml --case tnt_50mm \
        --radius 0.05 --source <standard_1d_source.npz> --out <cache.npz>

    python -m spherical_blast_pinn.contact_air.cli train \
        --config configs/contact_air/smoke.yaml --cases all \
        --max-loops 4 --output-dir outputs/contact_air_smoke

    python -m spherical_blast_pinn.contact_air.cli predict \
        --config configs/contact_air/smoke.yaml --case tnt_50mm \
        --checkpoint <last.pt> --output <prediction.npz>

    python -m spherical_blast_pinn.contact_air.cli evaluate \
        --config configs/contact_air/smoke.yaml --case tnt_50mm \
        --prediction <prediction.npz> --output <evaluation.json>

No path is baked into the repository; cache and output paths come from the
configuration or the command line.  There is no fixed-radius training ban:
the data split is whatever the configured ``cases`` entries explicitly say.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:  # pragma: no cover
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from scipy.interpolate import RegularGridInterpolator

from ..config import Config, load_config
from .data import (
    CaseData,
    CaseDataError,
    ContactLabelConfig,
    FreePredictionCase,
    PredictionCaseData,
    build_case,
    load_case,
    load_prediction_case,
    save_case,
    synthetic_case,
)
from .geometry import GeometryError
from .losses import LossError, data_coordinates, masked_rmse
from .models import (
    AirNet,
    ContactNet,
    ModelError,
    ShockNet,
    closure_from_precursor,
    scales_from_precursor,
)
from .one_d import (
    OneDDataError,
    ShockDetectionConfig,
    standard_source_digest,
    read_standard_1d,
)
from .precursor import PrecursorConfig, PrecursorError, compute_precursor
from .sampling import SamplingError, SamplingStreams
from .trainer import (
    AlternatingTrainer,
    TrainConfig,
    TrainingError,
    describe_matches,
    seed_everything,
)


class CommandError(RuntimeError):
    """A command's inputs are missing or inconsistent."""


def _section(config: Config) -> dict[str, Any]:
    section = config.section("contact_air")
    if not section:
        raise CommandError("configuration has no contact_air section")
    return section


def _resolve(config: Config, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (config.root / path)


def _precursor_payload(section: Mapping[str, Any]) -> dict[str, Any]:
    payload = copy.deepcopy(dict(section["precursor"]))
    return payload


def _precursor_config(section: Mapping[str, Any], radius: float) -> PrecursorConfig:
    payload = _precursor_payload(section)
    payload["charge_radius_m"] = float(radius)
    return PrecursorConfig.from_mapping(payload)


def _contact_config(section: Mapping[str, Any]) -> ContactLabelConfig:
    return ContactLabelConfig.from_mapping(section.get("contact_interval"))


def _shock_config(section: Mapping[str, Any]) -> ShockDetectionConfig:
    return ShockDetectionConfig.from_mapping(section.get("shock_detection"))


def _case_specs(section: Mapping[str, Any]) -> list[dict[str, Any]]:
    specs = list(section.get("cases", []) or [])
    if not specs:
        raise CommandError(
            "contact_air.cases is empty. Define an explicit data split: which "
            "radii are train/validation/test is a research decision, not a "
            "default. The smoke configuration is the only pre-filled example."
        )
    return [dict(spec) for spec in specs]


def _select_specs(section: Mapping[str, Any], which: str) -> list[dict[str, Any]]:
    specs = _case_specs(section)
    if str(which).strip().lower() in ("all", "train"):
        selected = [spec for spec in specs if str(spec.get("role", "train")) == "train"]
    else:
        wanted = {part.strip() for part in str(which).split(",") if part.strip()}
        selected = [
            spec for spec in specs
            if str(spec.get("case_id")) in wanted
            and str(spec.get("role", "train")) == "train"
        ]
        missing = wanted - {str(spec.get("case_id")) for spec in selected}
        if missing:
            raise CommandError(
                f"no train case matches {sorted(missing)}; training only accepts "
                "cases explicitly configured with role: train"
            )
    if not selected:
        raise CommandError(
            f"no training case matches {which!r}; define role: train explicitly"
        )
    return selected


#: Physics constants that must match between training and prediction.  Radius-
#: dependent derived values (R_sep, t0, Rc0, Rs0) intentionally differ.
_SHARED_PRECURSOR_SCALARS = (
    "epsilon_denominator_factor", "shock_model", "air_density", "air_pressure",
    "gamma_air", "material_source_verified",
)
# ``material_source`` is a provenance label, not a physics value.  The JWL,
# detonation and shared dimensionless blocks below are compared numerically, so
# relocating the same deck must not force a cache rebuild.  The verified flag
# is still checked.
_SHARED_DIMENSIONLESS = (
    "V_cj", "V_sep", "C", "p_sep", "u_c_sep", "D_s_sep",
)


def _value_mismatch(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) != bool(b)
    if isinstance(a, str) or isinstance(b, str):
        return str(a) != str(b)
    try:
        left, right = float(a), float(b)
    except (TypeError, ValueError):
        return a != b
    return not math.isclose(left, right, rel_tol=1.0e-12, abs_tol=1.0e-18)


def _compare_shared_precursor(
    cached: Mapping[str, Any], expected: Mapping[str, Any], *, label: str,
) -> None:
    problems: list[str] = []
    for key in _SHARED_PRECURSOR_SCALARS:
        if key not in cached or key not in expected:
            problems.append(f"{key}: missing")
        elif _value_mismatch(cached[key], expected[key]):
            problems.append(f"{key}: cache={cached[key]!r}, config={expected[key]!r}")
    for block in ("jwl", "detonation"):
        left = cached.get(block, {})
        right = expected.get(block, {})
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            problems.append(f"{block}: missing or malformed")
            continue
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                problems.append(f"{block}.{key}: missing")
            elif _value_mismatch(left[key], right[key]):
                problems.append(
                    f"{block}.{key}: cache={left[key]!r}, config={right[key]!r}"
                )
    if problems:
        raise CommandError(
            f"{label}: cached precursor does not match the current configuration "
            f"({', '.join(problems[:8])}). Re-run build-cache for this case."
        )


def _compare_dimensionless(cached: Mapping[str, Any], expected: Mapping[str, Any], *, label: str) -> None:
    problems = [
        key for key in _SHARED_DIMENSIONLESS
        if key not in cached or key not in expected
        or _value_mismatch(cached[key], expected[key])
    ]
    if problems:
        raise CommandError(
            f"{label}: dimensionless precursor values differ ({problems}); the "
            "shared physics/card is not the same"
        )


def _compare_cached_precursor(
    cached: Mapping[str, Any], expected: Mapping[str, Any], *, label: str,
) -> None:
    _compare_shared_precursor(cached, expected, label=label)
    _compare_dimensionless(cached, expected, label=label)
    for key in ("t0", "R_sep", "Rc0", "Rs0"):
        if key not in cached or key not in expected or _value_mismatch(cached[key], expected[key]):
            raise CommandError(
                f"{label}: cached {key}={cached.get(key)!r} does not match the "
                f"configured {expected.get(key)!r}; re-run build-cache"
            )


def _cache_metadata(path: Path) -> Mapping[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        if "metadata" not in archive.files:
            raise CommandError(f"{path}: cache has no metadata")
        return json.loads(str(archive["metadata"]))


def _cache_is_synthetic(path: Path) -> bool:
    try:
        metadata = _cache_metadata(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    case_meta = metadata.get("case", {})
    source = case_meta.get("source", {}) if isinstance(case_meta, Mapping) else {}
    return bool(isinstance(source, Mapping) and source.get("synthetic", False))


def _reject_synthetic_cache(
    case: CaseData | PredictionCaseData, spec: Mapping[str, Any], *, allow_synthetic: bool,
) -> None:
    if not bool(case.source.get("synthetic", False)):
        return
    if not bool(spec.get("synthetic", False)):
        raise CommandError(
            f"case {case.case_id!r}: a synthetic cache was loaded while the case "
            "is configured with synthetic: false; regenerate a real cache or set "
            "synthetic: true deliberately"
        )
    if not allow_synthetic:
        raise CommandError(
            f"case {case.case_id!r}: --no-synthetic forbids loading a synthetic cache"
        )


def _check_cached_case(
    case: CaseData | PredictionCaseData, section: Mapping[str, Any], *,
    case_id: str, radius: float, label: str,
) -> None:
    if str(case.case_id) != str(case_id):
        raise CommandError(
            f"{label}: cache case_id={case.case_id!r}, config says {case_id!r}"
        )
    if abs(float(case.charge_radius_m) - float(radius)) > 1.0e-12 * max(radius, 1.0):
        raise CommandError(
            f"{label}: cache R0={case.charge_radius_m!r}, config says {radius!r}"
        )
    expected = compute_precursor(_precursor_config(section, radius)).as_dict()
    _compare_cached_precursor(case.precursor, expected, label=label)


def _make_case(
    section: Mapping[str, Any], spec: Mapping[str, Any], config: Config, *,
    allow_synthetic: bool,
) -> CaseData:
    radius = float(spec["charge_radius_m"])
    case_id = str(spec["case_id"])
    role = str(spec.get("role", "train"))
    cached = spec.get("cache")
    if cached:
        path = _resolve(config, cached)
        if not path.is_file():
            raise CommandError(f"case {case_id!r}: cache {path} does not exist")
        if (not bool(spec.get("synthetic", False)) or not allow_synthetic) and _cache_is_synthetic(path):
            raise CommandError(
                f"case {case_id!r}: cache {path} is synthetic, but synthetic:false "
                "or --no-synthetic forbids loading it"
            )
        case = load_case(path, role=role)
        _reject_synthetic_cache(case, spec, allow_synthetic=allow_synthetic)
        _check_cached_case(
            case, section, case_id=case_id, radius=radius,
            label=f"case {case_id!r} cache {path}",
        )
        return case
    if not bool(spec.get("synthetic", False)) or not allow_synthetic:
        raise CommandError(
            f"case {case_id!r}: no cache is configured and synthetic data is not "
            "allowed. Run build-cache on a standard 1-D source first."
        )
    precursor = compute_precursor(_precursor_config(section, radius))
    return synthetic_case(
        case_id=case_id, charge_radius_m=radius, precursor=precursor, role=role,
        n_frames=int(spec.get("n_frames", 21)),
        n_radial=int(spec.get("n_radial", 2400)),
        duration_s=spec.get("duration_s"),
        tolerances=dict(section.get("tolerances", {})),
        contact_config=_contact_config(section),
        shock_config=_shock_config(section),
    )


def _make_prediction_case(
    section: Mapping[str, Any], spec: Mapping[str, Any], config: Config, *,
    allow_synthetic: bool,
) -> PredictionCaseData:
    radius = float(spec["charge_radius_m"])
    case_id = str(spec["case_id"])
    role = str(spec.get("role", "test"))
    cached = spec.get("cache")
    if cached:
        path = _resolve(config, cached)
        if not path.is_file():
            raise CommandError(f"case {case_id!r}: cache {path} does not exist")
        if (not bool(spec.get("synthetic", False)) or not allow_synthetic) and _cache_is_synthetic(path):
            raise CommandError(
                f"case {case_id!r}: prediction cache {path} is synthetic, but "
                "synthetic:false or --no-synthetic forbids loading it"
            )
        case = load_prediction_case(path, role=role)
        _reject_synthetic_cache(case, spec, allow_synthetic=allow_synthetic)
        _check_cached_case(
            case, section, case_id=case_id, radius=radius,
            label=f"case {case_id!r} prediction cache {path}",
        )
        return case
    if not bool(spec.get("synthetic", False)) or not allow_synthetic:
        raise CommandError(
            f"case {case_id!r}: no cache is configured and synthetic data is not allowed."
        )
    precursor = compute_precursor(_precursor_config(section, radius))
    case = synthetic_case(
        case_id=case_id, charge_radius_m=radius, precursor=precursor, role=role,
        n_frames=int(spec.get("n_frames", 21)),
        n_radial=int(spec.get("n_radial", 2400)),
        duration_s=spec.get("duration_s"),
        tolerances=dict(section.get("tolerances", {})),
        contact_config=_contact_config(section),
        shock_config=_shock_config(section),
    )
    return case.prediction_view()


def _networks(section: Mapping[str, Any]):
    if torch is None:  # pragma: no cover
        raise CommandError("PyTorch is required")
    net_section = section.get("networks", {})
    dtype_name = str(net_section.get("dtype", "float64"))
    dtype = getattr(torch, dtype_name, torch.float64)
    contact_section = net_section.get("contact", {})
    air_section = net_section.get("air", {})
    time_reference_s = float(net_section.get("time_reference_s", 1.0))
    time_input_mode = str(net_section.get("time_input", "legacy"))
    similarity_input_divisor = float(
        net_section.get("similarity_input_divisor", 64.0)
    )
    r0_input_gate = str(net_section.get("r0_input_gate", "none"))
    contact_output = str(net_section.get("contact_output", "sigmoid_rs"))
    contact_time_features = str(contact_section.get("time_features", "linear"))
    contact_chebyshev_degree = int(contact_section.get("chebyshev_degree", 0))
    contact = ContactNet(
        width=int(contact_section.get("width", 50)),
        depth=int(contact_section.get("depth", 5)),
        dtype=dtype, device="cpu",
        time_reference_s=time_reference_s,
        time_input_mode=time_input_mode,
        similarity_input_divisor=similarity_input_divisor,
        contact_output=contact_output,
        time_features=contact_time_features,
        chebyshev_degree=contact_chebyshev_degree,
        include_r0_feature=bool(
            contact_section.get("include_r0_feature", True)
        ),
        direct_radius_init=float(
            contact_section.get("direct_radius_init", 2.25)
        ),
        direct_time_slope=float(
            contact_section.get("direct_time_slope", 6.0)
        ),
    )
    air = AirNet(
        width=int(air_section.get("width", 32)),
        depth=int(air_section.get("depth", 10)),
        dtype=dtype, device="cpu",
        time_reference_s=time_reference_s,
        time_input_mode=time_input_mode,
        similarity_input_divisor=similarity_input_divisor,
        r0_input_gate=r0_input_gate,
        include_r0=bool(air_section.get("include_r0", True)),
    )
    return contact, air


def _shock_network(section: Mapping[str, Any]):
    """Build the shock branch when the configuration enables autonomous mode."""
    if not bool(section.get("training", {}).get("autonomous_shock", False)):
        return None
    if torch is None:  # pragma: no cover
        raise CommandError("PyTorch is required")
    net_section = section.get("networks", {})
    shock_section = net_section.get("shock", {})
    if (
        str(net_section.get("time_input", "legacy")) != "legacy"
        and net_section.get("time_input_window_s") is None
    ):
        raise CommandError(
            "autonomous_shock with networks.time_input='similarity' requires an "
            "explicit fixed networks.time_input_window_s.  A window taken from "
            "the training subset or prediction query range would change the "
            "network input between training and prediction."
        )
    dtype_name = str(net_section.get("dtype", "float64"))
    dtype = getattr(torch, dtype_name, torch.float64)
    return ShockNet(
        width=int(shock_section.get("width", 32)),
        depth=int(shock_section.get("depth", 5)),
        dtype=dtype, device="cpu",
        time_reference_s=float(net_section.get("time_reference_s", 1.0)),
        time_input_mode=str(net_section.get("time_input", "legacy")),
        similarity_input_divisor=float(
            net_section.get("similarity_input_divisor", 64.0)
        ),
        include_r0=bool(shock_section.get("include_r0", True)),
        time_features=str(shock_section.get("time_features", "linear")),
        chebyshev_degree=int(shock_section.get("chebyshev_degree", 0)),
        quadrature_nodes=int(
            shock_section.get("quadrature_nodes", 32)
        ),
        architecture=str(shock_section.get("architecture", "physics")),
        direct_radius_init=float(
            shock_section.get("direct_radius_init", 2.75)
        ),
        direct_time_slope=float(
            shock_section.get("direct_time_slope", 8.0)
        ),
    )


def _train_config(
    section: Mapping[str, Any], loops: int | None,
    contact_data_weight: float | None = None,
) -> TrainConfig:
    training = dict(section.get("training", {}))
    sampling = dict(section.get("sampling", {}))
    values = {
        "n_pde": int(sampling.get("n_pde", 512)),
        "n_ic": int(sampling.get("n_ic", 128)),
        "n_right": int(sampling.get("n_right", 128)),
        "n_data": int(sampling.get("n_data", 128)),
        "n_contact": int(sampling.get("n_contact", 128)),
        "n_shock_data": int(sampling.get("n_shock_data", 0)),
        "loops": int(training.get("loops", 2000)),
        "learning_rate": float(training.get("learning_rate", 1.0e-4)),
        "air_learning_rate": (
            None if training.get("air_learning_rate") is None
            else float(training["air_learning_rate"])
        ),
        "contact_learning_rate": (
            None if training.get("contact_learning_rate") is None
            else float(training["contact_learning_rate"])
        ),
        "shock_learning_rate": (
            None if training.get("shock_learning_rate") is None
            else float(training["shock_learning_rate"])
        ),
        "autonomous_shock": bool(training.get("autonomous_shock", False)),
        "shock_ic_weight": float(training.get("shock_ic_weight", 1.0)),
        "shock_data_weight": float(training.get("shock_data_weight", 1.0)),
        "shock_rh_weight": float(training.get("shock_rh_weight", 1.0)),
        "shock_pde_weight": float(training.get("shock_pde_weight", 1.0)),
        "shock_speed_weight": float(
            training.get("shock_speed_weight", 0.0)
        ),
        "shock_monotonicity_weight": float(
            training.get("shock_monotonicity_weight", 0.0)
        ),
        "shock_speed_floor_margin": float(
            training.get("shock_speed_floor_margin", 50.0)
        ),
        "shock_initial_decay_factor": float(
            training.get("shock_initial_decay_factor", 1.0)
        ),
        "time_input_window_s": (
            None
            if section.get("networks", {}).get("time_input_window_s") is None
            else float(section["networks"]["time_input_window_s"])
        ),
        "n_schedule": int(training.get("n_schedule", 2000)),
        "log_every": int(training.get("log_every", 50)),
        "checkpoint_every": int(training.get("checkpoint_every", 100)),
        "validate_every": int(training.get("validate_every", 100)),
        "seed": int(training.get("seed", 0)),
        "gradient_clip": float(training.get("gradient_clip", 0.0)),
        "fixed_loss_every": int(training.get("fixed_loss_every", 0)),
        "fixed_loss_dense_every": int(
            training.get("fixed_loss_dense_every", 0)
        ),
        "fixed_loss_dense_until": int(
            training.get("fixed_loss_dense_until", 0)
        ),
        "validation_holdout_fraction": float(
            section.get("validation", {}).get("holdout_fraction", 0.3)
        ),
        "validation_data_points": int(
            section.get("validation", {}).get("data_points", 256)
        ),
        "validation_contact_points": int(
            section.get("validation", {}).get("contact_points", 256)
        ),
        "contact_data_weight": float(
            training.get("contact_data_weight", 1.0)
        ),
        "air_ic_weight": float(training.get("air_ic_weight", 0.0)),
        "contact_ic_weight": float(
            training.get("contact_ic_weight", 0.0)
        ),
        "contact_ic_decay_start": (
            None if training.get("contact_ic_decay_start") is None
            else int(training["contact_ic_decay_start"])
        ),
        "contact_ic_decay_end": (
            None if training.get("contact_ic_decay_end") is None
            else int(training["contact_ic_decay_end"])
        ),
        "contact_ic_floor": float(training.get("contact_ic_floor", 0.0)),
        "contact_smooth_weight": float(
            training.get("contact_smooth_weight", 0.0)
        ),
        "contact_smooth_points": int(
            training.get("contact_smooth_points", 1024)
        ),
        "contact_normalization": str(
            training.get("contact_normalization", "separation_radius")
        ),
        "contact_loss_shape": str(
            training.get("contact_loss_shape", "quadratic")
        ),
        "contact_loss_beta": float(training.get("contact_loss_beta", 1.0)),
        "contact_smooth_l1_delta": float(
            training.get("contact_smooth_l1_delta", 1.0)
        ),
        "contact_target": str(training.get("contact_target", "interval")),
        "contact_point_scale": str(
            training.get("contact_point_scale", "separation_radius")
        ),
        "training_mode": str(training.get("training_mode", "alternating")),
        "boundary_warmup_loops": int(
            training.get("boundary_warmup_loops", 0)
        ),
        "boundary_warmup_learning_rate": (
            None
            if training.get("boundary_warmup_learning_rate") is None
            else float(training["boundary_warmup_learning_rate"])
        ),
        "boundary_warmup_shock_learning_rate": (
            None
            if training.get("boundary_warmup_shock_learning_rate") is None
            else float(
                training["boundary_warmup_shock_learning_rate"]
            )
        ),
        "pressure_data_loss": str(
            training.get("pressure_data_loss", "linear")
        ),
        "physics_terms": str(training.get("physics_terms", "full")),
        "data_only_uses_schedule": bool(
            training.get("data_only_uses_schedule", False)
        ),
    }
    if loops is not None:
        values["loops"] = int(loops)
    if contact_data_weight is not None:
        values["contact_data_weight"] = float(contact_data_weight)
    return TrainConfig(**values)


def _write_json(path: Path | str, payload: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_jsonable), encoding="utf-8")
    return path


def _file_sha256(path: Path | str | None) -> str | None:
    if path is None:
        return None
    target = Path(path)
    if not target.exists():
        return None
    hasher = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if hasattr(value, "detach"):
        return float(value.detach())
    return str(value)


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def command_precheck(args) -> int:
    config = load_config(args.config)
    section = _section(config)
    raw_specs = list(section.get("cases", []) or [])
    if not raw_specs:
        if args.case is not None:
            raise CommandError(
                f"contact_air.cases is empty; no case {args.case!r} is configured"
            )
        payload = {
            "status": "no_cases_configured",
            "n_cases": 0,
            "rows": [],
            "missing": [
                "no explicit train/validation/test split is configured",
                "a standard 1-D source (or a cache built from one) is required "
                "before any geometry, shock trajectory or contact label exists",
                "no real 50 mm ALE1D data is present; the binary reader is not "
                "implemented and must not be guessed",
            ],
            "note": (
                "base.yaml deliberately has cases: []. Define the split in a run "
                "configuration; no radius is a fixed default."
            ),
        }
        if args.output:
            _write_json(args.output, payload)
        print(json.dumps(payload, indent=2, default=_jsonable))
        return 0
    specs = [dict(spec) for spec in raw_specs]
    wanted = args.case
    selected = [
        spec for spec in specs
        if wanted is None or str(spec.get("case_id")) == wanted
    ]
    if not selected:
        raise CommandError(f"no case {wanted!r} in contact_air.cases")
    rows = []
    for spec in selected:
        radius = float(spec["charge_radius_m"])
        result = compute_precursor(_precursor_config(section, radius))
        row = {
            "case_id": spec.get("case_id"),
            "role": spec.get("role", "train"),
            "charge_radius_m": radius,
            "precursor": result.as_dict(),
            "precursor_checks": dict(result.checks),
            "initial_condition_verified": False,
            "status": "precursor_ready_ic_unverified",
            "missing": [
                "a standard 1-D source or cache is required for R_s(t_event) and "
                "the contact labels; the precursor alone does not define them"
            ],
        }
        cached = spec.get("cache")
        if cached:
            path = _resolve(config, cached)
            if path.is_file():
                case = load_case(path, role=str(spec.get("role", "train")))
                row.update({
                    "cache": str(path),
                    "t0": case.t0,
                    "t_end": case.t_end,
                    "R_s_at_t0": case.initial.Rs_data_at_t0,
                    "initial": case.as_dict()["initial"],
                    "shock_continuous_intervals": case.shock.continuous_intervals,
                    "event_alignment": case.event_alignment,
                    "observations": case.observations.size,
                    "initial_compatibility": case.initial_compatibility(),
                    "separation": case.separation,
                    "status": "ic_geometry_ready_physics_unverified",
                    "initial_condition_verified": False,
                    "missing": [],
                })
            else:
                row["missing"] = [f"cache {path} does not exist"]
        rows.append(row)
    payload = {
        "status": "precursor_table",
        "n_cases": len(rows),
        "rows": rows,
        "note": (
            "role assignments are exactly those in the configuration; no radius "
            "is reserved as a fixed blind test"
        ),
    }
    if args.output:
        _write_json(args.output, payload)
    print(json.dumps(payload, indent=2, default=_jsonable))
    return 0


def command_build_cache(args) -> int:
    config = load_config(args.config)
    section = _section(config)
    spec = next(
        (item for item in list(section.get("cases", []) or [])
         if str(item.get("case_id")) == args.case),
        None,
    )
    radius = args.radius if args.radius is not None else (
        float(spec["charge_radius_m"]) if spec is not None else None
    )
    if radius is None:
        raise CommandError(
            f"case {args.case!r} is not in contact_air.cases; pass --radius to "
            "build its cache"
        )
    role = args.role or (str(spec.get("role", "train")) if spec is not None else "train")
    try:
        source = read_standard_1d(args.source)
    except OneDDataError as exc:
        raise CommandError(str(exc)) from exc
    if source.case_id != args.case:
        raise CommandError(
            f"source case_id={source.case_id!r} does not match --case {args.case!r}"
        )
    if abs(source.charge_radius_m - float(radius)) > 1.0e-12:
        raise CommandError(
            f"source charge_radius_m={source.charge_radius_m!r} does not match "
            f"the configured {radius!r}"
        )
    precursor = compute_precursor(_precursor_config(section, float(radius)))
    case = build_case(
        source, precursor=precursor, role=role,
        tolerances=dict(section.get("tolerances", {})),
        contact_config=_contact_config(section),
        shock_config=_shock_config(section),
        source_meta={
            "case_id": args.case,
            "source_path": str(args.source),
            # Recorded at build time so a later process can prove that this
            # cache belongs to this standard, not merely to frame times that
            # happen to have the same length.
            "standard_data_digest": standard_source_digest(args.source),
        },
    )
    save_case(case, args.out)
    print(json.dumps(case.as_dict(), indent=2, default=_jsonable))
    return 0


def command_train(args) -> int:
    config = load_config(args.config)
    section = _section(config)
    specs = _select_specs(section, args.cases)
    cases = [_make_case(section, spec, config, allow_synthetic=not args.no_synthetic)
             for spec in specs]
    # Explicit role: validation cases are scored every validate_every loops and
    # can select best.pt, but they are never sampled for training.
    validation_specs = [
        spec for spec in _case_specs(section)
        if str(spec.get("role", "train")) == "validation"
    ]
    validation_cases = [
        _make_case(section, spec, config, allow_synthetic=not args.no_synthetic)
        for spec in validation_specs
    ]
    # Seed before constructing the networks: torch's default generator draws
    # the initial weights, so seeding only inside the trainer would leave the
    # initial parameters different between otherwise identical runs.
    seed = int(section.get("training", {}).get("seed", 0))
    seed_everything(seed)
    contact, air = _networks(section)
    shock = _shock_network(section)
    train_config = _train_config(
        section, args.max_loops,
        contact_data_weight=args.contact_data_weight,
    )
    output_dir = Path(args.output_dir) if args.output_dir else _resolve(
        config, section.get("output_dir", "outputs/contact_air")
    )
    # A ShockNet update must never advance the joint air/contact sampling
    # stream.  New autonomous runs use purpose-separated streams; a legacy
    # autonomous checkpoint without stream state keeps its old single-generator
    # behavior so it can still be resumed.
    sampling_streams = None
    if shock is not None:
        use_streams = True
        if args.resume and Path(args.resume).is_file():
            probe = torch.load(
                args.resume, map_location="cpu", weights_only=False
            )
            use_streams = "sampling_streams" in probe
        if use_streams:
            sampling_streams = SamplingStreams.from_seed(
                int(train_config.seed)
            )
    trainer = AlternatingTrainer(
        cases=cases, contact_net=contact, air_net=air, shock_net=shock,
        config=train_config, output_dir=output_dir,
        external_validation_cases=validation_cases,
        sampling_streams=sampling_streams,
    )
    if args.resume:
        info = trainer.load(args.resume)
        print(f"resumed from {args.resume} at loop {info['loop']}")
    start_loop = int(trainer.loop)
    # Public override first, then the ContactNet-specific override.  Both are
    # applied after resume because load() restores each optimizer's old lr.
    if args.learning_rate is not None:
        rate = float(args.learning_rate)
        if not math.isfinite(rate) or rate <= 0.0:
            raise CommandError(
                "--learning-rate must be a finite positive number"
            )
        optimizers = [trainer.opt_contact, trainer.opt_air]
        if trainer.opt_shock is not None:
            optimizers.append(trainer.opt_shock)
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = rate
        print(
            f"learning rate overridden to {rate:.3e} for "
            f"{len(optimizers)} optimizer(s)"
        )
    if args.contact_learning_rate is not None:
        trainer.set_contact_learning_rate(float(args.contact_learning_rate))
        print(
            "ContactNet learning rate overridden to "
            f"{trainer.effective_learning_rates()['contact']:.3e}"
        )
    if getattr(args, "shock_learning_rate", None) is not None:
        trainer.set_shock_learning_rate(float(args.shock_learning_rate))
        print(
            "ShockNet learning rate overridden to "
            f"{trainer.effective_learning_rates()['shock']:.3e}"
        )
    effective = trainer.effective_learning_rates()
    _write_json(output_dir / "run_metadata.json", {
        "config": str(args.config),
        "config_sha256": _file_sha256(args.config),
        "resume": str(args.resume) if args.resume else None,
        "resume_sha256": _file_sha256(args.resume) if args.resume else None,
        "original_config_learning_rate": float(train_config.learning_rate),
        "cli_learning_rate": (
            None if args.learning_rate is None else float(args.learning_rate)
        ),
        "cli_contact_learning_rate": (
            None if args.contact_learning_rate is None
            else float(args.contact_learning_rate)
        ),
        "cli_shock_learning_rate": (
            None if getattr(args, "shock_learning_rate", None) is None
            else float(args.shock_learning_rate)
        ),
        "effective_learning_rates": effective,
        "autonomous_shock": bool(train_config.autonomous_shock),
        "shock_network": (
            None if shock is None else shock.describe()
        ),
        "shock_initial_decay_factor": float(
            train_config.shock_initial_decay_factor
        ),
        "start_loop": start_loop,
        "target_loop": int(train_config.loops),
        "contact_data_weight": float(train_config.contact_data_weight),
        "contact_normalization": str(train_config.contact_normalization),
        "contact_loss_shape": str(train_config.contact_loss_shape),
        "contact_loss_beta": float(train_config.contact_loss_beta),
        "contact_smooth_l1_delta": float(
            train_config.contact_smooth_l1_delta
        ),
        "contact_target": str(train_config.contact_target),
        "contact_point_scale": str(train_config.contact_point_scale),
        "training_mode": str(train_config.training_mode),
        "physics_terms": str(train_config.physics_terms),
        "phase_weighting": "uniform",
        "n_schedule": int(train_config.n_schedule),
        "seed": int(train_config.seed),
        "time_input": str(section.get("networks", {}).get("time_input", "legacy")),
        "similarity_input_divisor": float(
            section.get("networks", {}).get("similarity_input_divisor", 64.0)
        ),
        "r0_input_gate": str(
            section.get("networks", {}).get("r0_input_gate", "none")
        ),
        "contact_include_r0_feature": bool(
            section.get("networks", {}).get("contact", {}).get(
                "include_r0_feature", True
            )
        ),
        "air_include_r0": bool(
            section.get("networks", {}).get("air", {}).get(
                "include_r0", True
            )
        ),
        "learning_rate_priority": (
            "configured < --learning-rate (both) < --contact-learning-rate "
            "(ContactNet only)"
        ),
    })
    result = trainer.train()
    result["effective_learning_rates"] = trainer.effective_learning_rates()
    result["start_loop"] = start_loop
    _write_json(output_dir / "train_result.json", result)
    print(json.dumps({
        "loops": result["loops"],
        "last_validation": result["last_validation"],
        "output_dir": str(output_dir),
    }, indent=2, default=_jsonable))
    return 0


def _check_checkpoint_state(module, state, name: str, path: Path) -> None:
    current = module.state_dict()
    if set(state) != set(current):
        raise CommandError(f"{path}: {name} keys do not match the configured architecture")
    for key, value in current.items():
        saved = state[key]
        if tuple(saved.shape) != tuple(value.shape) or saved.dtype != value.dtype:
            raise CommandError(
                f"{path}: {name} architecture mismatch at {key!r}: "
                f"{tuple(saved.shape)} vs {tuple(value.shape)}"
            )


def _load_checkpoint(
    path: Path, contact: ContactNet, air: AirNet,
    shock: ShockNet | None = None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "spherical_blast_pinn.contact_air_checkpoint":
        raise CommandError(f"{path}: not a contact-air checkpoint")
    version = payload.get("version")
    if version not in (5, 6):
        raise CommandError(
            f"{path}: checkpoint version {version!r} is not supported; "
            "version 5 is conditional and version 6 is autonomous-shock"
        )
    if version == 6 and shock is None:
        raise CommandError(
            f"{path}: this checkpoint contains an autonomous shock branch; use "
            "the 'predict-autonomous' command (the conditional 'predict' command "
            "requires an external measured R_s trajectory)"
        )
    if version == 5 and shock is not None:
        raise CommandError(
            f"{path}: this is a conditional version-5 checkpoint without a shock "
            "branch; it cannot be used for autonomous shock prediction"
        )
    _check_checkpoint_state(contact, payload["contact_net"], "contact_net", Path(path))
    _check_checkpoint_state(air, payload["air_net"], "air_net", Path(path))
    modules = [("contact_net", contact), ("air_net", air)]
    if shock is not None:
        if "shock_net" not in payload:
            raise CommandError(f"{path}: version-6 checkpoint has no shock_net state")
        _check_checkpoint_state(shock, payload["shock_net"], "shock_net", Path(path))
        modules.append(("shock_net", shock))
    for key, module in modules:
        if not describe_matches(payload.get(f"{key}_describe"), module.describe()):
            raise CommandError(
                f"{path}: {key} model convention/architecture metadata does not "
                "match the configured network"
            )
    contact.load_state_dict(payload["contact_net"])
    air.load_state_dict(payload["air_net"])
    if shock is not None:
        shock.load_state_dict(payload["shock_net"])
        shock.eval()
    contact.eval()
    air.eval()
    return payload


def _check_prediction_compatibility(
    case: PredictionCaseData, payload: Mapping[str, Any],
    contact: ContactNet, air: AirNet, shock: ShockNet | None = None,
) -> None:
    metadata = list(payload.get("case_metadata", []) or [])
    references = [
        (str(item.get("case_id", "<unknown>")), item.get("precursor"))
        for item in metadata
        if isinstance(item, Mapping) and isinstance(item.get("precursor"), Mapping)
    ]
    if not references:
        raise CommandError(
            "checkpoint has no training-case precursor metadata; retrain with the "
            "current version before predicting"
        )
    for case_id, reference in references:
        _compare_shared_precursor(
            case.precursor, reference,
            label=f"prediction physics vs training case {case_id!r}",
        )
        _compare_dimensionless(
            case.precursor, reference,
            label=f"prediction dimensionless physics vs training case {case_id!r}",
        )
    modules = [("contact_net", contact), ("air_net", air)]
    if shock is not None:
        modules.append(("shock_net", shock))
    for key, module in modules:
        if not describe_matches(payload.get(f"{key}_describe"), module.describe()):
            raise CommandError(
                f"checkpoint {key} model convention does not match the prediction model"
            )


def command_predict(args) -> int:
    config = load_config(args.config)
    section = _section(config)
    specs = _case_specs(section)
    spec = next((item for item in specs if str(item.get("case_id")) == args.case), None)
    if spec is None:
        raise CommandError(f"no case {args.case!r} in contact_air.cases")
    case = _make_prediction_case(section, spec, config, allow_synthetic=True)
    contact, air = _networks(section)
    payload = _load_checkpoint(Path(args.checkpoint), contact, air)
    _check_prediction_compatibility(case, payload, contact, air)
    n_t = int(args.n_times)
    n_z = int(args.n_zeta)
    times = np.linspace(case.t0, case.t_end, n_t)
    zetas = np.linspace(0.0, 1.0, n_z)
    t_grid, z_grid = np.meshgrid(times, zetas, indexing="ij")
    t_tensor = torch.as_tensor(t_grid.reshape(-1, 1), dtype=torch.float64)
    z_tensor = torch.as_tensor(z_grid.reshape(-1, 1), dtype=torch.float64)
    r0 = torch.full_like(t_tensor, float(case.charge_radius_m))
    rs, ds = case.shock_tensors(t_grid.reshape(-1))
    rs = rs.reshape(-1, 1).to(torch.float64)
    ds = ds.reshape(-1, 1).to(torch.float64)
    from .models import closure_from_precursor, scales_from_precursor
    closure = closure_from_precursor(case.precursor, like=t_tensor)
    scales = scales_from_precursor(case.precursor, like=t_tensor)
    with torch.enable_grad():
        c_fields = contact(
            t_tensor, r0, rs, ds, closure,
            time_input=case.time_input, create_graph=False,
        )
    c_fields = type(c_fields)(
        radius=c_fields.radius.detach(), speed=c_fields.speed.detach(),
        sigmoid=c_fields.sigmoid.detach(), raw=c_fields.raw.detach(),
        pressure=c_fields.pressure.detach(),
        relative_volume=c_fields.relative_volume.detach(),
    )
    with torch.no_grad():
        air_fields = air(
            z_tensor, t_tensor, r0, scales, time_input=case.time_input
        )
    length = rs - c_fields.radius
    radius = c_fields.radius + z_tensor * length
    payload_out = {
        "format": "spherical_blast_pinn.contact_air_prediction",
        "version": 2,
        "case_id": case.case_id,
        "synthetic": bool(case.source.get("synthetic", False)),
        "checkpoint": str(args.checkpoint),
        "checkpoint_loop": payload.get("loop"),
        "times": times,
        "zeta": zetas,
        "radius": radius.detach().numpy().reshape(n_t, n_z),
        "contact_radius": c_fields.radius.detach().numpy().reshape(n_t, n_z),
        "contact_speed": c_fields.speed.detach().numpy().reshape(n_t, n_z),
        "shock_radius": rs.detach().numpy().reshape(n_t, n_z),
        "shock_speed": ds.detach().numpy().reshape(n_t, n_z),
        "density": air_fields.density.detach().numpy().reshape(n_t, n_z),
        "velocity": air_fields.velocity.detach().numpy().reshape(n_t, n_z),
        "pressure": air_fields.pressure.detach().numpy().reshape(n_t, n_z),
        "specific_energy": air_fields.specific_energy.detach().numpy().reshape(n_t, n_z),
        "prediction_data_scope": np.asarray(json.dumps({
            "loaded_fields": ["metadata", "shock_times", "shock_radius", "shock_valid"],
            "not_loaded": ["internal observations", "contact interval"],
            "time_range_source": "continuous R_s segment containing t0",
            "internal_supervision_used_for_time_range": False,
        })),
        "note": (
            "prediction uses the identified external shock trajectory, dR_s/dt, "
            "the case physics and the trained networks; it is 'prediction given "
            "the measured shock trajectory', not autonomous cross-radius shock "
            "prediction"
        ),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **payload_out)
    print(f"written: {out}")
    return 0


def _time_input_for_network(net, case, window: float | None = None):
    mode = getattr(net, "time_input_mode", "legacy")
    if mode == "legacy":
        return None
    if window is not None:
        from .models import TimeInput
        return TimeInput(
            float(case.t0), float(case.time_scale), window=float(window)
        )
    return case.time_input


def _shock_decay_inputs(payload: Mapping[str, Any], case, c_inf: float):
    config = payload.get("config", {})
    factor = float(config.get("shock_initial_decay_factor", 1.0))
    if factor <= 0.0:
        return None, None
    return (
        float(case.precursor["D_s_sep"]) / float(c_inf),
        factor * float(case.time_scale),
    )


def command_predict_autonomous(args) -> int:
    """Predict contact, shock and air fields without any reference trajectory.

    The case is built from the configuration's precursor physics and an
    explicit physical time range.  No cache, target shock, internal air
    observation or contact label is read.  An optional reference cache is
    intentionally **not** accepted here; comparison belongs to
    ``evaluate-autonomous``.
    """
    config = load_config(args.config)
    section = _section(config)
    spec = next(
        (item for item in _case_specs(section)
         if str(item.get("case_id")) == args.case),
        None,
    )
    if spec is None:
        raise CommandError(f"no case {args.case!r} in contact_air.cases")
    radius = float(spec["charge_radius_m"])
    precursor = compute_precursor(
        _precursor_config(section, radius)
    ).as_dict()
    t_end = args.t_end
    if t_end is None:
        t_end = spec.get("t_end_s", section.get("prediction", {}).get("t_end_s"))
    if t_end is None:
        raise CommandError(
            "autonomous prediction needs an explicit physical end time: pass "
            "--t-end <seconds> or set cases[].t_end_s / prediction.t_end_s"
        )
    case = FreePredictionCase(
        case_id=str(spec.get("case_id")),
        charge_radius_m=radius,
        precursor=precursor,
        t_end=float(t_end),
        role=str(spec.get("role", "test")),
        source={"kind": "configured_autonomous_prediction"},
    )
    contact, air = _networks(section)
    shock = _shock_network(section)
    if shock is None:
        raise CommandError(
            "predict-autonomous requires training.autonomous_shock: true and a "
            "networks.shock block"
        )
    payload = _load_checkpoint(
        Path(args.checkpoint), contact, air, shock
    )
    _check_prediction_compatibility(case, payload, contact, air, shock)
    time_window = payload.get("config", {}).get("time_input_window_s")
    n_t = int(args.n_times)
    n_z = int(args.n_zeta)
    if n_t < 2 or n_z < 2:
        raise CommandError("--n-times and --n-zeta must be at least 2")
    times = np.linspace(case.t0, case.t_end, n_t)
    zetas = np.linspace(0.0, 1.0, n_z)
    t_tensor = torch.as_tensor(times.reshape(-1, 1), dtype=torch.float64)
    r0 = torch.full_like(t_tensor, float(case.charge_radius_m))
    c_inf = math.sqrt(
        float(case.gamma_air) * float(case.ambient_pressure)
        / float(case.ambient_density)
    )
    mach_initial, decay_time = _shock_decay_inputs(payload, case, c_inf)
    time_input = _time_input_for_network(shock, case, time_window)
    with torch.enable_grad():
        shock_fields = shock(
            t_tensor, r0, t0=float(case.t0), c_inf=c_inf,
            time_input=time_input, mach_initial=mach_initial,
            decay_time=decay_time,
        )
        contact_fields = contact(
            t_tensor, r0, shock_fields.radius, shock_fields.speed,
            closure_from_precursor(case.precursor, like=t_tensor),
            time_input=_time_input_for_network(contact, case, time_window),
            create_graph=False,
        )
    contact_fields = type(contact_fields)(
        radius=contact_fields.radius.detach(),
        speed=contact_fields.speed.detach(),
        sigmoid=contact_fields.sigmoid.detach(),
        raw=contact_fields.raw.detach(),
        pressure=contact_fields.pressure.detach(),
        relative_volume=contact_fields.relative_volume.detach(),
    )
    grid_t = np.repeat(times[:, None], n_z, axis=1)
    grid_z = np.tile(zetas[None, :], (n_t, 1))
    ct = torch.as_tensor(grid_t.reshape(-1, 1), dtype=torch.float64)
    cz = torch.as_tensor(grid_z.reshape(-1, 1), dtype=torch.float64)
    cr0 = torch.full_like(ct, float(case.charge_radius_m))
    scales = scales_from_precursor(case.precursor, like=ct)
    with torch.no_grad():
        air_fields = air(
            cz, ct, cr0, scales,
            time_input=_time_input_for_network(air, case, time_window),
        )
    rc2 = contact_fields.radius.reshape(n_t, 1)
    rs2 = shock_fields.radius.reshape(n_t, 1)
    z2 = torch.as_tensor(grid_z, dtype=torch.float64)
    length = rs2 - rc2
    # ``bounded_rs`` makes R_c = R0 + (R_s-R0)*sigmoid(a) < R_s in exact
    # arithmetic, but a saturated float64 sigmoid can round to exactly 1.  The
    # moving air layer must never collapse or invert (shock inside contact):
    # fail here instead of writing a non-physical prediction grid.
    if not bool(torch.isfinite(length).all() and (length > 0.0).all()):
        gap = length.detach().reshape(-1)
        raise CommandError(
            "predicted shock is not outside the contact surface: "
            f"min(R_s - R_c) = {float(gap.min()):.6e} m, "
            f"min gap index = {int(torch.argmin(gap))}; refusing to write a "
            "non-physical prediction"
        )
    radius_grid = rc2 + z2 * length
    shock_overshoot = (
        air_fields.pressure.reshape(n_t, n_z)[:, -1].detach()
        - float(case.ambient_pressure)
    )
    training_ends = [
        float(item["t_end"])
        for item in payload.get("case_metadata", [])
        if isinstance(item, Mapping) and item.get("t_end") is not None
    ]
    training_starts = [
        float(item["t0"])
        for item in payload.get("case_metadata", [])
        if isinstance(item, Mapping) and item.get("t0") is not None
    ]
    max_training_end = max(training_ends) if training_ends else None
    min_training_start = min(training_starts) if training_starts else None
    extrapolation = bool(
        max_training_end is not None
        and float(case.t_end) > float(max_training_end) + 1.0e-15
    )
    payload_out = {
        "format": "spherical_blast_pinn.autonomous_shock_prediction",
        "version": 1,
        "case_id": case.case_id,
        "checkpoint": str(args.checkpoint),
        "checkpoint_loop": payload.get("loop"),
        "trajectory_source": "predicted",
        "training_time_range_s": (
            None if max_training_end is None
            else np.asarray([float(min_training_start), float(max_training_end)])
        ),
        "extrapolation_beyond_training_range": extrapolation,
        "charge_radius_m": float(case.charge_radius_m),
        "time_origin_s": float(case.t0),
        "time_range_s": np.asarray([case.t0, case.t_end]),
        "times": times,
        "zeta": zetas,
        "radius": radius_grid.detach().numpy(),
        "contact_radius": rc2.repeat(1, n_z).detach().numpy(),
        "contact_speed": contact_fields.speed.reshape(n_t, 1)
            .repeat(1, n_z).detach().numpy(),
        "shock_radius": rs2.reshape(-1).detach().numpy(),
        "shock_speed": shock_fields.speed.reshape(n_t).detach().numpy(),
        "shock_mach": shock_fields.mach.reshape(n_t).detach().numpy(),
        "shock_overpressure_pa": shock_overshoot.numpy(),
        "scales": np.asarray(json.dumps({
            "rho_scale": float(case.rho_scale),
            "u_scale": float(case.u_scale),
            "p_scale": float(case.p_scale),
            "e_scale": float(case.e_scale),
            "length_scale": float(case.length_scale),
            "gamma_air": float(case.gamma_air),
            "ambient_density": float(case.ambient_density),
            "ambient_pressure": float(case.ambient_pressure),
        })),
        "density": air_fields.density.detach().numpy().reshape(n_t, n_z),
        "velocity": air_fields.velocity.detach().numpy().reshape(n_t, n_z),
        "pressure": air_fields.pressure.detach().numpy().reshape(n_t, n_z),
        "specific_energy": air_fields.specific_energy.detach().numpy()
            .reshape(n_t, n_z),
        "initial_positions": np.asarray(json.dumps({
            "R_c0_theory_m": float(case.precursor["Rc0"]),
            "R_s0_theory_m": float(case.precursor["Rs0"]),
            "R_c0_predicted_m": float(contact_fields.radius[0, 0]),
            "R_s0_predicted_m": float(shock_fields.radius[0, 0]),
            "R_s0_data_m": None,
        })),
        "geometry": np.asarray(json.dumps({
            "R0_m": float(case.charge_radius_m),
            "min_shock_minus_R0_m": float(
                (shock_fields.radius - float(case.charge_radius_m)).min()
            ),
            "min_air_layer_m": float(length.min()),
            "min_shock_minus_contact_m": float(length.min()),
            "all_finite": bool(
                torch.isfinite(air_fields.pressure).all()
                and torch.isfinite(shock_fields.radius).all()
            ),
        })),
        "prediction_data_scope": np.asarray(json.dumps({
            "loaded_fields": [
                "configuration precursor physics", "checkpoint networks",
                "explicit time range",
            ],
            "not_loaded": [
                "target shock trajectory", "target air observations",
                "target contact labels", "target data cache",
            ],
            "time_range_source": "explicit command/config value",
        })),
        "note": (
            "autonomous prediction: R_s and D_s are network outputs, the "
            "contact and air fields are evaluated on the predicted moving "
            "domain.  No reference shock velocity or target internal field was "
            "read by this command."
        ),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **payload_out)
    print(f"written: {out}")
    return 0


def command_evaluate_autonomous(args) -> int:
    """Independent evaluation of an autonomous prediction.

    Reference data are optional for geometry/time diagnostics but are required
    for shock/contact/air errors.  Loading them only affects the report, never
    the prediction arrays already written to disk.
    """
    config = load_config(args.config)
    section = _section(config)
    with np.load(args.prediction, allow_pickle=False) as archive:
        times = np.asarray(archive["times"], dtype=np.float64)
        zetas = np.asarray(archive["zeta"], dtype=np.float64)
        rho = np.asarray(archive["density"], dtype=np.float64)
        u = np.asarray(archive["velocity"], dtype=np.float64)
        p = np.asarray(archive["pressure"], dtype=np.float64)
        rc = np.asarray(archive["contact_radius"], dtype=np.float64)
        rs = np.asarray(archive["shock_radius"], dtype=np.float64)
        ds = np.asarray(archive["shock_speed"], dtype=np.float64)
        overpressure = np.asarray(
            archive["shock_overpressure_pa"], dtype=np.float64
        )
        prediction_case_id = (
            str(archive["case_id"]) if "case_id" in archive.files else None
        )
        radius_metadata = (
            float(archive["charge_radius_m"])
            if "charge_radius_m" in archive.files
            else float("nan")
        )
        saved_scales = (
            json.loads(str(archive["scales"]))
            if "scales" in archive.files
            else None
        )
    if rho.shape != (times.size, zetas.size):
        raise CommandError("prediction arrays have unexpected shapes")
    if rs.size != times.size or ds.size != times.size:
        raise CommandError("shock arrays must be one value per time")
    report: dict[str, Any] = {
        "case_id": prediction_case_id,
        "prediction": str(args.prediction),
        "n_times": int(times.size),
        "n_zeta": int(zetas.size),
        "time_origin_s": float(times[0]),
        "time_range_s": [float(times[0]), float(times[-1])],
        "trajectory_source": "predicted",
        "geometry": {
            "all_shock_finite": bool(np.isfinite(rs).all()),
            "all_contact_finite": bool(np.isfinite(rc).all()),
            "all_air_finite": bool(
                np.isfinite(rho).all() and np.isfinite(u).all()
                and np.isfinite(p).all()
            ),
            "min_air_layer_m": float(np.min(rs[:, None] - rc)),
            "min_shock_minus_R0_m": float(np.min(rs - float(
                radius_metadata
            ))),
        },
        "shock_overpressure_pa": {
            "min": float(np.min(overpressure)),
            "max": float(np.max(overpressure)),
            "note": (
                "pressure immediately behind the moving shock at each time; "
                "this is not a fixed-probe peak-overpressure history"
            ),
        },
        "evaluation_data_scope": {
            "loaded_fields": ["saved prediction"] + (
                ["reference cache"] if args.reference_cache else []
            ),
            "note": (
                "this command never changes the prediction; reference loading "
                "is evaluation-only"
            ),
        },
    }

    # RH residuals from the saved prediction itself (no reference needed).
    gamma = float(section.get("precursor", {}).get("air", {}).get("gamma", 1.4))
    rho_inf = float(section.get("precursor", {}).get("air", {}).get("density", 1.225))
    p_inf = float(section.get("precursor", {}).get("air", {}).get("pressure", 101320.0))
    if saved_scales is not None:
        gamma = float(saved_scales.get("gamma_air", gamma))
        rho_inf = float(saved_scales.get("ambient_density", rho_inf))
        p_inf = float(saved_scales.get("ambient_pressure", p_inf))
    c_inf = math.sqrt(gamma * p_inf / rho_inf)
    mach = ds / c_inf
    rho_rh = rho_inf * (gamma + 1.0) * mach ** 2 / (
        (gamma - 1.0) * mach ** 2 + 2.0
    )
    u_rh = 2.0 * c_inf / (gamma + 1.0) * (mach ** 2 - 1.0) / mach
    p_rh = p_inf * (2.0 * gamma * mach ** 2 - (gamma - 1.0)) / (gamma + 1.0)
    rho_b = rho[:, -1]
    u_b = u[:, -1]
    p_b = p[:, -1]
    s_rho = (
        float(saved_scales["rho_scale"]) if saved_scales is not None else rho_inf
    )
    s_u = (
        float(saved_scales["u_scale"]) if saved_scales is not None else c_inf
    )
    s_p = (
        float(saved_scales["p_scale"]) if saved_scales is not None else p_inf
    )
    report["rh_residuals"] = {
        "rho_rmse": float(np.sqrt(np.mean(((rho_b - rho_rh) / s_rho) ** 2))),
        "u_rmse": float(np.sqrt(np.mean(((u_b - u_rh) / s_u) ** 2))),
        "p_rmse": float(np.sqrt(np.mean(((p_b - p_rh) / s_p) ** 2))),
        "mach_min": float(np.min(mach)),
        "mach_max": float(np.max(mach)),
    }

    if args.checkpoint:
        from .mapping import assemble_residuals, build_geometry
        from .models import air_fields_with_derivatives
        from .losses import residual_scales
        if not np.isfinite(radius_metadata):
            raise CommandError(
                "PDE residual evaluation needs charge_radius_m in the prediction file"
            )
        precursor = compute_precursor(
            _precursor_config(section, float(radius_metadata))
        ).as_dict()
        pde_case = FreePredictionCase(
            case_id=str(prediction_case_id or "prediction"),
            charge_radius_m=float(radius_metadata),
            precursor=precursor,
            t_end=float(times[-1]),
        )
        contact, air = _networks(section)
        shock = _shock_network(section)
        if shock is None:
            raise CommandError("PDE residual evaluation requires a ShockNet")
        payload = _load_checkpoint(Path(args.checkpoint), contact, air, shock)
        time_window = payload.get("config", {}).get("time_input_window_s")
        n_t = min(64, int(times.size))
        n_z = min(64, int(zetas.size))
        t_eval = np.linspace(times[0], times[-1], n_t)
        z_eval = np.linspace(zetas[0] + 1.0e-4, zetas[-1] - 1.0e-4, n_z)
        tg, zg = np.meshgrid(t_eval, z_eval, indexing="ij")
        t_t = torch.as_tensor(tg.reshape(-1, 1), dtype=torch.float64)
        z_t = torch.as_tensor(zg.reshape(-1, 1), dtype=torch.float64)
        r0 = torch.full_like(t_t, float(radius_metadata))
        c_inf = math.sqrt(
            float(pde_case.gamma_air) * float(pde_case.ambient_pressure)
            / float(pde_case.ambient_density)
        )
        mach_initial, decay_time = _shock_decay_inputs(
            payload, pde_case, c_inf
        )
        with torch.enable_grad():
            s = shock(
                t_t, r0, t0=float(pde_case.t0), c_inf=c_inf,
                time_input=_time_input_for_network(
                    shock, pde_case, time_window
                ),
                mach_initial=mach_initial, decay_time=decay_time,
            )
            c = contact(
                t_t, r0, s.radius, s.speed,
                closure_from_precursor(pde_case.precursor, like=t_t),
                time_input=_time_input_for_network(
                    contact, pde_case, time_window
                ),
                create_graph=False,
            )
            geometry = build_geometry(
                c.radius.detach(), c.speed.detach(),
                s.radius.detach(), s.speed.detach(), z_t,
            )
            scales = scales_from_precursor(pde_case.precursor, like=t_t)
            fields, derivs = air_fields_with_derivatives(
                air, z_t, t_t, r0, scales, create_graph=True,
                time_input=_time_input_for_network(
                    air, pde_case, time_window
                ),
            )
            residuals = assemble_residuals(
                fields, derivs, geometry,
                gamma=torch.full_like(fields.density, pde_case.gamma_air),
            )
        scales_norm = residual_scales(pde_case)
        report["pde_residuals"] = {
            "n_points": int(t_t.numel()),
            "mass_rmse": float(np.sqrt(np.mean(
                (residuals.mass.detach().numpy() / scales_norm["mass_residual"]) ** 2
            ))),
            "momentum_rmse": float(np.sqrt(np.mean(
                (residuals.momentum.detach().numpy()
                 / scales_norm["momentum_residual"]) ** 2
            ))),
            "energy_rmse": float(np.sqrt(np.mean(
                (residuals.energy.detach().numpy()
                 / scales_norm["energy_residual"]) ** 2
            ))),
            "note": (
                "mapped spherical Euler residuals on the predicted moving "
                "domain, normalised by the same precursor scales used in training"
            ),
        }
    else:
        report["pde_residuals"] = None

    if args.reference_cache:
        case = load_case(args.reference_cache, role="test")
        if prediction_case_id is not None and prediction_case_id != case.case_id:
            raise CommandError(
                f"prediction is for case {prediction_case_id!r}, reference cache "
                f"is {case.case_id!r}"
            )
        # Shock position error on valid, slope-defined reference times.  The
        # reference PCHIP is never extrapolated: prediction times outside its
        # closed domain are counted and excluded, not filled.
        tolerance = 1.0e-15 * max(1.0, abs(float(case.t_end)))
        in_reference = (
            (times >= float(case.t0) - tolerance)
            & (times <= float(case.t_end) + tolerance)
        )
        ref_indices = np.flatnonzero(in_reference)
        reference_radius = np.full(times.size, np.nan)
        reference_speed = np.full(times.size, np.nan)
        if ref_indices.size:
            radii, speeds = case.shock.position_and_derivative_torch(
                torch.as_tensor(times[ref_indices], dtype=torch.float64)
            )
            reference_radius[ref_indices] = radii.detach().numpy().reshape(-1)
            reference_speed[ref_indices] = speeds.detach().numpy().reshape(-1)
        slope = np.zeros(times.size, dtype=bool)
        for index in ref_indices:
            slope[index] = case.shock.has_slope(float(times[index]))
        valid = in_reference & slope
        # has_slope is defined on the reference trajectory clock; also require
        # the time to lie inside one of its continuous segments.
        if np.any(valid):
            error = (rs[valid] - reference_radius[valid]) / float(case.length_scale)
            report["shock_reference"] = {
                "n": int(np.count_nonzero(valid)),
                "n_outside_reference_domain": int(
                    np.count_nonzero(~in_reference)
                ),
                "rmse_Rsep": float(np.sqrt(np.mean(error ** 2))),
                "max_abs_Rsep": float(np.max(np.abs(error))),
                "speed_reference_source": (
                    "PCHIP derivative of the extracted reference R_s; plateau "
                    "times are excluded by has_slope and the reference speed is "
                    "a diagnostic, not a training target"
                ),
                "speed_ref_min": float(np.min(reference_speed[valid])),
                "speed_ref_max": float(np.max(reference_speed[valid])),
                "pred_speed_min": float(np.min(ds[valid])),
                "pred_speed_max": float(np.max(ds[valid])),
            }
        else:
            report["shock_reference"] = {
                "n": 0,
                "n_outside_reference_domain": int(
                    np.count_nonzero(~in_reference)
                ),
                "rmse_Rsep": None,
                "note": "no prediction time lies on a continuous reference shock segment",
            }
        # Contact coverage and violation.
        valid_contact = (
            case.contact.valid
            & (case.contact.times >= times[0])
            & (case.contact.times <= times[-1])
        )
        if np.any(valid_contact):
            rc_at = np.interp(case.contact.times[valid_contact], times, rc[:, 0])
            below = np.maximum(case.contact.low[valid_contact] - rc_at, 0.0)
            above = np.maximum(rc_at - case.contact.up[valid_contact], 0.0)
            report["contact_reference"] = {
                "n_frames": int(np.count_nonzero(valid_contact)),
                "mean_violation_over_Rsep": float(
                    np.mean((below + above) / case.length_scale)
                ),
                "covered_frames": int(np.count_nonzero(
                    (below == 0.0) & (above == 0.0)
                )),
                "coverage": float(
                    np.count_nonzero((below == 0.0) & (above == 0.0))
                    / np.count_nonzero(valid_contact)
                ),
            }
        # Air observations, mapped with the predicted geometry.
        obs = case.observations
        in_time = (obs.time >= times[0]) & (obs.time <= times[-1])
        rc_at_obs = np.interp(obs.time, times, rc[:, 0])
        rs_at_obs = np.interp(obs.time, times, rs)
        with np.errstate(divide="ignore", invalid="ignore"):
            zeta_pred = (obs.radius - rc_at_obs) / (rs_at_obs - rc_at_obs)
        in_domain = (
            in_time & np.isfinite(zeta_pred)
            & (zeta_pred >= 0.0) & (zeta_pred <= 1.0)
        )
        below_contact = in_time & (obs.radius < rc_at_obs)
        above_shock = in_time & (obs.radius > rs_at_obs)
        points = np.column_stack([
            obs.time, np.clip(zeta_pred, 0.0, 1.0)
        ])
        interpolators = {
            name: RegularGridInterpolator(
                (times, zetas), values, bounds_error=False, fill_value=np.nan
            )
            for name, values in (("rho", rho), ("u", u), ("p", p))
        }
        predicted = {
            name: np.asarray(interpolators[name](points), dtype=np.float64)
            for name in ("rho", "u", "p")
        }
        air_metrics: dict[str, Any] = {
            "n_observations": int(obs.size),
            "n_in_domain": int(np.count_nonzero(in_domain)),
            "n_inside_contact": int(np.count_nonzero(below_contact)),
            "n_outside_shock": int(np.count_nonzero(above_shock)),
            "n_outside_domain": int(np.count_nonzero(in_time & ~in_domain)),
            "coverage": float(
                np.count_nonzero(in_domain) / max(int(np.count_nonzero(in_time)), 1)
            ),
        }
        for name, target, mask, scale in (
            ("rho", obs.density, obs.valid_density, case.rho_scale),
            ("u", obs.velocity, obs.valid_velocity, case.u_scale),
            ("p", obs.pressure, obs.valid_pressure, case.p_scale),
        ):
            use = (
                in_domain & np.asarray(mask, bool)
                & np.isfinite(predicted[name]) & np.isfinite(target)
            )
            if np.any(use):
                err = (predicted[name][use] - target[use]) / scale
                air_metrics[f"{name}_n"] = int(np.count_nonzero(use))
                air_metrics[f"{name}_rmse"] = float(
                    np.sqrt(np.mean(err ** 2))
                )
            else:
                air_metrics[f"{name}_n"] = 0
                air_metrics[f"{name}_rmse"] = None
        report["air_reference"] = air_metrics
        report["initial_positions"] = {
            "R_c0_theory_m": float(case.initial.Rc0),
            "R_s0_theory_m": float(case.initial.Rs0),
            "R_s0_data_m": float(case.initial.Rs_data_at_t0),
            "R_c0_predicted_m": float(rc[0, 0]),
            "R_s0_predicted_m": float(rs[0]),
            "theory_minus_data_R_s_m": float(
                case.initial.Rs0 - case.initial.Rs_data_at_t0
            ),
        }
        report["reference_cache"] = str(args.reference_cache)
    else:
        report["shock_reference"] = None
        report["contact_reference"] = None
        report["air_reference"] = None
        report["initial_positions"] = {
            "R_c0_predicted_m": float(rc[0, 0]),
            "R_s0_predicted_m": float(rs[0]),
            "note": "no reference cache supplied; theory/data comparison unavailable",
        }
    _write_json(args.output, report)
    print(json.dumps(report, indent=2, default=_jsonable))
    return 0


def command_evaluate(args) -> int:
    config = load_config(args.config)
    section = _section(config)
    specs = _case_specs(section)
    spec = next((item for item in specs if str(item.get("case_id")) == args.case), None)
    if spec is None:
        raise CommandError(f"no case {args.case!r} in contact_air.cases")
    case = _make_case(section, spec, config, allow_synthetic=True)
    with np.load(args.prediction, allow_pickle=False) as archive:
        if (
            "trajectory_source" in archive.files
            and str(archive["trajectory_source"]) == "predicted"
        ):
            raise CommandError(
                "this is an autonomous (predicted-trajectory) prediction; use "
                "evaluate-autonomous, not the conditional evaluate command"
            )
        prediction_case_id = str(archive["case_id"]) if "case_id" in archive.files else None
        times = np.asarray(archive["times"])
        zetas = np.asarray(archive["zeta"])
        rho = np.asarray(archive["density"])
        u = np.asarray(archive["velocity"])
        p = np.asarray(archive["pressure"])
        rc = np.asarray(archive["contact_radius"])[:, 0]
    if prediction_case_id is not None and prediction_case_id != case.case_id:
        raise CommandError(
            f"prediction is for case {prediction_case_id!r}, evaluation case is "
            f"{case.case_id!r}"
        )
    if times.ndim != 1 or zetas.ndim != 1 or rho.shape != (times.size, zetas.size):
        raise CommandError("prediction arrays have unexpected shapes")
    case.shock.require_interval(float(times[0]), float(times[-1]))
    interp = {
        "rho": RegularGridInterpolator((times, zetas), rho, bounds_error=False, fill_value=np.nan),
        "u": RegularGridInterpolator((times, zetas), u, bounds_error=False, fill_value=np.nan),
        "p": RegularGridInterpolator((times, zetas), p, bounds_error=False, fill_value=np.nan),
    }
    obs = case.observations
    valid_t = (obs.time >= times[0]) & (obs.time <= times[-1])
    rc_at_obs = np.interp(obs.time, times, rc)
    rs_at_obs = np.asarray(case.shock.position(obs.time), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        zeta_pred = (obs.radius - rc_at_obs) / (rs_at_obs - rc_at_obs)
    in_domain = valid_t & np.isfinite(zeta_pred) & (zeta_pred >= 0.0) & (zeta_pred <= 1.0)
    points = np.column_stack([obs.time, np.clip(zeta_pred, 0.0, 1.0)])
    predicted = {
        name: np.asarray(interp[name](points), dtype=np.float64)
        for name in ("rho", "u", "p")
    }
    metrics: dict[str, Any] = {
        "n_observations": int(obs.size), "n_in_domain": int(in_domain.sum()),
        "n_out_of_domain": int(obs.size - in_domain.sum()),
    }
    for name, target, mask, scale in (
        ("rho", obs.density, obs.valid_density, case.rho_scale),
        ("u", obs.velocity, obs.valid_velocity, case.u_scale),
        ("p", obs.pressure, obs.valid_pressure, case.p_scale),
    ):
        use = in_domain & np.asarray(mask, bool) & np.isfinite(predicted[name]) & np.isfinite(target)
        if np.any(use):
            error = (predicted[name][use] - target[use]) / scale
            metrics[f"{name}_n"] = int(use.sum())
            metrics[f"{name}_rmse"] = float(np.sqrt(np.mean(error * error)))
            metrics[f"{name}_max_abs"] = float(np.max(np.abs(error)))
        else:
            metrics[f"{name}_n"] = 0
            metrics[f"{name}_rmse"] = None
            metrics[f"{name}_max_abs"] = None
    valid_contact = case.contact.valid & (case.contact.times >= times[0]) & (
        case.contact.times <= times[-1]
    )
    contact_metrics: dict[str, Any] = {"n_contact_frames": int(valid_contact.sum())}
    if np.any(valid_contact):
        rc_contact = np.interp(case.contact.times[valid_contact], times, rc)
        below = np.maximum(case.contact.low[valid_contact] - rc_contact, 0.0)
        above = np.maximum(rc_contact - case.contact.up[valid_contact], 0.0)
        contact_metrics["mean_violation_over_Rsep"] = float(
            np.mean((below + above) / case.length_scale)
        )
        contact_metrics["covered_frames"] = int(np.count_nonzero(
            (below == 0.0) & (above == 0.0)
        ))
        contact_metrics["coverage"] = float(
            contact_metrics["covered_frames"] / valid_contact.sum()
        )
    report = {
        "case_id": case.case_id,
        "synthetic": bool(case.source.get("synthetic", False)),
        "prediction": str(args.prediction),
        "air": metrics,
        "contact": contact_metrics,
        "evaluation_data_scope": {
            "loaded_fields": ["saved prediction", "internal observations", "contact interval"],
            "note": "this command, not predict, is allowed to read internal reference data",
        },
        "note": (
            "the observation coordinate is recomputed with the predicted R_c and "
            "the measured shock R_s, not with the contact-interval midpoint"
        ),
    }
    _write_json(args.output, report)
    print(json.dumps(report, indent=2, default=_jsonable))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("precheck")
    pre.add_argument("--config", required=True)
    pre.add_argument("--case", default=None)
    pre.add_argument("--all", action="store_true", help="print every configured case")
    pre.add_argument("--output", default=None)
    cache = sub.add_parser("build-cache")
    cache.add_argument("--config", required=True)
    cache.add_argument("--case", required=True)
    cache.add_argument("--radius", type=float, default=None)
    cache.add_argument("--role", choices=("train", "validation", "test"), default=None)
    cache.add_argument("--source", required=True, help="standard 1-D source (.npz or directory)")
    cache.add_argument("--out", required=True)
    train = sub.add_parser("train")
    train.add_argument("--config", required=True)
    train.add_argument("--cases", default="all", help="'all' or comma-separated train case ids")
    train.add_argument("--max-loops", type=int, default=None)
    train.add_argument("--output-dir", default=None)
    train.add_argument("--resume", default=None)
    train.add_argument(
        "--learning-rate", type=float, default=None,
        help=(
            "override the configured learning rate for both optimizers.  "
            "Applied after --resume restores the Adam state, which otherwise "
            "brings back the old learning rate"
        ),
    )
    train.add_argument(
        "--contact-learning-rate", type=float, default=None,
        help=(
            "override only ContactNet's Adam learning rate.  Applied after "
            "--resume and after --learning-rate, so it takes precedence for "
            "ContactNet; AirNet keeps the configured or public-override value"
        ),
    )
    train.add_argument(
        "--shock-learning-rate", type=float, default=None,
        help="override only the shock branch's Adam learning rate",
    )
    train.add_argument(
        "--contact-data-weight", type=float, default=None,
        help=(
            "multiply the contact-interval supervision term (lambda_data * "
            "contact_data) by this factor; every other loss weight is unchanged"
        ),
    )
    train.add_argument("--no-synthetic", action="store_true")
    pred = sub.add_parser("predict")
    pred.add_argument("--config", required=True)
    pred.add_argument("--checkpoint", required=True)
    pred.add_argument("--output", required=True)
    pred.add_argument("--case", required=True)
    pred.add_argument("--n-times", type=int, default=64)
    pred.add_argument("--n-zeta", type=int, default=64)
    pred_auto = sub.add_parser("predict-autonomous")
    pred_auto.add_argument("--config", required=True)
    pred_auto.add_argument("--checkpoint", required=True)
    pred_auto.add_argument("--output", required=True)
    pred_auto.add_argument("--case", required=True)
    pred_auto.add_argument(
        "--t-end", type=float, default=None,
        help="explicit physical end time in seconds (required unless configured)",
    )
    pred_auto.add_argument("--n-times", type=int, default=64)
    pred_auto.add_argument("--n-zeta", type=int, default=64)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--config", required=True)
    ev.add_argument("--prediction", required=True)
    ev.add_argument("--output", required=True)
    ev.add_argument("--case", required=True)
    ev_auto = sub.add_parser("evaluate-autonomous")
    ev_auto.add_argument("--config", required=True)
    ev_auto.add_argument("--prediction", required=True)
    ev_auto.add_argument("--output", required=True)
    ev_auto.add_argument("--reference-cache", default=None)
    ev_auto.add_argument("--checkpoint", default=None)
    # The controlled-experiment commands live in experiment_cli but register on
    # this same parser; there is no second CLI.
    from .experiment_cli import register as register_experiment_commands

    register_experiment_commands(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        from .experiment_cli import (
            ExperimentCommandError,
            dispatch as dispatch_experiment_commands,
        )
        from .experiments import ExperimentError

        handled = dispatch_experiment_commands(args)
        if handled is not None:
            return handled
        if args.command == "precheck":
            return command_precheck(args)
        if args.command == "build-cache":
            return command_build_cache(args)
        if args.command == "train":
            return command_train(args)
        if args.command == "predict":
            return command_predict(args)
        if args.command == "predict-autonomous":
            return command_predict_autonomous(args)
        if args.command == "evaluate":
            return command_evaluate(args)
        if args.command == "evaluate-autonomous":
            return command_evaluate_autonomous(args)
        raise CommandError(f"unknown command {args.command!r}")
    except (
        CommandError, CaseDataError, PrecursorError, TrainingError, LossError,
        SamplingError, GeometryError, OneDDataError, ModelError, ValueError,
        ExperimentError, ExperimentCommandError,
    ) as exc:
        print(f"\n** {exc} **\n", file=sys.stderr)
        return 6


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
