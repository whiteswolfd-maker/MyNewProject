#!/usr/bin/env python
"""Paper figures for the R50 ContactNet/AirNet design (read-only).

This script only loads existing checkpoints, caches, manifests and fixed-budget
test reports.  It never trains, resumes, tunes, samples or modifies a model.
Every new artefact is written under ``outputs/paper_figures_20261208``.

What is produced
----------------
* experiment inventory and provenance
* Fig. 1  supervision / test distribution in (tau, r/R0)
* Fig. 2  ALE / DataNN / PINN fields and absolute-error maps (held-out frames)
* Fig. 3  radial profiles at four deterministic test frames
* Fig. 4  air-observation budget vs fixed-test error, with coverage
* Fig. 6  normalized conservation residuals on common physical points
* Fig. 7  peak-overpressure comparison (ALE + empirical + three networks)
* tables, pointwise exports, captions, README and figure_manifest.json

Fig. 5 (gap reconstruction) and the LS-PrePost simulation plates (A-D) are not
generated here; see the README for the exact reasons and manual steps.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from spherical_blast_pinn.config import load_config  # noqa: E402
from spherical_blast_pinn.contact_air.cli import (  # noqa: E402
    _case_specs,
    _load_checkpoint,
    _make_case,
    _networks,
    _section,
)
from spherical_blast_pinn.contact_air.experiment_eval import (  # noqa: E402
    EvaluationSettings,
    _air_fields_at,
    evaluate_batch,
)
from spherical_blast_pinn.contact_air.experiments import (  # noqa: E402
    code_fingerprint,
    fixed_batch_for_split,
    load_manifest,
    make_fixed_batch,
)
from spherical_blast_pinn.contact_air.sampling import CaseBatch  # noqa: E402
import physical_residuals as pr  # noqa: E402

# ---------------------------------------------------------------------------
# constants and paths
# ---------------------------------------------------------------------------
DATE_TAG = "20261208"
OUT = ROOT / "outputs" / f"paper_figures_{DATE_TAG}"
FIG = OUT / "figures"
TAB = OUT / "tables"
POINT = OUT / "pointwise"
CAP = OUT / "captions"
SIM = OUT / "simulation_exports"

CONFIG = ROOT / "configs/contact_air/experiments/r50_old_design_matrix.yaml"
STATES_MANIFEST = ROOT / "outputs/contact_air_states_100_50_10/split/split_manifest.npz"
OLD_MANIFEST = ROOT / "outputs/contact_air_old_design_matrix/split/split_manifest.npz"
PEAK_CSV = (
    ROOT
    / "outputs/contact_air_single_seed_20261211/data_100_50_10"
    / "peak_curves_100_50_10.csv"
)

MODES = ("data_only", "no_pde", "full")
MODE_LABEL = {"data_only": "DataNN", "no_pde": "no-PDE", "full": "PINN"}
MODE_COLOR = {
    "data_only": "#E69F00",  # orange
    "no_pde": "#0072B2",     # blue
    "full": "#009E73",       # green
}
ALE_COLOR = "#000000"
GAP_COLOR = "#D9D9D9"
EMP_COLORS = {"Henrych (1979)": "#555555", "Kinney-Graham (1985)": "#7B4FA0"}

BUDGETS = ("0.10", "0.50", "1.00")
BUDGET_LABEL = {"0.10": "10%", "0.50": "50%", "1.00": "100%"}
FIELD_UNITS = {
    "rho": ("$\\rho$ (kg m$^{-3}$)", "kg m$^{-3}$"),
    "u": ("$u$ (m s$^{-1}$)", "m s$^{-1}$"),
    "p": ("$p-p_\\infty$ (MPa)", "MPa"),
}
FIELD_ORDER = ("rho", "u", "p")
SEED = 20261211
N_R_GRID = 1200
N_RES_POINTS = 4096
SMOOTH_MARGIN = 0.10
LSPOST_PATH: str | None = None


def _detect_lsprepost() -> str | None:
    """Find an installed LS-PrePost without hard-coding one machine's path."""
    environment = os.environ.get("LSPREPOST_EXE")
    candidates: list[Path] = []
    if environment:
        candidates.append(Path(environment))
    for root in (
        Path("E:/ANSYS Inc"),
        Path("C:/Program Files/ANSYS Inc"),
        Path("D:/ANSYS Inc"),
    ):
        if root.is_dir():
            candidates.extend(
                root.glob("v*/ansys/bin/winx64/lsprepost*/lsprepost*.exe")
            )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _lspost_status() -> str:
    if LSPOST_PATH:
        return f"installed at {LSPOST_PATH}"
    return "not found on this machine"


def _subst_paths(text: str) -> str:
    return (
        text.replace("<LSPOST_STATUS>", _lspost_status())
        .replace("<LSPOST_PATH>", LSPOST_PATH or "not found")
        .replace("<OTHER_WORKTREE_D3PLOT>", "a different worktree")
    )


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def _mkdirs() -> None:
    for path in (OUT, FIG, TAB, POINT, CAP, SIM):
        path.mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer, np.bool_)):
            return value.item()
        if hasattr(value, "detach"):
            return float(value.detach())
        return str(value)

    path.write_text(
        json.dumps(payload, indent=2, default=default), encoding="utf-8"
    )


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(header))
        writer.writerows(rows)


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Arial"],
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.unicode_minus": False,
        }
    )


def _save(fig, stem: str, *, pdf: bool = True) -> None:
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
    if pdf:
        fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "n/a"
        return f"{float(value):.{digits}g}"
    return str(value)


# ---------------------------------------------------------------------------
# experiment inventory
# ---------------------------------------------------------------------------
def _run_dirs() -> list[Path]:
    paths: list[Path] = []
    for root in (
        ROOT / "outputs/contact_air_old_design_matrix/runs",
        ROOT / "outputs/contact_air_states_100_50_10/runs",
    ):
        if root.is_dir():
            paths.extend(sorted(p for p in root.iterdir() if p.is_dir()))
    return paths


def collect_runs() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for run in _run_dirs():
        identity_path = run / "experiment_identity.json"
        checkpoint = run / "last.pt"
        report_path = run / "test_fixed_budget.json"
        if not (identity_path.is_file() and checkpoint.is_file() and report_path.is_file()):
            continue
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        core = identity.get("core", {}) or {}
        report = json.loads(report_path.read_text(encoding="utf-8"))
        metrics = report.get("metrics", {}) or {}
        fields = report.get("air", {}).get("fields", {}) or {}
        entry = {
            "experiment_id": core.get("experiment_id", run.name),
            "run_dir": str(run.relative_to(ROOT)),
            "mode": core.get("mode"),
            "budget_key": core.get("budget_key"),
            "budget_fraction": core.get("budget_fraction"),
            "train_seed": core.get("train_seed"),
            "init_seed": core.get("init_seed"),
            "loops": core.get("loops"),
            "split_seed": core.get("split_seed"),
            "gap": core.get("gap"),
            "manifest_digest": core.get("manifest_digest"),
            "cache_sha256": core.get("cache_sha256"),
            "identity_core_sha256": identity.get("core_sha256"),
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": _sha256(checkpoint),
            "checkpoint_loop": report.get("checkpoint_loop"),
            "checkpoint_role": report.get("checkpoint_role"),
            "evaluation_protocol": report.get("evaluation_protocol"),
            "selected_by_validation": report.get("selected_by_validation"),
            "test_report": str(report_path.relative_to(ROOT)),
            "test_report_sha256": _sha256(report_path),
            "per_row": str((run / "test_fixed_budget_per_row.npz").relative_to(ROOT)),
            "metrics": metrics,
            "coverage": {
                field: (fields.get(field, {}) or {}).get("coverage")
                for field in FIELD_ORDER
            },
            "reference_valid": {
                field: (fields.get(field, {}) or {}).get("reference_valid")
                for field in FIELD_ORDER
            },
            "rmse": {
                field: (fields.get(field, {}) or {}).get("rmse")
                for field in FIELD_ORDER
            },
            "mae": {
                field: (fields.get(field, {}) or {}).get("mae")
                for field in FIELD_ORDER
            },
        }
        runs.append(entry)
    runs.sort(key=lambda r: (float(r["budget_fraction"]), MODES.index(r["mode"])))
    return runs


def write_inventory(runs: list[dict[str, Any]]) -> None:
    header = [
        "experiment_id", "mode", "budget_key", "budget_fraction", "train_seed",
        "loops", "checkpoint_loop", "checkpoint_role", "evaluation_protocol",
        "rho_rmse", "u_rmse", "p_rmse", "rho_coverage", "u_coverage",
        "p_coverage", "checkpoint_sha256", "manifest_digest", "run_dir",
    ]
    rows = []
    for run in runs:
        rows.append([
            run["experiment_id"], run["mode"], run["budget_key"],
            _fmt(run["budget_fraction"]), run["train_seed"], run["loops"],
            run["checkpoint_loop"], run["checkpoint_role"],
            run["evaluation_protocol"],
            _fmt(run["rmse"]["rho"]), _fmt(run["rmse"]["u"]), _fmt(run["rmse"]["p"]),
            _fmt(run["coverage"]["rho"]), _fmt(run["coverage"]["u"]),
            _fmt(run["coverage"]["p"]), run["checkpoint_sha256"],
            run["manifest_digest"], run["run_dir"],
        ])
    _write_csv(TAB / "experiment_inventory.csv", header, rows)
    _write_json(TAB / "experiment_inventory.json", runs)


# ---------------------------------------------------------------------------
# case and model loading
# ---------------------------------------------------------------------------
def load_case_and_config():
    config = load_config(CONFIG)
    section = _section(config)
    specs = _case_specs(section)
    spec = next(s for s in specs if str(s.get("case_id")) == "r50_full")
    case = _make_case(section, spec, config, allow_synthetic=False)
    return config, section, case


def load_model(section, run: Mapping[str, Any]):
    contact, air = _networks(section)
    payload = _load_checkpoint(ROOT / run["checkpoint"], contact, air)
    identity = payload.get("experiment", {}) or {}
    core = identity.get("core", {}) or {}
    if core.get("experiment_id") and core["experiment_id"] != run["experiment_id"]:
        raise RuntimeError(
            f"checkpoint {run['checkpoint']} belongs to {core['experiment_id']!r}, "
            f"not {run['experiment_id']!r}"
        )
    return contact, air, payload


def _arbitrary_batch(case, t: np.ndarray, r: np.ndarray) -> CaseBatch:
    t_tensor = torch.as_tensor(t, dtype=torch.float64).reshape(-1)
    r_tensor = torch.as_tensor(r, dtype=torch.float64).reshape(-1)
    zeros = torch.zeros_like(t_tensor)
    ones = torch.ones_like(t_tensor, dtype=torch.bool)
    empty = torch.zeros(0, dtype=torch.float64)
    empty_bool = torch.zeros(0, dtype=torch.bool)
    return CaseBatch(
        case_id=case.case_id,
        t_pde=empty, zeta_pde=empty, t_ic=empty, zeta_ic=empty,
        t_right=empty,
        t_data=t_tensor, radius_data=r_tensor,
        rho_data=zeros, u_data=zeros, p_data=zeros,
        valid_rho=ones, valid_u=ones.clone(), valid_p=ones.clone(),
        t_contact=empty, low_contact=empty, up_contact=empty,
    )


def _predict_fields(case, contact, air, t: np.ndarray, r: np.ndarray) -> dict[str, Any]:
    batch = _arbitrary_batch(case, t, r)
    result = _air_fields_at(
        contact, air, case, batch, chunk_size=8192
    )
    result["t"] = np.asarray(t, dtype=np.float64).reshape(-1)
    result["r"] = np.asarray(r, dtype=np.float64).reshape(-1)
    return result


def _frame_rows(case, frame: int) -> np.ndarray:
    obs = case.observations
    return np.flatnonzero(np.asarray(obs.frame_index) == int(frame))


def _tau(case, time_s: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(time_s) - case.t0) / (case.t_end - case.t0)


def _blocks(indices: Sequence[int]) -> list[list[int]]:
    values = sorted(int(x) for x in indices)
    if not values:
        return []
    blocks: list[list[int]] = [[values[0]]]
    for value in values[1:]:
        if value == blocks[-1][-1] + 1:
            blocks[-1].append(value)
        else:
            blocks.append([value])
    return blocks


def _frame_support(case, frame: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = _frame_rows(case, frame)
    if rows.size == 0:
        return rows, np.zeros(0), np.zeros(0)
    obs = case.observations
    order = np.argsort(obs.radius[rows])
    rows = rows[order]
    return rows, np.asarray(obs.radius[rows]), rows


# ---------------------------------------------------------------------------
# Fig. 1  supervision / test distribution
# ---------------------------------------------------------------------------
def fig1_data_distribution(case, manifest) -> dict[str, Any]:
    obs = case.observations
    t = np.asarray(obs.time)
    r_over_r0 = np.asarray(obs.radius) / float(case.charge_radius_m)
    tau = np.asarray(_tau(case, t))

    frame_split = manifest.case_array(case.case_id, "frame_split")
    frame_times = manifest.case_array(case.case_id, "frame_times_model_s")
    shock_t = np.linspace(case.t0, case.t_end, 600)
    shock_r = np.asarray(case.shock.position(shock_t)) / float(case.charge_radius_m)
    shock_tau = np.asarray(_tau(case, shock_t))

    common_initial = manifest.case_array(case.case_id, "air_common_initial_rows")
    validation_rows = manifest.case_array(case.case_id, "air_validation_rows")
    test_rows = manifest.case_array(case.case_id, "air_test_rows")

    budget_rows = {
        budget: manifest.case_array(case.case_id, f"air_budget_rows::{budget}")
        for budget in BUDGETS
    }
    limit = 15000
    # One global stride for all budgets and splits: the 100% panel is dense,
    # the 10% panel is sparse, so the budget difference stays visible.
    global_stride = max(
        int(math.ceil(rows.size / limit)) for rows in budget_rows.values()
    )
    global_stride = max(
        global_stride,
        int(math.ceil(validation_rows.size / limit)),
        int(math.ceil(test_rows.size / limit)),
    )
    val_show = np.asarray(validation_rows)[::global_stride]
    test_show = np.asarray(test_rows)[::global_stride]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), sharey=True)
    budget_stats = []
    for ax, budget in zip(axes, BUDGETS):
        train_rows = budget_rows[budget]
        train_show = np.asarray(train_rows)[::global_stride]
        ax.scatter(
            tau[val_show], r_over_r0[val_show],
            s=0.7, c="#7F7F7F", alpha=0.25, linewidths=0, rasterized=True,
        )
        ax.scatter(
            tau[test_show], r_over_r0[test_show],
            s=0.7, c="#56B4E9", alpha=0.30, linewidths=0, rasterized=True,
        )
        ax.scatter(
            tau[train_show], r_over_r0[train_show],
            s=0.8, c=MODE_COLOR["data_only"], alpha=0.45, linewidths=0,
            rasterized=True,
        )
        if common_initial.size:
            ax.scatter(
                tau[common_initial], r_over_r0[common_initial],
                s=26, facecolors="none", edgecolors="black", linewidths=0.8,
                label="common initial observations", zorder=5,
            )
        ax.plot(
            shock_tau, shock_r, color="black", linewidth=1.3,
            label="given $R_s(t)$",
        )
        ax.set_xlim(-0.02, 1.03)
        ax.set_xlabel(r"normalized time $\tau=(t-t_0)/(t_{end}-t_0)$")
        ax.set_title(
            f"{BUDGET_LABEL[budget]} air-observation budget\n"
            f"train {train_rows.size:,} rows; displayed {train_show.size:,}"
        )
        ax.grid(color="#E6E6E6", linewidth=0.4)
        ax.set_axisbelow(True)
        budget_stats.append({
            "budget": budget,
            "train_rows": int(train_rows.size),
            "validation_rows": int(validation_rows.size),
            "test_rows": int(test_rows.size),
            "global_display_stride": int(global_stride),
            "train_display_rows": int(train_show.size),
            "validation_display_rows": int(val_show.size),
            "test_display_rows": int(test_show.size),
            "common_initial_rows": int(common_initial.size),
        })
    axes[0].set_ylabel(r"$r/R_0$")
    handles = [
        Line2D([0], [0], marker="o", ls="", color=MODE_COLOR["data_only"],
               markersize=4, label="training (budget subset)"),
        Line2D([0], [0], marker="o", ls="", color="#7F7F7F", markersize=4,
               label="validation"),
        Line2D([0], [0], marker="o", ls="", color="#56B4E9", markersize=4,
               label="test"),
        Line2D([0], [0], marker="o", ls="", mfc="none", mec="black",
               markersize=5, label="common initial observations"),
        Line2D([0], [0], color="black", linewidth=1.3, label="given $R_s(t)$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Supervision and evaluation distribution (one seed, fixed split)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    _save(fig, "fig1_supervision_distribution")

    # verify the budget pools contain only training frames
    train_frames = set(np.flatnonzero(frame_split == 0).tolist())
    for i, budget in enumerate(BUDGETS):
        rows = manifest.case_array(case.case_id, f"air_budget_rows::{budget}")
        frames = set(np.unique(obs.frame_index[rows]).tolist())
        budget_stats[i]["budget_frames_outside_train_split"] = sorted(
            frames - train_frames
        )
    _write_csv(
        TAB / "fig1_supervision_counts.csv",
        ["budget", "train_rows", "validation_rows", "test_rows",
         "global_display_stride", "train_display_rows",
         "validation_display_rows", "test_display_rows",
         "common_initial_rows", "budget_frames_outside_train_split"],
        [[s["budget"], s["train_rows"], s["validation_rows"], s["test_rows"],
          s["global_display_stride"], s["train_display_rows"],
          s["validation_display_rows"], s["test_display_rows"],
          s["common_initial_rows"],
          ";".join(str(x) for x in s.get("budget_frames_outside_train_split", []))]
         for s in budget_stats],
    )
    return {"stats": budget_stats, "figure": "fig1_supervision_distribution"}


# ---------------------------------------------------------------------------
# Fig. 2  fields and absolute-error maps
# ---------------------------------------------------------------------------
def _test_frames(case, manifest) -> list[int]:
    frame_split = manifest.case_array(case.case_id, "frame_split")
    available = set(np.unique(case.observations.frame_index).tolist())
    return [int(f) for f in np.flatnonzero(frame_split == 2) if int(f) in available]


def _field_maps(case, section, runs_by_mode, manifest, *, n_r: int = N_R_GRID):
    frames = _test_frames(case, manifest)
    if not frames:
        raise RuntimeError("no held-out test frames with air observations")
    # common radial display grid over the held-out air-cell support
    support_min, support_max = np.inf, -np.inf
    frame_data = {}
    obs = case.observations
    for frame in frames:
        rows = _frame_rows(case, frame)
        if rows.size == 0:
            continue
        valid = (
            np.asarray(obs.valid_density[rows], bool)
            & np.asarray(obs.valid_velocity[rows], bool)
            & np.asarray(obs.valid_pressure[rows], bool)
            & np.isfinite(obs.density[rows])
            & np.isfinite(obs.velocity[rows])
            & np.isfinite(obs.pressure[rows])
        )
        rows = rows[valid]
        if rows.size < 2:
            continue
        order = np.argsort(obs.radius[rows])
        rows = rows[order]
        radius = np.asarray(obs.radius[rows])
        support_min = min(support_min, float(radius[0]))
        support_max = max(support_max, float(radius[-1]))
        frame_data[frame] = (rows, radius)
    if not frame_data:
        raise RuntimeError("no valid held-out air support")
    r_grid = np.linspace(support_min, support_max, int(n_r))

    # reference interpolation within each frame's contiguous support only
    ref = {field: np.full((len(frames), n_r), np.nan) for field in FIELD_ORDER}
    support = np.zeros((len(frames), n_r), dtype=bool)
    point_t: list[np.ndarray] = []
    point_r: list[np.ndarray] = []
    point_frame: list[np.ndarray] = []
    point_index: list[np.ndarray] = []
    segment_counts: list[int] = []
    for row_i, frame in enumerate(frames):
        if frame not in frame_data:
            continue
        rows, radius = frame_data[frame]
        # Split the frame into contiguous radial segments so interpolation
        # never crosses a real missing-cell gap.
        segments: list[tuple[int, int]] = []
        if radius.size:
            dr = np.diff(radius)
            positive = dr[dr > 0.0]
            median_dr = float(np.median(positive)) if positive.size else 0.0
            cuts = [0]
            if median_dr > 0.0:
                cuts.extend(
                    np.flatnonzero(dr > 3.0 * median_dr).astype(int).tolist()
                )
            cuts = sorted(set(cuts))
            bounds = cuts + [radius.size]
            segments = [
                (a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a
            ]
        segment_counts.append(len(segments))
        inside = np.zeros(n_r, dtype=bool)
        segment_indices: list[tuple[np.ndarray, int, int]] = []
        for a, b in segments:
            mask = (r_grid >= radius[a]) & (r_grid <= radius[b - 1])
            inside |= mask
            segment_indices.append((np.flatnonzero(mask), a, b))
        support[row_i] = inside
        idx = np.flatnonzero(inside)
        point_t.append(np.full(idx.size, float(obs.time[rows[0]])))
        point_r.append(r_grid[idx])
        point_frame.append(np.full(idx.size, row_i, dtype=np.int64))
        point_index.append(idx.astype(np.int64))
        for field, values in (
            ("rho", obs.density), ("u", obs.velocity), ("p", obs.pressure)
        ):
            array = np.asarray(values[rows], dtype=np.float64)
            for idx_seg, a, b in segment_indices:
                if idx_seg.size:
                    ref[field][row_i, idx_seg] = np.interp(
                        r_grid[idx_seg], radius[a:b], array[a:b]
                    )
    p_t = np.concatenate(point_t)
    p_r = np.concatenate(point_r)
    p_frame = np.concatenate(point_frame)
    p_index = np.concatenate(point_index)

    pred = {mode: {field: np.full((len(frames), n_r), np.nan)
                   for field in FIELD_ORDER} for mode in runs_by_mode}
    inside_map = {mode: np.zeros((len(frames), n_r), dtype=bool) for mode in runs_by_mode}
    for mode, run in runs_by_mode.items():
        contact, air, _ = load_model(section, run)
        result = _predict_fields(case, contact, air, p_t, p_r)
        for field, key in (("rho", "rho"), ("u", "u"), ("p", "p")):
            values = np.asarray(result["prediction"][key], dtype=np.float64)
            target = pred[mode][field]
            target[p_frame, p_index] = values
        inside = np.asarray(result["inside"], dtype=bool) & ~np.asarray(
            result["failure"], dtype=bool
        )
        target_inside = inside_map[mode]
        target_inside[p_frame, p_index] = inside
    return {
        "frames": frames,
        "r_grid": r_grid,
        "ref": ref,
        "pred": pred,
        "inside": inside_map,
        "support": support,
        "p_t": p_t,
        "p_r": p_r,
        "p_frame": p_frame,
        "segment_counts": segment_counts,
    }


def _block_y_edges(frames: Sequence[int], frame_times: np.ndarray):
    edges = []
    for block in _blocks(frames):
        if len(block) == 1:
            dt = frame_times[1] - frame_times[0] if frame_times.size > 1 else 1.0e-7
            edges.append([frame_times[block[0]] - dt / 2.0,
                          frame_times[block[0]] + dt / 2.0])
            continue
        mid = (frame_times[block[1:]] + frame_times[block[:-1]]) / 2.0
        left = frame_times[block[0]] - (mid[0] - frame_times[block[0]])
        right = frame_times[block[-1]] + (frame_times[block[-1]] - mid[-1])
        edges.append(np.concatenate([[left], mid, [right]]).tolist())
    return edges


def _x_edges(values: np.ndarray) -> np.ndarray:
    edges = np.empty(values.size + 1, dtype=np.float64)
    edges[1:-1] = (values[1:] + values[:-1]) / 2.0
    edges[0] = values[0] - (edges[1] - values[0])
    edges[-1] = values[-1] + (values[-1] - edges[-2])
    return edges


def _draw_field_blocks(ax, frames, frame_times, r_grid, values, *, cmap, norm):
    y_edges = _block_y_edges(frames, frame_times)
    x_edges = _x_edges(r_grid)
    for block, y_edge in zip(_blocks(frames), y_edges):
        row_i = [frames.index(f) for f in block]
        ax.pcolormesh(
            x_edges, y_edge, values[row_i, :],
            cmap=cmap, norm=norm, shading="flat", rasterized=True,
        )
    ax.set_xlim(r_grid[0], r_grid[-1])
    ax.set_ylim(frame_times[frames[0]], frame_times[frames[-1]])


def fig2_fields(case, section, runs, manifest) -> dict[str, Any]:
    runs_by_mode = {
        run["mode"]: run for run in runs if float(run["budget_fraction"]) == 1.0
    }
    needed = {mode: runs_by_mode[mode] for mode in ("data_only", "no_pde", "full")}
    data = _field_maps(case, section, needed, manifest)
    frames = data["frames"]
    frame_times = np.asarray(
        manifest.case_array(case.case_id, "frame_times_model_s")
    )
    frame_times_us = frame_times * 1.0e6
    r_over_r0 = data["r_grid"] / float(case.charge_radius_m)

    # values for common color limits over ALE + both displayed networks
    field_limits = {}
    for field in FIELD_ORDER:
        values = [data["ref"][field]]
        for mode in ("data_only", "full"):
            values.append(data["pred"][mode][field])
        finite = np.concatenate([v[np.isfinite(v)].reshape(-1) for v in values])
        if field == "p":
            finite = finite[finite > 0.0]
            field_limits[field] = (float(np.min(finite)), float(np.max(finite)))
        else:
            field_limits[field] = (float(np.min(finite)), float(np.max(finite)))
    error_limits = {}
    for field in FIELD_ORDER:
        errors = []
        for mode in ("data_only", "full"):
            err = np.abs(data["pred"][mode][field] - data["ref"][field])
            errors.append(err[np.isfinite(err)].reshape(-1))
        finite = np.concatenate(errors)
        positive = finite[finite > 0.0]
        error_limits[field] = (
            float(positive.min()) if positive.size else 1.0e-12,
            float(finite.max()) if finite.size else 1.0,
        )

    scale_for_units = {
        "rho": 1.0,
        "u": 1.0,
        "p": 1.0e-6,
    }
    scale_for_units["p"] = 1.0e-6  # Pa -> MPa
    ambient_pa = 101320.0
    for field in FIELD_ORDER:
        if field == "p":
            data["ref"][field] = (data["ref"][field] - ambient_pa) * 1.0e-6
            for mode in ("data_only", "no_pde", "full"):
                data["pred"][mode][field] = (
                    data["pred"][mode][field] - ambient_pa
                ) * 1.0e-6
        else:
            data["ref"][field] = data["ref"][field] * scale_for_units[field]
            for mode in ("data_only", "no_pde", "full"):
                data["pred"][mode][field] = (
                    data["pred"][mode][field] * scale_for_units[field]
                )

    # recompute limits in display units
    field_limits = {}
    for field in FIELD_ORDER:
        values = [data["ref"][field]]
        for mode in ("data_only", "no_pde", "full"):
            values.append(data["pred"][mode][field])
        finite = np.concatenate([v[np.isfinite(v)].reshape(-1) for v in values])
        if field == "p":
            finite = finite[finite > 0.0]
        field_limits[field] = (float(np.min(finite)), float(np.max(finite)))
    error_limits = {}
    for field in FIELD_ORDER:
        errors = []
        for mode in ("data_only", "no_pde", "full"):
            err = np.abs(data["pred"][mode][field] - data["ref"][field])
            errors.append(err[np.isfinite(err)].reshape(-1))
        finite = np.concatenate(errors)
        positive = finite[finite > 0.0]
        error_limits[field] = (
            float(positive.min()) if positive.size else 1.0e-12,
            float(finite.max()) if finite.size else 1.0,
        )

    outputs = []
    for field in FIELD_ORDER:
        label, unit = FIELD_UNITS[field]
        fig, axes = plt.subplots(
            1, 7, figsize=(20.0, 4.6),
            gridspec_kw={"width_ratios": [1, 1, 1, 0.05, 1, 1, 0.05]},
            constrained_layout=True,
        )
        panels = [
            (data["ref"][field], f"ALE reference\n{label}"),
            (data["pred"]["data_only"][field], "DataNN (100%)"),
            (data["pred"]["full"][field], "PINN (100%)"),
        ]
        if field == "p":
            field_norm = LogNorm(*field_limits[field])
        else:
            field_norm = plt.Normalize(*field_limits[field])
        cmap = "viridis" if field != "p" else "viridis"
        for ax, (values, title) in zip(axes[:3], panels):
            _draw_field_blocks(
                ax, frames, frame_times_us, r_over_r0, values,
                cmap=cmap, norm=field_norm,
            )
            ax.set_title(title)
            ax.set_xlabel(r"$r/R_0$")
        axes[0].set_ylabel(r"$t$ ($\mu$s)")
        sm = plt.cm.ScalarMappable(norm=field_norm, cmap=cmap)
        cbar = fig.colorbar(sm, cax=axes[3])
        cbar.set_label(f"{label}")

        err_norm = LogNorm(*error_limits[field])
        for ax, mode, title in (
            (axes[4], "data_only", "|DataNN − ALE|"),
            (axes[5], "full", "|PINN − ALE|"),
        ):
            error = np.abs(data["pred"][mode][field] - data["ref"][field])
            error = np.where(error > 0.0, error, np.nan)
            _draw_field_blocks(
                ax, frames, frame_times_us, r_over_r0, error,
                cmap="magma", norm=err_norm,
            )
            ax.set_title(title)
            ax.set_xlabel(r"$r/R_0$")
            finite = np.isfinite(error) & data["support"]
            coverage = finite.sum() / max(data["support"].sum(), 1)
            ax.text(
                0.02, 0.98,
                f"display coverage {coverage:.3f}\nrows shown {int(finite.sum()):,}",
                transform=ax.transAxes, va="top", ha="left", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC",
                          alpha=0.85),
            )
        sm_err = plt.cm.ScalarMappable(norm=err_norm, cmap="magma")
        cbar_err = fig.colorbar(sm_err, cax=axes[6])
        cbar_err.set_label(f"|error| ({unit})")
        fig.suptitle(
            f"R50 held-out test frames: {field} fields and absolute errors "
            f"(seed {SEED}; last.pt @ 6600)",
            fontsize=11,
        )
        _save(fig, f"fig2_fields_{field}")
        outputs.append(f"fig2_fields_{field}")

        # supplementary no-PDE plate
        fig, axes = plt.subplots(
            1, 5, figsize=(14.0, 4.4),
            gridspec_kw={"width_ratios": [1, 1, 0.05, 1, 0.05]},
            constrained_layout=True,
        )
        for ax, (values, title) in zip(
            axes[:2],
            [
                (data["ref"][field], f"ALE reference\n{label}"),
                (data["pred"]["no_pde"][field], "no-PDE (100%, supplement)"),
            ],
        ):
            _draw_field_blocks(
                ax, frames, frame_times_us, r_over_r0, values,
                cmap=cmap, norm=field_norm,
            )
            ax.set_title(title)
            ax.set_xlabel(r"$r/R_0$")
        axes[0].set_ylabel(r"$t$ ($\mu$s)")
        sm = plt.cm.ScalarMappable(norm=field_norm, cmap=cmap)
        fig.colorbar(sm, cax=axes[2]).set_label(label)
        error = np.abs(data["pred"]["no_pde"][field] - data["ref"][field])
        error = np.where(error > 0.0, error, np.nan)
        _draw_field_blocks(
            axes[3], frames, frame_times_us, r_over_r0, error,
            cmap="magma", norm=err_norm,
        )
        axes[3].set_title("|no-PDE − ALE|")
        axes[3].set_xlabel(r"$r/R_0$")
        sm_err = plt.cm.ScalarMappable(norm=err_norm, cmap="magma")
        fig.colorbar(sm_err, cax=axes[4]).set_label(f"|error| ({unit})")
        fig.suptitle(
            f"Supplement: R50 held-out test frames, {field}, no-PDE network",
            fontsize=11,
        )
        _save(fig, f"figS2_no_pde_{field}")
        outputs.append(f"figS2_no_pde_{field}")

    # pointwise export for the main comparison
    np.savez_compressed(
        POINT / "fig2_field_maps.npz",
        frames=np.asarray(frames, dtype=np.int64),
        frame_times=frame_times[frames],
        tau=np.asarray(_tau(case, frame_times[frames])),
        r_over_R0=r_over_r0,
        r_grid_m=data["r_grid"],
        reference_rho=data["ref"]["rho"],
        reference_u=data["ref"]["u"],
        reference_p_overpressure=data["ref"]["p"],
        data_only_rho=data["pred"]["data_only"]["rho"],
        data_only_u=data["pred"]["data_only"]["u"],
        data_only_p_overpressure=data["pred"]["data_only"]["p"],
        no_pde_rho=data["pred"]["no_pde"]["rho"],
        no_pde_u=data["pred"]["no_pde"]["u"],
        no_pde_p_overpressure=data["pred"]["no_pde"]["p"],
        full_rho=data["pred"]["full"]["rho"],
        full_u=data["pred"]["full"]["u"],
        full_p_overpressure=data["pred"]["full"]["p"],
        support=data["support"],
    )
    return {
        "figures": outputs,
        "frames": frames,
        "frame_times": frame_times[frames].tolist(),
        "tau": np.asarray(_tau(case, frame_times[frames])).tolist(),
        "n_frames": len(frames),
        "blocks": len(_blocks(frames)),
        "radial_display_grid_points": int(N_R_GRID),
        "reference_interpolation": (
            "linear interpolation within each frame's contiguous valid air-cell "
            "segments onto a common r/R0 grid; segments are split at radial "
            "gaps >3x the median cell spacing; no interpolation across frames "
            "or across missing cells"
        ),
        "max_radial_segments_per_frame": int(max(data["segment_counts"])),
        "total_radial_segments": int(sum(data["segment_counts"])),
        "displayed_models": ["data_only", "full"],
        "supplementary_model": "no_pde",
        "field_limits_display_units": field_limits,
        "error_limits_display_units": error_limits,
        "pressure_definition": "absolute pressure minus p_inf = 101320 Pa",
    }


# ---------------------------------------------------------------------------
# Fig. 3  radial profiles at four deterministic test frames
# ---------------------------------------------------------------------------
def fig3_profiles(case, section, runs, manifest) -> dict[str, Any]:
    runs_by_mode = {
        run["mode"]: run for run in runs if float(run["budget_fraction"]) == 1.0
    }
    frame_split = manifest.case_array(case.case_id, "frame_split")
    frame_times = np.asarray(
        manifest.case_array(case.case_id, "frame_times_model_s")
    )
    available = set(np.unique(case.observations.frame_index).tolist())
    test_frames = [int(f) for f in np.flatnonzero(frame_split == 2) if int(f) in available]
    test_tau = np.asarray(_tau(case, frame_times[test_frames]))
    targets = (0.1, 0.4, 0.7, 0.9)
    chosen = []
    for target in targets:
        j = int(np.argmin(np.abs(test_tau - target)))
        chosen.append(test_frames[j])
    # deterministic, and distinct frames only
    chosen = list(dict.fromkeys(chosen))
    while len(chosen) < len(targets):
        candidates = [f for f in test_frames if f not in chosen]
        chosen.append(max(candidates, key=lambda f: frame_times[f]))

    models = {mode: load_model(section, runs_by_mode[mode]) for mode in MODES}
    fig, axes = plt.subplots(
        3, len(chosen), figsize=(3.4 * len(chosen), 7.4), sharex="col",
        constrained_layout=True,
    )
    point_rows = []
    for col, frame in enumerate(chosen):
        rows = _frame_rows(case, frame)
        obs = case.observations
        order = np.argsort(obs.radius[rows])
        rows = rows[order]
        batch = make_fixed_batch(case, rows, [])
        predictions = {}
        for mode in MODES:
            contact, air, _ = models[mode]
            result = _air_fields_at(contact, air, case, batch, chunk_size=8192)
            predictions[mode] = result
        time_s = float(obs.time[rows[0]])
        tau_val = float(_tau(case, time_s))
        r_over_r0 = np.asarray(obs.radius[rows]) / float(case.charge_radius_m)
        low = float(case.contact.low[frame])
        up = float(case.contact.up[frame])
        for row_i, field in enumerate(FIELD_ORDER):
            ax = axes[row_i, col]
            ax.axvspan(low / case.charge_radius_m, up / case.charge_radius_m,
                       color=GAP_COLOR, alpha=0.7, linewidth=0)
            ref = np.asarray(batch.rho_data if field == "rho" else
                             batch.u_data if field == "u" else batch.p_data,
                             dtype=np.float64)
            if field == "p":
                ref = (ref - 101320.0) * 1.0e-6
            ax.plot(r_over_r0, ref, color=ALE_COLOR, linewidth=1.4,
                    marker="o", markersize=2.0, markerfacecolor="none",
                    markevery=max(1, r_over_r0.size // 18),
                    label="ALE")
            for mode in MODES:
                values = np.asarray(
                    predictions[mode]["prediction"][field], dtype=np.float64
                )
                inside = np.asarray(predictions[mode]["inside"], bool) & ~np.asarray(
                    predictions[mode]["failure"], bool
                )
                values = np.where(inside, values, np.nan)
                if field == "p":
                    values = (values - 101320.0) * 1.0e-6
                ax.plot(r_over_r0, values, color=MODE_COLOR[mode],
                        linewidth=1.2, linestyle="--" if mode == "data_only" else
                        "-.", label=MODE_LABEL[mode],
                        rasterized=True)
            if row_i == 0:
                ax.set_title(
                    rf"$\tau$={tau_val:.3f}, $t$={time_s * 1e6:.3f} $\mu$s"
                )
            if col == 0:
                ax.set_ylabel(FIELD_UNITS[field][0])
            if row_i == 2:
                ax.set_xlabel(r"$r/R_0$")
            ax.grid(color="#E6E6E6", linewidth=0.4)
            ax.set_axisbelow(True)
            # pointwise export
            preds = {}
            for mode in MODES:
                values = np.asarray(
                    predictions[mode]["prediction"][field], dtype=np.float64
                )
                inside = np.asarray(predictions[mode]["inside"], bool) & ~np.asarray(
                    predictions[mode]["failure"], bool
                )
                preds[mode] = values
                preds[f"inside_{mode}"] = inside
            for k in range(rows.size):
                point_rows.append([
                    frame, time_s, tau_val, float(obs.radius[rows[k]]),
                    float(r_over_r0[k]), field,
                    float(ref[k]), float(preds["data_only"][k]),
                    float(preds["no_pde"][k]), float(preds["full"][k]),
                    int(preds["inside_data_only"][k]),
                    int(preds["inside_no_pde"][k]),
                    int(preds["inside_full"][k]),
                ])
    handles = [
        Line2D([0], [0], color=ALE_COLOR, marker="o", markerfacecolor="none",
               linewidth=1.4, label="ALE"),
        Line2D([0], [0], color=MODE_COLOR["data_only"], linestyle="--",
               linewidth=1.2, label="DataNN"),
        Line2D([0], [0], color=MODE_COLOR["no_pde"], linestyle="-.",
               linewidth=1.2, label="no-PDE"),
        Line2D([0], [0], color=MODE_COLOR["full"], linewidth=1.2, label="PINN"),
        Patch(facecolor=GAP_COLOR, alpha=0.7, label="reference contact interval"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.10))
    fig.suptitle(
        "Radial profiles at deterministic held-out test frames "
        "(100% budget, seed 20261211)",
        fontsize=11,
    )
    _save(fig, "fig3_radial_profiles")

    _write_csv(
        TAB / "fig3_profiles.csv",
        ["frame", "time_s", "tau", "radius_m", "r_over_R0", "field",
         "reference", "data_only", "no_pde", "full",
         "inside_data_only", "inside_no_pde", "inside_full"],
        point_rows,
    )
    return {
        "figure": "fig3_radial_profiles",
        "frames": chosen,
        "times_s": [float(frame_times[f]) for f in chosen],
        "tau": [float(_tau(case, frame_times[f])) for f in chosen],
        "targets": list(targets),
        "selection_rule": "closest held-out test frame to each target tau; ties broken by lower frame index",
        "contact_band": "reference measured interval [low, up], not a midpoint truth",
    }


# ---------------------------------------------------------------------------
# Fig. 4  budget vs error, with own and common coverage
# ---------------------------------------------------------------------------
def _load_per_row(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def _aligned_common(runs: Sequence[Mapping[str, Any]], field: str):
    arrays = [_load_per_row(ROOT / run["per_row"]) for run in runs]
    base_index = arrays[0]["row_index"]
    for array in arrays[1:]:
        if not np.array_equal(array["row_index"], base_index):
            raise RuntimeError("fixed-budget per-row indices differ across runs")
    masks = [np.isfinite(array[f"{field}_error"]) for array in arrays]
    common = np.logical_and.reduce(masks)
    own = []
    for mask, array in zip(masks, arrays):
        error = array[f"{field}_error"][mask]
        own.append(float(np.sqrt(np.mean(error * error))) if error.size else None)
    errors = [array[f"{field}_error"][common] for array in arrays]
    common_rmse = [
        float(np.sqrt(np.mean(error * error))) if error.size else None
        for error in errors
    ]
    return {
        "row_index": base_index,
        "own_masks": masks,
        "common": common,
        "own_rmse": own,
        "common_rmse": common_rmse,
        "n_common": int(common.sum()),
        "n_reference": int(base_index.size),
    }


def fig4_budget_errors(case, runs) -> dict[str, Any]:
    by_key = {(run["budget_key"], run["mode"]): run for run in runs}
    rows = []
    common_data = {}
    for budget in BUDGETS:
        group = [by_key[(budget, mode)] for mode in MODES]
        for field in FIELD_ORDER:
            aligned = _aligned_common(group, field)
            common_data[(budget, field)] = aligned
            for i, mode in enumerate(MODES):
                run = group[i]
                rows.append([
                    budget, mode, field,
                    _fmt(run["rmse"][field]),
                    _fmt(run["coverage"][field]),
                    _fmt(aligned["own_rmse"][i]),
                    _fmt(aligned["common_rmse"][i]),
                    _fmt(aligned["n_common"] / aligned["n_reference"]),
                    aligned["n_common"],
                    aligned["n_reference"],
                ])
    _write_csv(
        TAB / "fig4_budget_error.csv",
        ["budget", "mode", "field", "official_normalized_rmse",
         "official_coverage", "per_row_own_normalized_rmse",
         "common_normalized_rmse", "common_coverage", "n_common",
         "n_reference"],
        rows,
    )

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4), sharey=False,
                             constrained_layout=True)
    width = 0.24
    x = np.arange(len(BUDGETS))
    for ax, field in zip(axes, FIELD_ORDER):
        own = [
            [by_key[(budget, mode)]["rmse"][field] for mode in MODES]
            for budget in BUDGETS
        ]
        for i, mode in enumerate(MODES):
            heights = [own[j][i] for j in range(len(BUDGETS))]
            ax.bar(x + (i - 1) * width, heights, width,
                   color=MODE_COLOR[mode], edgecolor="black", linewidth=0.4,
                   label=MODE_LABEL[mode])
            for j, height in enumerate(heights):
                if height is not None:
                    ax.text(x[j] + (i - 1) * width, height, _fmt(height, 3),
                            ha="center", va="bottom", fontsize=6.0,
                            rotation=90)
            common = [
                common_data[(BUDGETS[j], field)]["common_rmse"][i]
                if common_data[(BUDGETS[j], field)]["common_rmse"][i] is not None
                else np.nan
                for j in range(len(BUDGETS))
            ]
            ax.scatter(x + (i - 1) * width, common, marker="D", s=22,
                       color="black", zorder=5,
                       label="common-point RMSE" if i == 0 and field == "rho" else None)
        ax.set_xticks(x, labels=[BUDGET_LABEL[b] for b in BUDGETS])
        ax.tick_params(axis="x", pad=2)
        ax.set_xlabel("air-observation budget")
        ax.set_title(FIELD_UNITS[field][0], pad=6)
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.4)
        ax.set_axisbelow(True)
        ymax = 0.0
        for values in own:
            ymax = max(ymax, max(v for v in values if v is not None))
        for (budget_key, field_key), entry in common_data.items():
            if field_key == field:
                ymax = max(ymax, max(
                    v for v in entry["common_rmse"] if v is not None
                ))
        ax.set_ylim(0.0, ymax * 1.28)
    axes[0].set_ylabel("normalized RMSE (fraction of field scale)")
    handles = [
        Patch(facecolor=MODE_COLOR[m], edgecolor="black", label=MODE_LABEL[m])
        for m in MODES
    ] + [Line2D([0], [0], marker="D", color="black", ls="", markersize=5,
                label="common-point RMSE")]
    fig.legend(handles=handles, loc="center left", ncol=1, frameon=False,
               bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(
        "Fixed held-out test set (16,384 rows per field); last.pt at 6600 loops; "
        "single seed 20261211",
        fontsize=10.5,
    )
    _save(fig, "fig4_budget_error")

    scales = {
        "rho": float(case.rho_scale),
        "u": float(case.u_scale),
        "p": float(case.p_scale),
    }
    return {
        "figure": "fig4_budget_error",
        "budgets": list(BUDGETS),
        "normalization_scales": scales,
        "normalization_definition": (
            "E_q = sqrt(mean(((q_pred - q_ref)/q_scale)^2)) on the evaluable "
            "fixed test rows; bars are the official own-coverage metric, "
            "diamonds are the common-point metric"
        ),
        "coverage_note": (
            "own coverage = evaluable/reference-valid per model; common "
            "coverage = rows finite for all three modes at that budget"
        ),
    }


# ---------------------------------------------------------------------------
# Fig. 5  gap reconstruction status
# ---------------------------------------------------------------------------
def fig5_status(runs) -> dict[str, Any]:
    gap_runs = [run for run in runs if run.get("gap")]
    payload = {
        "status": "not_completed",
        "reason": (
            "no completed gap experiment checkpoint exists in this worktree; "
            "the fixed split manifests have gap.enabled=false and no run "
            "directory contains a gap checkpoint"
        ),
        "existing_gap_config": "configs/contact_air/experiments/r50_gap.yaml",
        "required_next_step": (
            "run the existing gap config (no new gap positions) and then "
            "evaluate gap_test_rows with the fixed-budget protocol; do not "
            "use a model that saw the gap rows"
        ),
        "gap_runs_found": gap_runs,
        "not_generated": [
            "per-frame gap error band",
            "radial profiles at tau=0.45/0.50/0.55",
            "gap rho/u/p error bars",
        ],
    }
    _write_json(TAB / "fig5_gap_status.json", payload)
    text = [
        "# Fig. 5 status: not completed",
        "",
        "No completed gap-experiment checkpoint is present in this worktree.",
        "The fixed split manifests have `gap.enabled=false`; no run directory",
        "contains a gap checkpoint.  The existing `r50_gap.yaml` was not run.",
        "",
        "This figure is therefore not fabricated from the ordinary 100% model.",
        "Required next step:",
        "",
        "```bash",
        "python -m spherical_blast_pinn.cli.contact_air run-matrix \\",
        "    --plan <gap plan> --batch all",
        "python -m spherical_blast_pinn.cli.contact_air evaluate-split \\",
        "    --config configs/contact_air/experiments/r50_gap.yaml \\",
        "    --manifest <gap manifest.npz> \\",
        "    --experiment-dir <gap run> --split gap",
        "```",
        "",
        "Only then can the three requested panels be drawn from `gap_test_rows`.",
    ]
    (FIG / "fig5_gap_STATUS.md").write_text("\n".join(text), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Fig. 6  normalized conservation residuals
# ---------------------------------------------------------------------------
def _residual_candidates(case) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    obs = case.observations
    frames = np.asarray(obs.frame_index)
    t = np.asarray(obs.time, dtype=np.float64)
    r = np.asarray(obs.radius, dtype=np.float64)
    valid = (
        np.asarray(obs.valid_density, bool)
        & np.asarray(obs.valid_velocity, bool)
        & np.asarray(obs.valid_pressure, bool)
        & np.isfinite(obs.density)
        & np.isfinite(obs.velocity)
        & np.isfinite(obs.pressure)
        & (t >= float(case.t0))
        & (t <= float(case.t_end))
    )
    rs = np.asarray(case.shock.position(t), dtype=np.float64)
    low = np.asarray(case.contact.low[frames], dtype=np.float64)
    up = np.asarray(case.contact.up[frames], dtype=np.float64)
    valid &= np.isfinite(rs) & np.isfinite(up) & (rs > up)
    width = np.maximum(rs - up, 1.0e-12)
    valid &= (r >= up + SMOOTH_MARGIN * width) & (r <= rs - SMOOTH_MARGIN * width)
    index = np.flatnonzero(valid)
    if index.size > N_RES_POINTS:
        pick = np.linspace(0, index.size - 1, N_RES_POINTS).astype(np.int64)
        index = index[np.unique(pick)]
    return t[index], r[index], {
        "rule": (
            "valid density/velocity/pressure, finite, t in [t0,t_end], and "
            "r inside the smooth air interior: r >= contact_up + 0.10*(Rs-contact_up) "
            "and r <= Rs - 0.10*(Rs-contact_up); no result-based selection"
        ),
        "n_candidates": int(index.size),
        "smooth_margin": SMOOTH_MARGIN,
    }


def fig6_residuals(case, section, runs) -> dict[str, Any]:
    t_np, r_np, protocol = _residual_candidates(case)
    t = torch.as_tensor(t_np, dtype=torch.float64)
    r = torch.as_tensor(r_np, dtype=torch.float64)
    by_key = {(run["budget_key"], run["mode"]): run for run in runs}
    models = {}
    domains = {}
    for budget in BUDGETS:
        for mode in MODES:
            run = by_key[(budget, mode)]
            contact, air, payload = load_model(section, run)
            models[(budget, mode)] = (contact, air, payload)
            inside, rc, rcd, rs, ds, _, scales = pr._domain(case, contact, t, r)
            domains[(budget, mode)] = {
                "inside": inside,
                "rc": rc, "rcd": rcd, "rs": rs, "ds": ds, "scales": scales,
            }

    overall_common = torch.ones_like(t, dtype=torch.bool)
    for key in models:
        overall_common &= domains[key]["inside"]
    overall_n = int(overall_common.sum())

    rows = []
    point_arrays: dict[str, np.ndarray] = {
        "point_id": np.arange(t_np.size, dtype=np.int64),
        "time_s": t_np,
        "tau": np.asarray(_tau(case, t_np)),
        "radius_m": r_np,
        "r_over_R0": r_np / float(case.charge_radius_m),
        "overall_common": overall_common.cpu().numpy().astype(bool),
    }
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2), constrained_layout=True)
    width = 0.24
    x = np.arange(len(BUDGETS))
    for budget_i, budget in enumerate(BUDGETS):
        group = [by_key[(budget, mode)] for mode in MODES]
        common = torch.ones_like(t, dtype=torch.bool)
        for mode in MODES:
            common &= domains[(budget, mode)]["inside"]
        n_common = int(common.sum())
        for mode in MODES:
            key = (budget, mode)
            contact, air, payload = models[key]
            dom = domains[key]
            own_inside = dom["inside"]
            own = pr._residual_rms(
                case, air, t, r, dom["rc"], dom["rcd"], dom["rs"], dom["ds"],
                dom["scales"], common,
            )
            own_values = pr._residual_rms(
                case, air, t, r, dom["rc"], dom["rcd"], dom["rs"], dom["ds"],
                dom["scales"], own_inside,
            )
            rows.append({
                "budget": budget,
                "mode": mode,
                "candidates": int(t_np.size),
                "common_at_budget": n_common,
                "overall_common": overall_n,
                "own_inside": int(own_inside.sum()),
                "excluded_own": int(t_np.size - int(own_inside.sum())),
                "mass_rms": own["mass"], "momentum_rms": own["momentum"],
                "energy_rms": own["energy"], "n_finite": own["n"],
                "own_mass_rms": own_values["mass"],
                "own_momentum_rms": own_values["momentum"],
                "own_energy_rms": own_values["energy"],
                "own_n_finite": own_values["n"],
                "checkpoint": by_key[(budget, mode)]["checkpoint"],
            })
            own_inside_np = own_inside.cpu().numpy().astype(bool)
            for field in ("mass", "momentum", "energy"):
                full = np.full(t_np.size, np.nan, dtype=np.float64)
                full[own_inside_np] = np.asarray(
                    own_values[field], dtype=np.float64
                )
                point_arrays[f"{budget}_{mode}_{field}"] = full
            point_arrays[f"{budget}_{mode}_inside"] = own_inside_np
        for field_i, field in enumerate(("mass", "momentum", "energy")):
            for mode_i, mode in enumerate(MODES):
                entry = next(
                    row for row in rows
                    if row["budget"] == budget and row["mode"] == mode
                )
                value = entry[f"{field}_rms"]
                height = (
                    float(value)
                    if value is not None and float(value) > 0.0
                    else np.nan
                )
                axes[field_i].bar(
                    x[budget_i] + (mode_i - 1) * width, height, width,
                    color=MODE_COLOR[mode], edgecolor="black", linewidth=0.4,
                    label=MODE_LABEL[mode] if budget_i == 0 else None,
                )
                if np.isfinite(height):
                    axes[field_i].text(
                        x[budget_i] + (mode_i - 1) * width, height,
                        _fmt(value, 3), ha="center", va="bottom", fontsize=6.5,
                        rotation=90,
                    )
    for ax, name in zip(axes, ("mass", "momentum", "energy")):
        ax.set_yscale("log")
        ax.set_xticks(x, labels=[BUDGET_LABEL[b] for b in BUDGETS])
        ax.set_xlabel("air-observation budget")
        ax.set_ylabel("normalized residual RMS")
        ax.set_title(f"{name} residual", pad=8)
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.4)
        ax.set_axisbelow(True)
        top = max(
            (row[f"{name}_rms"] for row in rows
             if row[f"{name}_rms"] is not None),
            default=1.0,
        )
        ax.set_ylim(top=top * 4.0)
    handles = [
        Patch(facecolor=MODE_COLOR[m], edgecolor="black", label=MODE_LABEL[m])
        for m in MODES
    ]
    fig.legend(handles=handles, loc="center left", ncol=1, frameon=False,
               bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(
        f"Normalized conservation residuals on common physical points "
        f"(n={overall_n:,} overall-common); single seed 20261211",
        fontsize=10.5,
    )
    _save(fig, "fig6_conservation_residuals")

    _write_csv(
        TAB / "fig6_conservation_residuals.csv",
        ["budget", "mode", "candidates", "common_at_budget", "overall_common",
         "own_inside", "excluded_own", "mass_rms", "momentum_rms", "energy_rms",
         "n_finite", "own_mass_rms", "own_momentum_rms", "own_energy_rms",
         "own_n_finite", "checkpoint"],
        [[r["budget"], r["mode"], r["candidates"], r["common_at_budget"],
          r["overall_common"], r["own_inside"], r["excluded_own"],
          _fmt(r["mass_rms"]), _fmt(r["momentum_rms"]), _fmt(r["energy_rms"]),
          r["n_finite"], _fmt(r["own_mass_rms"]), _fmt(r["own_momentum_rms"]),
          _fmt(r["own_energy_rms"]), r["own_n_finite"], r["checkpoint"]]
         for r in rows],
    )
    np.savez_compressed(POINT / "fig6_residual_points.npz", **point_arrays)
    return {
        "figure": "fig6_conservation_residuals",
        "protocol": protocol,
        "overall_common": overall_n,
        "per_budget_common": {
            budget: int(torch.stack(
                [domains[(budget, mode)]["inside"] for mode in MODES], dim=0
            ).all(dim=0).sum())
            for budget in BUDGETS
        },
        "normalization": (
            "mapped Euler residuals divided by residual_scales and reported "
            "as RMS; the training-log PDE loss is not used"
        ),
        "coordinate": "physical (t, r), each model uses its own predicted R_c(t)",
    }


# ---------------------------------------------------------------------------
# Verification of the read-only evaluation path
# ---------------------------------------------------------------------------
def write_verification(case, section, runs) -> dict[str, Any]:
    run = next(
        r for r in runs
        if r["budget_key"] == "1.00" and r["mode"] == "full"
    )
    contact, air, payload = load_model(section, run)
    manifest = load_manifest(STATES_MANIFEST)
    batch = fixed_batch_for_split(case, manifest, "test")
    result = _air_fields_at(contact, air, case, batch, chunk_size=8192)
    per_row = _load_per_row(ROOT / run["per_row"])
    row_index = np.asarray(batch.data_row_index, dtype=np.int64)
    official_report = json.loads(
        (ROOT / run["test_report"]).read_text(encoding="utf-8")
    )
    checks: dict[str, Any] = {
        "row_index_equal": bool(np.array_equal(row_index, per_row["row_index"])),
        "checkpoint_sha_matches_report": bool(
            _sha256(ROOT / run["checkpoint"])
            == official_report.get("checkpoint_sha256")
        ),
    }
    scale_by_field = {
        "rho": float(case.rho_scale),
        "u": float(case.u_scale),
        "p": float(case.p_scale),
    }
    for field in FIELD_ORDER:
        pred = np.asarray(result["prediction"][field], dtype=np.float64)
        target = np.asarray(result["target"][field], dtype=np.float64)
        valid = np.asarray(result["valid"][field], dtype=bool)
        inside = np.asarray(result["inside"], dtype=bool)
        failure = np.asarray(result["failure"], dtype=bool)
        finite = np.isfinite(pred)
        evaluable = valid & inside & finite & ~failure
        out_domain = valid & ~inside & ~failure
        non_finite = valid & inside & ~finite & ~failure
        error = np.full_like(pred, np.nan)
        error[evaluable] = (
            pred[evaluable] - target[evaluable]
        ) / scale_by_field[field]
        official_error = np.asarray(per_row[f"{field}_error"], dtype=np.float64)
        diff = np.abs(error[evaluable] - official_error[evaluable])
        official_fields = official_report["air"]["fields"][field]
        checks[field] = {
            "max_abs_error_difference": (
                float(np.nanmax(diff)) if diff.size else 0.0
            ),
            "evaluable": int(evaluable.sum()),
            "official_evaluable": int(official_fields["evaluable"]),
            "out_of_domain": int(out_domain.sum()),
            "official_out_of_domain": int(official_fields["out_of_domain"]),
            "non_finite": int(non_finite.sum()),
            "official_non_finite": int(
                official_fields["non_finite_prediction"]
            ),
            "rmse_recomputed": (
                float(np.sqrt(np.mean(error[evaluable] ** 2)))
                if evaluable.any() else None
            ),
            "rmse_official": official_fields["rmse"],
        }
    passed = (
        checks["row_index_equal"]
        and checks["checkpoint_sha_matches_report"]
        and all(
            checks[field]["evaluable"] == checks[field]["official_evaluable"]
            and checks[field]["out_of_domain"]
            == checks[field]["official_out_of_domain"]
            and checks[field]["non_finite"]
            == checks[field]["official_non_finite"]
            and checks[field]["max_abs_error_difference"] < 1.0e-10
            for field in FIELD_ORDER
        )
    )
    payload = {
        "status": "passed" if passed else "failed",
        "run": run["experiment_id"],
        "protocol": run["evaluation_protocol"],
        "checks": checks,
        "notes": {
            "same_physical_points": (
                "the fixed test batch row_index is compared with the official "
                "per-row report; predictions use the model's own R_c(t)"
            ),
            "units": (
                "errors are (prediction - reference)/field_scale; the pressure "
                "display layer subtracts p_inf only for figures, never here"
            ),
            "coverage": (
                "out-of-domain and non-finite rows remain in the denominator "
                "and are counted, not zero-filled"
            ),
            "gap_leakage": (
                "no gap experiment is evaluated; the fixed manifests have "
                "gap.enabled=false"
            ),
            "checkpoint_unchanged": (
                "checkpoint SHA-256 matches the official test report; this "
                "script only loads checkpoints"
            ),
        },
    }
    _write_json(TAB / "verification_report.json", payload)
    if not passed:
        raise RuntimeError(f"verification failed: {json.dumps(payload, indent=2)}")
    return payload


# ---------------------------------------------------------------------------
# Fig. 7  peak overpressure
# ---------------------------------------------------------------------------
def fig7_peak_overpressure(case) -> dict[str, Any]:
    with PEAK_CSV.open(newline="", encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))
    reference = None
    curves = {}
    for mode in MODES:
        rows = [r for r in all_rows if r["budget"] == "1.00" and r["mode"] == mode]
        rows.sort(key=lambda r: float(r["Z_m_kg13"]))
        curves[mode] = rows
        if reference is None:
            reference = rows
    if not reference:
        raise RuntimeError("no 100% peak curves found")
    z = np.asarray([float(r["Z_m_kg13"]) for r in reference])
    ale = np.asarray([float(r["dp_ALE_MPa"]) for r in reference])
    henrych = np.asarray([float(r["dp_Henrych_MPa"]) for r in reference])
    kb = np.asarray([float(r["dp_KB_MPa"]) for r in reference])

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)
    ax = axes[0]
    ax.plot(z, ale, color=ALE_COLOR, marker="o", markerfacecolor="none",
            markersize=3.0, linewidth=1.4, label="ALE post-shock peak")
    ax.plot(z, henrych, color=EMP_COLORS["Henrych (1979)"], linestyle="--",
            linewidth=1.5, label="Henrych (1979)")
    ax.plot(z, kb, color=EMP_COLORS["Kinney-Graham (1985)"], linestyle="-.",
            linewidth=1.5, label="Kinney–Graham (1985)")
    ax.set_title("(A) ALE and empirical free-air TNT correlations")

    ax = axes[1]
    ax.plot(z, ale, color=ALE_COLOR, marker="o", markerfacecolor="none",
            markersize=3.0, linewidth=1.4, label="ALE")
    for mode in MODES:
        rows = curves[mode]
        zz = np.asarray([float(r["Z_m_kg13"]) for r in rows])
        dp = np.asarray([float(r["dp_model_MPa"]) for r in rows])
        ax.plot(zz, dp, color=MODE_COLOR[mode], linewidth=1.5,
                linestyle="-" if mode == "full" else "--",
                label=MODE_LABEL[mode])
    ax.set_title("(B) ALE and the three networks (100% budget)")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.11, 1.42)
        ax.set_ylim(0.2, 80.0)
        ax.set_xticks([0.12, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3])
        ax.set_xticklabels(["0.12", "0.15", "0.2", "0.3", "0.5", "0.7", "1.0", "1.3"])
        ax.minorticks_off()
        ax.set_xlabel(r"scaled distance $Z=R_s/W^{1/3}$ (m kg$^{-1/3}$)")
        ax.set_ylabel(r"peak overpressure $\Delta p$ (MPa)")
        ax.grid(color="#E6E6E6", linewidth=0.4, which="major")
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right")
    fig.suptitle(
        r"R50 free-air spherical TNT: $W=0.853466$ kg, "
        r"$Z=0.1207$–$1.3376$; model conditioned on given $R_s(t)$",
        fontsize=10.5,
    )
    _save(fig, "fig7_peak_overpressure")

    rows = []
    for mode in MODES:
        for r in curves[mode]:
            rows.append([
                mode, r["time_s"], r["R_s_m"], r["Z_m_kg13"],
                r["dp_ALE_MPa"], r["dp_Henrych_MPa"], r["dp_KB_MPa"],
                r["dp_model_MPa"],
            ])
    _write_csv(
        TAB / "fig7_peak_overpressure.csv",
        ["mode", "time_s", "R_s_m", "Z_m_kg13", "dp_ALE_MPa",
         "dp_Henrych_MPa", "dp_KB_MPa", "dp_model_MPa"],
        rows,
    )
    return {
        "figure": "fig7_peak_overpressure",
        "n_points": int(z.size),
        "W_kg": 0.853466,
        "Z_range": [float(z.min()), float(z.max())],
        "definitions": {
            "ALE": "maximum pressure in the five pure-air cells just behind the detected shock",
            "model": "network pressure at zeta=1 minus ambient",
            "empirical": "Henrych (1979) and Kinney-Graham (1985) free-air peak incident overpressure",
        },
        "conditions": {
            "burst": "free-air spherical TNT",
            "quantity": "peak incident overpressure (not reflected)",
            "henrych_range": "0.05 <= Z <= 10; plotted data 0.1207-1.3376",
            "kinney_graham": "closed-form fit, not piecewise Kingery-Bulmash",
            "ale_definition": "max pressure in five pure-air cells behind the shock",
            "model_definition": "network pressure at zeta=1 minus ambient",
            "not_computed": "impulse and positive-phase duration are not supported",
        },
        "caveat": (
            "empirical correlations only constrain trend and order of magnitude; "
            "this is not a full-field validation, and the model uses the given "
            "shock trajectory and RH information"
        ),
    }


# ---------------------------------------------------------------------------
# README, captions and manifest
# ---------------------------------------------------------------------------
def write_captions(manifest_info: Mapping[str, Any]) -> None:
    zh = """# 图注（中文）

## 图 1 监督与评价数据分布

R50 单一训练种子（20261211）的监督与评价数据在归一化时间
τ=(t−t0)/(t_end−t0) 与 r/R0 平面上的分布。三列分别为 10%、50%、100%
空气观测预算；训练点只取该预算的候选训练行，验证与测试行为固定 split。
黑圈标出公共初始观测；黑线为给定的实测激波轨迹 Rs(t)，不是网络预测。
点云为确定性抽稀显示，图注与 `tables/fig1_supervision_counts.csv` 记录完整计数
和抽稀步长。

## 图 2 流场与绝对误差云图

主图固定 100% 空气预算、种子 20261211、正式固定预算检查点（`last.pt`，
6600 轮）。每个物理量给出一行：ALE 参考、DataNN、PINN、|DataNN−ALE|、
|PINN−ALE|；no-PDE 见补充图 `figS2_no_pde_*`。只显示固定测试 split 的
150 个留出帧（13 个连续块），不包含训练帧。ALE 参考在同一帧的连续有效
空气单元支撑内线性插值到公共 r/R0 网格；不跨帧、不跨缺失单元插值。
域外或无参考点留白。三张场图共用同一色标；两张误差图共用同一误差色标。
压力场显示 p−p∞（p∞=101320 Pa）。图内 coverage 是显示覆盖率，不是正式
测试指标；正式指标见图 4 与 `tables/fig4_budget_error.csv`。

## 图 3 典型时刻径向剖面

100% 预算、同一固定预算检查点。从实际留出测试帧中确定性地选择最接近
τ=0.1、0.4、0.7、0.9 的帧（实际 τ 标在标题中）。三行分别为 ρ、u、p−p∞；
黑色 ALE、橙色 DataNN、蓝色 no-PDE、绿色 PINN。灰色带是参考接触区间
[low, up]，不是中点真值。域外预测断开，不填零。曲线数值见
`tables/fig3_profiles.csv`。

## 图 4 空气观测预算—误差

固定留出测试集（每场 16,384 行），检查点为各 run 的 `last.pt`（6600 轮）。
纵轴是特征尺度归一化 RMSE：
E_q = sqrt(mean(((q_pred−q_ref)/q_scale)^2))，
scale 为 ρ_s=7.35 kg/m³、u_s=6960.79 m/s、p_s=71.225 MPa。
柱为正式 own-coverage 指标；黑菱形为三模型共同有效点上的 common 指标。
单种子，不画种子误差棒。own 与 common 覆盖率见
`tables/fig4_budget_error.csv`；coverage 不足时不能只按较低 RMSE 排名。

## 图 5 中间缺口重构

未完成。当前工作树没有已完成的 gap 检查点，固定 split 的
`gap.enabled=false`。没有用看过缺口数据的普通模型伪装缺口实验。
需要先按 `configs/contact_air/experiments/r50_gap.yaml` 完成训练和
`--split gap` 评价，再绘制逐帧误差、τ=0.45/0.50/0.55 剖面和误差柱状图。

## 图 6 三个网络的守恒残差

只比较 DataNN、no-PDE、PINN，不加入经验公式的“PDE 残差”。在固定物理候选点
(t,r) 上计算映射 Euler 质量、动量、能量残差，除以 `residual_scales` 后取
RMS。候选点规则：三场有效、有限、t∈[t0,t_end]，且位于光滑空气内部
r∈[contact_up+0.1(Rs−contact_up), Rs−0.1(Rs−contact_up)]。各模型用自身
Rc(t) 判断有效域；正式比较在共同有效点上进行。候选数、共同数、各模型
排除数见 `tables/fig6_conservation_residuals.csv`。纵轴是归一化残差 RMS，
不是训练日志里的 PDE loss。本图只计算光滑空气内部的强形式残差，
不包含激波跳跃面的 RH 跳条件检查。

## 图 7 峰值超压参考比较

R50 自由空气球形 TNT，W=0.853466 kg。面板 A 为 ALE 激波后峰值与
Henrych (1979)、Kinney–Graham (1985) 自由空气峰值入射超压；面板 B 为
ALE 与 DataNN、no-PDE、PINN（100% 预算）。模型峰值取 ζ=1 的压力减环境压力。比较的是自由空气球形爆炸的**入射**
峰值超压，不是反射超压，也不是地面爆炸条件。Henrych (1979) 的适用范围为
0.05≤Z≤10，本图 Z=0.1207–1.3376 落在范围内；Kinney–Graham 是闭式拟合，
不是分段 Kingery–Bulmash。ALE 值是激波后 5 个纯空气单元内的最大压力，
不是固定测点时程峰值；模型值是激波边界状态。现有数据不足以支持冲量和
持续时间，因此没有新增这两项计算。经验公式只支持趋势和量级比较，不能代替
完整流场验证；模型使用给定激波轨迹和 RH 信息。

## 仿真图 A–D

待导出。本机 LS-PrePost 状态：<LSPOST_STATUS>。
但当前模型 d3plot 源为 `G:\\50-500\\50\\d3plot`，本机不可访问，且在
the local drives 未找到该算例的本地副本。未用其他 worktree 的 d3plot，也未用
自绘图冒充软件导出图。具体人工导出步骤见 `README.md` 与
`simulation_exports/README.md`。
"""
    (CAP / "captions_zh.md").write_text(_subst_paths(zh), encoding="utf-8")

    en = """# Captions (English)

## Fig. 1 Supervision and evaluation distribution

Distribution of supervision and evaluation rows in normalized time
tau=(t-t0)/(t_end-t0) and r/R0 for the single R50 training seed 20261211.
Columns are the 10%, 50% and 100% air-observation budgets. Training points are
the budget's candidate training rows; validation and test rows are the fixed
split. Black circles mark the common initial observations; the black line is
the given measured shock trajectory Rs(t), not a network prediction. Point
clouds are deterministically thinned; complete counts and strides are recorded
in `tables/fig1_supervision_counts.csv`.

## Fig. 2 Fields and absolute-error maps

Main plate fixed at 100% air budget, seed 20261211, official fixed-budget
checkpoint (`last.pt`, 6600 loops). Each field row shows ALE reference, DataNN,
PINN, |DataNN-ALE| and |PINN-ALE|; no-PDE is in the supplementary plate
`figS2_no_pde_*`. Only the 150 held-out test frames (13 contiguous blocks) are
shown; training frames are excluded. The ALE reference is linearly interpolated
within each frame's contiguous valid air-cell support onto a common r/R0 grid;
there is no interpolation across frames or across missing cells. Out-of-domain
and unsupported points are left white. The three field panels share one colour
scale; the two error panels share one error scale. Pressure is p-p_inf with
p_inf=101320 Pa. The coverage printed in the error panels is display coverage,
not the official test metric; official metrics are in Fig. 4 and
`tables/fig4_budget_error.csv`.

## Fig. 3 Radial profiles at typical times

100% budget and the same fixed-budget checkpoint. Actual held-out test frames
closest to tau=0.1, 0.4, 0.7 and 0.9 are selected deterministically (actual tau
printed in each title). Rows are rho, u and p-p_inf; black ALE, orange DataNN,
blue no-PDE, green PINN. The grey band is the reference contact interval
[low, up], not a midpoint truth. Out-of-domain predictions are broken, never
filled with zero. Curve values are in `tables/fig3_profiles.csv`.

## Fig. 4 Air-observation budget vs error

Fixed held-out test set (16,384 rows per field); checkpoints are each run's
`last.pt` (6600 loops). The vertical axis is the feature-scale normalized RMSE
E_q = sqrt(mean(((q_pred-q_ref)/q_scale)^2)) with rho_s=7.35 kg/m3,
u_s=6960.79 m/s and p_s=71.225 MPa. Bars are the official own-coverage metric;
black diamonds are the common-point metric over rows finite for all three
models. Single seed, so no seed error bars. Own and common coverage are in
`tables/fig4_budget_error.csv`; a lower RMSE with insufficient coverage must
not be ranked as better.

## Fig. 5 Gap reconstruction

Not completed. No finished gap checkpoint exists in this worktree and the
fixed split manifests have `gap.enabled=false`. An ordinary model that saw the
gap rows is not relabelled as a gap experiment. The existing
`configs/contact_air/experiments/r50_gap.yaml` must be trained and evaluated
with `--split gap` before the per-frame error band, tau=0.45/0.50/0.55 profiles
and gap error bars can be drawn.

## Fig. 6 Conservation residuals of the three networks

Only DataNN, no-PDE and PINN are compared; no empirical-formula "PDE residual"
is added. Mapped Euler mass, momentum and energy residuals are evaluated on
fixed physical candidate points (t,r), divided by `residual_scales`, and
reported as RMS. Candidate rule: all three fields valid and finite,
t in [t0,t_end], and inside the smooth air interior
r in [contact_up+0.1(Rs-contact_up), Rs-0.1(Rs-contact_up)]. Each model uses
its own Rc(t) to decide its valid domain; the formal comparison uses common
valid points. Candidate, common and excluded counts are in
`tables/fig6_conservation_residuals.csv`. The vertical axis is normalized
residual RMS, not the training-log PDE loss. The plate evaluates only the
smooth-air strong-form residuals; a shock-jump RH check is not included.

## Fig. 7 Peak-overpressure reference comparison

R50 free-air spherical TNT, W=0.853466 kg. Panel A compares the ALE post-shock
peak with Henrych (1979) and Kinney-Graham (1985) free-air peak incident
overpressure; panel B compares ALE with DataNN, no-PDE and PINN at the 100%
budget. The model peak is p(zeta=1) minus ambient. The comparison is for a
free-air spherical burst, peak **incident** overpressure, not reflected
overpressure and not a surface burst. Henrych (1979) is used inside its
0.05<=Z<=10 range; Kinney-Graham is the closed-form fit, not the piecewise
Kingery-Bulmash curve. The ALE value is the maximum pressure in the five pure
air cells behind the shock, not a fixed-gauge time-history peak; the model
value is the shock-boundary state. The available data do not support impulse
or positive-phase duration, so those quantities are not computed. The
empirical correlations only constrain trend and order of magnitude; they are
not a full-field validation, and the model uses the given shock trajectory and
RH information.

## Simulation plates A-D

Pending export. LS-PrePost status: <LSPOST_STATUS>.
However, the current model d3plot source `G:\\50-500\\50\\d3plot` is not accessible
and no local copy of that R50 case was found on the local drives. The d3plot family
under `E:\\2\\runs\\50mm_hifi` is from a different worktree and is not used.
No Python drawing is passed off as a software export. Manual export steps are
in `README.md` and `simulation_exports/README.md`.
"""
    (CAP / "captions_en.md").write_text(_subst_paths(en), encoding="utf-8")


def write_readme(
    runs, inventory, fig1, fig2, fig3, fig4, fig5, fig6, fig7
) -> None:
    text = f"""# Paper figures {DATE_TAG}

Read-only figure pass for the R50 spherical-blast ContactNet/AirNet design.
No model was trained, resumed, tuned or modified; no old figure, checkpoint,
evaluation or simulation file was overwritten.

## 1. Experiment inventory actually used

- One training seed: **20261211**.
- Air-observation budgets: **10% / 50% / 100%**.
- Modes: **data_only (DataNN) / no_pde / full (PINN)**.
- Loops: **6600** for all nine runs.
- No `best.pt` exists (the full-coverage gate was not met); the formal
  comparison therefore uses the **fixed_budget** protocol with `last.pt`.
- Fixed test set: `air_test_eval_rows`, **16,384 rows per field**, identical
  across all nine runs (verified by `row_index`).
- Time coordinate: physical seconds, tau=(t-t0)/(t_end-t0), with
  t0={inventory['t0']:.12g} s, t_end={inventory['t_end']:.12g} s.
- The 10%/100% checkpoints are in `outputs/contact_air_old_design_matrix`;
  the 50% checkpoints are in `outputs/contact_air_states_100_50_10`.
- The two split manifests have identical `frame_split`, validation rows and
  test rows; only the 50% budget pool exists in the states manifest.
- The budget changes **air-field observations only**. Contact labels, the
  given shock trajectory Rs(t), the initial/right-boundary conditions and the
  PDE/interface targets are shared across budgets and modes.

### Recorded discrepancies (not silently resolved)

- Cache metadata records `material_source = G:/50-500/50/R50_meth2_tssfac02.k`,
  while the config records `G:/50-500/50/R50_d3plot_v4.k`. The JWL and
  detonation values agree, but the provenance labels differ. This was not
  changed.
- The manifest metadata was created under `F:\\2-codex-coupled-handoff-pinn\\...`;
  the current tree is `{ROOT}`. The cache and split arrays are identical; only
  the recorded root differs.
- No completed gap run/checkpoint exists (see Fig. 5).
- LS-PrePost status: <LSPOST_STATUS>; the model d3plot source
  `G:\\50-500\\50\\d3plot` is not accessible and no local copy was found
  (see simulation plates).

## 2. Figures produced by program

| Figure | File | Meaning |
|---|---|---|
| Fig. 1 | `figures/fig1_supervision_distribution.png/pdf` | supervision/test distribution in (tau, r/R0) |
| Fig. 2 | `figures/fig2_fields_rho.png/pdf`, `fig2_fields_u.png/pdf`, `fig2_fields_p.png/pdf` | ALE / DataNN / PINN fields and absolute errors on held-out frames |
| Fig. 2 supp. | `figures/figS2_no_pde_<field>.png/pdf` | no-PDE field and error plates |
| Fig. 3 | `figures/fig3_radial_profiles.png/pdf` | rho/u/p profiles at four deterministic test frames |
| Fig. 4 | `figures/fig4_budget_error.png/pdf` | budget vs normalized RMSE, own and common coverage |
| Fig. 6 | `figures/fig6_conservation_residuals.png/pdf` | mass/momentum/energy residual RMS on common physical points |
| Fig. 7 | `figures/fig7_peak_overpressure.png/pdf` | peak overpressure vs Z, empirical and three networks |

Existing figures from `outputs/contact_air_single_seed_20261211/figures_publication/`
(the 3x3 plate, three bar plates and nine group plates) were **not modified**.
They remain valid as previously drawn; this pass adds the missing figures and
uses the requested new model-colour convention (DataNN orange, no-PDE blue,
PINN green).

Numeric exports are in `tables/`, pointwise exports in `pointwise/`, captions
in `captions/`.

## 3. What each figure tests

- **Fig. 1** — where the supervision and held-out rows live. It does not test
  model accuracy; it makes the budget difference and the fixed split visible.
- **Fig. 2** — field reconstruction and absolute error over the held-out
  space-time support, using the same physical points for ALE and networks.
- **Fig. 3** — the same comparison as radial profiles at four actual times,
  including the reference contact interval as a band.
- **Fig. 4** — the formal fixed-test error versus air-observation budget, with
  own and common coverage. It is the primary quantitative comparison.
- **Fig. 5** — pending; no gap checkpoint exists.
- **Fig. 6** — whether the three networks satisfy the mapped Euler residuals
  on the same smooth-air interior points. It does not replace the data error.
- **Fig. 7** — peak-overpressure trend and order of magnitude against
  free-air empirical correlations; supplementary evidence only.

## 4. Not completed, and why

### Fig. 5 — gap reconstruction

No completed gap checkpoint exists. The fixed split manifests have
`gap.enabled=false`; no run directory contains a gap checkpoint. The ordinary
100% model is not used as a substitute because it saw the gap rows.
`figures/fig5_gap_STATUS.md` records the exact next steps.

### Simulation plates A-D — LS-PrePost

LS-PrePost status: <LSPOST_STATUS>
(shortcut `lsprepost4.11.lnk` when available). However, the current 1-D cache was imported
from `G:\\50-500\\50\\d3plot`, which is not mounted, and no local copy of the
R50 deck or d3plot family was found on the local drives. The d3plot family under
`E:\\2\\runs\\50mm_hifi` belongs to a different worktree and is **not** assumed
to be the same simulation. Therefore plates A-D remain pending: no software
drawing is passed off as an LS-PrePost export. See
`simulation_exports/README.md` for the exact manual export checklist (Fig. A
model/material zones, Fig. B mesh + zoom, Fig. C ALE pressure/density/velocity
frames, Fig. D curves with numeric export).

## 5. Reproduction

```bash
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONPATH=src
python scripts/paper_figures_20261208.py \\
    --figures inventory,fig1,fig2,fig3,fig4,fig5,fig6,fig7
```

Per-figure subsets are available, e.g. `--figures fig4,fig7`. The script only
reads existing checkpoints, caches, manifests and fixed-budget reports.

## 6. Key conventions

- Colours: ALE black; DataNN orange `#E69F00`; no-PDE blue `#0072B2`;
  PINN green `#009E73`; gap light grey `#D9D9D9`.
- Error bars: none (single seed). No confidence interval and no significance
  stars are drawn.
- Pressure: field plates and profiles use p-p_inf (p_inf=101320 Pa); the
  normalized RMSE in Fig. 4 uses the official pressure scale, not overpressure.
- Normalized RMSE is a feature-scale fraction, **not** a local percentage
  error, MAPE or relative L2.
- Fig. 2/3 use held-out test frames only. Fig. 4 uses the formal fixed test
  rows. Fig. 6 uses fixed physical candidate points for residual diagnostics,
  not a test-set error. No test data enters checkpoint selection.
"""
    (OUT / "README.md").write_text(_subst_paths(text), encoding="utf-8")

    sim = """# Simulation exports: pending

LS-PrePost status: <LSPOST_STATUS>
(shortcut `lsprepost4.11.lnk` when available; reported version 4.11.0.1). The current 1-D
model d3plot source recorded in the cache metadata is
`G:\\50-500\\50\\d3plot`, which is not accessible here, and no local copy of
the R50 deck or d3plot family was found on the local drives. The d3plot family under
`E:\\2\\runs\\50mm_hifi` is from a different worktree and is not assumed to be
the same simulation.

No Python drawing is presented as an LS-PrePost export. The four simulation
plates below remain **待导出**. The command-file usage (`-c` or positional)
and the exact export keywords were **not** verified in a batch run, so only
verified GUI steps are given below.

## Fig. A — numerical model, material zones, data-extraction path

Export from the actual deck:

1. Open `G:\\50-500\\50\\input.k` (or the deck that produced the d3plot).
2. Fringe/plot the volume-fraction or material-ID field to show charge
   (product) and air zones.
3. Show the initial charge radius R0, the computational domain and boundaries.
4. If the data are radial, mark the **radial extraction path**, not invented
   discrete gauges. State whether a 2-D section is a rotation of the 1-D/axisymmetric
   model.
5. Export a clean image (colorbar, units, no desktop/menu).

## Fig. B — mesh and local zoom

1. Plot the element mesh.
2. Zoom on the charge-air interface.
3. Record element type, element count, local element size and spatial scale.
4. Do not hide real non-uniformity to make the mesh look regular.

## Fig. C — ALE field snapshots

1. Prefer pressure; add density and radial velocity if needed.
2. Use a small set of pre-fixed states matching the network profile times.
3. Record real state/frame IDs and physical times.
4. Use one colour scale per variable across times; label units.
5. Do not let the product region compress the air colour scale; if the air
   region is isolated, state the display range.
6. Do not label the velocity magnitude as radial velocity.
7. Record node averaging, element display and smoothing settings.
8. Do not hide extrema or over-smooth to improve appearance.

## Fig. D — ALE curves with numeric export

1. Export the fixed-time radial profiles and fixed-point time histories.
2. Save the curve numbers (CSV), not only a screenshot, for later overlay with
   network results.
3. Record the state/frame IDs and units.

## Required provenance

For every exported image record: deck path and hash, d3plot path and state IDs,
LS-PrePost version, display settings (fringe component, averaging, smoothing,
colour scale, view), and the exact export command. Save the original
high-resolution image and keep layout annotations in a separate copy.
"""
    (SIM / "README.md").write_text(_subst_paths(sim), encoding="utf-8")


def write_figure_index() -> None:
    """All paper figures: new, unchanged existing, and pending."""
    rows = [
        ["fig1", "generated", "figures/fig1_supervision_distribution.png",
         "supervision/test distribution in (tau, r/R0)"],
        ["fig2_rho", "generated", "figures/fig2_fields_rho.png",
         "ALE/DataNN/PINN density field and absolute error, held-out frames"],
        ["fig2_u", "generated", "figures/fig2_fields_u.png",
         "ALE/DataNN/PINN radial velocity field and absolute error"],
        ["fig2_p", "generated", "figures/fig2_fields_p.png",
         "ALE/DataNN/PINN pressure-overpressure field and absolute error"],
        ["figS2_rho", "generated_supplement", "figures/figS2_no_pde_rho.png",
         "no-PDE density field/error supplement"],
        ["figS2_u", "generated_supplement", "figures/figS2_no_pde_u.png",
         "no-PDE velocity field/error supplement"],
        ["figS2_p", "generated_supplement", "figures/figS2_no_pde_p.png",
         "no-PDE pressure field/error supplement"],
        ["fig3", "generated", "figures/fig3_radial_profiles.png",
         "rho/u/p profiles at four deterministic held-out frames"],
        ["fig4", "generated", "figures/fig4_budget_error.png",
         "budget vs normalized test RMSE, own and common coverage"],
        ["fig5", "pending_missing_checkpoint", "figures/fig5_gap_STATUS.md",
         "gap reconstruction; no completed gap checkpoint"],
        ["fig6", "generated", "figures/fig6_conservation_residuals.png",
         "normalized mass/momentum/energy residual RMS on common points"],
        ["fig7", "generated", "figures/fig7_peak_overpressure.png",
         "peak overpressure vs Z, empirical and three networks"],
        ["sim_A", "pending_missing_model_d3plot", "simulation_exports/README.md",
         "numerical model, material zones and extraction path"],
        ["sim_B", "pending_missing_model_d3plot", "simulation_exports/README.md",
         "mesh and interface zoom"],
        ["sim_C", "pending_missing_model_d3plot", "simulation_exports/README.md",
         "ALE pressure/density/velocity snapshots"],
        ["sim_D", "pending_missing_model_d3plot", "simulation_exports/README.md",
         "ALE curves with numeric export"],
        ["existing_3x3", "existing_unchanged",
         "outputs/contact_air_single_seed_20261211/figures_publication/fig_3x3_100_50_10.png",
         "previous 3x3 peak-overpressure plate (not modified)"],
        ["existing_bars_peak", "existing_unchanged",
         "outputs/contact_air_single_seed_20261211/figures_publication/fig_bars_peak_100_50_10.png",
         "previous peak-error bars (not modified)"],
        ["existing_bars_field", "existing_unchanged",
         "outputs/contact_air_single_seed_20261211/figures_publication/fig_bars_field_100_50_10.png",
         "previous field-error bars (not modified)"],
        ["existing_bars_mae", "existing_unchanged",
         "outputs/contact_air_single_seed_20261211/figures_publication/fig_bars_mae_100_50_10.png",
         "previous physical-unit MAE bars (not modified)"],
        ["existing_groups", "existing_unchanged",
         "outputs/contact_air_single_seed_20261211/figures_publication/groups/",
         "previous nine single-group plates (not modified)"],
        ["older_empirical", "not_reused",
         "outputs/empirical_comparison_r50/peak_overpressure_vs_Z.png",
         "older combined empirical plate; its model curve is not one of the current nine runs"],
    ]
    _write_csv(TAB / "figure_index.csv",
               ["figure_id", "status", "path", "description"], rows)


def write_manifest(
    runs, inventory, fig_payloads, sim_status, code_info, verification
) -> None:
    existing: dict[str, Any] = {}
    manifest_path = OUT / "figure_manifest.json"
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    merged_figures = dict(existing.get("figures", {}) or {})
    merged_figures.update(fig_payloads)
    payload = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(OUT.relative_to(ROOT)),
        "source_code": code_info,
        "input_config": {
            "path": str(CONFIG.relative_to(ROOT)),
            "sha256": _sha256(CONFIG),
        },
        "split_manifests": {
            "states": {
                "path": str(STATES_MANIFEST.relative_to(ROOT)),
                "sha256": _sha256(STATES_MANIFEST),
            },
            "old_design": {
                "path": str(OLD_MANIFEST.relative_to(ROOT)),
                "sha256": _sha256(OLD_MANIFEST),
            },
        },
        "time_coordinate": {
            "definition": "tau=(t-t0)/(t_end-t0)",
            "t0_s": inventory["t0"],
            "t_end_s": inventory["t_end"],
            "time_scale_s": inventory["time_scale"],
        },
        "units": {
            "time": "s", "radius": "m", "density": "kg/m^3",
            "velocity": "m/s", "pressure": "Pa (absolute)",
        },
        "pressure_display": "p - p_inf with p_inf=101320 Pa",
        "checkpoint_protocol": (
            "fixed_budget: last.pt at the declared 6600-loop budget; "
            "not selected by validation"
        ),
        "seed": SEED,
        "runs": runs,
        "verification": verification,
        "figures": merged_figures,
        "simulation_exports": sim_status,
        "selection_rules": {
            "fig2_frames": "all held-out test frames with air observations",
            "fig3_frames": "closest held-out test frame to tau=0.1,0.4,0.7,0.9",
            "fig4_common": "rows finite for all three modes at the same budget",
            "fig6_points": "deterministic smooth-air interior candidate points",
        },
        "colors": {
            "ALE": "#000000", "DataNN": "#E69F00",
            "no_pde": "#0072B2", "PINN": "#009E73", "gap": "#D9D9D9",
        },
        "existing_unchanged": {
            "publication_plate": "outputs/contact_air_single_seed_20261211/figures_publication/fig_3x3_100_50_10.png",
            "publication_bars": [
                "outputs/contact_air_single_seed_20261211/figures_publication/fig_bars_peak_100_50_10.png",
                "outputs/contact_air_single_seed_20261211/figures_publication/fig_bars_field_100_50_10.png",
                "outputs/contact_air_single_seed_20261211/figures_publication/fig_bars_mae_100_50_10.png",
            ],
            "publication_groups": "outputs/contact_air_single_seed_20261211/figures_publication/groups/",
            "note": "not modified; kept at their original paths",
        },
        "not_generated": {
            "fig5_gap": "no completed gap checkpoint",
            "simulation_A_D": "LS-PrePost not installed; G: d3plot unavailable",
        },
    }
    _write_json(OUT / "figure_manifest.json", payload)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    global N_R_GRID, N_RES_POINTS, LSPOST_PATH
    LSPOST_PATH = _detect_lsprepost()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--figures", default="inventory,fig1,fig2,fig3,fig4,fig5,fig6,fig7"
    )
    parser.add_argument("--n-r", type=int, default=N_R_GRID)
    parser.add_argument("--n-res-points", type=int, default=N_RES_POINTS)
    args = parser.parse_args(argv)
    N_R_GRID = int(args.n_r)
    N_RES_POINTS = int(args.n_res_points)
    wanted = {part.strip() for part in args.figures.split(",") if part.strip()}
    _mkdirs()
    _setup_style()

    config, section, case = load_case_and_config()
    runs = collect_runs()
    if not runs:
        raise RuntimeError("no completed runs with test reports found")
    write_inventory(runs)
    inventory = {
        "n_runs": len(runs),
        "t0": float(case.t0),
        "t_end": float(case.t_end),
        "time_scale": float(case.time_scale),
        "seeds": sorted({int(r["train_seed"]) for r in runs}),
        "budgets": sorted({r["budget_key"] for r in runs}),
        "modes": sorted({r["mode"] for r in runs}),
        "loops": sorted({int(r["loops"]) for r in runs if r["loops"] is not None}),
        "checkpoint_roles": sorted({str(r["checkpoint_role"]) for r in runs}),
        "protocols": sorted({str(r["evaluation_protocol"]) for r in runs}),
    }
    manifest = load_manifest(STATES_MANIFEST)
    fig_payloads: dict[str, Any] = {}
    print("[verify] fixed-test evaluation path", flush=True)
    verification = write_verification(case, section, runs)
    print(f"[verify] {verification['status']}", flush=True)

    if "fig1" in wanted:
        print("[fig1] supervision distribution", flush=True)
        fig_payloads["fig1"] = fig1_data_distribution(case, manifest)
    if "fig2" in wanted:
        print("[fig2] field/error maps", flush=True)
        fig_payloads["fig2"] = fig2_fields(case, section, runs, manifest)
    if "fig3" in wanted:
        print("[fig3] radial profiles", flush=True)
        fig_payloads["fig3"] = fig3_profiles(case, section, runs, manifest)
    if "fig4" in wanted:
        print("[fig4] budget-error bars", flush=True)
        fig_payloads["fig4"] = fig4_budget_errors(case, runs)
    if "fig5" in wanted:
        print("[fig5] gap status", flush=True)
        fig_payloads["fig5"] = fig5_status(runs)
    if "fig6" in wanted:
        print("[fig6] conservation residuals", flush=True)
        fig_payloads["fig6"] = fig6_residuals(case, section, runs)
    if "fig7" in wanted:
        print("[fig7] peak overpressure", flush=True)
        fig_payloads["fig7"] = fig7_peak_overpressure(case)

    shortcut = (
        Path(os.environ.get("APPDATA", ""))
        / "Microsoft/Windows/Start Menu/Programs/lsprepost4.11.lnk"
    )
    sim_status = {
        "ls_prepost_installed": LSPOST_PATH is not None,
        "ls_prepost_path": LSPOST_PATH,
        "ls_prepost_version": (
            "4.11.x" if LSPOST_PATH and "4.11" in LSPOST_PATH else "unknown"
        ),
        "ls_prepost_shortcut": str(shortcut) if shortcut.is_file() else None,
        "model_d3plot_source": "G:/50-500/50/d3plot",
        "model_d3plot_accessible": Path("G:/50-500/50/d3plot").is_file(),
        "local_copy_search": (
            "no local copy of R50_d3plot_v4.k, R50_meth2_tssfac02.k or the "
            "50-500 d3plot family was found on the local drives"
        ),
        "other_d3plot_not_used": "a different worktree (not used)",
        "figures_A_D": "pending_missing_model_d3plot",
        "existing_command_file": "lspost.cfile contains: openc d3plot \"-h\"",
        "verified_batch_export": False,
    }
    write_captions({})
    write_figure_index()
    write_readme(
        runs, inventory, fig_payloads.get("fig1"), fig_payloads.get("fig2"),
        fig_payloads.get("fig3"), fig_payloads.get("fig4"),
        fig_payloads.get("fig5"), fig_payloads.get("fig6"),
        fig_payloads.get("fig7"),
    )
    write_manifest(
        runs, inventory, fig_payloads, sim_status, code_fingerprint(ROOT),
        verification,
    )
    _write_json(TAB / "run_summary.json", {"inventory": inventory, "figures": fig_payloads})
    print(f"written: {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
