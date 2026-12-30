"""Plot actual R50 reference/model r-t fields in the supplied four-panel style.

The script loads final checkpoints from the archived controlled experiment,
loads the original full-frame cache, evaluates the saved networks on a common
physical time sequence, and renders four figures:

* A: 100% air observations
* B: 50% air observations
* C: 10% air observations
* D: continuous spatial-gap observations, with the missing band outlined

No field values are synthesized.  Reference fields are interpolated from the
saved LS-DYNA cell data; model fields come from the saved final networks.
Relative-L2 labels are read from the archived final-epoch test reports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator

from spherical_blast_pinn.config import load_config
from spherical_blast_pinn.contact_air import cli
from spherical_blast_pinn.contact_air.data import load_case
from spherical_blast_pinn.contact_air.models import (
    closure_from_precursor,
    scales_from_precursor,
)


MODES = ("full", "no_pde", "ann")
MODE_LABELS = {
    "full": "完整 PINN",
    "no_pde": "无 PDE 约束模型",
    "ann": "ANN",
}
CONDITIONS = (
    {
        "key": "A",
        "budget": "100",
        "label": "100%",
        "title": "100% 空气观测条件下的流场重构",
        "file": "field_reconstruction_A_100pct",
        "gap": False,
    },
    {
        "key": "B",
        "budget": "050",
        "label": "50%",
        "title": "50% 空气观测条件下的流场重构",
        "file": "field_reconstruction_B_50pct",
        "gap": False,
    },
    {
        "key": "C",
        "budget": "010",
        "label": "10%",
        "title": "10% 空气观测条件下的流场重构",
        "file": "field_reconstruction_C_10pct",
        "gap": False,
    },
    {
        "key": "D",
        "budget": "100",
        "label": "D",
        "title": "连续空间缺测条件下的流场重构",
        "file": "field_reconstruction_D_gap",
        "gap": True,
    },
)
FIELDS = (
    ("rho", r"密度 $\rho$", r"$\rho$ (kg m$^{-3}$)", 1.0),
    ("u", r"速度 $u$", r"$u$ (m s$^{-1}$)", 1.0),
    ("p", r"压力 $p$", r"$p$ (MPa)", 1.0e-6),
)


# Same classical blue-cyan-green-yellow-red scale used in the two supplied
# underwater-explosion and incomplete-data paper figures.
PAPER_RAINBOW = plt.get_cmap("jet")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _model_paths(
    main_archive: Path, gap_archive: Path, condition: dict[str, Any], mode: str,
) -> tuple[Path, Path]:
    if condition["gap"]:
        identifier = f"gap_r50_full__{mode}__air100__seed20261212"
        root = gap_archive
    else:
        identifier = (
            f"r50_full__{mode}__air{condition['budget']}__seed20261212"
        )
        root = main_archive
    return root / "runs" / identifier, root


def _report_path(
    main_archive: Path, gap_archive: Path, condition: dict[str, Any], mode: str,
) -> tuple[Path, bool]:
    if condition["gap"]:
        identifier = f"gap_r50_full__{mode}__air100__seed20261212"
        return (
            gap_archive
            / "evaluations"
            / "final_epoch"
            / "gap"
            / f"{identifier}.json",
            True,
        )
    identifier = (
        f"r50_full__{mode}__air{condition['budget']}__seed20261212"
    )
    return (
        main_archive
        / "evaluations"
        / "final_epoch"
        / "test"
        / f"{identifier}.json",
        False,
    )


def _warped_fields(
    cache: dict[str, np.ndarray],
    frame_ids: np.ndarray,
    r_grid: np.ndarray,
) -> dict[str, np.ndarray]:
    """Interpolate original saved cell fields onto a physical ``(r, t)`` grid."""
    obs_frame = cache["obs_frame"]
    nt, nz = r_grid.shape
    fields = {
        "rho": np.full((nt, nz), np.nan, dtype=np.float64),
        "u": np.full((nt, nz), np.nan, dtype=np.float64),
        "p": np.full((nt, nz), np.nan, dtype=np.float64),
    }
    lookup = {
        int(frame): np.flatnonzero(obs_frame == frame)
        for frame in frame_ids
    }
    for row, frame in enumerate(frame_ids):
        indices = lookup[int(frame)]
        radius = np.asarray(cache["obs_radius"][indices], dtype=np.float64)
        order = np.argsort(radius, kind="stable")
        radius = radius[order]
        target = r_grid[row]
        for name, source, valid_name in (
            ("rho", "obs_density", "valid_density"),
            ("u", "obs_velocity", "valid_velocity"),
            ("p", "obs_pressure", "valid_pressure"),
        ):
            values = np.asarray(cache[source][indices], dtype=np.float64)[order]
            valid = np.asarray(cache[valid_name][indices], dtype=bool)[order]
            valid &= np.isfinite(radius) & np.isfinite(values)
            if np.count_nonzero(valid) >= 2:
                fields[name][row] = np.interp(
                    target,
                    radius[valid],
                    values[valid],
                    left=values[valid][0],
                    right=values[valid][-1],
                )
    return fields


def _load_state(path: Path, config_path: Path):
    config = load_config(config_path)
    section = cli._section(config)
    # Preserve the archived weights exactly and load them without invoking the
    # CLI's strict metadata comparison (older checkpoints include extra keys).
    cnet, anet = cli._networks(section)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cnet.load_state_dict(payload["contact_net"])
    anet.load_state_dict(payload["air_net"])
    cnet.eval()
    anet.eval()
    return cnet, anet, payload


def _contact_radii(
    cnet,
    case,
    t_grid: np.ndarray,
) -> np.ndarray:
    device = next(cnet.parameters()).device
    t_model = torch.as_tensor(
        t_grid.reshape(-1, 1), dtype=torch.float64, device=device
    )
    r0 = torch.full_like(t_model, float(case.charge_radius_m))
    rs_np, ds_np = case.shock_tensors(t_grid)
    rs = torch.as_tensor(
        rs_np, dtype=torch.float64, device=device
    ).reshape(-1, 1)
    ds = torch.as_tensor(
        ds_np, dtype=torch.float64, device=device
    ).reshape(-1, 1)
    like = torch.zeros((), dtype=torch.float64, device=device)
    closure = closure_from_precursor(case.precursor, like=like)
    with torch.enable_grad():
        contact = cnet(
            t_model, r0, rs, ds, closure,
            time_input=case.time_input, create_graph=False,
        )
    return contact.radius.detach().cpu().numpy().reshape(-1)


def _evaluate_model(
    anet,
    case,
    t_grid: np.ndarray,
    r_grid: np.ndarray,
    rc_pred: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate one saved model on the shared physical ``(r, t)`` grid.

    The reference and all model panels show the same physical points.  Each
    model's own predicted contact radius converts those physical radii to the
    normalized coordinate on which its AirNet was trained.
    """
    device = next(anet.parameters()).device
    nt, nz = r_grid.shape
    rs_np, _ = case.shock_tensors(t_grid)
    rs_np = np.asarray(rs_np, dtype=np.float64).reshape(-1)
    like = torch.zeros((), dtype=torch.float64, device=device)
    scales = scales_from_precursor(case.precursor, like=like)
    rc_value = rc_pred.reshape(-1, 1)
    rs_value = rs_np.reshape(-1, 1)
    # Map each common physical radius to the model's own normalized coordinate.
    zeta_model = (r_grid - rc_value) / (rs_value - rc_value)
    inside = (
        np.isfinite(zeta_model)
        & (zeta_model >= -1.0e-10)
        & (zeta_model <= 1.0 + 1.0e-10)
    )
    zeta_eval = np.clip(zeta_model, 0.0, 1.0)
    tt = np.repeat(t_grid[:, None], nz, axis=1)
    t_flat = torch.as_tensor(
        tt, dtype=torch.float64, device=device
    ).reshape(-1, 1)
    z_flat = torch.as_tensor(
        zeta_eval, dtype=torch.float64, device=device
    ).reshape(-1, 1)
    with torch.no_grad():
        air = anet(z_flat, t_flat, scales, time_input=case.time_input)
    values = {
        "rho": air.density.detach().cpu().numpy().reshape(nt, nz),
        "u": air.velocity.detach().cpu().numpy().reshape(nt, nz),
        "p": air.pressure.detach().cpu().numpy().reshape(nt, nz),
    }
    for value in values.values():
        value[~inside] = np.nan
    return values


def _plot_condition(
    condition: dict[str, Any],
    t_us: np.ndarray,
    reference: dict[str, Any],
    models: dict[str, dict[str, Any]],
    norms: dict[str, Normalize],
    shared_max: dict[str, float],
    output_dir: Path,
) -> Path:
    plt.rcParams.update({
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(15.4, 8.3), facecolor="white")
    grid = GridSpec(
        3, 5, figure=fig,
        width_ratios=(1.0, 1.0, 1.0, 1.0, 0.055),
        left=0.115, right=0.935, bottom=0.085, top=0.815,
        wspace=0.11, hspace=0.48,
    )
    axes = np.empty((3, 4), dtype=object)
    cax = np.empty(3, dtype=object)
    for row in range(3):
        for col in range(4):
            axes[row, col] = fig.add_subplot(grid[row, col])
        cax[row] = fig.add_subplot(grid[row, 4])

    fig.text(
        0.115, 0.965, condition["title"],
        ha="left", va="top", fontsize=11.5, fontweight="normal",
        color="#1f1f1f",
    )
    fig.text(
        0.115, 0.928,
        "条件重建：给定 ALE 激波轨迹 $R_s(t)$",
        ha="left", va="top", fontsize=8.4, color="#666666",
    )
    if condition["gap"]:
        fig.text(
            0.115, 0.900,
            "连续空间缺测条件；标注误差按完整固定测试集计算",
            ha="left", va="top", fontsize=7.8, color="#777777",
        )

    column_centers = []
    for col, label in enumerate(("ALE 参考", "完整 PINN", "无 PDE 约束模型", "ANN")):
        box = axes[0, col].get_position()
        column_centers.append(0.5 * (box.x0 + box.x1))
        fig.text(
            column_centers[-1],
            0.865 if not condition["gap"] else 0.845,
            label, ha="center", va="bottom",
            fontsize=9.5, color="#222222",
        )

    for row, (field, row_label, cb_label, factor) in enumerate(FIELDS):
        cells = [
            (reference["r"], reference["fields"][field] * factor),
            *[
                (
                    models[mode]["r"],
                    models[mode]["fields"][field] * factor,
                )
                for mode in MODES
            ],
        ]
        for col, (radial, values) in enumerate(cells):
            ax = axes[row, col]
            mesh = ax.pcolormesh(
                radial * 1e3,
                t_us,
                values,
                shading="auto",
                cmap=PAPER_RAINBOW,
                norm=norms[field],
                rasterized=True,
            )
            ax.set_xlim(90.0, 1310.0)
            ax.set_ylim(0.0, 1010.0)
            if col == 0:
                ax.set_ylabel(r"时间 $t$ ($\mu$s)", fontsize=8.3)
            else:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
            if row == 2:
                ax.set_xlabel(r"位置 $r$ (mm)", fontsize=8.3)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.tick_params(labelsize=7.4, color="#888888", labelcolor="#4f4f4f")
            for spine in ax.spines.values():
                spine.set_color("#888888")
                spine.set_linewidth(0.55)
            if col > 0:
                mode = MODES[col - 1]
                l2 = models[mode]["l2"][field]
                prefix = r"$L_2$（全域）" if condition["gap"] else r"$L_2$"
                ax.text(
                    0.5, 1.045, f"{prefix} = {l2:.2f}%",
                    transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=7.8, color="#555555",
                )
        box = axes[row, 0].get_position()
        fig.text(
            0.018, 0.5 * (box.y0 + box.y1),
            f"({'abc'[row]}) {row_label}",
            ha="left", va="center", fontsize=9.5, color="#222222",
        )

        if isinstance(norms[field], LogNorm):
            norm = norms[field]
            tick_candidates = np.asarray({
                "rho": [0.2, 0.5, 1.0, 2.0, 5.0],
                "u": [100.0, 500.0, 1000.0, 2000.0, 5000.0],
                "p": [0.1, 0.5, 2.0, 10.0, 20.0],
            }[field])
            ticks = tick_candidates[
                (tick_candidates >= float(norm.vmin))
                & (tick_candidates <= float(norm.vmax))
            ]
            cb = fig.colorbar(mesh, cax=cax[row], ticks=ticks)
            cb.ax.set_yticklabels([f"{value:g}" for value in ticks])
            cb.set_label(
                {
                    "rho": "密度 $\\rho$ (kg m$^{-3}$，对数色标)",
                    "u": "速度 $u$ (m s$^{-1}$，对数色标)",
                    "p": "压力 $p$ (MPa，对数色标)",
                }[field],
                fontsize=8.2,
                labelpad=8,
            )
        else:
            cb = fig.colorbar(
                mesh, cax=cax[row], extend="max",
                ticks=MaxNLocator(nbins=6).tick_values(
                    0.0, shared_max[field]
                ),
            )
            cb.set_label(cb_label, fontsize=8.2, labelpad=8)
        cb.ax.tick_params(labelsize=7.4)
        cb.outline.set_linewidth(0.55)
        cb.outline.set_edgecolor("#777777")

    png = output_dir / f"{condition['file']}.png"
    pdf = output_dir / f"{condition['file']}.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    return png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-archive", type=Path, required=True)
    parser.add_argument("--gap-archive", type=Path, required=True)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("outputs/fullframes/cache/r50_full.npz"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output/pdf"))
    parser.add_argument("--nz", type=int, default=146)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_file = np.load(args.cache, allow_pickle=False)
    cache = {name: cache_file[name] for name in cache_file.files}
    case = load_case(args.cache, role="train")
    frame_ids = np.asarray([
        frame
        for frame in np.unique(cache["obs_frame"])
        if (
            float(case.contact.times[frame]) >= float(case.t0) - 1.0e-15
            and float(case.contact.times[frame]) <= float(case.t_end) + 1.0e-15
            and bool(cache["shock_valid"][frame])
            and np.isfinite(float(cache["shock_radius"][frame]))
        )
    ], dtype=np.int64)
    # Cell-centred normalized coordinates.  Exact zeta=1 is a shock
    # discontinuity and is not an evaluable interior test point; including the
    # endpoint in a dense interpolation creates an artificial colour jump.
    zeta = (np.arange(int(args.nz), dtype=np.float64) + 0.5) / int(args.nz)
    t_grid = np.asarray(case.contact.times[frame_ids], dtype=np.float64)
    t_us = t_grid * 1.0e6
    r_ref = np.asarray(cache["contact_up"][frame_ids], dtype=np.float64)
    r_shock_cache = np.asarray(
        cache["shock_radius"][frame_ids], dtype=np.float64
    )
    r_shock_model, _ = case.shock_tensors(t_grid)
    r_shock_model = np.asarray(r_shock_model, dtype=np.float64).reshape(-1)
    # The cached shock radius and the analytic trajectory used by the networks
    # can differ by a tiny floating-point amount at a frame.  Use their
    # intersection as the plotting ceiling so no panel is silently clipped.
    r_shock_grid = np.minimum(r_shock_cache, r_shock_model)

    all_data: dict[str, dict[str, Any]] = {}
    all_references: dict[str, dict[str, Any]] = {}
    for condition in CONDITIONS:
        model_data: dict[str, Any] = {}
        pending: dict[str, dict[str, Any]] = {}
        print(f"Evaluating condition {condition['key']} ({condition['label']})")
        for mode in MODES:
            run_dir, report_root = _model_paths(
                args.main_archive, args.gap_archive, condition, mode
            )
            report_path, is_gap = _report_path(
                args.main_archive, args.gap_archive, condition, mode
            )
            report = _read_json(report_path)
            if is_gap:
                report = report["regions"]["full_test_evaluation_set"]
            l2 = {
                name: float(report["air"]["fields"][name]["relative_l2_percent"])
                for name, *_ in FIELDS
            }
            cnet, anet, payload = _load_state(
                run_dir / "last.pt", run_dir / "expanded_config.yaml"
            )
            pending[mode] = {
                "anet": anet,
                "payload": payload,
                "rc_pred": _contact_radii(cnet, case, t_grid),
                "run_dir": run_dir,
                "report_path": report_path,
                "l2": l2,
            }
            del cnet

        # Plot every panel on the intersection of the reference air support
        # and the three model domains.  This removes artificial white slivers
        # while guaranteeing that identical screen positions are identical
        # physical (r, t) points in all four columns.
        r_low = np.maximum.reduce(
            [r_ref, *[pending[mode]["rc_pred"] for mode in MODES]]
        )
        r_grid = r_low[:, None] + zeta[None, :] * (
            r_shock_grid[:, None] - r_low[:, None]
        )
        ref_fields = _warped_fields(cache, frame_ids, r_grid)
        all_references[condition["key"]] = {
            "r": r_grid,
            "fields": ref_fields,
            "common_r_low_range_mm": [
                float(np.min(r_low) * 1e3),
                float(np.max(r_low) * 1e3),
            ],
        }

        for mode in MODES:
            entry = pending[mode]
            values = _evaluate_model(
                entry["anet"], case, t_grid, r_grid, entry["rc_pred"]
            )
            model_data[mode] = {
                "r": r_grid,
                "fields": values,
                "l2": entry["l2"],
                "contact_radius_m": entry["rc_pred"],
                "checkpoint": str(entry["run_dir"] / "last.pt"),
                "checkpoint_loop": int(entry["payload"].get("loop", -1)),
                "checkpoint_sha256": _sha256(entry["run_dir"] / "last.pt"),
                "report": str(entry["report_path"]),
            }
            print(
                f"  {mode:6s}: rho={entry['l2']['rho']:.3f}% "
                f"u={entry['l2']['u']:.3f}% p={entry['l2']['p']:.3f}%"
            )
        del pending
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        all_data[condition["key"]] = model_data

    # Each of the four experiment figures gets its own display range.  Density
    # and velocity use the 99.5 percentile upper bound; pressure uses its own
    # positive logarithmic range so the late low-pressure field is not hidden.
    # Exact ranges are recorded in the provenance sidecar.
    conversion = {name: factor for name, _, _, factor in FIELDS}
    condition_ranges: dict[str, dict[str, dict[str, float | str]]] = {}
    condition_norms: dict[str, dict[str, Normalize]] = {}
    condition_max: dict[str, dict[str, float]] = {}
    for condition in CONDITIONS:
        key = condition["key"]
        ranges: dict[str, dict[str, float | str]] = {}
        norms: dict[str, Normalize] = {}
        shared_max: dict[str, float] = {}
        for field, *_ in FIELDS:
            samples = [
                all_references[key]["fields"][field] * conversion[field],
                *[
                    mode_data["fields"][field] * conversion[field]
                    for mode_data in all_data[key].values()
                ],
            ]
            finite = np.concatenate([
                a[np.isfinite(a)].ravel() for a in samples
            ])
            positive = finite[finite > 0.0]
            vmin = float(np.min(positive))
            vmax = float(np.max(positive))
            ranges[field] = {
                "actual_min": float(np.min(finite)),
                "actual_max": float(np.max(finite)),
                "display_vmin": vmin,
                "display_vmax": vmax,
                "normalization": "log10",
            }
            shared_max[field] = vmax
            norms[field] = LogNorm(vmin=vmin, vmax=vmax, clip=True)
        condition_ranges[key] = ranges
        condition_norms[key] = norms
        condition_max[key] = shared_max

    outputs = []
    for condition in CONDITIONS:
        key = condition["key"]
        outputs.append(
            str(
                _plot_condition(
                    condition,
                    t_us,
                    all_references[key],
                    all_data[key],
                    condition_norms[key],
                    condition_max[key],
                    args.output_dir,
                )
            )
        )

    metadata = {
        "source": "archived actual checkpoints, final-epoch reports and r50 cache",
        "data_facts": {
            "n_time_frames": int(frame_ids.size),
            "n_zeta": int(zeta.size),
            "time_range_us": [float(t_us.min()), float(t_us.max())],
            "cache": str(args.cache),
            "cache_sha256": _sha256(args.cache),
            "grid_rule": (
                "all panels in a condition share the physical grid "
                "r=R_low(t)+zeta_cell*(Rs(t)-R_low(t)), where R_low is the "
                "pointwise maximum of the reference contact_up and the three "
                "model-predicted Rc(t); each model maps r back with "
                "zeta_model=(r-Rc_model(t))/(Rs(t)-Rc_model(t))"
            ),
            "zeta_rule": "cell-centred zeta=(k+0.5)/nz; exact shock endpoint excluded",
        },
        "display_ranges_by_condition": condition_ranges,
        "conditions": {},
    }
    for condition in CONDITIONS:
        key = condition["key"]
        metadata["conditions"][key] = {
            "title": condition["title"],
            "common_r_low_range_mm": all_references[key][
                "common_r_low_range_mm"
            ],
            "models": {
                mode: {
                    "checkpoint": all_data[key][mode]["checkpoint"],
                    "checkpoint_loop": all_data[key][mode]["checkpoint_loop"],
                    "checkpoint_sha256": all_data[key][mode]["checkpoint_sha256"],
                    "report": all_data[key][mode]["report"],
                    "l2_percent": all_data[key][mode]["l2"],
                }
                for mode in MODES
            },
        }
    (args.output_dir / "field_reconstruction_provenance.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("written:")
    for path in outputs:
        print(f"  {path}")
    print(f"  {args.output_dir / 'field_reconstruction_provenance.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
