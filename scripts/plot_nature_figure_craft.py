"""Redraw real R50 results with the installed nature-figure-craft production skill.

The complete quantitative figures are built directly on exact 180 mm double-column
1:1 canvases with the skill's journal typography, panel alignment, PDF/SVG/PNG
exports and PDF/font auditing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import MaxNLocator


SCRIPT_DIR = Path(__file__).resolve().parent
NATURE_ASSET_DIR = Path.home() / ".agents" / "skills" / "nature-figure-production" / "assets"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(NATURE_ASSET_DIR))

import plot_field_reconstructions as base  # noqa: E402
from nature_style import (  # noqa: E402
    audit_figure,
    clean_axes,
    label_panels,
    new_figure,
    save_all,
    set_outdir,
)


ROW_NAMES = ("Density $\\rho$", "Velocity $u$", "Pressure $p$")
LOG_TICKS = {
    "rho": np.asarray([0.2, 0.5, 1.0, 2.0, 5.0]),
    "u": np.asarray([100.0, 500.0, 2000.0, 5000.0]),
    "p": np.asarray([0.1, 0.5, 2.0, 10.0, 20.0]),
}
LOG_LABELS = {
    "rho": r"Density (kg m$^{-3}$, log)",
    "u": r"Velocity (m s$^{-1}$, log)",
    "p": "Pressure (MPa, log)",
}
LINEAR_LABELS = {
    "rho": r"Density (kg m$^{-3}$)",
    "u": r"Velocity (m s$^{-1}$)",
    "p": "Pressure (MPa)",
}


def _field_norms(
    reference: dict[str, np.ndarray],
    fields_list: list[dict[str, np.ndarray]],
    *,
    logarithmic: bool,
    time_mask: np.ndarray | None = None,
) -> dict[str, Normalize]:
    norms: dict[str, Normalize] = {}
    for field in ("rho", "u", "p"):
        factor = 1.0e-6 if field == "p" else 1.0
        arrays = [reference[field], *[fields[field] for fields in fields_list]]
        if time_mask is not None:
            arrays = [array[time_mask] for array in arrays]
        values = np.concatenate([
            (array * factor)[np.isfinite(array * factor)].reshape(-1)
            for array in arrays
        ])
        if logarithmic:
            positive = values[values > 0.0]
            norms[field] = LogNorm(
                vmin=float(positive.min()),
                vmax=float(positive.max()),
                clip=True,
            )
        else:
            norms[field] = Normalize(
                vmin=float(values.min()), vmax=float(values.max()), clip=False
            )
    return norms


def _render(
    *,
    base_name: str,
    columns: list[dict[str, Any]],
    norms: dict[str, Normalize],
    t_us: np.ndarray,
    height_mm: float,
    bottom_xlabel: str,
    l2_enabled: bool,
    out_dir: Path,
    x_limits: tuple[float, float] = (90.0, 1310.0),
    y_limits: tuple[float, float] = (0.0, 1010.0),
) -> dict[str, Any]:
    """Render one complete 3-row field matrix at exact 180 mm width."""
    fig, spec = new_figure(
        "double",
        height_mm=height_mm,
        preset="journal",
        constrained=True,
        caption_words=120,
    )
    ncols = len(columns)
    grid = fig.add_gridspec(
        3,
        ncols + 1,
        width_ratios=(*([1.0] * ncols), 0.052),
        wspace=0.11,
        hspace=0.30,
    )
    axes = np.empty((3, ncols), dtype=object)
    cax = np.empty(3, dtype=object)
    for row in range(3):
        for col in range(ncols):
            axes[row, col] = fig.add_subplot(grid[row, col])
        cax[row] = fig.add_subplot(grid[row, ncols])

    # Leave a clean top band for column headers and small L2 annotations.
    layout = fig.get_layout_engine()
    if layout is not None:
        layout.set(h_pad=0.015, w_pad=0.02, rect=(0.0, 0.0, 1.0, 0.855))

    for row, field in enumerate(("rho", "u", "p")):
        norm = norms[field]
        factor = 1.0e-6 if field == "p" else 1.0
        mesh = None
        for col, column in enumerate(columns):
            ax = axes[row, col]
            values = column["fields"][field] * factor
            mesh = ax.pcolormesh(
                column["r"] * 1.0e3,
                t_us,
                values,
                shading="auto",
                cmap=base.PAPER_RAINBOW,
                norm=norm,
                rasterized=True,
            )
            ax.set_xlim(*x_limits)
            ax.set_ylim(*y_limits)
            clean_axes(ax, grid_axis=None, box=True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if col == 0:
                ax.set_ylabel(r"Time $t$ ($\mu$s)", fontsize=spec.tick)
            else:
                ax.tick_params(labelleft=False)
            if row == 2:
                ax.set_xlabel(bottom_xlabel, fontsize=spec.tick)
            if l2_enabled and col > 0:
                l2 = column["l2"][field]
                ax.text(
                    0.985,
                    1.018,
                    rf"$L_2$ = {l2:.2f}%",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=spec.tick,
                    color="#333333",
                )
        ticks = LOG_TICKS[field]
        if isinstance(norm, LogNorm):
            ticks = ticks[
                (ticks >= float(norm.vmin)) & (ticks <= float(norm.vmax))
            ]
            cb = fig.colorbar(mesh, cax=cax[row], ticks=ticks)
            cb.ax.set_yticklabels([f"{value:g}" for value in ticks])
            cb.set_label(LOG_LABELS[field], fontsize=spec.tick, labelpad=2.0)
        else:
            ticks = MaxNLocator(nbins=4).tick_values(
                float(norm.vmin), float(norm.vmax)
            )
            ticks = ticks[(ticks >= float(norm.vmin)) & (ticks <= float(norm.vmax))]
            cb = fig.colorbar(mesh, cax=cax[row], ticks=ticks)
            cb.ax.set_yticklabels([f"{value:g}" for value in ticks])
            cb.set_label(LINEAR_LABELS[field], fontsize=spec.tick, labelpad=2.0)
        cb.ax.tick_params(labelsize=spec.tick, length=2.0, width=0.5)
        cb.outline.set_linewidth(0.5)
        cb.outline.set_edgecolor("#555555")

    # Place headers after layout resolution so they align to each column center.
    fig.canvas.draw()
    for col, column in enumerate(columns):
        box = axes[0, col].get_position()
        fig.text(
            0.5 * (box.x0 + box.x1),
            box.y1 + 3.6 / spec.height_mm,
            column["label"],
            ha="center",
            va="bottom",
            fontsize=spec.tick,
            color="#222222",
        )

    # Nature-style bold lowercase panel letters, then row names in a separate
    # physical gutter immediately to their right.
    letters = label_panels(
        fig,
        [axes[0, 0], axes[1, 0], axes[2, 0]],
        letters=["a", "b", "c"],
        dy_mm=1.2,
        size=spec.letter,
    )
    for letter_text, row_name in zip(letters, ROW_NAMES):
        x_frac, y_frac = letter_text.get_position()
        fig.text(
            x_frac + 3.4 / spec.width_mm,
            y_frac,
            row_name,
            ha="left",
            va="bottom",
            fontsize=spec.tick,
            color="#222222",
        )

    set_outdir(str(out_dir))
    written = save_all(base_name, fig, spec=spec, formats=("pdf", "svg", "png"), audit=False)
    pdf_path = out_dir / "pdf" / f"{base_name}.pdf"
    report, violations = audit_figure(
        fig, spec=spec, pdf_path=pdf_path, verbose=True
    )
    if violations:
        raise RuntimeError(
            f"{base_name}: nature_style audit reported {violations} violations"
        )
    return {"written": written, "audit": report}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-archive", type=Path, required=True)
    parser.add_argument("--gap-archive", type=Path, required=True)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("outputs/fullframes/cache/r50_full.npz"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/pdf/nature_figure_craft"),
    )
    parser.add_argument("--nz", type=int, default=180)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cache_file = np.load(args.cache, allow_pickle=False)
    cache = {name: cache_file[name] for name in cache_file.files}
    case = base.load_case(args.cache, role="train")
    conditions = {item["key"]: item for item in base.CONDITIONS}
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
    t_grid = np.asarray(case.contact.times[frame_ids], dtype=np.float64)
    t_us = t_grid * 1.0e6
    r_ref = np.asarray(cache["contact_up"][frame_ids], dtype=np.float64)
    r_shock_cache = np.asarray(
        cache["shock_radius"][frame_ids], dtype=np.float64
    )
    r_shock_model, _ = case.shock_tensors(t_grid)
    r_shock_grid = np.minimum(
        r_shock_cache,
        np.asarray(r_shock_model, dtype=np.float64).reshape(-1),
    )
    zeta = (np.arange(int(args.nz), dtype=np.float64) + 0.5) / int(args.nz)

    needed = [
        ("A", "full"), ("B", "full"), ("C", "full"),
        ("D", "full"), ("D", "no_pde"), ("D", "ann"),
    ]
    loaded: dict[tuple[str, str], dict[str, Any]] = {}
    for key, mode in needed:
        condition = conditions[key]
        run_dir, _ = base._model_paths(
            args.main_archive, args.gap_archive, condition, mode
        )
        report_path, is_gap = base._report_path(
            args.main_archive, args.gap_archive, condition, mode
        )
        report = base._read_json(report_path)
        if is_gap:
            report = report["regions"]["full_test_evaluation_set"]
        l2 = {
            field: float(report["air"]["fields"][field]["relative_l2_percent"])
            for field in ("rho", "u", "p")
        }
        cnet, anet, payload = base._load_state(
            run_dir / "last.pt", run_dir / "expanded_config.yaml"
        )
        rc_pred = base._contact_radii(cnet, case, t_grid)
        loaded[(key, mode)] = {
            "anet": anet,
            "payload": payload,
            "rc": rc_pred,
            "l2": l2,
            "run_dir": run_dir,
            "report_path": report_path,
        }
        del cnet

    r_low = np.maximum.reduce(
        [r_ref, *[entry["rc"] for entry in loaded.values()]]
    )
    r_grid = r_low[:, None] + zeta[None, :] * (
        r_shock_grid[:, None] - r_low[:, None]
    )
    reference = base._warped_fields(cache, frame_ids, r_grid)
    models: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for key_mode, entry in loaded.items():
        models[key_mode] = base._evaluate_model(
            entry["anet"], case, t_grid, r_grid, entry["rc"]
        )

    reports: dict[str, Any] = {}

    # 1. Underwater-explosion paper analogue: early high-impact phase, local
    # linear scales, reference versus full PINN, two columns x three fields.
    t0_us = float(case.t0) * 1.0e6
    early = t_us <= t0_us + 25.0 + 1.0e-9
    early_norms = _field_norms(
        reference,
        [models[("A", "full")]],
        logarithmic=False,
        time_mask=early,
    )
    reports["underwater_early25us"] = _render(
        base_name="underwater_early25us",
        columns=[
            {"label": "ALE reference", "r": r_grid[early],
             "fields": {f: reference[f][early] for f in ("rho", "u", "p")}},
            {"label": "Full PINN", "r": r_grid[early],
             "fields": {f: models[("A", "full")][f][early] for f in ("rho", "u", "p")}},
        ],
        norms=early_norms,
        t_us=t_us[early],
        height_mm=132.0,
        bottom_xlabel=r"Radial position $r$ (mm)",
        l2_enabled=False,
        out_dir=args.output_dir,
        x_limits=(90.0, 240.0),
        y_limits=(float(t_us[early].min()) - 0.5, float(t_us[early].max()) + 0.5),
    )

    # 2. Missing-data paper analogue: one column per observation condition for
    # the same full PINN. Shared log scales per row expose the full r-t field.
    condition_fields = [models[(key, "full")] for key in ("A", "B", "C", "D")]
    condition_norms = _field_norms(
        reference, condition_fields, logarithmic=True
    )
    reports["missing_conditions"] = _render(
        base_name="missing_conditions_full_pinn",
        columns=[
            {"label": "ALE reference", "r": r_grid, "fields": reference},
            {"label": "A (100%)", "r": r_grid, "fields": models[("A", "full")]},
            {"label": "B (50%)", "r": r_grid, "fields": models[("B", "full")]},
            {"label": "C (10%)", "r": r_grid, "fields": models[("C", "full")]},
            {"label": "D (spatial gap)", "r": r_grid, "fields": models[("D", "full")]},
        ],
        norms=condition_norms,
        t_us=t_us,
        height_mm=92.0,
        bottom_xlabel=r"$r$ (mm)",
        l2_enabled=False,
        out_dir=args.output_dir,
    )

    # 3. Main missing-region model comparison: ALE reference, full PINN,
    # no-PDE ablation and ANN. No overlay lines are drawn on the fields.
    gap_models = {
        key: value for key, value in models.items() if key[0] == "D"
    }
    gap_norms = _field_norms(
        reference, list(gap_models.values()), logarithmic=True
    )
    gap_columns = [
        {"label": "ALE reference", "r": r_grid, "fields": reference},
        *[
            {
                "label": label,
                "r": r_grid,
                "fields": models[("D", mode)],
                "l2": loaded[("D", mode)]["l2"],
            }
            for mode, label in (
                ("full", "Full PINN"),
                ("no_pde", "PINN w/o PDE"),
                ("ann", "ANN"),
            )
        ],
    ]
    reports["gap_models"] = _render(
        base_name="missing_gap_model_comparison",
        columns=gap_columns,
        norms=gap_norms,
        t_us=t_us,
        height_mm=108.0,
        bottom_xlabel=r"Radial position $r$ (mm)",
        l2_enabled=True,
        out_dir=args.output_dir,
    )

    audit_path = args.output_dir / "nature_figure_craft_audit.json"
    audit_path.write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Audit report: {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
