"""Paper-style R50 result figures using the archived real models and fields.

Two visual grammars are reproduced:

* Underwater-explosion paper (Xing et al.): CFD/reference versus PINN r-t
  fields for rho, u and p during the high-impact early phase, with one
  independent colour scale per row.
* Sparse/incomplete-data paper (Xu et al.): benchmark plus several observation
  or missing-data conditions, with a separate sequential colour scale per
  field.

All fields are evaluated from the real archived checkpoints and original cache.
Pressure is positive over three decades; full-duration panels therefore use an
explicitly labelled logarithmic colour scale instead of a linear scale that
would hide the low-pressure late-time field.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator

import plot_field_reconstructions as base


MODEL_LABELS = {
    "full": "完整 PINN",
    "no_pde": "无 PDE 约束模型",
    "ann": "ANN",
}
LOG_TICKS = {
    "rho": np.asarray([0.2, 0.5, 1.0, 2.0, 5.0]),
    "u": np.asarray([100.0, 500.0, 1000.0, 2000.0, 5000.0]),
    "p": np.asarray([0.1, 0.5, 2.0, 10.0, 20.0]),
}
LOG_LABELS = {
    "rho": r"$\rho$ (kg m$^{-3}$，对数色标)",
    "u": r"$u$ (m s$^{-1}$，对数色标)",
    "p": "压力 $p$ (MPa，对数色标)",
}


def _log_ticks(field: str, norm: LogNorm) -> np.ndarray:
    candidates = LOG_TICKS[field]
    return candidates[
        (candidates >= float(norm.vmin)) & (candidates <= float(norm.vmax))
    ]


def _draw_grid(
    *,
    output_stem: Path,
    title: str,
    subtitle: str,
    t_us: np.ndarray,
    columns: list[dict[str, Any]],
    norms: dict[str, Normalize],
    row_labels: tuple[str, str, str],
    figsize: tuple[float, float],
    layout: dict[str, float],
    convert_pressure: bool,
    top_notes: dict[int, dict[str, str]] | None = None,
) -> None:
    plt.rcParams.update({
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    ncols = len(columns)
    fig = plt.figure(figsize=figsize, facecolor="white")
    grid = GridSpec(
        3, ncols + 1, figure=fig,
        width_ratios=(*([1.0] * ncols), 0.048),
        left=layout["left"], right=layout["right"],
        bottom=layout["bottom"], top=layout["top"],
        wspace=layout["wspace"], hspace=layout["hspace"],
    )
    axes = np.empty((3, ncols), dtype=object)
    cax = np.empty(3, dtype=object)
    for row in range(3):
        for col in range(ncols):
            axes[row, col] = fig.add_subplot(grid[row, col])
        cax[row] = fig.add_subplot(grid[row, ncols])

    fig.text(
        layout["left"], 0.972, title, ha="left", va="top",
        fontsize=11.5, fontweight="normal", color="#1f1f1f",
    )
    fig.text(
        layout["left"], 0.938, subtitle, ha="left", va="top",
        fontsize=8.0, color="#666666",
    )
    for col, column in enumerate(columns):
        box = axes[0, col].get_position()
        fig.text(
            0.5 * (box.x0 + box.x1), 0.875, column["label"],
            ha="center", va="bottom", fontsize=9.5, color="#222222",
        )

    rows = (
        ("rho", row_labels[0], r"$\rho$ (kg m$^{-3}$)", 1.0),
        ("u", row_labels[1], r"$u$ (m s$^{-1}$)", 1.0),
        ("p", row_labels[2], r"$p$ (MPa)", 1.0e-6),
    )
    for row, (field, row_label, color_label, factor) in enumerate(rows):
        norm = norms[field]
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
            if col == 0:
                ax.set_ylabel(r"时间 $t$ ($\mu$s)", fontsize=8.3)
            else:
                ax.tick_params(labelleft=False)
            if row == 2:
                ax.set_xlabel(r"位置 $r$ (mm)", fontsize=8.3)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.tick_params(labelsize=7.4, color="#888888", labelcolor="#4f4f4f")
            for spine in ax.spines.values():
                spine.set_color("#888888")
                spine.set_linewidth(0.55)

            if top_notes and col in top_notes and field in top_notes[col]:
                ax.text(
                    0.5, 1.035, top_notes[col][field],
                    transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=7.8, color="#555555",
                )

        box = axes[row, 0].get_position()
        fig.text(
            layout["row_label_x"], 0.5 * (box.y0 + box.y1),
            f"({'abc'[row]}) {row_label}",
            ha="left", va="center", fontsize=9.5, color="#222222",
        )
        if isinstance(norm, LogNorm):
            ticks = _log_ticks(field, norm)
            cb = fig.colorbar(mesh, cax=cax[row], ticks=ticks)
            cb.ax.set_yticklabels([f"{value:g}" for value in ticks])
            cb.set_label(LOG_LABELS[field], fontsize=8.2, labelpad=7)
        else:
            extend = str(layout.get("extend", "neither"))
            ticks = MaxNLocator(nbins=6).tick_values(
                0.0, float(norm.vmax)
            )
            ticks = ticks[(ticks >= float(norm.vmin)) & (ticks <= float(norm.vmax))]
            cb = fig.colorbar(
                mesh, cax=cax[row], ticks=ticks, extend=extend
            )
            cb.set_label(color_label, fontsize=8.2, labelpad=7)
        cb.ax.tick_params(labelsize=7.4)
        cb.outline.set_edgecolor("#777777")
        cb.outline.set_linewidth(0.5)

    fig.savefig(output_stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(output_stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def _global_norms(
    reference: dict[str, np.ndarray],
    models: dict[tuple[str, str], dict[str, np.ndarray]],
) -> tuple[dict[str, Normalize], dict[str, dict[str, float]]]:
    norms: dict[str, Normalize] = {}
    metadata: dict[str, dict[str, float | str]] = {}
    all_arrays: dict[str, list[np.ndarray]] = {"rho": [], "u": [], "p": []}
    for fields in [reference, *models.values()]:
        for field in all_arrays:
            factor = 1.0e-6 if field == "p" else 1.0
            all_arrays[field].append(fields[field] * factor)
    for field in ("rho", "u", "p"):
        finite = np.concatenate([
            value[np.isfinite(value)].reshape(-1) for value in all_arrays[field]
        ])
        positive = finite[finite > 0.0]
        vmin = float(np.min(positive))
        vmax = float(np.max(positive))
        norms[field] = LogNorm(vmin=vmin, vmax=vmax, clip=True)
        metadata[field] = {
            "normalization": "log10",
            "actual_min": float(np.min(finite)),
            "actual_max": float(np.max(finite)),
            "display_vmin": vmin,
            "display_vmax": vmax,
        }
    return norms, metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-archive", type=Path, required=True)
    parser.add_argument("--gap-archive", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path,
        default=Path("outputs/fullframes/cache/r50_full.npz"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("output/pdf/paper_style"),
    )
    parser.add_argument("--nz", type=int, default=180)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cache_file = np.load(args.cache, allow_pickle=False)
    cache = {name: cache_file[name] for name in cache_file.files}
    case = base.load_case(args.cache, role="train")
    conditions = {item["key"]: item for item in base.CONDITIONS}
    frame_ids = np.asarray([
        frame for frame in np.unique(cache["obs_frame"])
        if (
            float(case.contact.times[frame]) >= float(case.t0) - 1.0e-15
            and float(case.contact.times[frame]) <= float(case.t_end) + 1.0e-15
            and bool(cache["shock_valid"][frame])
            and np.isfinite(float(cache["shock_radius"][frame]))
        )
    ], dtype=np.int64)
    t_grid = np.asarray(case.contact.times[frame_ids], dtype=np.float64)
    t_us = t_grid * 1.0e6
    zeta = (np.arange(int(args.nz), dtype=np.float64) + 0.5) / int(args.nz)
    r_ref = np.asarray(cache["contact_up"][frame_ids], dtype=np.float64)
    r_shock_cache = np.asarray(
        cache["shock_radius"][frame_ids], dtype=np.float64
    )
    r_shock_model, _ = case.shock_tensors(t_grid)
    r_shock_grid = np.minimum(
        r_shock_cache,
        np.asarray(r_shock_model, dtype=np.float64).reshape(-1),
    )

    needed = [
        ("A", "full"), ("B", "full"), ("C", "full"),
        ("D", "full"), ("D", "no_pde"), ("D", "ann"),
    ]
    loaded: dict[tuple[str, str], dict[str, Any]] = {}
    print("Loading real archived checkpoints")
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
            name: float(report["air"]["fields"][name]["relative_l2_percent"])
            for name in ("rho", "u", "p")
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
        print(f"  {key}/{mode}: L2 rho/u/p = {l2}")

    r_low = np.maximum.reduce(
        [r_ref, *[entry["rc"] for entry in loaded.values()]]
    )
    r_grid = r_low[:, None] + zeta[None, :] * (
        r_shock_grid[:, None] - r_low[:, None]
    )
    reference = base._warped_fields(cache, frame_ids, r_grid)
    models: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    print("Evaluating fields on the common physical (r,t) grid")
    for key_mode, entry in loaded.items():
        models[key_mode] = base._evaluate_model(
            entry["anet"], case, t_grid, r_grid, entry["rc"]
        )

    # Full-duration style.
    global_norms, norm_metadata = _global_norms(reference, models)
    gap_models = {
        key: value for key, value in models.items() if key[0] == "D"
    }
    gap_norms, gap_norm_metadata = _global_norms(reference, gap_models)
    full_layout = {
        "left": 0.055, "right": 0.955, "bottom": 0.09, "top": 0.825,
        "wspace": 0.13, "hspace": 0.40, "row_label_x": 0.006,
        "extend": "max",
    }
    condition_columns = [
        {
            "label": "ALE 参考", "r": r_grid, "fields": reference,
        },
        {
            "label": "A：100% 观测 · 完整 PINN",
            "r": r_grid, "fields": models[("A", "full")],
        },
        {
            "label": "B：50% 观测 · 完整 PINN",
            "r": r_grid, "fields": models[("B", "full")],
        },
        {
            "label": "C：10% 观测 · 完整 PINN",
            "r": r_grid, "fields": models[("C", "full")],
        },
        {
            "label": "D：连续空间缺测 · 完整 PINN",
            "r": r_grid, "fields": models[("D", "full")],
        },
    ]
    print("Drawing missing-data style condition comparison")
    _draw_grid(
        output_stem=args.output_dir / "missing_style_conditions_full_pinn",
        title="不同观测与缺测条件下的流场重构（完整 PINN）",
        subtitle="全时段 $t_0$–1000 μs；每行独立色标，三场均采用对数色标并保留真实物理单位刻度",
        t_us=t_us,
        columns=condition_columns,
        norms=global_norms,
        row_labels=("密度 $\\rho$", "速度 $u$", "压力 $p$"),
        figsize=(18.8, 8.4),
        layout=full_layout,
        convert_pressure=True,
    )

    gap_columns = [
        {
            "label": "ALE 参考", "r": r_grid, "fields": reference,
        },
        *[
            {
                "label": MODEL_LABELS[mode],
                "r": r_grid,
                "fields": models[("D", mode)],
            }
            for mode in ("full", "no_pde", "ann")
        ],
    ]
    gap_notes: dict[int, dict[str, str]] = {}
    for col, mode in enumerate(("full", "no_pde", "ann"), start=1):
        l2 = loaded[("D", mode)]["l2"]
        gap_notes[col] = {
            field: rf"$L_2$（全域）= {l2[field]:.2f}%"
            for field in ("rho", "u", "p")
        }
    print("Drawing missing-data style D-gap model comparison")
    _draw_grid(
        output_stem=args.output_dir / "missing_style_gap_model_comparison",
        title="连续空间缺测 D：三种模型重构对比",
        subtitle="全时段连续空间缺测 D；三场采用真实物理单位对数色标",
        t_us=t_us,
        columns=gap_columns,
        norms=gap_norms,
        row_labels=("密度 $\\rho$", "速度 $u$", "压力 $p$"),
        figsize=(15.8, 8.4),
        layout={
            "left": 0.115, "right": 0.946, "bottom": 0.09, "top": 0.82,
            "wspace": 0.11, "hspace": 0.44, "row_label_x": 0.018,
            "extend": "max",
        },
        convert_pressure=True,
        top_notes=gap_notes,
    )

    # Underwater-paper style: early high-impact phase, independent linear
    # colour scale per row, reference versus PINN only.
    t0_us = float(case.t0) * 1.0e6
    early = t_us <= t0_us + 25.0 + 1.0e-9
    t_early = t_us[early]
    early_columns = [
        {
            "label": "ALE 参考",
            "r": r_grid[early],
            "fields": {
                field: reference[field][early] for field in ("rho", "u", "p")
            },
        },
        {
            "label": "完整 PINN（A 组 100% 观测）",
            "r": r_grid[early],
            "fields": {
                field: models[("A", "full")][field][early]
                for field in ("rho", "u", "p")
            },
        },
    ]
    early_norms: dict[str, Normalize] = {}
    for field in ("rho", "u", "p"):
        factor = 1.0e-6 if field == "p" else 1.0
        values = np.concatenate([
            (column["fields"][field] * factor).reshape(-1)
            for column in early_columns
        ])
        values = values[np.isfinite(values)]
        early_norms[field] = Normalize(
            vmin=float(np.min(values)), vmax=float(np.max(values)), clip=False
        )
    print("Drawing underwater-paper style early high-impact comparison")
    _draw_grid(
        output_stem=args.output_dir / "underwater_style_full_pinn_early25us",
        title="早期高冲击阶段：ALE 参考与完整 PINN 密度/速度/压力重构",
        subtitle=(
            f"早期窗口 ${t0_us:.3f}$–${t0_us + 25.0:.3f}$ μs"
            "（自激波到达装药表面起 25 μs）；三行分别使用线性色标"
        ),
        t_us=t_early,
        columns=early_columns,
        norms=early_norms,
        row_labels=("密度 $\\rho$", "速度 $u$", "压力 $p$"),
        figsize=(11.0, 8.6),
        layout={
            "left": 0.145, "right": 0.935, "bottom": 0.095, "top": 0.815,
            "wspace": 0.13, "hspace": 0.37, "row_label_x": 0.016,
            "extend": "neither",
        },
        convert_pressure=True,
        top_notes=None,
    )

    print("written:")
    for name in (
        "underwater_style_full_pinn_early25us",
        "missing_style_conditions_full_pinn",
        "missing_style_gap_model_comparison",
    ):
        print(f"  {args.output_dir / (name + '.png')}")
        print(f"  {args.output_dir / (name + '.pdf')}")
    print("display ranges:", norm_metadata)
    print("D-gap display ranges:", gap_norm_metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
