"""Plot loss evolution of the full-data Full PINN with nature-figure-craft."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator


NATURE_ASSET_DIR = Path.home() / ".agents" / "skills" / "nature-figure-production" / "assets"
sys.path.insert(0, str(NATURE_ASSET_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_field_reconstructions as base  # noqa: E402
from nature_style import (  # noqa: E402
    audit_figure,
    clean_axes,
    label_panels,
    new_figure,
    save_all,
    set_outdir,
)


def _read_full_data_log(path: Path) -> dict[str, np.ndarray]:
    loops: list[int] = []
    total_loss: list[float] = []
    air_loss: list[float] = []
    contact_loss: list[float] = []
    data_loss: list[float] = []
    ic_loss: list[float] = []
    boundary_loss: list[float] = []
    pde_loss: list[float] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            loops.append(int(record["loop"]))
            total_loss.append(float(record["total_loss"]))
            air_loss.append(float(record["air_loss"]))
            contact_loss.append(float(record["contact_loss"]))
            parts = record["air_parts"]
            data_loss.append(float(
                float(parts.get("data_rho", 0.0))
                + float(parts.get("data_u", 0.0))
                + float(parts.get("data_p", 0.0))
            ))
            ic_loss.append(float(parts.get("ic", 0.0)))
            boundary_loss.append(float(
                float(parts.get("interface", 0.0))
                + float(parts.get("right", 0.0))
            ))
            pde_loss.append(float(
                float(parts.get("pde_mass_normalised", 0.0))
                + float(parts.get("pde_momentum_normalised", 0.0))
                + float(parts.get("pde_energy_normalised", 0.0))
            ))
    iteration = np.asarray(loops, dtype=np.float64) / 1000.0
    if not np.allclose(iteration, iteration[0] + np.arange(iteration.size) * 0.001):
        raise RuntimeError(f"unexpected iteration grid in {path}")
    return {
        "iteration": iteration,
        "total_loss": np.asarray(total_loss, dtype=np.float64),
        "air_loss": np.asarray(air_loss, dtype=np.float64),
        "contact_loss": np.asarray(contact_loss, dtype=np.float64),
        "air_data_loss": np.asarray(data_loss, dtype=np.float64),
        "air_ic_loss": np.asarray(ic_loss, dtype=np.float64),
        "air_boundary_loss": np.asarray(boundary_loss, dtype=np.float64),
        "air_pde_loss_normalised": np.asarray(pde_loss, dtype=np.float64),
    }


def _log_limits(series: list[np.ndarray]) -> tuple[float, float]:
    values = np.concatenate(series)
    positive = values[np.isfinite(values) & (values > 0.0)]
    return float(positive.min()) * 0.75, float(positive.max()) * 1.35


def _moving_mean(values: np.ndarray, window: int = 100) -> np.ndarray:
    """Centred moving mean with correct denominator at both boundaries."""
    kernel = np.ones(window, dtype=np.float64)
    numerator = np.convolve(values, kernel, mode="same")
    denominator = np.convolve(np.ones_like(values), kernel, mode="same")
    return numerator / denominator


def _plot_group(
    ax,
    history: dict[str, np.ndarray],
    specifications: list[tuple[str, str, str, str]],
    y_label: str,
) -> None:
    for field, label, color, style in specifications:
        values = _moving_mean(history[field], window=100)
        ax.plot(
            history["iteration"],
            values,
            color=color,
            linestyle=style,
            linewidth=1.05,
            label=label,
            solid_capstyle="round",
        )
    ax.set_yscale("log")
    ax.set_xlim(0.0, 6.6)
    ax.set_ylim(*_log_limits([
        _moving_mean(history[field], window=100)
        for field, *_ in specifications
    ]))
    ax.set_xticks([0.0, 2.0, 4.0, 6.0])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_xlabel(r"Training iteration ($\times10^3$)")
    ax.set_ylabel(y_label)
    clean_axes(ax, grid_axis="y", box=False)
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.8,
        borderaxespad=0.25,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-archive", type=Path, required=True)
    parser.add_argument("--gap-archive", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/pdf/nature_figure_craft"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    conditions = {item["key"]: item for item in base.CONDITIONS}
    run_dir, _ = base._model_paths(
        args.main_archive, args.gap_archive, conditions["A"], "full"
    )
    log_path = run_dir / "train_log.jsonl"
    history = _read_full_data_log(log_path)
    print(
        f"A/full (100% observations): {history['iteration'].size} records; "
        f"final total={history['total_loss'][-1]:.6g}, "
        f"air={history['air_loss'][-1]:.6g}, "
        f"contact={history['contact_loss'][-1]:.6g}"
    )

    fig, spec = new_figure(
        "double",
        height_mm=88.0,
        preset="journal",
        constrained=True,
        caption_words=90,
    )
    grid = fig.add_gridspec(1, 2, wspace=0.25)
    ax_total = fig.add_subplot(grid[0, 0])
    ax_parts = fig.add_subplot(grid[0, 1])
    layout = fig.get_layout_engine()
    if layout is not None:
        layout.set(h_pad=0.025, w_pad=0.03, rect=(0.0, 0.0, 1.0, 0.92))

    _plot_group(
        ax_total,
        history,
        [
            ("total_loss", "Total objective", "#222222", "-"),
            ("air_loss", "AirNet loss", "#3C5488", "--"),
            ("contact_loss", "ContactNet loss", "#E64B35", ":"),
        ],
        "Loss (dimensionless)",
    )
    ax_total.set_title(
        "Training objective (100-iteration mean)", loc="left", pad=4.0
    )

    _plot_group(
        ax_parts,
        history,
        [
            ("air_data_loss", "Air data (rho + u + p)", "#3C5488", "-"),
            ("air_ic_loss", "Air initial condition", "#E18727", "--"),
            ("air_boundary_loss", "Interface + right boundary", "#00A087", "-."),
            ("air_pde_loss_normalised", "Normalised PDE residual", "#8172B3", ":"),
        ],
        "Loss contribution (dimensionless)",
    )
    ax_parts.set_title(
        "AirNet loss components (100-iteration mean)", loc="left", pad=4.0
    )
    ax_parts.tick_params(labelleft=True)

    fig.canvas.draw()
    label_panels(
        fig,
        [ax_total, ax_parts],
        letters=["a", "b"],
        dy_mm=1.7,
        size=spec.letter,
    )

    set_outdir(str(args.output_dir))
    written = save_all(
        "training_loss_evolution_full_data_full_pinn",
        fig,
        spec=spec,
        formats=("pdf", "svg", "png"),
        audit=False,
    )
    pdf_path = (
        args.output_dir / "pdf" / "training_loss_evolution_full_data_full_pinn.pdf"
    )
    report, violations = audit_figure(
        fig, spec=spec, pdf_path=pdf_path, verbose=True
    )
    if violations:
        raise RuntimeError(f"nature_style audit reported {violations} violations")

    summary = {
        "figure": "training_loss_evolution_full_data_full_pinn",
        "model": "A/full: Full PINN trained with 100% air observations",
        "source_log": str(log_path),
        "records": int(history["iteration"].size),
        "canvas_mm": [spec.width_mm, spec.height_mm],
        "written": written,
        "final_values": {
            field: float(values[-1])
            for field, values in history.items()
            if field != "iteration"
        },
        "definitions": {
            "air_data_loss": "data_rho + data_u + data_p",
            "air_boundary_loss": "interface + right",
            "air_pde_loss_normalised": (
                "pde_mass_normalised + pde_momentum_normalised "
                "+ pde_energy_normalised"
            ),
            "smoothing": "centred moving mean, window=100 iterations",
        },
        "audit": report,
    }
    report_path = (
        args.output_dir / "training_loss_evolution_full_data_full_pinn_audit.json"
    )
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Audit report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
