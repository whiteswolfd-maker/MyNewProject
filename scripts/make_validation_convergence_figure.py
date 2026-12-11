from __future__ import annotations

import json
import csv
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SKILL_ROOT = Path(
    "C:/Users/work/.codex/skills/scientific-visualization"
)
sys.path[:0] = [
    str(SKILL_ROOT / "scripts"),
    str(SKILL_ROOT / "assets"),
]

from figure_export import export_figure  # noqa: E402
from style_presets import style_context  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument(
    "--history",
    default=str(
        ROOT
        / "outputs/r50_direct_boundary_detached/final_paper_6600"
        / "validation_history.jsonl"
    ),
)
parser.add_argument(
    "--output-dir",
    default=str(
        ROOT / "outputs/paper_figures_20261210/final_validation"
    ),
)
parser.add_argument("--overwrite", action="store_true")
args = parser.parse_args()

history_path = Path(args.history)
output_path = Path(args.output_dir) / "convergence_final"

rows = []
for line in history_path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    record = json.loads(line)
    case = record["cases"][0]
    metrics = case["metrics"]
    contact = case["contact"]
    rows.append(
        {
            "loop": int(record["loop"]),
            "air_coverage": float(case["air"]["coverage"]),
            "rho_rmse": float(metrics["rho_rmse"]),
            "u_rmse": float(metrics["u_rmse"]),
            "p_rmse": float(metrics["p_rmse"]),
            "contact_rmse_mm": float(contact["violation_rmse_mm"]),
            "contact_mae_mm": float(contact["violation_mae_mm"]),
            "contact_p95_mm": float(contact["violation_p95_mm"]),
            "shock_rmse_fraction": float(metrics["shock_rmse_Rsep"]),
            "shock_max_fraction": float(metrics["shock_max_abs_Rsep"]),
        }
    )

rows = [
    row
    for row in rows
    if row["loop"] > 0
    and all(
        np.isfinite(row[key])
        for key in (
            "rho_rmse",
            "u_rmse",
            "p_rmse",
            "contact_rmse_mm",
            "contact_mae_mm",
            "contact_p95_mm",
            "shock_rmse_fraction",
            "shock_max_fraction",
        )
    )
]
rows.sort(key=lambda item: item["loop"])
loops = np.asarray([row["loop"] for row in rows], dtype=float)

output_path.parent.mkdir(parents=True, exist_ok=True)
data_path = output_path.parent / f"{output_path.name}_data.csv"
with data_path.open(
    "w" if args.overwrite else "x", encoding="utf-8", newline=""
) as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def values(key: str) -> np.ndarray:
    return np.asarray([row[key] for row in rows], dtype=float)


with style_context(
    "default",
    palette_name="okabe_ito_on_white",
):
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(7.0, 6.4),
        sharex=True,
        layout="constrained",
    )
    all_axes = np.asarray(axes).reshape(-1)
    series = [
        (
            [
                ("rho", values("rho_rmse"), "#0072B2", "-", "o"),
                ("u", values("u_rmse"), "#D55E00", "--", "s"),
                ("p", values("p_rmse"), "#009E73", "-.", "^"),
            ],
            "Normalized RMSE",
        ),
        (
            [
                ("RMSE", values("contact_rmse_mm"), "#0072B2", "-", "o"),
                ("MAE", values("contact_mae_mm"), "#D55E00", "--", "s"),
                ("P95", values("contact_p95_mm"), "#009E73", "-.", "^"),
            ],
            "Contact error (mm)",
        ),
        (
            [
                (
                    "RMSE",
                    100.0 * values("shock_rmse_fraction"),
                    "#0072B2",
                    "-",
                    "o",
                ),
                (
                    "Maximum",
                    100.0 * values("shock_max_fraction"),
                    "#D55E00",
                    "--",
                    "s",
                ),
            ],
            "Shock error (% $R_{sep}$)",
        ),
    ]
    for axis, (items, ylabel) in zip(all_axes, series):
        for label, y, color, linestyle, marker in items:
            axis.plot(
                loops,
                y,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markevery=max(1, len(loops) // 14),
                markersize=3.2,
                linewidth=1.35,
                label=label,
            )
        axis.set_yscale("log")
        axis.set_ylabel(ylabel)
        axis.grid(
            True,
            which="major",
            color="#D9D9D9",
            linestyle=":",
            linewidth=0.7,
        )
        axis.grid(
            True,
            which="minor",
            color="#EEEEEE",
            linestyle=":",
            linewidth=0.45,
        )
        axis.axvline(
            1000.0,
            color="#666666",
            linestyle=(0, (3, 2)),
            linewidth=0.9,
            alpha=0.8,
        )
        axis.legend(frameon=False, ncol=len(items), loc="upper right")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    for label, axis in zip("ABC", all_axes):
        axis.text(
            -0.095,
            1.04,
            label,
            transform=axis.transAxes,
            fontsize=11,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    all_axes[-1].set_xlabel("Training loop")
    all_axes[-1].set_xlim(max(0.0, loops.min() - 100.0), loops.max() + 100.0)

    report = export_figure(
        fig,
        output_path,
        formats=["pdf", "png", "svg"],
        dpi=600,
        bbox_inches=None,
        facecolor="white",
        overwrite=bool(args.overwrite),
        metadata={
            "Title": "Validation convergence of the three-network blast PINN",
        },
        provenance={
            "raw_data": (
                str(history_path.relative_to(ROOT))
                if history_path.is_relative_to(ROOT)
                else str(history_path)
            ),
            "accessible_data": (
                str(data_path.relative_to(ROOT))
                if data_path.is_relative_to(ROOT)
                else str(data_path)
            ),
            "transformations": [
                "validation metrics read directly",
                "no smoothing",
                "shock fractions multiplied by 100 for display only",
            ],
            "uncertainty": "none displayed; these are deterministic validation metrics",
            "missing_data": "non-finite points are rejected",
            "boundary_warmup_loops": 1000,
            "air_coverage_note": (
                "air field coverage is reported in JSON and is not plotted here"
            ),
        },
    )

print(json.dumps(report, indent=2))
