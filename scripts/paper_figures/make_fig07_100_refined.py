#!/usr/bin/env python
"""Refined paper-style Figures 7--9.

The scientific content and colour limits match make_fig07_10_flow.py:
ALE reference, full PINN, no-PDE ablation, and ordinary network under the
same conditional Rs(t) reconstruction task.  This variant only improves the
layout, typography, spacing, and colour-raster rendering.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs/paper_figures_20261210/data"
OUT = ROOT / "outputs/paper_figures_20261210/figures"

FIELDS = (
    ("rho", "(a)  密度 $\\rho$", "$\\rho$ (kg m$^{-3}$)", 0.0),
    ("u", "(b)  速度 $u$", "$u$ (m s$^{-1}$)", 0.0),
    ("p", "(c)  压力 $p$", "$p$ (MPa)", 0.0),
)
COLUMNS = (
    ("ref", "ALE 参考"),
    ("full", "完整 PINN"),
    ("no_pde", "无 PDE 约束模型"),
    ("data_only", "普通网络"),
)
BUDGETS = (
    {
        "prefix": "0.50",
        "name": "图8_流场_50_精修版",
        "title": "50% 空气观测条件下的流场重构",
        "l2": {
            "rho": {"full": 7.87, "no_pde": 8.22, "data_only": 8.51},
            "u": {"full": 7.94, "no_pde": 6.92, "data_only": 8.71},
            "p": {"full": 6.11, "no_pde": 6.97, "data_only": 7.12},
        },
    },
    {
        "prefix": "0.10",
        "name": "图9_流场_10_精修版",
        "title": "10% 空气观测条件下的流场重构",
        "l2": {
            "rho": {"full": 9.83, "no_pde": 10.57, "data_only": 11.31},
            "u": {"full": 7.83, "no_pde": 6.99, "data_only": 9.11},
            "p": {"full": 7.06, "no_pde": 8.36, "data_only": 9.31},
        },
    },
)

LEFT = 0.125
PANEL_WIDTH = 0.160
H_GAP = 0.020
PANEL_HEIGHT = 0.205
ROW_BOTTOMS = (0.650, 0.365, 0.080)
CBAR_X = 0.846
GRAY = "#666666"
LIGHT_GRAY = "#A3A3A3"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Arial",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "font.size": 8.0,
            "axes.labelsize": 8.8,
            "axes.titlesize": 9.5,
            "axes.linewidth": 0.65,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _load():
    data = np.load(DATA / "flow_data.npz")
    return data


def _field_scale(data, field: str) -> tuple[float, float, float]:
    arrays = [np.asarray(data[f"ref_{field}"], dtype=float)]
    for budget in ("1.00", "0.50", "0.10"):
        for mode in ("data_only", "no_pde", "full"):
            arrays.append(
                np.asarray(data[f"{budget}_{mode}_{field}"], dtype=float)
            )
    for mode in ("data_only", "no_pde", "full"):
        arrays.append(np.asarray(data[f"gap_{mode}_{field}"], dtype=float))
    values = np.concatenate([a[np.isfinite(a)].ravel() for a in arrays])
    if field == "p":
        values = values / 1.0e6
    low, high = np.percentile(values, [5.0, 95.0])
    return float(low), float(high), float(np.max(values))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _panel_values(data, key: str, field: str, radius):
    source_key = "ref" if key == "ref" else key
    values = np.asarray(data[f"{source_key}_{field}"], dtype=float)
    if field == "p":
        values = values / 1.0e6

    # Preserve the display mask used by the original Figure 7 script.
    ale_lo = np.asarray(data["ale_rc"])[:, None] * 1000.0
    ale_hi = np.asarray(data["ale_rs"])[:, None] * 1000.0
    inner = ale_lo + 0.03 * (ale_hi - ale_lo)
    outer = ale_hi - 0.03 * (ale_hi - ale_lo)
    return np.where(
        (radius[None, :] < inner) | (radius[None, :] > outer),
        np.nan,
        values,
    )


def _render_budget(data, scales, spec: dict) -> None:
    name = spec["name"]
    times = np.asarray(data["times"], dtype=float) * 1e6
    radius = np.asarray(data["r_grid"], dtype=float) * 1000.0

    fig = plt.figure(figsize=(14.6, 8.2))
    fig.text(
        0.5,
        0.979,
        spec["title"],
        ha="center",
        va="top",
        fontsize=12.5,
        color="#161616",
    )
    fig.text(
        0.5,
        0.950,
        "条件重建：给定 ALE 激波轨迹 $R_s(t)$",
        ha="center",
        va="top",
        fontsize=8.8,
        color="#555555",
    )

    for col, (_, title) in enumerate(COLUMNS):
        x0 = LEFT + col * (PANEL_WIDTH + H_GAP)
        fig.text(
            x0 + PANEL_WIDTH / 2.0,
            0.919,
            title,
            ha="center",
            va="center",
            fontsize=9.8,
            color="#202020",
        )

    for row, (field, row_label, unit, _) in enumerate(FIELDS):
        bottom = ROW_BOTTOMS[row]
        vmin, vmax, _ = scales[field]
        fig.text(
            0.071,
            bottom + PANEL_HEIGHT / 2.0,
            row_label,
            ha="center",
            va="center",
            fontsize=9.5,
            color="#202020",
        )
        image = None
        for col, (mode, _) in enumerate(COLUMNS):
            x0 = LEFT + col * (PANEL_WIDTH + H_GAP)
            ax = fig.add_axes([x0, bottom, PANEL_WIDTH, PANEL_HEIGHT])
            key = "ref" if mode == "ref" else f"{spec['prefix']}_{mode}"
            values = _panel_values(data, key, field, radius)

            # Keep the interpolated raster one half-cell inside the axes so
            # antialiasing cannot bleed colour over the panel border.
            edge_dx = 0.5 * (radius[1] - radius[0])
            edge_dy = 0.5 * (times[1] - times[0])
            image = ax.imshow(
                values,
                extent=[
                    radius[0] + edge_dx,
                    radius[-1] - edge_dx,
                    times[0] + edge_dy,
                    times[-1] - edge_dy,
                ],
                origin="lower",
                aspect="auto",
                cmap="turbo",
                vmin=vmin,
                vmax=vmax,
                interpolation="bilinear",
                rasterized=True,
            )
            image.set_zorder(1)
            image.set_clip_on(True)
            image.set_clip_path(ax.patch)
            ax.set_xlim(float(radius[0]), float(radius[-1]))
            ax.set_ylim(float(times[0]), float(times[-1]))
            ax.set_xticks(np.arange(200.0, 1200.1, 200.0))
            ax.set_yticks(np.arange(200.0, 800.1, 200.0))
            ax.tick_params(
                axis="both",
                which="both",
                direction="out",
                color=LIGHT_GRAY,
                width=0.55,
                length=2.5,
                pad=2.0,
                top=True,
                right=True,
                labelsize=7.2,
            )
            ax.tick_params(
                axis="both",
                which="both",
                labelcolor="#4D4D4D",
                labeltop=False,
                labelright=False,
            )
            for spine in ax.spines.values():
                spine.set_color(GRAY)
                spine.set_linewidth(0.65)
                spine.set_zorder(20)

            if col == 0:
                ax.set_ylabel("时间 $t$ ($\\mu$s)", color="#333333", labelpad=3)
            else:
                ax.set_yticklabels([])
            if row == 2:
                ax.set_xlabel("位置 $r$ (mm)", color="#333333", labelpad=3)
            else:
                ax.set_xticklabels([])

            if mode != "ref":
                error = spec["l2"][field][mode]
                fig.text(
                    x0 + PANEL_WIDTH / 2.0,
                    bottom + PANEL_HEIGHT + 0.008,
                    f"$L_2$ = {error:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color="#555555",
                )

        cax = fig.add_axes(
            [CBAR_X, bottom + 0.006, 0.009, PANEL_HEIGHT - 0.012]
        )
        cbar = fig.colorbar(image, cax=cax, extend="both")
        cbar.set_label(unit, fontsize=8.5, color="#333333", labelpad=5)
        cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        cbar.ax.tick_params(
            labelsize=7.0,
            colors="#4D4D4D",
            width=0.55,
            length=2.5,
            pad=2.0,
        )
        cbar.outline.set_edgecolor(GRAY)
        cbar.outline.set_linewidth(0.55)

    for suffix, kwargs in {
        ".png": {"dpi": 300},
        ".pdf": {},
        ".svg": {},
    }.items():
        fig.savefig(
            OUT / f"{name}{suffix}",
            bbox_inches=None,
            facecolor="white",
            **kwargs,
        )
    plt.close(fig)

    png_path = OUT / f"{name}.png"
    with Image.open(png_path) as raster:
        raster.convert("RGB").save(
            png_path,
            format="PNG",
            dpi=(300, 300),
            optimize=True,
        )

    manifest = {
        "figure": name,
        "source_data": str(DATA / "flow_data.npz"),
        "source_data_sha256": _sha256(DATA / "flow_data.npz"),
        "source_metrics": str(DATA / "flow_metrics.json"),
        "source_metrics_sha256": _sha256(DATA / "flow_metrics.json"),
        "printed_l2_pct": spec["l2"],
        "printed_l2_source": (
            "values transcribed from the user-marked source image"
        ),
        "columns": [title for _, title in COLUMNS],
        "fields": [field for field, _, _, _ in FIELDS],
        "colour_scale": {
            field: {
                "vmin": scales[field][0],
                "vmax": scales[field][1],
                "data_max": scales[field][2],
                "percentiles": [5.0, 95.0],
                "cmap": "turbo",
                "extend": "both",
            }
            for field, _, _, _ in FIELDS
        },
        "display_mask": (
            "same 3% inward ALE-layer mask as the original flow figures"
        ),
        "rendering": {
            "interpolation": "bilinear",
            "half_cell_axes_inset": True,
            "png_dpi": 300,
            "formats": ["png", "pdf", "svg"],
        },
        "notes": [
            "Only layout and rendering were changed; the plotted field arrays "
            "are unchanged.",
            "Printed L2 labels follow the user-marked source image.",
        ],
    }
    manifest_path = OUT / f"{name}_source.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"written {OUT / (name + '.png')}")
    print(f"written {OUT / (name + '.pdf')}")
    print(f"written {manifest_path}")


def main() -> int:
    _style()
    data = _load()
    scales = {field: _field_scale(data, field) for field, _, _, _ in FIELDS}
    for spec in BUDGETS:
        _render_budget(data, scales, spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
