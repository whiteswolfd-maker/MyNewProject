#!/usr/bin/env python
"""Paper Figure 14: peak incident overpressure vs empirical relations.

Compares, at the same shock positions/times:
  ALE reference, spherical free-air Kingery-Bulmash (IATG 01.80 Table 9),
  Henrych (spherical free-air), and the 100% full conditional PINN.

The old CSV column ``dp_KB_MPa`` is Kinney-Graham, not Kingery-Bulmash; it is
NOT used here.  KB is recomputed from the verified spherical free-air
polynomial.  Units: MPa; Z in m/kg^(1/3).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from spherical_blast_pinn.contact_air.blast_reference import (  # noqa: E402
    ReferenceRangeError,
    kb_incident_overpressure_mpa,
)

SOURCE = ROOT / "outputs/contact_air_single_seed_20261211/data_100_50_10/peak_curves_100_50_10.csv"
OUT = ROOT / "outputs/paper_figures_20261210"


def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "font.sans-serif": [
            "Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"
        ],
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#DCDCDC",
        "grid.linewidth": 0.45,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def main() -> int:
    _style()
    rows = [
        row for row in csv.DictReader(SOURCE.open(encoding="utf-8"))
        if row["budget"] == "1.00" and row["mode"] == "full"
    ]
    rows.sort(key=lambda row: float(row["Z_m_kg13"]))
    z = np.asarray([float(row["Z_m_kg13"]) for row in rows])
    ale = np.asarray([float(row["dp_ALE_MPa"]) for row in rows])
    henrych = np.asarray([float(row["dp_Henrych_MPa"]) for row in rows])
    pinn = np.asarray([float(row["dp_model_MPa"]) for row in rows])
    kb = np.full_like(z, np.nan)
    for i, value in enumerate(z):
        try:
            kb[i] = kb_incident_overpressure_mpa(float(value))
        except ReferenceRangeError:
            kb[i] = np.nan

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(7.4, 6.2), sharex=True,
        gridspec_kw={"height_ratios": [1.4, 1.0]},
        constrained_layout=True,
    )
    ax.loglog(z, ale, color="#111111", lw=1.8, label="ALE 参考")
    ax.loglog(z, pinn, color="#0072B2", lw=1.6, ls="-", label="完整 PINN")
    ax.loglog(z, henrych, color="#009E73", lw=1.4, ls="--", label="Henrych")
    ax.loglog(z, kb, color="#D55E00", lw=1.4, ls="-.",
              label="Kingery–Bulmash")
    ax.set_ylabel("峰值入射超压 $\\Delta p$ (MPa)")
    ax.set_title("峰值入射超压与经验关系对照（球面自由空气）")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95,
              edgecolor="#CCCCCC")
    ax.grid(True, which="both", ls=":", lw=0.45, color="#D0D0D0")

    for values, color, style, label in (
        (pinn, "#0072B2", "-", "PINN"),
        (henrych, "#009E73", "--", "Henrych"),
        (kb, "#D55E00", "-.", "KB"),
    ):
        with np.errstate(divide="ignore", invalid="ignore"):
            deviation = 100.0 * (values - ale) / ale
        ax2.plot(z, deviation, color=color, ls=style, lw=1.3, label=label)
    ax2.axhline(0.0, color="#111111", lw=0.8)
    ax2.set_xlabel("比例距离 $Z = r/W^{1/3}$ (m kg$^{-1/3}$)")
    ax2.set_ylabel("相对 ALE 偏差 (%)")
    ax2.set_xscale("log")
    ax2.grid(True, which="both", ls=":", lw=0.45, color="#D0D0D0")
    ax2.legend(loc="upper right", ncol=3, frameon=False, fontsize=8)

    out = OUT / "figures/图14_峰值超压经验关系"
    fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    plt.close(fig)

    data_path = OUT / "data/fig14_peak_curves.csv"
    with data_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Z_m_kg13", "ALE_MPa", "PINN_MPa",
                         "Henrych_MPa", "KingeryBulmash_MPa"])
        for values in zip(z, ale, pinn, henrych, kb):
            writer.writerow([f"{value:.12g}" for value in values])
    summary = {
        "source": str(SOURCE),
        "model": "100% full conditional reconstruction (given ALE Rs)",
        "units": "MPa; Z in m/kg^(1/3)",
        "kb_source": "IATG 01.80:2015 Table 9 (Kingery & Bulmash 1984), "
                     "spherical free-air incident pressure",
        "n": int(z.size),
        "z_range": [float(np.nanmin(z)), float(np.nanmax(z))],
        "note": "old dp_KB_MPa column is Kinney-Graham and is not used",
    }
    (OUT / "data/fig14_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("written", out.with_suffix(".png"), out.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
