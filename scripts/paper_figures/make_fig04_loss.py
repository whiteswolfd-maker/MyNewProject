#!/usr/bin/env python
"""Paper Figure 4: raw training-loss evolution of the selected main run.

Source: outputs/old_mode_integrated_shock_contact_smooth/run_6600/train_log.jsonl
(the 6600-loop selected autonomous model).  The log stores per-loop minibatch
records, so the curves are noisy by construction.  No smoothing is applied.
Every 10th loop is drawn; the raw log is unchanged and the caption says so.

Components are UNWEIGHTED per-loop terms (the weighted objective is not
plotted): data (air rho/u/p + contact data + contact smooth + shock data),
air PDE (normalised mass/momentum/energy), boundary (interface + right +
shock RH), initial (contact IC + shock IC).  Air IC is zero in this config
and is therefore not drawn.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "outputs/old_mode_integrated_shock_contact_smooth/run_6600/train_log.jsonl"
OUT = ROOT / "outputs/paper_figures_20261210"
STRIDE = 10


def _read(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _num(values, key, default=0.0):
    try:
        value = float(values.get(key, default))
    except (TypeError, ValueError):
        return float(default)
    return value if np.isfinite(value) else float(default)


def _components(row):
    air = row.get("air_parts") or {}
    contact = row.get("contact_parts") or {}
    shock = row.get("shock_parts") or {}
    data = (
        _num(air, "data_rho") + _num(air, "data_u") + _num(air, "data_p")
        + _num(contact, "contact_data")
        + _num(contact, "contact_smooth")
        + _num(shock, "shock_data")
    )
    pde = (
        _num(air, "pde_mass_normalised")
        + _num(air, "pde_momentum_normalised")
        + _num(air, "pde_energy_normalised")
    )
    boundary = (
        _num(air, "interface") + _num(air, "right")
        + _num(shock, "right")
    )
    initial = _num(contact, "contact_ic") + _num(shock, "shock_ic")
    return {
        "数据": data,
        "PDE": pde,
        "边界": boundary,
        "初始": initial,
    }


def main() -> int:
    rows = _read(LOG)
    rows = rows[::STRIDE]
    loops = np.asarray([int(row["loop"]) for row in rows], dtype=float)
    values = {name: np.asarray([_components(row)[name] for row in rows])
              for name in ("数据", "PDE", "边界", "初始")}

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
        "grid.color": "#C8C8C8",
        "grid.linestyle": ":",
        "grid.linewidth": 0.45,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(7.4, 4.4), constrained_layout=True)
    styles = {
        "数据": ("#0072B2", "-"),
        "PDE": ("#009E73", "--"),
        "边界": ("#D55E00", "-."),
        "初始": ("#CC79A7", ":"),
    }
    for name, (color, style) in styles.items():
        ax.plot(loops, np.maximum(values[name], 1.0e-12),
                color=color, ls=style, lw=0.9, label=name)
    ax.set_yscale("log")
    ax.set_xlim(0.0, float(loops.max()))
    positive = np.concatenate([
        series[series > 0] for series in values.values()
        if np.any(series > 0)
    ])
    if positive.size:
        ax.set_ylim(10.0 ** np.floor(np.log10(positive.min()) - 0.2),
                    10.0 ** np.ceil(np.log10(positive.max()) + 0.2))
    ax.axvspan(5805, 5845, color="#999999", alpha=0.16, lw=0)
    ax.text(5825, ax.get_ylim()[1] * 0.55, "随机 batch\n异常",
            ha="center", va="top", fontsize=7, color="#444444")
    ax.set_xlabel("迭代次数")
    ax.set_ylabel("未加权损失（对数坐标）")
    ax.set_title("训练损失演化（每 10 轮抽点，未平滑）")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95,
              edgecolor="#CCCCCC")
    out = OUT / "figures/图4_训练损失"
    fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    plt.close(fig)

    data_path = OUT / "data/fig04_loss_raw.csv"
    with data_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["loop", "data", "pde", "boundary", "initial"])
        for index, loop in enumerate(loops):
            writer.writerow([
                int(loop),
                *[f"{values[name][index]:.12g}" for name in
                  ("数据", "PDE", "边界", "初始")],
            ])
    summary = {
        "source": str(LOG),
        "stride": STRIDE,
        "counterfactual": "air IC is zero in this config and is not drawn",
        "components": {
            "data": "air rho/u/p + contact_data + contact_smooth + shock_data (unweighted)",
            "pde": "air normalised mass/momentum/energy (unweighted)",
            "boundary": "interface + right + shock right (unweighted)",
            "initial": "contact_ic + shock_ic (unweighted)",
        },
        "transient": {"loop_range": [5805, 5845],
                      "cause": "one pathological random minibatch"},
    }
    (OUT / "data/fig04_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("written", out.with_suffix(".png"), out.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
