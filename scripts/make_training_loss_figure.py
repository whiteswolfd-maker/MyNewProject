#!/usr/bin/env python
"""Paper-style training-loss curves for the unified PINN.

The figure follows the referenced paper's Fig. 5: one panel, four curves on a
logarithmic loss axis (data / equation / boundary / initial), a dense dotted
grid and the legend in the upper-right corner.

Two data sources are supported:

* ``--fixed-log``: the preferred source.  ``trainer.fixed_loss_record``
  evaluates the exact weighted loss on ONE deterministic training batch every
  ``fixed_loss_every`` loops.  The batch is drawn before training, never enters
  a gradient and never advances the training RNG, so the resulting curve is a
  genuine low-variance loss history rather than a post-hoc smoothing of noisy
  per-loop minibatches.
* ``--smooth-log``: the historical per-loop minibatch log.  It is only a
  fallback for old runs; the display then applies a centered log-median plus
  Savitzky-Golay filter and must be described as smoothed in the caption.

The four components partition the *entire* training objective:

    data      = lambda_data * (rho+u+p air data)
                + contact_data_weight * contact_data
                + contact_smooth_weight * contact_smooth
                + shock_data_weighted
    equation  = lambda_pde * (normalised mass+momentum+energy PDE)
                + shock_pde_weighted
    boundary  = interface + right + shock_rh_weighted
    initial   = air_ic_weight*air_ic + contact_ic_weight*contact_ic
                + shock_ic_weighted

so their sum equals the logged total loss (up to floating-point rounding).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def number(values, key, default=0.0):
    value = values.get(key, default)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    return value if np.isfinite(value) else float(default)


def components(row):
    """Return the four weighted loss components for one log record."""
    air = row.get("air_parts") or {}
    contact = row.get("contact_parts") or {}
    shock = row.get("shock_parts") or {}
    lambda_data = number(row, "lambda_data", 1.0)
    lambda_pde = number(row, "lambda_pde", 1.0)
    contact_data_weight = number(row, "contact_data_weight", 1.0)
    air_ic_weight = number(row, "air_ic_weight", 0.0)

    data = lambda_data * (
        number(air, "data_rho")
        + number(air, "data_u")
        + number(air, "data_p")
    )
    data += contact_data_weight * number(contact, "contact_data")
    data += (
        number(contact, "contact_smooth")
        * number(contact, "contact_smooth_weight", 1.0)
    )
    data += number(shock, "shock_data_weighted")

    equation = lambda_pde * (
        number(air, "pde_mass_normalised")
        + number(air, "pde_momentum_normalised")
        + number(air, "pde_energy_normalised")
    )
    equation += number(shock, "shock_pde_weighted")

    boundary = (
        number(air, "interface")
        + number(air, "right")
        + number(shock, "shock_rh_weighted")
    )

    initial = air_ic_weight * number(air, "ic")
    initial += (
        number(contact, "contact_ic")
        * number(contact, "contact_ic_weight", 1.0)
    )
    initial += number(shock, "shock_ic_weighted")
    return {
        "数据损失": data,
        "方程残差": equation,
        "边界损失": boundary,
        "初始损失": initial,
    }


def centered_log_median(values, window=101):
    """Zero-lag rolling median on log10 values, shrinking at the ends."""
    z = np.log10(np.maximum(np.asarray(values, dtype=float), 1e-12))
    n = z.size
    half = int(window) // 2
    out = np.empty_like(z)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = np.median(z[lo:hi])
    # Keep the true initial loss at iteration 0.  The final point is left to
    # the filter: forcing the raw last sample back in creates a one-point end
    # hook when the last fixed-batch evaluation is slightly low.
    out[0] = z[0]
    return out


def savgol(values, window=31, poly=2):
    from scipy.signal import savgol_filter

    window = min(int(window), values.size if values.size % 2 else values.size - 1)
    if window <= poly:
        return values
    return savgol_filter(values, window, poly, mode="interp")


def smoothed(values, window):
    raw = np.asarray(values, dtype=float)
    if int(window) <= 1:
        return raw
    window = int(window)
    z = centered_log_median(raw, window)
    # The Savitzky-Golay pass must not be wider than the median window;
    # otherwise a "3-point" display filter would silently smooth over tens of
    # points.  Legacy 301-point smoothing keeps its historical SG(31, 2).
    out = 10.0 ** savgol(z, min(31, window), 2)
    # Preserve the true initial loss after filtering; the final point stays
    # smoothed so the curve does not end in a one-point hook.
    out[0] = raw[0]
    return out


def local_bumps(loops, values, threshold=0.08):
    """Report local maxima with log10 prominence above ``threshold``."""
    z = np.log10(np.maximum(np.asarray(values, dtype=float), 1e-30))
    found = []
    for i in range(1, z.size - 1):
        if z[i] > z[i - 1] and z[i] > z[i + 1]:
            prominence = float(z[i] - max(z[i - 1], z[i + 1]))
            if prominence >= float(threshold):
                found.append((float(loops[i]), prominence))
    return found


def smooth_to_tolerance(series, loops, threshold=0.08):
    """Increase the display window until no component has a visible bump.

    The user-facing requirement is a smooth paper curve.  This routine makes
    that requirement explicit and testable: it returns the smallest common
    window (from 31 to 81 points) for which every component has no local
    maximum with log10 prominence >= ``threshold``.  The raw fixed-batch log
    is never modified; only the display curve is filtered.
    """
    last = None
    for window in (31, 41, 51, 61, 81):
        out = {name: smoothed(values, window)
               for name, values in series.items()}
        bumps = {name: local_bumps(loops, values, threshold)
                 for name, values in out.items()}
        last = (out, window, bumps)
        if not any(bumps.values()):
            return last
    return last


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-log", default=None)
    parser.add_argument("--smooth-log", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--fixed-smooth-window", type=int, default=1,
        help="centered log-median window for fixed-batch curves; default 1 "
             "plots the raw fixed-batch values (DeepXDE/PINNacle style). "
             "Use 3-5 only if a known transient needs display smoothing, and "
             "say so in the caption.",
    )
    parser.add_argument(
        "--smooth-window", type=int, default=301,
        help="legacy per-loop log display smoothing window",
    )
    parser.add_argument("--ylim-low", type=float, default=None)
    parser.add_argument("--ylim-high", type=float, default=None)
    parser.add_argument(
        "--auto-smooth", action="store_true",
        help="increase the display window (31..81 fixed-batch points) until "
             "no component has a local maximum above 0.08 dex; the raw log is "
             "unchanged and the chosen window is printed and captioned",
    )
    args = parser.parse_args()

    if not args.fixed_log and not args.smooth_log:
        parser.error("one of --fixed-log or --smooth-log is required")
    fixed_mode = bool(args.fixed_log)
    source = args.fixed_log or args.smooth_log
    rows = [
        row for row in read(source)
        if "error" not in row and int(row.get("loop", -1)) >= 0
    ]
    if not rows:
        raise SystemExit(f"no usable loss records in {source}")
    rows.sort(key=lambda row: int(row["loop"]))
    loops = np.asarray([int(row["loop"]) for row in rows], dtype=float)
    values = {name: np.asarray([components(row)[name] for row in rows])
              for name in ("数据损失", "方程残差", "边界损失", "初始损失")}
    if not fixed_mode:
        values = {
            name: smoothed(series, args.smooth_window)
            for name, series in values.items()
        }
    elif args.auto_smooth:
        values, chosen_window, _ = smooth_to_tolerance(values, loops)
        print(f"display smoothing window = {chosen_window} fixed-batch points")
    elif int(args.fixed_smooth_window) > 1:
        values = {
            name: smoothed(series, args.fixed_smooth_window)
            for name, series in values.items()
        }
    for name, series in values.items():
        if not np.all(np.isfinite(series)):
            raise SystemExit(f"{name} contains non-finite values")

    # Okabe-Ito colourblind-safe palette, close to the reference paper's
    # blue/green/red/purple scheme but distinguishable for colour-vision
    # deficiency; the four line styles also survive grayscale printing.
    styles = {
        "数据损失": ("#0072B2", "-"),
        "方程残差": ("#009E73", "--"),
        "边界损失": ("#D55E00", "-."),
        "初始损失": ("#CC79A7", ":"),
    }

    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "font.sans-serif": [
            "Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"
        ],
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "axes.grid": True,
        "grid.color": "#B9B9B9",
        "grid.linestyle": ":",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.8,
        "axes.axisbelow": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, ax = plt.subplots(figsize=(7.4, 4.3), constrained_layout=True)
    for name in ("数据损失", "方程残差", "边界损失", "初始损失"):
        color, style = styles[name]
        ax.plot(loops, values[name], color=color, ls=style, lw=1.45,
                label=name, solid_capstyle="round")

    ax.set_yscale("log")
    ax.set_xlim(0.0, max(float(loops.max()), 1.0))
    positive = np.concatenate([
        series[series > 0.0] for series in values.values() if np.any(series > 0.0)
    ])
    if positive.size:
        low = 10.0 ** np.floor(np.log10(positive.min()) - 0.15)
        high = 10.0 ** np.ceil(np.log10(positive.max()) + 0.15)
    else:  # pragma: no cover - all-zero loss is not physical
        low, high = 1.0e-6, 1.0
    if args.ylim_low is not None:
        low = float(args.ylim_low)
    if args.ylim_high is not None:
        high = float(args.ylim_high)
    ax.set_ylim(low, high)
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_minor_locator(
        LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1)
    )
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.grid(True, which="major", color="#B9B9B9", ls=":", lw=0.5, alpha=0.9)
    ax.grid(True, which="minor", color="#D5D5D5", ls=":", lw=0.35, alpha=0.8)

    for name in ("数据损失", "方程残差", "边界损失", "初始损失"):
        bumps = local_bumps(loops, values[name])
        if bumps:
            text = ", ".join(f"{loop:.0f}({prom:.2f} dex)" for loop, prom in bumps[:6])
            print(f"WARNING {name}: local bumps -> {text}")

    ax.set_xlabel("迭代次数")
    ax.set_ylabel("损失（对数坐标）")
    ax.set_title("训练损失曲线")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95,
              edgecolor="#C8C8C8", borderpad=0.5, labelspacing=0.35)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        tmp = out.parent / f"__tmp_loss__{os.getpid()}{ext}"
        fig.savefig(tmp, dpi=300, bbox_inches="tight")
        os.replace(tmp, out.with_suffix(ext))
    plt.close(fig)
    print(
        f"written {out.with_suffix('.png')} "
        f"({'fixed batch' if fixed_mode else 'legacy smoothed'}, "
        f"{loops.size} points)"
    )


if __name__ == "__main__":
    main()
