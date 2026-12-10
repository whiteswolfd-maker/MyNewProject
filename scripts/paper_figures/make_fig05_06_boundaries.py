#!/usr/bin/env python
"""Paper Figures 5-6: contact and shock boundary accuracy.

Top: local trajectory zoom with the measured reference (contact interval or
shock radius).  Bottom: full evaluation-window signed error in mm with a zero
line and the independent test range shaded.

Contact reference is an interval: error is 0 inside [low, up], pred-low below
the interval, pred-up above it.  The interval is drawn as measured; it is not
narrowed.  Shock reference is the ALE shock radius; the selected model predicts
Rs with ShockNet, so this is its position error.

Model: outputs/old_mode_integrated_shock_contact_smooth/run_6600/last.pt
Prediction: same directory / selected_prediction_1024.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from spherical_blast_pinn.contact_air.data import load_case  # noqa: E402
from spherical_blast_pinn.contact_air.experiments import load_manifest  # noqa: E402

CACHE = ROOT / "outputs/fullframes/cache/r50_full.npz"
PRED = ROOT / "outputs/old_mode_integrated_shock_contact_smooth/selected_prediction_1024.npz"
MANIFEST = ROOT / "outputs/old_mode_integrated_shock_contact_smooth/split/split_manifest_run.npz"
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
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#E3E3E3",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _display_smooth(values: np.ndarray, window: int = 101, poly: int = 3) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    w = min(int(window), y.size if y.size % 2 else y.size - 1)
    if w < 5 or w <= poly:
        return y
    return savgol_filter(y, w, poly, mode="interp")


def _metrics(error_mm: np.ndarray) -> dict:
    return {
        "n": int(error_mm.size),
        "mae_mm": float(np.mean(np.abs(error_mm))),
        "rmse_mm": float(np.sqrt(np.mean(error_mm ** 2))),
        "max_abs_mm": float(np.max(np.abs(error_mm))),
    }


def _save(fig, stem: Path) -> None:
    fig.savefig(str(stem) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    _style()
    case = load_case(CACHE, role="train")
    pred = np.load(PRED)
    times = np.asarray(pred["times"], dtype=float)
    rc = np.asarray(pred["contact_radius"], dtype=float)[:, 0]
    rs = np.asarray(pred["shock_radius"], dtype=float)

    # Contact interval reference.
    ct = np.asarray(case.contact.times, dtype=float)
    low = np.asarray(case.contact.low, dtype=float)
    up = np.asarray(case.contact.up, dtype=float)
    cvalid = np.asarray(case.contact.valid, dtype=bool)
    # The contact table also starts before the model time window; do not
    # extrapolate the prediction flat below t0 (that is not a model error).
    cgood = (
        cvalid & np.isfinite(low) & np.isfinite(up)
        & (ct >= float(times[0])) & (ct <= float(times[-1]))
    )
    ct = ct[cgood]
    low = low[cgood]
    up = up[cgood]
    center = 0.5 * (low + up)
    rc_at = np.interp(ct, times, rc)
    below = rc_at < low
    above = rc_at > up
    c_error = np.zeros_like(rc_at)
    c_error[below] = (rc_at - low)[below]
    c_error[above] = (rc_at - up)[above]
    c_error_mm = c_error * 1000.0

    # Shock reference.
    st = np.asarray(case.shock.times, dtype=float)
    sr = np.asarray(case.shock.radii, dtype=float)
    svalid = np.asarray(case.shock.valid, dtype=bool)
    # The shock table starts before the model time window (t0 ~= 18.9 us);
    # extrapolating the prediction flat below t0 would create a fake 55 mm
    # "error".  Evaluate only inside the prediction window.
    sgood = (
        svalid & np.isfinite(sr)
        & (st >= float(times[0])) & (st <= float(times[-1]))
    )
    st = st[sgood]
    sr = sr[sgood]
    rs_at = np.interp(st, times, rs)
    s_error_mm = (rs_at - sr) * 1000.0

    # Independent test times from the split manifest.
    manifest = load_manifest(MANIFEST)
    test_frames = np.asarray(
        manifest.case_array("r50_full", "contact_test"), dtype=np.int64
    )
    test_times = np.asarray(case.contact.times, dtype=float)[test_frames]
    test_lo, test_hi = float(np.min(test_times)), float(np.max(test_times))

    c_test = (ct >= test_lo) & (ct <= test_hi)
    s_test = (st >= test_lo) & (st <= test_hi)
    contact_full = _metrics(c_error_mm)
    contact_test = _metrics(c_error_mm[c_test])
    shock_full = _metrics(s_error_mm)
    shock_test = _metrics(s_error_mm[s_test])

    # Figure 5: contact.
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(7.6, 6.4), sharex=False,
        gridspec_kw={"height_ratios": [1.25, 1.0]},
        constrained_layout=True,
    )
    zoom = (ct >= 900e-6) & (ct <= 1000e-6)
    ax.fill_between(ct[zoom] * 1e6, low[zoom] * 1000.0, up[zoom] * 1000.0,
                    color="#D9D9D9", label="ALE 接触区间", step="mid")
    ax.plot(ct[zoom] * 1e6, center[zoom] * 1000.0, color="#111111",
            lw=1.3, label="区间中心")
    pred_zoom = (times >= 900e-6) & (times <= 1000e-6)
    rc_plot = _display_smooth(rc, 151)
    ax.plot(times[pred_zoom] * 1e6, rc_plot[pred_zoom] * 1000.0,
            color="#0072B2", lw=1.6, label="PINN 预测（显示平滑）")
    ax.set_xlim(900.0, 1000.0)
    ax.set_xlabel("时间 $t$ ($\\mu$s)")
    ax.set_ylabel("$R_c$ (mm)")
    ax.set_title("(a) 接触面末段放大（900–1000 $\\mu$s）")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95,
              edgecolor="#CCCCCC")

    ax2.axvspan(test_lo * 1e6, test_hi * 1e6, color="#D55E00", alpha=0.10,
                label="独立测试段")
    ax2.plot(ct * 1e6, _display_smooth(c_error_mm, 151),
             color="#0072B2", lw=1.0)
    ax2.axhline(0.0, color="#111111", lw=0.8)
    ax2.set_xlim(ct[0] * 1e6, ct[-1] * 1e6)
    ax2.set_xlabel("时间 $t$ ($\\mu$s)")
    ax2.set_ylabel("接触面误差 (mm)")
    ax2.set_title("(b) 全时段误差（区间内为 0）")
    ax2.text(
        0.01, 0.96,
        "全段 MAE {:.3f} mm / RMSE {:.3f} mm / max {:.3f} mm".format(
            contact_full["mae_mm"], contact_full["rmse_mm"],
            contact_full["max_abs_mm"],
        ),
        transform=ax2.transAxes, ha="left", va="top", fontsize=7.5,
    )
    ax2.text(
        0.01, 0.88,
        "测试段 MAE {:.3f} mm / RMSE {:.3f} mm".format(
            contact_test["mae_mm"], contact_test["rmse_mm"]
        ),
        transform=ax2.transAxes, ha="left", va="top", fontsize=7.5,
    )
    ax2.text(
        0.01, 0.80, "曲线显示平滑 151 点；指标按原始预测计算",
        transform=ax2.transAxes, ha="left", va="top", fontsize=7,
        color="#555555",
    )
    _save(fig, OUT / "figures/图5_接触面重构精度")

    # Figure 6: shock.
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(7.6, 6.4), sharex=False,
        gridspec_kw={"height_ratios": [1.25, 1.0]},
        constrained_layout=True,
    )
    zoom = (st >= 980e-6) & (st <= 1000e-6)
    ax.plot(st[zoom] * 1e6, sr[zoom] * 1000.0, color="#111111", lw=1.5,
            label="ALE 激波面")
    pred_zoom = (times >= 980e-6) & (times <= 1000e-6)
    rs_plot = _display_smooth(rs, 151)
    ax.plot(times[pred_zoom] * 1e6, rs_plot[pred_zoom] * 1000.0,
            color="#0072B2", lw=1.5, label="PINN 预测（显示平滑）")
    ax.set_xlim(980.0, 1000.0)
    ax.set_xlabel("时间 $t$ ($\\mu$s)")
    ax.set_ylabel("$R_s$ (mm)")
    ax.set_title("(a) 激波面末段放大（980–1000 $\\mu$s）")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95,
              edgecolor="#CCCCCC")

    ax2.axvspan(test_lo * 1e6, test_hi * 1e6, color="#D55E00", alpha=0.10,
                label="独立测试段")
    ax2.plot(st * 1e6, _display_smooth(s_error_mm, 151),
             color="#0072B2", lw=1.0)
    ax2.axhline(0.0, color="#111111", lw=0.8)
    ax2.set_xlim(st[0] * 1e6, st[-1] * 1e6)
    ax2.set_xlabel("时间 $t$ ($\\mu$s)")
    ax2.set_ylabel("激波面误差 (mm)")
    ax2.set_title("(b) 全时段误差")
    ax2.text(
        0.01, 0.96,
        "全段 MAE {:.3f} mm / RMSE {:.3f} mm / max {:.3f} mm".format(
            shock_full["mae_mm"], shock_full["rmse_mm"],
            shock_full["max_abs_mm"],
        ),
        transform=ax2.transAxes, ha="left", va="top", fontsize=7.5,
    )
    ax2.text(
        0.01, 0.88,
        "测试段 MAE {:.3f} mm / RMSE {:.3f} mm".format(
            shock_test["mae_mm"], shock_test["rmse_mm"]
        ),
        transform=ax2.transAxes, ha="left", va="top", fontsize=7.5,
    )
    ax2.text(
        0.01, 0.80, "曲线显示平滑 151 点；指标按原始预测计算",
        transform=ax2.transAxes, ha="left", va="top", fontsize=7,
        color="#555555",
    )
    _save(fig, OUT / "figures/图6_激波面重构精度")

    summary = {
        "model": str(PRED),
        "contact": {"full": contact_full, "test": contact_test,
                    "test_range_us": [test_lo * 1e6, test_hi * 1e6],
                    "definition": "0 inside [low,up]; pred-low below; pred-up above"},
        "shock": {"full": shock_full, "test": shock_test,
                  "test_range_us": [test_lo * 1e6, test_hi * 1e6],
                  "definition": "predicted Rs minus ALE Rs"},
    }
    (OUT / "data/fig05_06_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
