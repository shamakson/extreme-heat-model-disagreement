#!/usr/bin/env python3
"""Create a concise, Nature-style 3-panel climate-model evaluation figure.

This is a PLOTTING script: it uses the *actual*, already computed
Fig7_four_panel_incremental_R1_LOOCV.csv rather than recomputing response
curves or fitting the models. The CSV is produced by
Fig7_four_panel_existing_diagnostics.py.

Figure:
(a) Historical EHD RMSE vs 0.5-4 C EHD response-curve RMSE (22 models).
(b) Held-out absolute response-error comparison for EHD-only vs EHD+R1.
(c) Partial rank association between R1 and response errors, after removing
    their linear dependence on the rank of historical EHD error.

The comparison assumes the underlying E-OBS and CMIP6 input diagnostics
have been harmonized for reference period and season (as confirmed by the
study authors). The plotting script reads summary CSV values; it cannot
independently establish harmonization or model-family independence.

Requirements: numpy pandas scipy matplotlib

Example:
    python Fig7_nature_three_panel.py \\
        --csv figures/main/Fig7_four_panel_incremental_R1_LOOCV.csv \\
        --out figures/main/Fig7_model_evaluation

Outputs: *_three_panel.png, *_three_panel.pdf, *_three_panel.svg,
         *_three_panel_stats.json
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

REQUIRED = (
    "model", "historical_EHD_RMSE", "response_curve_RMSE",
    "R1_RMSE_percentage_points", "LOOCV_pred_EHD_only",
    "LOOCV_pred_EHD_plus_R1",
)
NAVY = "#345B75"
TEAL = "#177E89"
RUST = "#C76944"
INK = "#1B242B"
GREY = "#777F84"
LIGHT = "#D8DDE0"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=Path("Fig7_four_panel_incremental_R1_LOOCV.csv"),
                   help="Model-level CSV exported by the earlier Figure 7 script")
    p.add_argument("--out", type=Path, default=Path("Fig7_model_evaluation"),
                   help="Output filename prefix, without extension")
    p.add_argument("--label-models", action="store_true",
                   help="Label each model in panel a (may be crowded)")
    return p.parse_args()


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.labelsize": 7.0,
        "axes.titlesize": 8.0,
        "axes.titleweight": "medium",
        "axes.linewidth": 0.7,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "savefig.dpi": 600,
    })


def partial_rank_residuals(r1_error: np.ndarray, response_error: np.ndarray,
                           historical_error: np.ndarray):
    """Same rank-residualization convention as the previous Figure 7 code."""
    r1_rank = rankdata(r1_error)
    response_rank = rankdata(response_error)
    historical_rank = rankdata(historical_error)
    confound = np.column_stack((np.ones(len(historical_rank)), historical_rank))
    x = r1_rank - confound @ np.linalg.lstsq(confound, r1_rank, rcond=None)[0]
    y = response_rank - confound @ np.linalg.lstsq(confound, response_rank, rcond=None)[0]
    rho = float(np.corrcoef(x, y)[0, 1])
    return x, y, rho


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual)-np.asarray(predicted)) ** 2)))


def r2(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return float(1 - np.sum((actual-predicted)**2) /
                 np.sum((actual-actual.mean())**2))


def load_and_check(path):
    d = pd.read_csv(path)
    missing = sorted(set(REQUIRED) - set(d.columns))
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    if len(d) < 6 or d.model.duplicated().any():
        raise ValueError("Need at least 6 unique model records")
    if d[list(REQUIRED[1:])].isna().any().any():
        raise ValueError("Predictor / response / LOOCV columns contain missing values")
    for field in REQUIRED[1:]:
        if not np.all(np.isfinite(d[field].to_numpy(dtype=float))):
            raise ValueError(f"Nonfinite values in {field}")
    if len(d) != 22:
        warnings.warn(f"Expected 22 CMIP6 models but CSV contains {len(d)}")
    return d


def compute_stats(d):
    hist = d.historical_EHD_RMSE.to_numpy(dtype=float)
    resp = d.response_curve_RMSE.to_numpy(dtype=float)
    near = d.R1_RMSE_percentage_points.to_numpy(dtype=float)
    pred0 = d.LOOCV_pred_EHD_only.to_numpy(dtype=float)
    pred1 = d.LOOCV_pred_EHD_plus_R1.to_numpy(dtype=float)
    err0 = np.abs(resp-pred0)
    err1 = np.abs(resp-pred1)
    rho, p = spearmanr(hist, resp)
    xres, yres, prho = partial_rank_residuals(near, resp, hist)
    score0, score1 = rmse(resp,pred0), rmse(resp,pred1)
    n_help = int(np.sum(err1 < err0))
    # Descriptive deletion diagnostic: remove one model's held-out error at a
    # time WITHOUT retraining the LOOCV models. This is not independent CV.
    deleted = []
    for i in range(len(d)):
        keep = np.arange(len(d)) != i
        v0, v1 = rmse(resp[keep],pred0[keep]), rmse(resp[keep],pred1[keep])
        deleted.append(100*(v0-v1)/v0)
    stats = {
        "n_models": int(len(d)),
        "spearman_historical_vs_response": float(rho),
        "spearman_p_unadjusted": float(p),
        "partial_rank_R1_vs_response_given_historical_EHD": prho,
        "LOOCV_RMSE_EHD_only_degC_d": score0,
        "LOOCV_RMSE_EHD_plus_R1_degC_d": score1,
        "LOOCV_RMSE_reduction_percent": 100*(score0-score1)/score0,
        "LOOCV_R2_EHD_only": r2(resp,pred0),
        "LOOCV_R2_EHD_plus_R1": r2(resp,pred1),
        "n_models_with_lower_heldout_absolute_error": n_help,
        "n_models_with_higher_heldout_absolute_error": int(np.sum(err1>err0)),
        "descriptive_one_model_deletion_min_RMSE_improvement_percent": float(np.min(deleted)),
        "descriptive_one_model_deletion_max_RMSE_improvement_percent": float(np.max(deleted)),
        "important_caveat": (
            "The study authors confirm that E-OBS and CMIP6 seasons and historical "
            "periods were harmonized upstream; this CSV-only plot does not independently "
            "verify those preprocessing steps. LOOCV across related models is not "
            "independent model-family validation."
        )
    }
    return stats, (xres,yres,err0,err1)


def panel_tag(ax, text):
    ax.text(-.18, 1.14, text, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", ha="left", va="center", color=INK, clip_on=False)


def plot_figure(d, stats, arrays, out, label_models=False):
    xres, yres, e0, e1 = arrays
    set_style()
    # 183 mm wide: typical double-column publication format.
    fig, axs = plt.subplots(1,3,figsize=(7.20,2.94))
    fig.subplots_adjust(left=.077, right=.99, bottom=.245, top=.87, wspace=.51)
    axa, axb, axc = axs
    
    # a. All errors computed on the same common European/R1-supported mask.
    axa.scatter(d.historical_EHD_RMSE, d.response_curve_RMSE,
                s=26, facecolor=NAVY, edgecolor="white", lw=.35, zorder=3)
    axa.set_title("Historical vs response errors", pad=12)
    axa.set_xlabel("Historical EHD RMSE\n(°C d)", labelpad=5)
    axa.set_ylabel("Response-curve RMSE\n(°C d)", labelpad=5)
    axa.text(.05,.965,
             rf"Spearman $\rho$ = {stats['spearman_historical_vs_response']:.2f}",
             transform=axa.transAxes, ha="left", va="top", fontsize=7.6, color=INK)
    axa.margins(x=.105,y=.18)
    if label_models:
        for row in d.itertuples():
            axa.annotate(row.model,(row.historical_EHD_RMSE,row.response_curve_RMSE),
                         xytext=(3,1),textcoords="offset points",fontsize=4.9)
    panel_tag(axa,"a")

    # b. Held-out absolute-error improvement; markers reinforce direction.
    improved = e1 < e0
    lim = max(e0.max(),e1.max())*1.08
    axb.plot([0,lim],[0,lim],color=GREY,ls=(0,(3,2)),lw=.9,zorder=1)
    axb.scatter(e0[improved], e1[improved], s=27, marker="o",
                c=TEAL, edgecolors="white", lw=.35,zorder=3)
    axb.scatter(e0[~improved],e1[~improved],s=32,marker="^",
                c=RUST,edgecolors="white",lw=.35,zorder=3)
    axb.set(xlim=(0,lim),ylim=(0,lim))
    axb.set_aspect("equal", adjustable="box")
    axb.set_title("Additional value of $R_1$", pad=12)
    axb.set_xlabel("Held-out absolute error\nEHD only (°C d)",labelpad=5)
    axb.set_ylabel("Held-out absolute error\nEHD + $R_1$ (°C d)",labelpad=5)
    axb.text(.045,.965,
             "LOOCV RMSE (°C d)\n"
             f"{stats['LOOCV_RMSE_EHD_only_degC_d']:.3f} → "
             f"{stats['LOOCV_RMSE_EHD_plus_R1_degC_d']:.3f} "
             f"(−{stats['LOOCV_RMSE_reduction_percent']:.1f}%)\n"
             f"{stats['n_models_with_lower_heldout_absolute_error']}/{stats['n_models']} improve",
             transform=axb.transAxes, ha="left",va="top",fontsize=7.15,
             color=INK, linespacing=1.3)
    # In-figure legend: nonredundant and colorblind-aware.
    handles = [Line2D([],[],ls="",marker="o",markersize=4,markerfacecolor=TEAL,
                      markeredgecolor="none",label="Lower error"),
               Line2D([],[],ls="",marker="^",markersize=4,markerfacecolor=RUST,
                      markeredgecolor="none",label="Higher error")]
    axb.legend(handles=handles,loc="lower right",fontsize=6.1,frameon=False,
               borderpad=0,handletextpad=.35,labelspacing=.25)
    panel_tag(axb,"b")

    # c. Partial rank association, no causal interpretation implied.
    axc.axhline(0,color=LIGHT,lw=.65,zorder=0)
    axc.axvline(0,color=LIGHT,lw=.65,zorder=0)
    axc.scatter(xres,yres,s=26,facecolor=NAVY,edgecolor="white",lw=.35,zorder=3)
    # Ordinary least-squares line through the rank-residual values.
    slope,intercept = np.polyfit(xres,yres,1)
    xr = np.array([xres.min(),xres.max()])
    axc.plot(xr,slope*xr+intercept,color=RUST,lw=1.15,zorder=2)
    axc.set_title("Partial $R_1$ association",pad=12)
    axc.set_xlabel("$R_1$-error rank residual",labelpad=5)
    axc.set_ylabel("Response-error rank residual",labelpad=5)
    axc.text(.05,.965,
             rf"Partial rank $\rho$ = {stats['partial_rank_R1_vs_response_given_historical_EHD']:.2f}",
             transform=axc.transAxes,ha="left",va="top",fontsize=7.6,color=INK)
    axc.margins(x=.11,y=.14)
    panel_tag(axc,"c")

    out.parent.mkdir(parents=True,exist_ok=True)
    for ext in ("png","pdf","svg"):
        fig.savefig(out.parent/(out.name+"_three_panel."+ext),
                    dpi=600,bbox_inches="tight",pad_inches=.075)
    plt.close(fig)


def main():
    args = parse_args()
    if not args.csv.exists():
        raise FileNotFoundError(f"Missing CSV: {args.csv}\n"
            "Pass --csv <path-to-Fig7_four_panel_incremental_R1_LOOCV.csv>")
    df = load_and_check(args.csv)
    stats, arr = compute_stats(df)
    plot_figure(df,stats,arr,args.out,args.label_models)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    stats_path = args.out.parent/(args.out.name+"_three_panel_stats.json")
    stats_path.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8")
    print("Three-panel Figure 7 created:")
    for ext in ("png","pdf","svg"):
        print(" ",args.out.parent/(args.out.name+"_three_panel."+ext))
    print(" ",stats_path)
    print("Spearman rho =",round(stats["spearman_historical_vs_response"],3))
    print("LOOCV RMSE reduction =",round(stats["LOOCV_RMSE_reduction_percent"],1),"%")
    print("Partial rank rho =",round(stats["partial_rank_R1_vs_response_given_historical_EHD"],3))


if __name__ == "__main__":
    main()
