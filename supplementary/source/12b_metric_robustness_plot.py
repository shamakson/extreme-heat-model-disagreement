#!/usr/bin/env python3
"""
12b_metric_robustness_plot.py

Companion analysis/plotting script for 12_metric_robustness_compute.py.

Tasks
-----
1. Repeat the fully crossed historical-distribution x projected-local-warming
   experiment for P95 exceedance-frequency response.
2. Validate interpolation of the empirical frequency shift-response curves
   against each model's exact native pairing.
3. Produce two supplementary figures:

   FigS_metric_robustness_future
       Future 2071--2100 changes in P95 exceedance frequency,
       P95 >=3-day persistent-heat days, and P99 EHD.

   FigS_metric_robustness_equalwarming_crossed
       +1 degC controlled historical responses and the crossed P95-frequency
       variance partition.

Outputs
-------
    diagnostics/robustness/metric_package/
        F95_crossed_partition_global.csv
        F95_crossed_partition_regional.csv
        metric_package_summary.csv
        metric_package_QA.csv

    figures/supplementary/
        FigS_metric_robustness_future.png/.pdf
        FigS_metric_robustness_equalwarming_crossed.png/.pdf
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr


# =============================================================================
# PATHS
# =============================================================================

COMMON_FILE = Path("diagnostics/ensemble/Fig4_common_grid_predictors.nc")
OUTDIR = Path("diagnostics/robustness/metric_package")
PER_MODEL_DIR = OUTDIR / "per_model"
GLOBAL_CSV = OUTDIR / "metric_global_diagnostics.csv"
REGIONAL_CSV = OUTDIR / "metric_regional_diagnostics.csv"

CROSS_GLOBAL_CSV = OUTDIR / "F95_crossed_partition_global.csv"
CROSS_REGIONAL_CSV = OUTDIR / "F95_crossed_partition_regional.csv"
SUMMARY_CSV = OUTDIR / "metric_package_summary.csv"
QA_CSV = OUTDIR / "metric_package_QA.csv"

FIGDIR = Path("figures/supplementary")
FIGDIR.mkdir(parents=True, exist_ok=True)

FUTURE_PNG = FIGDIR / "FigS_metric_robustness_future.png"
FUTURE_PDF = FIGDIR / "FigS_metric_robustness_future.pdf"
CONTROL_PNG = FIGDIR / "FigS_metric_robustness_equalwarming_crossed.png"
CONTROL_PDF = FIGDIR / "FigS_metric_robustness_equalwarming_crossed.pdf"

REGIONS = [
    ("90–60°S", -90.0, -60.0),
    ("60–30°S", -60.0, -30.0),
    ("30°S–0°", -30.0, 0.0),
    ("0–30°N", 0.0, 30.0),
    ("30–60°N", 30.0, 60.0),
    ("60–90°N", 60.0, 90.0001),
]

# Component colors aligned with the main paper.
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
GREY = "#777777"
HIST_COLOR = "#E69F00"
WARM_COLOR = "#0072B2"
INTER_COLOR = "#999999"

EARTH_RADIUS = 6_371_000.0


# =============================================================================
# STYLE
# =============================================================================

def set_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "axes.labelweight": "bold",
            "axes.titlesize": 7.8,
            "axes.titleweight": "bold",
            "xtick.labelsize": 5.5,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.5,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.0,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")


def panel_label(ax, letter):
    ax.text(
        -0.13, 1.03, letter,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        ha="left", va="bottom", clip_on=False,
    )


# =============================================================================
# LOADERS
# =============================================================================

def load_models():
    with xr.open_dataset(COMMON_FILE) as ds:
        return [str(x) for x in ds["model"].values]


def load_metric_data():
    if not GLOBAL_CSV.exists() or not REGIONAL_CSV.exists():
        raise RuntimeError("Run 12_metric_robustness_compute.py first")
    return pd.read_csv(GLOBAL_CSV), pd.read_csv(REGIONAL_CSV)


def load_cross_inputs(models):
    curves = []
    warming = []
    exact_shift = []
    actual = []
    landshare = []
    shift_coord = None
    lat = None
    lon = None

    for model in models:
        path = PER_MODEL_DIR / f"{model}_metric_robustness_5deg.nc"
        if not path.exists():
            raise RuntimeError(f"Missing per-model metric file: {path}")
        with xr.open_dataset(path) as ds:
            if shift_coord is None:
                shift_coord = np.asarray(ds["shift"].values, dtype=float)
                lat = np.asarray(ds["lat"].values, dtype=float)
                lon = np.asarray(ds["lon"].values, dtype=float)
            curves.append(np.asarray(ds["freq_shift_response"].values, dtype=float))
            warming.append(np.asarray(ds["delta_mu"].values, dtype=float))
            exact_shift.append(np.asarray(ds["shiftF95_exact"].values, dtype=float))
            actual.append(np.asarray(ds["dF95"].values, dtype=float))
            landshare.append(np.asarray(ds["analysis_land_share"].values, dtype=float))

    return (
        np.asarray(curves),
        np.asarray(warming),
        np.asarray(exact_shift),
        np.asarray(actual),
        np.asarray(landshare),
        shift_coord,
        lat,
        lon,
    )


# =============================================================================
# COMMON-GRID AREA WEIGHTS
# =============================================================================

def cell_area_weights(lat_centers, lon_centers, landshare_models):
    dlat = np.deg2rad(5.0)
    dlon = np.deg2rad(5.0)
    latc = np.deg2rad(lat_centers)
    south = latc - dlat / 2.0
    north = latc + dlat / 2.0
    area_lat = EARTH_RADIUS ** 2 * dlon * (np.sin(north) - np.sin(south))
    area = area_lat[:, None] * np.ones((1, len(lon_centers)))
    median_landshare = np.nanmedian(landshare_models, axis=0)
    return area * median_landshare


# =============================================================================
# FULLY CROSSED P95-FREQUENCY EXPERIMENT
# =============================================================================

def interp_curve(shifts, response, target):
    valid = np.isfinite(shifts) & np.isfinite(response)
    if valid.sum() < 2 or not np.isfinite(target):
        return np.nan
    x = shifts[valid]
    y = response[valid]
    if target < x.min() or target > x.max():
        return np.nan
    return float(np.interp(target, x, y))


def crossed_partition(models):
    (
        curves, warming, exact_shift, actual, landshare,
        shifts, lat, lon,
    ) = load_cross_inputs(models)

    nmodel, nshift, nlat, nlon = curves.shape
    if nmodel != len(models):
        raise RuntimeError("Cross input model count mismatch")

    fH = np.full((nlat, nlon), np.nan)
    fW = np.full((nlat, nlon), np.nan)
    fHW = np.full((nlat, nlon), np.nan)
    diag_error = np.full((nmodel, nlat, nlon), np.nan)

    # Strict balanced support: every historical response curve and every warming
    # model must be represented in the 5-degree cell.
    support = (
        np.all(np.isfinite(warming), axis=0)
        & np.all(np.isfinite(exact_shift), axis=0)
        & np.all(np.isfinite(curves[:, 0, :, :]), axis=0)
        & np.all(np.isfinite(curves[:, -1, :, :]), axis=0)
    )

    for iy in range(nlat):
        for ix in range(nlon):
            if not support[iy, ix]:
                continue

            S = np.full((nmodel, nmodel), np.nan)
            for i in range(nmodel):
                curve = curves[i, :, iy, ix]
                for j in range(nmodel):
                    S[i, j] = interp_curve(shifts, curve, warming[j, iy, ix])

            if not np.all(np.isfinite(S)):
                continue

            grand = S.mean()
            H = S.mean(axis=1) - grand
            W = S.mean(axis=0) - grand
            interaction = S - grand - H[:, None] - W[None, :]

            ssH = nmodel * np.sum(H ** 2)
            ssW = nmodel * np.sum(W ** 2)
            ssHW = np.sum(interaction ** 2)
            ssT = np.sum((S - grand) ** 2)

            if ssT <= 0:
                continue

            fH[iy, ix] = ssH / ssT
            fW[iy, ix] = ssW / ssT
            fHW[iy, ix] = ssHW / ssT

            for i in range(nmodel):
                diag_error[i, iy, ix] = S[i, i] - exact_shift[i, iy, ix]

    weight = cell_area_weights(lat, lon, landshare)
    valid = np.isfinite(fH) & np.isfinite(fW) & np.isfinite(fHW) & np.isfinite(weight) & (weight > 0)

    def wmean(arr, mask):
        m = mask & np.isfinite(arr)
        return float(np.sum(arr[m] * weight[m]) / np.sum(weight[m]))

    global_rec = {
        "historical_distribution_pct": 100.0 * wmean(fH, valid),
        "mean_warming_pct": 100.0 * wmean(fW, valid),
        "interaction_pct": 100.0 * wmean(fHW, valid),
        "n_supported_5deg_cells": int(valid.sum()),
    }
    pd.DataFrame([global_rec]).to_csv(CROSS_GLOBAL_CSV, index=False)

    regional_records = []
    lat2d = np.broadcast_to(lat[:, None], (len(lat), len(lon)))
    for idx, (name, lower, upper) in enumerate(REGIONS):
        if idx == len(REGIONS) - 1:
            rmask = valid & (lat2d >= lower) & (lat2d <= upper)
        else:
            rmask = valid & (lat2d >= lower) & (lat2d < upper)
        regional_records.append(
            {
                "region": name,
                "historical_distribution_pct": 100.0 * wmean(fH, rmask),
                "mean_warming_pct": 100.0 * wmean(fW, rmask),
                "interaction_pct": 100.0 * wmean(fHW, rmask),
                "n_supported_5deg_cells": int(rmask.sum()),
            }
        )
    regional_df = pd.DataFrame(regional_records)
    regional_df.to_csv(CROSS_REGIONAL_CSV, index=False)

    # Area-weighted diagonal interpolation QA across all model-cell pairs.
    errs = []
    weights = []
    for i in range(nmodel):
        m = valid & np.isfinite(diag_error[i])
        errs.append(diag_error[i][m])
        weights.append(weight[m])
    errs = np.concatenate(errs) if errs else np.array([])
    weights = np.concatenate(weights) if weights else np.array([])
    diag_rmse = float(np.sqrt(np.sum(weights * errs ** 2) / np.sum(weights)))
    diag_bias = float(np.sum(weights * errs) / np.sum(weights))

    closure = np.nanmax(np.abs((fH + fW + fHW) - 1.0)) * 100.0

    qa = {
        "crossed_models": nmodel,
        "supported_5deg_cells": int(valid.sum()),
        "variance_fraction_max_closure_error_pp": float(closure),
        "frequency_crossed_diagonal_rmse_days": diag_rmse,
        "frequency_crossed_diagonal_bias_days": diag_bias,
        "minimum_local_warming_C": float(np.nanmin(warming[:, valid])),
        "maximum_local_warming_C": float(np.nanmax(warming[:, valid])),
        "shift_grid_min_C": float(shifts.min()),
        "shift_grid_max_C": float(shifts.max()),
    }

    return global_rec, regional_df, qa


# =============================================================================
# SUMMARY TABLE
# =============================================================================

def distribution_stats(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return {
        "q10": float(np.percentile(v, 10)),
        "q25": float(np.percentile(v, 25)),
        "median": float(np.median(v)),
        "q75": float(np.percentile(v, 75)),
        "q90": float(np.percentile(v, 90)),
        "mean": float(np.mean(v)),
    }


def make_summary(global_df, regional_df, cross_global, cross_regional):
    rows = []
    metrics = [
        "dF95", "shiftF95", "DF95",
        "dH95_3", "shiftH95_3", "DH95_3",
        "dB99", "I99", "R99", "D99",
        "eq1_dF95", "eq1_dH95_3", "eq1_dB99", "eq1_I99", "eq1_R99",
    ]
    for metric in metrics:
        rows.append({"scope": "global_model_distribution", "region": "Global land", "metric": metric, **distribution_stats(global_df[metric])})

    for name, _, _ in REGIONS:
        sub = regional_df.loc[regional_df["region"] == name]
        for metric in ["dF95", "shiftF95", "DF95", "dH95_3", "shiftH95_3", "DH95_3", "dB99", "I99", "R99", "D99"]:
            rows.append({"scope": "regional_model_distribution", "region": name, "metric": metric, **distribution_stats(sub[metric])})

    rows.append(
        {
            "scope": "crossed_F95_global",
            "region": "Global land",
            "metric": "historical_distribution_pct",
            "q10": np.nan, "q25": np.nan, "median": cross_global["historical_distribution_pct"],
            "q75": np.nan, "q90": np.nan, "mean": cross_global["historical_distribution_pct"],
        }
    )
    rows.append(
        {
            "scope": "crossed_F95_global",
            "region": "Global land",
            "metric": "mean_warming_pct",
            "q10": np.nan, "q25": np.nan, "median": cross_global["mean_warming_pct"],
            "q75": np.nan, "q90": np.nan, "mean": cross_global["mean_warming_pct"],
        }
    )
    rows.append(
        {
            "scope": "crossed_F95_global",
            "region": "Global land",
            "metric": "interaction_pct",
            "q10": np.nan, "q25": np.nan, "median": cross_global["interaction_pct"],
            "q75": np.nan, "q90": np.nan, "mean": cross_global["interaction_pct"],
        }
    )

    out = pd.DataFrame(rows)
    out.to_csv(SUMMARY_CSV, index=False)
    return out


# =============================================================================
# BAR HELPERS
# =============================================================================

def signed_stack(ax, x, components, width=0.76):
    positive_bottom = np.zeros(len(x))
    negative_bottom = np.zeros(len(x))
    for values, color, label in components:
        values = np.asarray(values, dtype=float)
        pos = np.where(values >= 0, values, 0.0)
        neg = np.where(values < 0, values, 0.0)
        ax.bar(x, pos, width=width, bottom=positive_bottom, color=color, edgecolor="white", linewidth=0.25, label=label)
        ax.bar(x, neg, width=width, bottom=negative_bottom, color=color, edgecolor="white", linewidth=0.25)
        positive_bottom += pos
        negative_bottom += neg


def plot_global_metric(ax, df, total, components, title, ylabel, letter):
    d = df.sort_values(total).reset_index(drop=True)
    x = np.arange(len(d))
    signed_stack(ax, x, [(d[v], c, lab) for v, c, lab in components])
    ax.scatter(x, d[total], s=9, color="black", zorder=5)
    ax.axhline(0, color="0.5", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(d["source_id"], rotation=70, ha="right")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_title(title, loc="left", pad=4)
    panel_label(ax, letter)
    clean_axis(ax)


def plot_regional_metric(ax, regional_df, total, components, title, ylabel, letter):
    order = {name: i for i, (name, _, _) in enumerate(REGIONS)}
    m = regional_df.groupby("region", as_index=False)[[total] + [v for v, _, _ in components]].mean()
    m["_order"] = m["region"].map(order)
    m = m.sort_values("_order")
    x = np.arange(len(m))
    signed_stack(ax, x, [(m[v], c, lab) for v, c, lab in components])
    ax.scatter(x, m[total], s=11, color="black", zorder=5)
    ax.axhline(0, color="0.5", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(m["region"], rotation=34, ha="right")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_title(title, loc="left", pad=4)
    panel_label(ax, letter)
    clean_axis(ax)


# =============================================================================
# FIGURE 1: FUTURE METRIC ROBUSTNESS
# =============================================================================

def make_future_figure(global_df, regional_df):
    set_style()
    fig, axes = plt.subplots(2, 3, figsize=(10.3, 5.8))

    plot_global_metric(
        axes[0, 0], global_df, "dF95",
        [("shiftF95", ORANGE, "Uniform-translation response"), ("DF95", GREEN, "Residual")],
        "P95 exceedance frequency", "Change (days)", "a",
    )
    plot_regional_metric(
        axes[0, 1], regional_df, "dF95",
        [("shiftF95", ORANGE, "Uniform-translation response"), ("DF95", GREEN, "Residual")],
        "Regional P95 exceedance frequency", "Change (days)", "b",
    )

    plot_global_metric(
        axes[0, 2], global_df, "dH95_3",
        [("shiftH95_3", ORANGE, "Uniform-translation response"), ("DH95_3", GREEN, "Residual")],
        "P95 persistent-heat days", "Change (days)", "c",
    )
    plot_regional_metric(
        axes[1, 0], regional_df, "dH95_3",
        [("shiftH95_3", ORANGE, "Uniform-translation response"), ("DH95_3", GREEN, "Residual")],
        "Regional persistent-heat days", "Change (days)", "d",
    )

    plot_global_metric(
        axes[1, 1], global_df, "dB99",
        [("I99", BLUE, "Intensification"), ("R99", ORANGE, "Exceedance expansion"), ("D99", GREEN, "Distribution-change residual")],
        "P99 EHD", r"Change ($^\circ$C d)", "e",
    )
    plot_regional_metric(
        axes[1, 2], regional_df, "dB99",
        [("I99", BLUE, "Intensification"), ("R99", ORANGE, "Exceedance expansion"), ("D99", GREEN, "Distribution-change residual")],
        "Regional P99 EHD", r"Change ($^\circ$C d)", "f",
    )

    # Compact shared legend with unique labels.
    handles = [
        mpl.patches.Patch(color=BLUE, label="Intensification"),
        mpl.patches.Patch(color=ORANGE, label="Shift/expansion"),
        mpl.patches.Patch(color=GREEN, label="Residual"),
        mpl.lines.Line2D([], [], marker="o", color="black", linestyle="None", markersize=4, label="Simulated change"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.96, bottom=0.22, wspace=0.34, hspace=0.55)
    fig.savefig(FUTURE_PNG, dpi=600, facecolor="white")
    fig.savefig(FUTURE_PDF, facecolor="white")
    plt.close(fig)


# =============================================================================
# FIGURE 2: CONTROLLED WARMING + CROSSED FREQUENCY PARTITION
# =============================================================================

def equal_warming_panel(ax, global_df, metric, title, ylabel, letter, components=None):
    d = global_df.sort_values(metric).reset_index(drop=True)
    x = np.arange(len(d))

    if components is None:
        ax.scatter(x, d[metric], s=19, color="0.25", zorder=3)
    else:
        signed_stack(ax, x, [(d[v], c, lab) for v, c, lab in components], width=0.70)
        ax.scatter(x, d[metric], s=8, color="black", zorder=5)

    ax.axhline(0, color="0.5", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(d["source_id"], rotation=70, ha="right")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_title(title, loc="left", pad=4)
    panel_label(ax, letter)
    clean_axis(ax)


def crossed_panel(ax, cross_global, cross_regional, letter):
    labels = ["Global"] + cross_regional["region"].tolist()
    H = np.array([cross_global["historical_distribution_pct"]] + cross_regional["historical_distribution_pct"].tolist())
    W = np.array([cross_global["mean_warming_pct"]] + cross_regional["mean_warming_pct"].tolist())
    HW = np.array([cross_global["interaction_pct"]] + cross_regional["interaction_pct"].tolist())
    x = np.arange(len(labels))

    ax.bar(x, H, color=HIST_COLOR, edgecolor="white", linewidth=0.25, label="Historical distribution")
    ax.bar(x, W, bottom=H, color=WARM_COLOR, edgecolor="white", linewidth=0.25, label="Mean warming")
    ax.bar(x, HW, bottom=H + W, color=INTER_COLOR, edgecolor="white", linewidth=0.25, label="Interaction")
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=34, ha="right")
    ax.set_ylabel("Variance contribution (%)", fontweight="bold")
    ax.set_title("Crossed P95-frequency response", loc="left", pad=4)
    panel_label(ax, letter)
    clean_axis(ax)
    ax.legend(frameon=False, ncol=1, loc="lower left", fontsize=5.1)


def make_control_figure(global_df, cross_global, cross_regional):
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.8))

    equal_warming_panel(
        axes[0, 0], global_df, "eq1_dF95",
        "+1°C P95 exceedance-frequency response", "Response (days)", "a",
    )
    equal_warming_panel(
        axes[0, 1], global_df, "eq1_dH95_3",
        "+1°C persistent-heat-day response", "Response (days)", "b",
    )
    equal_warming_panel(
        axes[1, 0], global_df, "eq1_dB99",
        "+1°C P99 EHD response", r"Response ($^\circ$C d)", "c",
        components=[("eq1_I99", BLUE, "Intensification"), ("eq1_R99", ORANGE, "Exceedance expansion")],
    )
    crossed_panel(axes[1, 1], cross_global, cross_regional, "d")

    fig.subplots_adjust(left=0.085, right=0.985, top=0.96, bottom=0.22, wspace=0.33, hspace=0.55)
    fig.savefig(CONTROL_PNG, dpi=600, facecolor="white")
    fig.savefig(CONTROL_PDF, facecolor="white")
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "=" * 78)
    print("FINAL METRIC ROBUSTNESS PACKAGE — CROSSED ANALYSIS AND PLOTS")
    print("=" * 78)

    models = load_models()
    global_df, regional_df = load_metric_data()

    missing = sorted(set(models) - set(global_df["source_id"].astype(str)))
    if missing:
        raise RuntimeError(f"Metric computation incomplete. Missing: {missing}")

    cross_global, cross_regional, cross_qa = crossed_partition(models)
    make_summary(global_df, regional_df, cross_global, cross_regional)
    make_future_figure(global_df, regional_df)
    make_control_figure(global_df, cross_global, cross_regional)

    compute_qa = pd.read_csv(OUTDIR / "metric_compute_QA.csv").iloc[0].to_dict()
    qa = {**compute_qa, **cross_qa}
    pd.DataFrame([qa]).to_csv(QA_CSV, index=False)

    print("\nP95 exceedance-frequency crossed partition")
    print("------------------------------------------")
    print(f"Historical distribution: {cross_global['historical_distribution_pct']:.1f}%")
    print(f"Mean warming:            {cross_global['mean_warming_pct']:.1f}%")
    print(f"Interaction:             {cross_global['interaction_pct']:.1f}%")
    print(f"Supported 5° cells:      {cross_global['n_supported_5deg_cells']}")
    print(f"Diagonal RMSE:           {cross_qa['frequency_crossed_diagonal_rmse_days']:.3f} days")
    print(f"Diagonal bias:           {cross_qa['frequency_crossed_diagonal_bias_days']:.3f} days")
    print(f"Partition closure:       {cross_qa['variance_fraction_max_closure_error_pp']:.3e} pp")

    print("\nOutputs")
    print("-------")
    for path in [
        CROSS_GLOBAL_CSV, CROSS_REGIONAL_CSV, SUMMARY_CSV, QA_CSV,
        FUTURE_PNG, FUTURE_PDF, CONTROL_PNG, CONTROL_PDF,
    ]:
        print(path)


if __name__ == "__main__":
    main()
