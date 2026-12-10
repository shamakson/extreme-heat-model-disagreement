#!/usr/bin/env python3
"""
Combined-paper Figure 1 — similar reference extreme-heat burden can maskContrasting exceedance expansion
contrasting responses to identical warming.

This script connects the existing observational workflow used for the GRL
matched-climate and balanced-matching figures. It does not recompute the
one-to-one matching analysis: panels d-e read the cached Script 14 summary.
Panels a-c are reconstructed from the same E-OBS / Script 13 inputs used by
the existing matched-trajectory figure.

Panels
------
(a) Threshold-relative 1991-2020 JJA distributions for the matched Ukraine
    and Italy blocks. Successive 1 C reference-temperature source bands are
    shaded.
(b) Controlled EHD trajectories B(delta) from 0 to +4 C.
(c) Exact exceedance-expansion contribution during each 1 C increment.
(d) Directional consistency across 1000 randomized one-to-one matchings:
    fraction of pairs for which the higher-R1 member has greater expansion
    from the deeper, non-overlapping source band.
(e) Europe-wide expansion contrast for Q1 versus Q4 of within-pair Delta R1.

Terminology
-----------
The numerical quantity previously labelled "recruitment" is unchanged. In
this combined-paper figure it is labelled "exceedance expansion" (X): burden
from temperatures that were below the historical threshold and enter
exceedance under the imposed warming.

Inputs
------
data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc
data/derived/europe_reference_diagnostics_v31_strict_europe.nc
data/derived/recruitment_potential_blocks_v31.csv
data/derived/recruitment_potential_curves_v31.csv
outputs/subthreshold_persistence/one_to_one_interval_summary.csv

Outputs
-------
outputs/main_figures/figure1_observed_response_heterogeneity.png
outputs/main_figures/figure1_observed_response_heterogeneity.pdf
outputs/main_figures/figure1_observed_response_heterogeneity.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import xarray as xr

from threshold_recruitment.eobs import open_eobs_tg, select_jja


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

BAND_ORDER = ["1_to_2C", "2_to_3C", "3_to_4C"]
BAND_LABELS = [r"$+1\to+2$", r"$+2\to+3$", r"$+3\to+4$"]
SCOPES = [
    ("europe", "Europe"),
    ("same_ar6", "Same AR6"),
    ("same_country", "Same country"),
]

# Restrained, colour-blind-friendly palette. The same pair colours are used
# throughout panels a-c; matching scopes use distinct symbols and colours.
COL_UKRAINE = "#3B6FB6"
COL_ITALY = "#D9792B"
COL_EUROPE = "#3B6FB6"
COL_AR6 = "#D9792B"
COL_COUNTRY = "#4B8B5A"
COL_Q1 = "#3B6FB6"
COL_Q4 = "#D9792B"
GREY = "#6F6F6F"
LIGHT_GREY = "#D7D7D7"


# -----------------------------------------------------------------------------
# Helpers carried over from the existing matched-trajectory workflow
# -----------------------------------------------------------------------------

def block_bounds_from_lower(lat_block, lon_block, resolution):
    return (
        float(lat_block),
        float(lat_block + resolution),
        float(lon_block),
        float(lon_block + resolution),
    )


def select_window(da, coord, lower, upper):
    values = np.asarray(da[coord].values, dtype=float)
    keep = values[(values >= lower) & (values < upper)]
    if len(keep) == 0:
        raise ValueError(f"No {coord} coordinates in [{lower}, {upper}).")
    return da.sel({coord: keep})


def nearest_block(blocks, latitude, longitude):
    d2 = (
        (blocks["latitude"].to_numpy(float) - float(latitude)) ** 2
        + (blocks["longitude"].to_numpy(float) - float(longitude)) ** 2
    )
    return blocks.iloc[int(np.nanargmin(d2))]


def weighted_histogram(values, weights, bins):
    counts, edges = np.histogram(values, bins=bins, weights=weights)
    widths = np.diff(edges)
    total = np.sum(counts)
    density = np.divide(
        counts,
        total * widths,
        out=np.zeros_like(counts, dtype=float),
        where=(total > 0) & (widths > 0),
    )
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, density


def block_relative_samples(ref, strict, row, resolution):
    """Pool threshold-relative JJA samples for one 0.5-degree block."""
    lat0, lat1, lon0, lon1 = block_bounds_from_lower(
        float(row["lat_block"]),
        float(row["lon_block"]),
        resolution,
    )

    block = select_window(ref, "latitude", lat0, lat1)
    block = select_window(block, "longitude", lon0, lon1)

    mask = (
        strict["analysis_mask"]
        .sel(latitude=block.latitude, longitude=block.longitude)
        .values.astype(bool)
    )

    if "threshold" in strict:
        threshold = (
            strict["threshold"]
            .sel(latitude=block.latitude, longitude=block.longitude)
            .values
        )
    else:
        raw = block.load().values
        threshold = np.nanquantile(raw, 0.95, axis=0, method="linear")

    raw = block.load().values
    relative = raw - threshold[None, :, :]
    relative = np.where(mask[None, :, :], relative, np.nan)

    lat = np.asarray(block.latitude.values, dtype=float)
    area2 = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], mask.shape)
    weights3 = np.broadcast_to(area2[None, :, :], relative.shape)

    values = relative.reshape(-1)
    weights = weights3.reshape(-1)
    good = np.isfinite(values) & np.isfinite(weights)

    return values[good], weights[good], int(np.sum(mask))


def fetch_curve(curves, row):
    """Match one block in Script 13's long controlled-shift curve cache."""
    tol = 1e-6
    g = curves[
        np.isclose(
            curves["lat_block"].to_numpy(float),
            float(row["lat_block"]),
            atol=tol,
        )
        & np.isclose(
            curves["lon_block"].to_numpy(float),
            float(row["lon_block"]),
            atol=tol,
        )
    ].copy()

    if g.empty:
        raise RuntimeError(
            "Selected block not found in curve cache: "
            f"{row['lat_block']}, {row['lon_block']}"
        )

    return g.sort_values("delta_degC")


def ordered_band_frame(df):
    out = df.copy()
    out["band"] = pd.Categorical(out["band"], BAND_ORDER, ordered=True)
    return out.sort_values("band")


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False)


def panel_label(ax, label, x=-0.16, y=1.055):
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        clip_on=False,
    )


def require_columns(frame, columns, label):
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise KeyError(f"{label} missing required columns:\n" + "\n".join(missing))


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--eobs",
        default="data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc",
    )
    p.add_argument(
        "--strict-diagnostics",
        default="data/derived/europe_reference_diagnostics_v31_strict_europe.nc",
    )
    p.add_argument(
        "--block-cache",
        default="data/derived/recruitment_potential_blocks_v31.csv",
    )
    p.add_argument(
        "--curve-cache",
        default="data/derived/recruitment_potential_curves_v31.csv",
    )
    p.add_argument(
        "--interval-summary",
        default=(
            "outputs/subthreshold_persistence/"
            "one_to_one_interval_summary.csv"
        ),
    )

    # Same flagship pair used in the current GRL matched-trajectory figure.
    p.add_argument("--ukraine-lat", type=float, default=46.7495)
    p.add_argument("--ukraine-lon", type=float, default=35.2499)
    p.add_argument("--italy-lat", type=float, default=45.2495)
    p.add_argument("--italy-lon", type=float, default=8.2499)

    p.add_argument("--block-resolution", type=float, default=0.5)
    p.add_argument("--chunks-time", type=int, default=365)
    p.add_argument("--hist-bin-width", type=float, default=0.15)
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument(
        "--output-prefix",
        default=(
            "outputs/main_figures/"
            "figure1_observed_response_heterogeneity"
        ),
    )

    args = p.parse_args()

    for f in [
        args.eobs,
        args.strict_diagnostics,
        args.block_cache,
        args.curve_cache,
        args.interval_summary,
    ]:
        if not Path(f).exists():
            raise FileNotFoundError(
                f"Required input not found: {f}\n"
                "Run the existing observational workflow first."
            )

    out = Path(args.output_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)

    blocks = pd.read_csv(args.block_cache)
    curves = pd.read_csv(args.curve_cache)
    intervals = pd.read_csv(args.interval_summary)

    require_columns(
        blocks,
        [
            "lat_block",
            "lon_block",
            "latitude",
            "longitude",
            "baseline_ehd",
            "r_1C",
            "rp_1C_degCday",
            "recruitment_1_to_2C_degCday",
            "recruitment_2_to_3C_degCday",
            "recruitment_3_to_4C_degCday",
        ],
        "Block cache",
    )
    require_columns(
        curves,
        ["lat_block", "lon_block", "delta_degC", "ehd_degCday"],
        "Curve cache",
    )
    require_columns(
        intervals,
        [
            "scope",
            "band",
            "concordance_pct_q05",
            "concordance_pct_median",
            "concordance_pct_q95",
            "Q1_contrast_pct_q05",
            "Q1_contrast_pct_median",
            "Q1_contrast_pct_q95",
            "Q4_contrast_pct_q05",
            "Q4_contrast_pct_median",
            "Q4_contrast_pct_q95",
        ],
        "One-to-one interval summary",
    )

    ukr = nearest_block(blocks, args.ukraine_lat, args.ukraine_lon)
    ita = nearest_block(blocks, args.italy_lat, args.italy_lon)

    if (
        float(ukr["lat_block"]) == float(ita["lat_block"])
        and float(ukr["lon_block"]) == float(ita["lon_block"])
    ):
        raise RuntimeError("Ukraine and Italy defaults resolved to the same block.")

    strict = xr.open_dataset(args.strict_diagnostics)
    tg = open_eobs_tg(args.eobs, chunks={"time": int(args.chunks_time)})
    ref = select_jja(tg, 1991, 2020)

    ukr_values, ukr_weights, ukr_n = block_relative_samples(
        ref, strict, ukr, args.block_resolution
    )
    ita_values, ita_weights, ita_n = block_relative_samples(
        ref, strict, ita, args.block_resolution
    )

    ukr_curve = fetch_curve(curves, ukr)
    ita_curve = fetch_curve(curves, ita)

    # The combined paper uses 0 to +4 C. Restrict explicitly in case the cache
    # contains additional shifts.
    ukr_curve = ukr_curve[
        (ukr_curve["delta_degC"] >= 0.0)
        & (ukr_curve["delta_degC"] <= 4.0)
    ].copy()
    ita_curve = ita_curve[
        (ita_curve["delta_degC"] >= 0.0)
        & (ita_curve["delta_degC"] <= 4.0)
    ].copy()

    if ukr_curve.empty or ita_curve.empty:
        raise RuntimeError("Controlled-shift curve cache does not contain 0-4 C data.")
    if ukr_curve["delta_degC"].max() < 4.0 or ita_curve["delta_degC"].max() < 4.0:
        raise RuntimeError(
            "Controlled-shift curve cache stops below +4 C. "
            "Rerun Script 13 with the 0-4 C curve output."
        )

    baseline_diff_pct = (
        100.0
        * abs(float(ukr["baseline_ehd"]) - float(ita["baseline_ehd"]))
        / (0.5 * (float(ukr["baseline_ehd"]) + float(ita["baseline_ehd"])))
    )

    # Exact exceedance-expansion contributions. These are the same quantities
    # named recruitment_* in the existing cache; only the manuscript label changes.
    ukr_expansion = np.array(
        [
            float(ukr["rp_1C_degCday"]),
            float(ukr["recruitment_1_to_2C_degCday"]),
            float(ukr["recruitment_2_to_3C_degCday"]),
            float(ukr["recruitment_3_to_4C_degCday"]),
        ]
    )
    ita_expansion = np.array(
        [
            float(ita["rp_1C_degCday"]),
            float(ita["recruitment_1_to_2C_degCday"]),
            float(ita["recruitment_2_to_3C_degCday"]),
            float(ita["recruitment_3_to_4C_degCday"]),
        ]
    )

    # -------------------------------------------------------------------------
    # Nature-style figure settings
    # -------------------------------------------------------------------------
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.titlesize": 7.2,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": int(args.dpi),
        }
    )

    # GridSpec for figure layout
    fig = plt.figure(figsize=(7.20, 5.55))
    gs = GridSpec(
        nrows=2,
        ncols=6,
        figure=fig,
        height_ratios=[1.0, 0.90],
        hspace=0.35,
        wspace=0.88,
    )

    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[0, 4:6])
    ax_d = fig.add_subplot(gs[1, 0:3])
    ax_e = fig.add_subplot(gs[1, 3:6])

    # -------------------------------------------------------------------------
    # a — matched reference distributions
    # -------------------------------------------------------------------------
    pooled = np.concatenate([ukr_values, ita_values])
    lo = max(-6.0, float(np.nanpercentile(pooled, 0.5)))
    hi = min(2.5, float(np.nanpercentile(pooled, 99.8)))
    lo = min(lo, -4.1)
    hi = max(hi, 1.2)

    width = float(args.hist_bin_width)
    bins = np.arange(
        np.floor(lo / width) * width,
        np.ceil(hi / width) * width + width,
        width,
    )

    xc_u, yd_u = weighted_histogram(ukr_values, ukr_weights, bins)
    xc_i, yd_i = weighted_histogram(ita_values, ita_weights, bins)

    for lower, upper, alpha in [
        (-4.0, -3.0, 0.035),
        (-3.0, -2.0, 0.055),
        (-2.0, -1.0, 0.075),
        (-1.0, 0.0, 0.11),
    ]:
        ax_a.axvspan(lower, upper, color=GREY, alpha=alpha, lw=0, zorder=0)

    ax_a.plot(
        xc_u,
        yd_u,
        color=COL_UKRAINE,
        lw=1.35,
        label=rf"Ukraine ($R_1$={100*float(ukr['r_1C']):.1f}%)",
    )
    ax_a.plot(
        xc_i,
        yd_i,
        color=COL_ITALY,
        lw=1.35,
        label=rf"Italy ($R_1$={100*float(ita['r_1C']):.1f}%)",
    )
    ax_a.axvline(0.0, color="black", lw=0.8, ls="--")

    ymax = max(np.nanmax(yd_u), np.nanmax(yd_i))
    for xpos, text in [
        (-3.5, r"$3\to4$"),
        (-2.5, r"$2\to3$"),
        (-1.5, r"$1\to2$"),
        (-0.5, r"$0\to1$"),
    ]:
        ax_a.text(
            xpos,
            0.96 * ymax,
            text,
            ha="center",
            va="top",
            fontsize=5.8,
            color=GREY,
        )

    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(bottom=0)
    ax_a.set_xlabel(r"Reference, relative to local P95 ($^\circ$C)", fontweight="bold")
    ax_a.set_ylabel("Probability density", fontweight="bold")
    ax_a.set_title("Reference distribution", loc="left", pad=5, fontweight="bold")
    ax_a.legend(loc="lower left", handlelength=1.5, handletextpad=0.35)
    clean_axis(ax_a)
    panel_label(ax_a, "a")

    # -------------------------------------------------------------------------
    # b — controlled EHD trajectories
    # -------------------------------------------------------------------------
    ax_b.plot(
        ukr_curve["delta_degC"],
        ukr_curve["ehd_degCday"],
        color=COL_UKRAINE,
        lw=1.5,
        label="Ukraine",
    )
    ax_b.plot(
        ita_curve["delta_degC"],
        ita_curve["ehd_degCday"],
        color=COL_ITALY,
        lw=1.5,
        label="Italy",
    )

    for xline in [1.0, 2.0, 3.0, 4.0]:
        ax_b.axvline(xline, color=LIGHT_GREY, lw=0.55, zorder=0)

    ax_b.scatter([0.0], [float(ukr["baseline_ehd"])], s=12, color=COL_UKRAINE, zorder=5)
    ax_b.scatter([0.0], [float(ita["baseline_ehd"])], s=12, color=COL_ITALY, zorder=5)

    ax_b.text(
        0.04,
        0.95,
        (
            rf"$B_0$={float(ukr['baseline_ehd']):.2f} vs. "
            rf"{float(ita['baseline_ehd']):.2f} $^\circ$C d"
        ),
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=6.0,
    )

    ax_b.set_xlim(0.0, 4.0)
    ax_b.set_xticks([0, 1, 2, 3, 4])
    ax_b.set_xlabel(r"Controlled mean-temperature shift, $\delta$ ($^\circ$C)", fontweight="bold")
    ax_b.set_ylabel(r"EHD, $B(\delta)$ ($^\circ$C d)", fontweight="bold")
    ax_b.set_title("Response to identical warming", loc="left", pad=5, fontweight="bold")
    ax_b.legend(loc="center left")
    clean_axis(ax_b)
    panel_label(ax_b, "b")

    # -------------------------------------------------------------------------
    # c — exact exceedance expansion
    # -------------------------------------------------------------------------
    increment_labels = [r"$0\to+1$", r"$+1\to+2$", r"$+2\to+3$", r"$+3\to+4$"]
    xpos = np.arange(4)
    bar_width = 0.34

    ax_c.bar(
        xpos - 0.5 * bar_width,
        ukr_expansion,
        width=bar_width,
        color=COL_UKRAINE,
        label="Ukraine",
    )
    ax_c.bar(
        xpos + 0.5 * bar_width,
        ita_expansion,
        width=bar_width,
        color=COL_ITALY,
        label="Italy",
    )

    ax_c.set_xticks(xpos, increment_labels)
    ax_c.set_xlabel(r"Warming increment ($^\circ$C)", fontweight="bold")
    ax_c.set_ylabel(r"Exceedance expansion, $X$ ($^\circ$C d)", fontweight="bold")
    ax_c.set_title("Exceedance expansion", loc="left", pad=5, fontweight="bold")
    ax_c.legend(loc="upper left")
    clean_axis(ax_c)
    panel_label(ax_c, "c")

    # -------------------------------------------------------------------------
    # d — systematic one-to-one matched-climate test
    # -------------------------------------------------------------------------
    x = np.arange(3)
    scope_styles = {
        "europe": ("Europe", COL_EUROPE, "o", -0.08),
        "same_ar6": ("Same AR6", COL_AR6, "s", 0.0),
        "same_country": ("Same country", COL_COUNTRY, "^", 0.08),
    }

    for scope, (label, colour, marker, offset) in scope_styles.items():
        g = ordered_band_frame(intervals[intervals["scope"] == scope])
        if len(g) != 3:
            raise RuntimeError(f"Expected three bands for scope={scope!r}; found {len(g)}")

        yy = g["concordance_pct_median"].to_numpy(float)
        lower = yy - g["concordance_pct_q05"].to_numpy(float)
        upper = g["concordance_pct_q95"].to_numpy(float) - yy

        ax_d.errorbar(
            x + offset,
            yy,
            yerr=np.vstack([lower, upper]),
            color=colour,
            marker=marker,
            markersize=3.7,
            lw=1.05,
            elinewidth=0.8,
            capsize=2.0,
            capthick=0.7,
            label=label,
        )

    ax_d.axhline(50.0, color=GREY, lw=0.7, ls="--", zorder=0)
    ax_d.set_xticks(x, BAND_LABELS)
    ax_d.set_xlabel(r"Warming increment ($^\circ$C)", fontweight="bold")
    ax_d.set_ylabel(r"Directional consistency (%)", fontweight="bold")
    ax_d.set_title("Pattern persists across matched climates", loc="left", pad=5, fontweight="bold")
    ax_d.legend(loc="upper right")
    clean_axis(ax_d)
    panel_label(ax_d, "d", x=-0.10)

    # -------------------------------------------------------------------------
    # e — response contrast by Delta R1 quartile
    # -------------------------------------------------------------------------
    g = ordered_band_frame(intervals[intervals["scope"] == "europe"])
    if len(g) != 3:
        raise RuntimeError(f"Expected three Europe-wide bands; found {len(g)}")

    q1 = g["Q1_contrast_pct_median"].to_numpy(float)
    q1_lo = q1 - g["Q1_contrast_pct_q05"].to_numpy(float)
    q1_hi = g["Q1_contrast_pct_q95"].to_numpy(float) - q1

    q4 = g["Q4_contrast_pct_median"].to_numpy(float)
    q4_lo = q4 - g["Q4_contrast_pct_q05"].to_numpy(float)
    q4_hi = g["Q4_contrast_pct_q95"].to_numpy(float) - q4

    ax_e.errorbar(
        x,
        q1,
        yerr=np.vstack([q1_lo, q1_hi]),
        color=COL_Q1,
        marker="o",
        markersize=4.0,
        lw=1.2,
        elinewidth=0.8,
        capsize=2.0,
        capthick=0.7,
        label=r"Q1 $\Delta R_1$",
    )
    ax_e.errorbar(
        x,
        q4,
        yerr=np.vstack([q4_lo, q4_hi]),
        color=COL_Q4,
        marker="o",
        markersize=4.0,
        lw=1.2,
        elinewidth=0.8,
        capsize=2.0,
        capthick=0.7,
        label=r"Q4 $\Delta R_1$",
    )

    ax_e.axhline(0.0, color=GREY, lw=0.7, ls="--", zorder=0)
    ax_e.set_xticks(x, BAND_LABELS)
    ax_e.set_xlabel(r"Warming increment ($^\circ$C)", fontweight="bold")
    ax_e.set_ylabel("Relative exceedance-expansion (%)", fontweight="bold")
    ax_e.set_title(
        "Larger distribution contrasts",
        loc="left",
        pad=5,
        fontweight="bold",
    )
    ax_e.legend(loc="upper right")
    clean_axis(ax_e)
    panel_label(ax_e, "e", x=-0.10)

    fig.subplots_adjust(
        left=0.082,
        right=0.987,
        bottom=0.105,
        top=0.955,
    )

    png = out.with_suffix(".png")
    pdf = out.with_suffix(".pdf")
    txt = out.with_suffix(".txt")

    fig.savefig(png, dpi=int(args.dpi), bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    report = [
        "Combined-paper Figure 1 — observed response heterogeneity",
        "========================================================",
        "",
        "Matched illustrative pair:",
        (
            f"Ukraine centroid = {float(ukr['latitude']):.4f} N, "
            f"{float(ukr['longitude']):.4f} E"
        ),
        f"Ukraine native cells = {ukr_n}",
        f"Ukraine reference EHD = {float(ukr['baseline_ehd']):.6f} degC d",
        f"Ukraine R1 = {100*float(ukr['r_1C']):.6f}%",
        (
            f"Italy centroid = {float(ita['latitude']):.4f} N, "
            f"{float(ita['longitude']):.4f} E"
        ),
        f"Italy native cells = {ita_n}",
        f"Italy reference EHD = {float(ita['baseline_ehd']):.6f} degC d",
        f"Italy R1 = {100*float(ita['r_1C']):.6f}%",
        f"Symmetric reference-EHD difference = {baseline_diff_pct:.6f}%",
        "",
        "Exceedance expansion by warming increment (degC d):",
        "Ukraine: " + ", ".join(f"{v:.6f}" for v in ukr_expansion),
        "Italy: " + ", ".join(f"{v:.6f}" for v in ita_expansion),
        "",
        "Balanced one-to-one matching (cached Script 14 output):",
    ]

    for scope, label in SCOPES:
        report.append(f"{label}:")
        gg = ordered_band_frame(intervals[intervals["scope"] == scope])
        for _, r in gg.iterrows():
            report.append(
                f"- {r['band']}: concordance="
                f"{float(r['concordance_pct_median']):.2f}% "
                f"({float(r['concordance_pct_q05']):.2f}-"
                f"{float(r['concordance_pct_q95']):.2f})"
            )

    report.extend(["", "Europe-wide Q1/Q4 expansion contrasts:"])
    for _, r in g.iterrows():
        report.append(
            f"- {r['band']}: Q1="
            f"{float(r['Q1_contrast_pct_median']):.2f}% "
            f"({float(r['Q1_contrast_pct_q05']):.2f}-"
            f"{float(r['Q1_contrast_pct_q95']):.2f}); Q4="
            f"{float(r['Q4_contrast_pct_median']):.2f}% "
            f"({float(r['Q4_contrast_pct_q05']):.2f}-"
            f"{float(r['Q4_contrast_pct_q95']):.2f})"
        )

    report.extend(
        [
            "",
            (
                "Panels a-c use the existing Script 13/E-OBS observational workflow. "
                "Panels d-e use outputs/subthreshold_persistence/"
                "one_to_one_interval_summary.csv from Script 14."
            ),
            (
                "The quantity previously labelled recruitment is unchanged numerically "
                "and is labelled exceedance expansion in this combined-paper figure."
            ),
            (
                "Error bars in panels d-e are 5th-95th percentile ranges across "
                "randomized one-to-one matching realizations; they characterize "
                "matching-design robustness, not spatial sampling uncertainty."
            ),
        ]
    )

    txt.write_text("\n".join(report))

    print(png)
    print(pdf)
    print(txt)
    print("\n".join(report))


if __name__ == "__main__":
    main()
