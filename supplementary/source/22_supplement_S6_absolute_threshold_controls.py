#!/usr/bin/env python3
"""
Supplementary Figure S6
=======================

Fixed absolute-threshold robustness with geographic restriction and
reference-JJA-mean control.

Purpose
-------
This script addresses the principal interpretation issue for the very high
absolute-threshold persistence correlations: broad climatological gradients
could contribute to the raw Europe-wide relationship.

It therefore combines:
    (a) raw block-scale persistence at 25 and 27.5 C;
    (b) one-to-one directional consistency at 25 C for Europe, same AR6,
        and same country;
    (c) the same at 27.5 C;
    (d) partial Spearman persistence after conditioning on reference JJA
        mean temperature.

The matching summaries are reused directly from Script 16. The only new
calculation is the strict-Europe 0.5-degree reference-JJA-mean cache and the
partial-rank analysis.

Inputs
------
data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc
data/derived/europe_reference_diagnostics_v31_strict_europe.nc
data/derived/absolute_threshold_recruitment_blocks_v31.csv
outputs/absolute_threshold_recruitment/persistence_correlations.csv
outputs/absolute_threshold_recruitment/one_to_one_interval_summary.csv

Outputs
-------
outputs/supplement/
    figureS6_absolute_threshold_geographic_control.png
    figureS6_absolute_threshold_geographic_control.pdf
    figureS6_absolute_threshold_geographic_control.txt
    figureS6_jja_mean_partial_rank.csv
    reference_jja_mean_0p5deg_v31.csv

Notes
-----
- Raw and partial block-scale rank correlations are descriptive.
- The geographically restricted one-to-one matching results are the primary
  robustness evidence against a broad continental gradient explanation.
- The 5th-95th percentile matching ranges quantify matching-realization
  robustness, not spatial sampling uncertainty.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from threshold_recruitment.eobs import open_eobs_tg, select_jja


BANDS = [
    ("1_to_2C", r"$+1\to+2$"),
    ("2_to_3C", r"$+2\to+3$"),
    ("3_to_4C", r"$+3\to+4$"),
]

SCOPES = [
    ("europe", "Europe"),
    ("same_ar6", "Same AR6"),
    ("same_country", "Same country"),
]


def block_lower(values, resolution):
    return np.floor(np.asarray(values, float) / float(resolution)) * float(resolution)


def weighted_mean(values, weights):
    x = np.asarray(values, float)
    w = np.asarray(weights, float)
    good = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(good):
        return np.nan
    return float(np.sum(x[good] * w[good]) / np.sum(w[good]))


def rank_values(x):
    return pd.Series(np.asarray(x, float)).rank(method="average").to_numpy(float)


def residualize(y, X):
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    design = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def spearman_rho(x, y):
    z = pd.DataFrame(
        {
            "x": np.asarray(x, float),
            "y": np.asarray(y, float),
        }
    ).replace([np.inf, -np.inf], np.nan).dropna()

    if len(z) < 3:
        return np.nan, len(z)

    rx = rank_values(z["x"])
    ry = rank_values(z["y"])
    return float(np.corrcoef(rx, ry)[0, 1]), len(z)


def partial_spearman(x, y, controls):
    arrays = {
        "x": np.asarray(x, float),
        "y": np.asarray(y, float),
    }

    controls = np.asarray(controls, float)
    if controls.ndim == 1:
        controls = controls[:, None]

    for j in range(controls.shape[1]):
        arrays[f"c{j}"] = controls[:, j]

    z = (
        pd.DataFrame(arrays)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if len(z) < max(10, controls.shape[1] + 4):
        return np.nan, len(z)

    rx = rank_values(z["x"])
    ry = rank_values(z["y"])

    C = np.column_stack(
        [rank_values(z[f"c{j}"]) for j in range(controls.shape[1])]
    )

    rx_res = residualize(rx, C)
    ry_res = residualize(ry, C)

    return float(np.corrcoef(rx_res, ry_res)[0, 1]), len(z)


def compute_reference_jja_mean_blocks(
    eobs_path,
    strict_path,
    resolution,
    min_native_cells,
    chunks_time,
    cache_path,
):
    """
    Compute strict-Europe 1991-2020 JJA mean temperature on the same 0.5-degree
    block support used by the matching analyses.
    """
    print("Computing 1991-2020 strict-Europe JJA mean block cache.")

    strict = xr.open_dataset(strict_path)

    if "analysis_mask" not in strict:
        raise KeyError(
            "Strict diagnostics require an 'analysis_mask' variable."
        )

    tg = open_eobs_tg(
        eobs_path,
        chunks={"time": int(chunks_time)},
    )
    ref = select_jja(tg, 1991, 2020)

    # Dask/xarray performs the time reduction before materializing the
    # 2-D field, keeping memory use modest.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        jja_mean = ref.mean("time", skipna=True).load()

    mask = strict["analysis_mask"] == 1

    # Match coordinates explicitly.
    jja_mean = jja_mean.sel(
        latitude=mask.latitude,
        longitude=mask.longitude,
    )

    mean_arr = np.asarray(jja_mean.values, float)
    mask_arr = np.asarray(mask.values, bool)

    lat = np.asarray(mask.latitude.values, float)
    lon = np.asarray(mask.longitude.values, float)

    lat_grid = np.broadcast_to(lat[:, None], mask_arr.shape)
    lon_grid = np.broadcast_to(lon[None, :], mask_arr.shape)

    good = mask_arr & np.isfinite(mean_arr)

    df = pd.DataFrame(
        {
            "latitude": lat_grid[good],
            "longitude": lon_grid[good],
            "reference_jja_mean_degC": mean_arr[good],
        }
    )

    df["lat_block"] = block_lower(
        df["latitude"].to_numpy(float),
        resolution,
    )
    df["lon_block"] = block_lower(
        df["longitude"].to_numpy(float),
        resolution,
    )
    df["area_weight"] = np.cos(
        np.deg2rad(df["latitude"].to_numpy(float))
    )

    rows = []

    for (latb, lonb), g in df.groupby(
        ["lat_block", "lon_block"],
        observed=True,
        sort=True,
    ):
        if len(g) < int(min_native_cells):
            continue

        w = g["area_weight"].to_numpy(float)

        rows.append(
            {
                "lat_block": float(latb),
                "lon_block": float(lonb),
                "latitude": weighted_mean(g["latitude"], w),
                "longitude": weighted_mean(g["longitude"], w),
                "n_native_cells": int(len(g)),
                "reference_jja_mean_degC": weighted_mean(
                    g["reference_jja_mean_degC"],
                    w,
                ),
            }
        )

    out = pd.DataFrame(rows).sort_values(
        ["lat_block", "lon_block"]
    ).reset_index(drop=True)

    if len(out) < 3500:
        raise RuntimeError(
            f"Only {len(out):,} mean-temperature blocks were produced; "
            "expected approximately 4,020. Check the strict mask and "
            "block definition."
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache_path, index=False)

    print(f"Wrote {cache_path}")
    print(f"Reference-JJA-mean blocks: {len(out):,}")

    return out


def load_or_compute_mean_cache(args):
    cache = Path(args.mean_cache)

    if cache.exists() and not args.recompute_mean_cache:
        print(f"Reusing reference-JJA-mean cache: {cache}")
        return pd.read_csv(cache)

    eobs = Path(args.eobs)
    strict = Path(args.strict_diagnostics)

    if not eobs.exists():
        raise FileNotFoundError(eobs)
    if not strict.exists():
        raise FileNotFoundError(strict)

    return compute_reference_jja_mean_blocks(
        eobs,
        strict,
        resolution=float(args.block_resolution),
        min_native_cells=int(args.min_native_cells),
        chunks_time=int(args.chunks_time),
        cache_path=cache,
    )


def ordered_band_frame(df):
    out = df.copy()
    order = [x[0] for x in BANDS]
    out["band"] = pd.Categorical(
        out["band"],
        order,
        ordered=True,
    )
    return out.sort_values("band")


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
        "--absolute-blocks",
        default="data/derived/absolute_threshold_recruitment_blocks_v31.csv",
    )
    p.add_argument(
        "--persistence",
        default=(
            "outputs/absolute_threshold_recruitment/"
            "persistence_correlations.csv"
        ),
    )
    p.add_argument(
        "--intervals",
        default=(
            "outputs/absolute_threshold_recruitment/"
            "one_to_one_interval_summary.csv"
        ),
    )
    p.add_argument(
        "--mean-cache",
        default="data/derived/reference_jja_mean_0p5deg_v31.csv",
    )
    p.add_argument(
        "--output-dir",
        default="outputs/supplement",
    )
    p.add_argument(
        "--thresholds",
        default="25,27.5",
        help="Comma-separated thresholds to display; default 25,27.5.",
    )
    p.add_argument("--block-resolution", type=float, default=0.5)
    p.add_argument("--min-native-cells", type=int, default=12)
    p.add_argument("--chunks-time", type=int, default=365)
    p.add_argument(
        "--recompute-mean-cache",
        action="store_true",
    )
    p.add_argument("--dpi", type=int, default=400)

    args = p.parse_args()

    thresholds = [
        float(x.strip())
        for x in args.thresholds.split(",")
        if x.strip()
    ]

    if len(thresholds) != 2:
        raise ValueError(
            "This S6 layout expects exactly two thresholds, "
            "normally 25 and 27.5 C."
        )

    blocks_path = Path(args.absolute_blocks)
    corr_path = Path(args.persistence)
    intervals_path = Path(args.intervals)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    for path in [blocks_path, corr_path, intervals_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"{path}\nRun 16_absolute_threshold_recruitment_robustness.py "
                "first."
            )

    blocks = pd.read_csv(blocks_path)
    corr = pd.read_csv(corr_path)
    intervals = pd.read_csv(intervals_path)
    means = load_or_compute_mean_cache(args)

    need_blocks = [
        "threshold_degC",
        "lat_block",
        "lon_block",
        "r_1C",
        "baseline_ehd",
        "recruitment_1_to_2C_degCday",
        "recruitment_2_to_3C_degCday",
        "recruitment_3_to_4C_degCday",
    ]
    missing = [c for c in need_blocks if c not in blocks.columns]
    if missing:
        raise KeyError(
            "Absolute-threshold block cache missing:\n"
            + "\n".join(missing)
        )

    mean_need = [
        "lat_block",
        "lon_block",
        "reference_jja_mean_degC",
    ]
    missing = [c for c in mean_need if c not in means.columns]
    if missing:
        raise KeyError(
            "JJA-mean cache missing:\n"
            + "\n".join(missing)
        )

    blocks = blocks[
        blocks["threshold_degC"].round(6).isin(
            np.round(thresholds, 6)
        )
    ].copy()

    blocks = blocks.merge(
        means[mean_need],
        on=["lat_block", "lon_block"],
        how="left",
        validate="many_to_one",
    )

    if blocks["reference_jja_mean_degC"].notna().mean() < 0.95:
        raise RuntimeError(
            "More than 5% of absolute-threshold blocks failed to match "
            "the reference-JJA-mean cache."
        )

    # --------------------------------------------------------------
    # Partial-rank results for all displayed disjoint bands.
    # --------------------------------------------------------------
    partial_rows = []

    for u in thresholds:
        g = blocks[
            np.isclose(
                blocks["threshold_degC"].to_numpy(float),
                float(u),
            )
        ].copy()

        for band, _ in BANDS:
            qcol = f"recruitment_{band}_degCday"

            raw_rho, raw_n = spearman_rho(
                g["r_1C"],
                g[qcol],
            )
            partial_rho, partial_n = partial_spearman(
                g["r_1C"],
                g[qcol],
                g[["reference_jja_mean_degC"]].to_numpy(float),
            )

            # Also report the positive-reference-EHD subset as a secondary
            # descriptive diagnostic; this is not required for the figure.
            gp = g[
                np.isfinite(g["baseline_ehd"])
                & (g["baseline_ehd"] > 0)
            ].copy()

            pos_raw, pos_raw_n = spearman_rho(
                gp["r_1C"],
                gp[qcol],
            )
            pos_partial, pos_partial_n = partial_spearman(
                gp["r_1C"],
                gp[qcol],
                gp[["reference_jja_mean_degC"]].to_numpy(float),
            )

            partial_rows.append(
                {
                    "threshold_degC": float(u),
                    "band": band,
                    "raw_spearman_rho_all_blocks": raw_rho,
                    "partial_spearman_rho_given_jja_mean_all_blocks": partial_rho,
                    "n_all_blocks": partial_n,
                    "raw_spearman_rho_positive_ehd": pos_raw,
                    "partial_spearman_rho_given_jja_mean_positive_ehd": pos_partial,
                    "n_positive_ehd_blocks": pos_partial_n,
                }
            )

    partial = pd.DataFrame(partial_rows)

    partial.to_csv(
        outdir / "figureS6_jja_mean_partial_rank.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # Figure.
    # --------------------------------------------------------------
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.labelsize": 11.0,
            "legend.fontsize": 8.8,
        }
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.4, 8.2),
        constrained_layout=True,
    )

    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    x = np.arange(3)
    xlabels = [lab for _, lab in BANDS]

    # (a) Raw persistence.
    for u in thresholds:
        g = corr[
            np.isclose(
                corr["threshold_degC"].to_numpy(float),
                float(u),
            )
            & (corr["outcome"] == "recruitment")
        ].copy()

        g = ordered_band_frame(g)

        ax_a.plot(
            x,
            g["spearman_rho_with_R1"].to_numpy(float),
            marker="o",
            lw=1.8,
            label=rf"{u:g}$^\circ$C",
        )

    ax_a.set_xticks(x, xlabels)
    ax_a.set_ylim(0.0, 1.0)
    ax_a.set_ylabel(r"Spearman $\rho$ with reference $R_1$")
    ax_a.set_xlabel(r"Warming increment ($^\circ$C)")
    ax_a.set_title("Raw block-scale persistence")
    ax_a.legend(frameon=False, loc="lower left")
    ax_a.text(
        0.01, 1.02, "a",
        transform=ax_a.transAxes,
        fontweight="bold",
        fontsize=13,
    )

    # Reusable matching-panel function.
    def draw_matching(ax, threshold):
        for scope, label in SCOPES:
            g = intervals[
                np.isclose(
                    intervals["threshold_degC"].to_numpy(float),
                    float(threshold),
                )
                & (intervals["scope"] == scope)
            ].copy()

            g = ordered_band_frame(g)

            y = g["concordance_pct_median"].to_numpy(float)
            lo = y - g["concordance_pct_q05"].to_numpy(float)
            hi = g["concordance_pct_q95"].to_numpy(float) - y

            ax.errorbar(
                x,
                y,
                yerr=np.vstack([lo, hi]),
                marker="o",
                lw=1.7,
                capsize=3,
                label=label,
            )

        ax.axhline(
            50.0,
            lw=0.8,
            ls="--",
            alpha=0.6,
        )
        ax.set_xticks(x, xlabels)
        ax.set_ylim(50.0, 92.0)
        ax.set_xlabel(
            r"Warming increment ($^\circ$C)"
        )
        ax.set_ylabel("Directional consistency (%)")
        ax.legend(frameon=False, loc="upper right")

    # (b) 25 C matching.
    draw_matching(ax_b, thresholds[0])
    ax_b.set_title(
        rf"{thresholds[0]:g}$^\circ$C: geographically restricted matching"
    )
    ax_b.text(
        0.01, 1.02, "b",
        transform=ax_b.transAxes,
        fontweight="bold",
        fontsize=13,
    )

    # (c) 27.5 C matching.
    draw_matching(ax_c, thresholds[1])
    ax_c.set_title(
        rf"{thresholds[1]:g}$^\circ$C: geographically restricted matching"
    )
    ax_c.text(
        0.01, 1.02, "c",
        transform=ax_c.transAxes,
        fontweight="bold",
        fontsize=13,
    )

    # (d) JJA-mean controlled persistence.
    for u in thresholds:
        g = partial[
            np.isclose(
                partial["threshold_degC"].to_numpy(float),
                float(u),
            )
        ].copy()

        g = ordered_band_frame(g)

        ax_d.plot(
            x,
            g[
                "partial_spearman_rho_given_jja_mean_all_blocks"
            ].to_numpy(float),
            marker="o",
            lw=1.8,
            label=rf"{u:g}$^\circ$C",
        )

    ax_d.set_xticks(x, xlabels)
    ax_d.set_ylim(-1.0, 1.0)
    ax_d.axhline(0.0, linewidth=0.8)
    ax_d.set_xlabel(
        r"Warming increment ($^\circ$C)"
    )
    ax_d.set_ylabel(
        r"Partial $\rho$ given reference JJA mean"
    )
    ax_d.set_title(
        "Persistence after mean-temperature control"
    )
    ax_d.legend(frameon=False, loc="lower left")
    ax_d.text(
        0.01, 1.02, "d",
        transform=ax_d.transAxes,
        fontweight="bold",
        fontsize=13,
    )

    base = outdir / "figureS6_absolute_threshold_geographic_control"

    fig.savefig(
        base.with_suffix(".png"),
        dpi=int(args.dpi),
        bbox_inches="tight",
    )
    fig.savefig(
        base.with_suffix(".pdf"),
        bbox_inches="tight",
    )
    plt.close(fig)

    # --------------------------------------------------------------
    # Text report.
    # --------------------------------------------------------------
    report = [
        "Supplementary Figure S6",
        "=======================",
        "",
        "Partial-rank persistence after conditioning on reference JJA mean:",
    ]

    for _, r in partial.sort_values(
        ["threshold_degC", "band"]
    ).iterrows():
        report.append(
            f"- {r['threshold_degC']:g} C / {r['band']}: "
            f"raw rho={r['raw_spearman_rho_all_blocks']:.6f}; "
            f"partial rho={r['partial_spearman_rho_given_jja_mean_all_blocks']:.6f}; "
            f"n={int(r['n_all_blocks']):,}; "
            f"positive-EHD partial rho="
            f"{r['partial_spearman_rho_given_jja_mean_positive_ehd']:.6f} "
            f"(n={int(r['n_positive_ehd_blocks']):,})."
        )

    report.extend(
        [
            "",
            "Matching guardrail:",
            (
                "Panels b-c reuse the 1,000 one-to-one matching summaries "
                "from Script 16. The 5th-95th percentile ranges reflect "
                "matching-realization robustness, not spatial sampling "
                "uncertainty."
            ),
            (
                "Same-AR6 and same-country matching are emphasized because "
                "the raw Europe-wide absolute-threshold correlations can "
                "partly reflect broad climatological temperature gradients."
            ),
        ]
    )

    txt = base.with_suffix(".txt")
    txt.write_text("\n".join(report))

    print(base.with_suffix(".png"))
    print(base.with_suffix(".pdf"))
    print(txt)
    print(outdir / "figureS6_jja_mean_partial_rank.csv")
    print()
    print("\n".join(report))


if __name__ == "__main__":
    main()
