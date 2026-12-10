#!/usr/bin/env python3
"""
Supplementary Figure S2
=======================

Warm-tail descriptors and disjoint later recruitment.

Purpose
-------
This script addresses the key reviewer-proofing question:

    Does R1 remain informative about recruitment during +1 -> +2 C
    after accounting for familiar location/scale and warm-tail descriptors?

The target outcome is deliberately DISJOINT from the interval defining R1:
Q_{1->2} is recruited from reference temperatures in (u-2, u-1], whereas
R1 is defined from (u-1, u].

Panels
------
(a) R1 versus the Bekris-style 0.5-sigma shift ratio.
(b) Spearman association of R1 and established distribution descriptorsF
    with Q_{1->2}.
(c) Partial Spearman association between R1 and Q_{1->2}, using one common
    complete-case sample, after conditioning on:
        - JJA standard deviation;
        - P95-P50 warm-tail span;
        - Bekris-style shift ratio;
        - all three jointly.

Inputs
------
data/derived/recruitment_potential_blocks_v31.csv
data/derived/tail_metrics_0p5deg_v31.csv

The tail-metric cache is produced by 10_compare_tail_metrics.py.
The recruitment block cache is produced by
13_recruitment_potential_later_response.py.

Outputs
-------
outputs/supplement/
    figureS2_tail_metrics_disjoint_partial_rank.png
    figureS2_tail_metrics_disjoint_partial_rank.pdf
    figureS2_tail_metrics_disjoint_partial_rank.txt
    figureS2_descriptor_correlations.csv
    figureS2_partial_rank_results.csv
    figureS2_merged_blocks.csv

Notes
-----
- This is a descriptive block-scale analysis; it does not treat blocks as
  independent statistical replicates.
- "Partial Spearman" is implemented by rank-transforming all variables,
  residualizing ranked R1 and ranked Q_{1->2} against ranked conditioning
  variables by OLS, and correlating the two residual series.
- All panel-c estimates use the SAME complete-case block sample so attenuation
  across conditioning sets is directly comparable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TARGET = "recruitment_1_to_2C_degCday"

DESCRIPTORS = [
    ("r_1C", r"$R_1$"),
    ("shift_ratio_bekris", "Bekris shift ratio"),
    ("shift_ratio_pooled_jja", "Pooled-JJA shift ratio"),
    ("p95_minus_p50_degC", "P95-P50 span"),
    ("p95_minus_p50_sigma", "Standardized P95-P50 span"),
    ("jja_std_degC", "JJA standard deviation"),
    ("anomaly_skewness", "Calendar-day-anomaly skewness"),
]

JOINT_CONTROLS = [
    "jja_std_degC",
    "p95_minus_p50_degC",
    "shift_ratio_bekris",
]


def spearman_rho(x, y):
    x = pd.Series(np.asarray(x, float))
    y = pd.Series(np.asarray(y, float))
    good = x.notna() & y.notna()
    if int(good.sum()) < 3:
        return np.nan, int(good.sum())
    rx = x[good].rank(method="average").to_numpy(float)
    ry = y[good].rank(method="average").to_numpy(float)
    return float(np.corrcoef(rx, ry)[0, 1]), int(good.sum())


def rank_values(x):
    return pd.Series(np.asarray(x, float)).rank(method="average").to_numpy(float)


def residualize(y, X):
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    design = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def partial_spearman_complete_case(df, xcol, ycol, controls):
    """
    Rank residualization on an already complete-case dataframe.
    """
    cols = [xcol, ycol] + list(controls)
    z = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()

    if len(z) < max(10, len(controls) + 4):
        return np.nan, len(z)

    ranked = pd.DataFrame(
        {c: rank_values(z[c]) for c in cols},
        index=z.index,
    )

    rx = ranked[xcol].to_numpy(float)
    ry = ranked[ycol].to_numpy(float)

    if controls:
        C = ranked[list(controls)].to_numpy(float)
        rx = residualize(rx, C)
        ry = residualize(ry, C)

    rho = float(np.corrcoef(rx, ry)[0, 1])
    return rho, len(z)


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--recruitment-blocks",
        default="data/derived/recruitment_potential_blocks_v31.csv",
    )
    p.add_argument(
        "--tail-metrics",
        default="data/derived/tail_metrics_0p5deg_v31.csv",
    )
    p.add_argument(
        "--output-dir",
        default="outputs/supplement",
    )
    p.add_argument(
        "--hexbin-gridsize",
        type=int,
        default=48,
    )
    p.add_argument("--dpi", type=int, default=400)

    args = p.parse_args()

    recruitment_path = Path(args.recruitment_blocks)
    tail_path = Path(args.tail_metrics)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not recruitment_path.exists():
        raise FileNotFoundError(
            f"{recruitment_path}\n"
            "Run 13_recruitment_potential_later_response.py first."
        )

    if not tail_path.exists():
        raise FileNotFoundError(
            f"{tail_path}\n"
            "Run 10_compare_tail_metrics.py first or provide --tail-metrics."
        )

    rec = pd.read_csv(recruitment_path)
    tails = pd.read_csv(tail_path)

    need_rec = [
        "lat_block",
        "lon_block",
        "r_1C",
        TARGET,
    ]
    need_tail = [
        "lat_block",
        "lon_block",
        "shift_ratio_bekris",
        "shift_ratio_pooled_jja",
        "p95_minus_p50_degC",
        "p95_minus_p50_sigma",
        "jja_std_degC",
        "anomaly_skewness",
    ]

    missing = [c for c in need_rec if c not in rec.columns]
    if missing:
        raise KeyError(
            "Recruitment block cache missing columns:\n"
            + "\n".join(missing)
        )

    missing = [c for c in need_tail if c not in tails.columns]
    if missing:
        raise KeyError(
            "Tail-metric cache missing columns:\n"
            + "\n".join(missing)
        )

    # Avoid duplicate non-key columns from the two caches.
    rec_cols = list(dict.fromkeys(
        need_rec
        + [
            c for c in [
                "latitude",
                "longitude",
                "baseline_ehd",
                "ar6_region",
                "n_native_cells",
            ]
            if c in rec.columns
        ]
    ))

    merged = rec[rec_cols].merge(
        tails[need_tail],
        on=["lat_block", "lon_block"],
        how="inner",
        validate="one_to_one",
    )

    merged = merged.replace([np.inf, -np.inf], np.nan)

    if len(merged) < 3500:
        raise RuntimeError(
            f"Only {len(merged):,} blocks survived the merge; expected "
            "approximately 4,020. Check that both caches use the same "
            "strict-Europe block definition."
        )

    merged.to_csv(
        outdir / "figureS2_merged_blocks.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # Panel-b descriptor associations with DISJOINT recruitment.
    # --------------------------------------------------------------
    descriptor_rows = []

    for col, label in DESCRIPTORS:
        rho, n = spearman_rho(merged[col], merged[TARGET])
        descriptor_rows.append(
            {
                "descriptor": col,
                "label": label,
                "spearman_rho_with_Q1_to_2": rho,
                "n_blocks": n,
            }
        )

    descriptor = pd.DataFrame(descriptor_rows)
    descriptor.to_csv(
        outdir / "figureS2_descriptor_correlations.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # Panel-c partial rank test.
    # Use one common complete-case sample for every displayed estimate.
    # --------------------------------------------------------------
    common_cols = ["r_1C", TARGET] + JOINT_CONTROLS
    common = (
        merged[common_cols]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .copy()
    )

    partial_specs = [
        ("Raw", []),
        (r"Condition on JJA $\sigma$", ["jja_std_degC"]),
        ("Condition on P95-P50", ["p95_minus_p50_degC"]),
        ("Condition on shift ratio", ["shift_ratio_bekris"]),
        (
            r"Condition jointly on $\sigma$, span, shift ratio",
            JOINT_CONTROLS,
        ),
    ]

    partial_rows = []

    # Force every result to the identical common sample.
    for label, controls in partial_specs:
        rho, n = partial_spearman_complete_case(
            common,
            "r_1C",
            TARGET,
            controls,
        )
        partial_rows.append(
            {
                "conditioning": label,
                "controls": ";".join(controls) if controls else "none",
                "partial_spearman_rho": rho,
                "n_blocks": n,
            }
        )

    partial = pd.DataFrame(partial_rows)
    partial.to_csv(
        outdir / "figureS2_partial_rank_results.csv",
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
            "legend.fontsize": 9.0,
        }
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.4, 4.6),
        constrained_layout=True,
    )

    ax_a, ax_b, ax_c = axes

    # (a) Related descriptors.
    good = (
        np.isfinite(merged["r_1C"])
        & np.isfinite(merged["shift_ratio_bekris"])
    )

    hb = ax_a.hexbin(
        100.0 * merged.loc[good, "r_1C"].to_numpy(float),
        merged.loc[good, "shift_ratio_bekris"].to_numpy(float),
        gridsize=int(args.hexbin_gridsize),
        mincnt=1,
        bins="log",
        cmap="viridis",
    )

    rho_rb, n_rb = spearman_rho(
        merged["r_1C"],
        merged["shift_ratio_bekris"],
    )

    cb = fig.colorbar(
        hb,
        ax=ax_a,
        orientation="vertical",
        pad=0.02,
        fraction=0.05,
    )
    cb.set_label(r"$0.5^\circ$ block count (log scale)")

    ax_a.set_xlabel(r"Near-threshold reservoir, $R_1$ (%)")
    ax_a.set_ylabel(r"Bekris-style $0.5\sigma$ shift ratio")
    ax_a.set_title(
        rf"Related descriptors ($\rho={rho_rb:.2f}$)"
    )
    ax_a.text(
        0.01,
        1.02,
        "a",
        transform=ax_a.transAxes,
        fontweight="bold",
        fontsize=13,
    )

    # (b) Association with disjoint Q1->2.
    plot_b = descriptor.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot_b))

    ax_b.barh(
        y,
        plot_b["spearman_rho_with_Q1_to_2"].to_numpy(float),
    )
    ax_b.set_yticks(y, plot_b["label"])
    ax_b.axvline(0.0, linewidth=0.8)
    ax_b.set_xlim(-1.0, 1.0)
    ax_b.set_xlabel(
        r"Spearman $\rho$ with $Q_{1\rightarrow2}$"
    )
    ax_b.set_title("Disjoint recruitment")
    ax_b.text(
        0.01,
        1.02,
        "b",
        transform=ax_b.transAxes,
        fontweight="bold",
        fontsize=13,
    )

    for yi, val in zip(
        y,
        plot_b["spearman_rho_with_Q1_to_2"].to_numpy(float),
    ):
        ha = "right" if val >= 0 else "left"
        dx = 0.025 if val >= 0 else -0.025
        ax_b.text(
            val + dx,
            yi,
            f"{val:.2f}",
            va="center",
            ha=ha,
            fontsize=7.5,
        )

    # (c) Partial rank on common sample.
    x = np.arange(len(partial))
    vals = partial["partial_spearman_rho"].to_numpy(float)

    ax_c.bar(
        x,
        vals,
    )
    ax_c.axhline(0.0, linewidth=0.8)
    ax_c.set_ylim(-1.0, 1.0)
    ax_c.set_xticks(
        x,
        [
            "Raw",
            r"JJA $\sigma$",
            "P95-P50",
            "Shift\nratio",
            "Joint",
        ],
    )
    ax_c.set_ylabel(
        r"Partial Spearman $\rho(R_1,Q_{1\rightarrow2})$"
    )
    ax_c.set_title(
        "R$_1$ versus standard descriptors"
    )
    ax_c.text(
        0.01,
        1.02,
        "c",
        transform=ax_c.transAxes,
        fontweight="bold",
        fontsize=13,
    )

    for xi, val in zip(x, vals):
        va = "bottom" if val >= 0 else "top"
        dy = 0.035 if val >= 0 else -0.035
        ax_c.text(
            xi,
            val + dy,
            f"{val:.2f}",
            ha="center",
            va=va,
            fontsize=8.7,
        )

    ax_c.text(
        0.98,
        0.04,
        f"common complete-case n={len(common):,}",
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.6,
    )

    base = outdir / "figureS2_tail_metrics_disjoint_partial_rank"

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
        "Supplementary Figure S2",
        "=======================",
        "",
        f"Merged strict-Europe blocks: {len(merged):,}",
        f"Common complete-case blocks for partial-rank panel: {len(common):,}",
        "",
        "Descriptor associations with disjoint Q_{1->2}:",
    ]

    for _, r in descriptor.iterrows():
        report.append(
            f"- {r['descriptor']}: "
            f"rho={r['spearman_rho_with_Q1_to_2']:.6f}, "
            f"n={int(r['n_blocks']):,}"
        )

    report.extend(
        [
            "",
            "Partial Spearman R1 versus Q_{1->2}:",
        ]
    )

    for _, r in partial.iterrows():
        report.append(
            f"- {r['conditioning']}: "
            f"rho={r['partial_spearman_rho']:.6f}, "
            f"n={int(r['n_blocks']):,}"
        )

    report.extend(
        [
            "",
            "Interpretation guardrail:",
            (
                "Q_{1->2} is supplied by reference temperatures in "
                "(u-2,u-1], which is disjoint from the (u-1,u] interval "
                "used to define R1."
            ),
            (
                "Partial-rank estimates are descriptive block-scale "
                "associations and do not imply causal control by R1."
            ),
        ]
    )

    txt = base.with_suffix(".txt")
    txt.write_text("\n".join(report))

    print(base.with_suffix(".png"))
    print(base.with_suffix(".pdf"))
    print(txt)
    print(outdir / "figureS2_descriptor_correlations.csv")
    print(outdir / "figureS2_partial_rank_results.csv")
    print()
    print("\n".join(report))


if __name__ == "__main__":
    main()
